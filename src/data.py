import argparse
import os
import re
import sys

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio

from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from models import SpeakerEncoder

# usage: python src/data.py <step> [options]
# example: python src/data.py f0 --fmin 60 --fmax 400

# options for each step, every one of them can be changed from the command line
step_options = {
    # save the waveforms of each split in a single file
    'wav': {
        # read the .wav files again even if the saved file exists
        'rebuild': False,
    },
    # features for the classical models: ltas<fft size>, mfcc<count> (mean and deviation), mfccmean<count>
    'features': {
        'features': 'ltas512,mfcc20',
    },
    # pitch of the voice in each clip, needed by groups and pseudo
    'f0': {
        'fmin': 60.0,
        'fmax': 400.0,
        # number of processes, -1 for all processors
        'jobs': -1,
    },
    # groups of similar voices, from simple features
    'groups': {
        'k': 24,
        'pca': 20,
        'seed': 0,
        'out': 'groups',
    },
    # groups of similar voices, from a neural network trained without labels
    # this replaces the saved groups, and the group numbers can be different on another computer
    'speakers': {
        'clusters': '16,32,64',
        'epochs': 60,
        'bs': 256,
        'lr': 0.001,
        'tau': 0.1,
        # number of samples in a crop
        'crop': 8000,
        'fmin': 60.0,
        'fmax': 2000.0,
        'n_mels': 48,
        'seed': 0,
        'device': 'auto',
    },
    # labels for the clips the models are most sure of, preds is a list of files from results/preds
    'pseudo': {
        'split': 'test',
        'preds': '',
        # how much of the split is kept
        'frac': 0.5,
        'out': '',
    },
}

# names of the splits and the endings used for their files
splits = ['train', 'validation', 'test']
split_endings = {
    'train': '',
    'validation': '_val',
    'test': '_test',
}

# all clips have one second
sample_rate = 16000
clip_length = 16000

# pitch intervals in Hz
f0_bands = [(0, 100), (100, 130), (130, 165), (165, 210), (210, 1000)]

# all paths are relative to the project folder
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# create the folders for the results
def create_folders():
    os.makedirs('images', exist_ok=True)
    for folder in ['cache', 'data', 'logs', 'models', 'preds', 'submissions']:
        os.makedirs(f"results/{folder}", exist_ok=True)


# create a command line option for every entry of the dictionary
def create_parser(options):
    parser = argparse.ArgumentParser(allow_abbrev=False)
    for name, value in options.items():
        if isinstance(value, bool):
            parser.add_argument(f"--{name}", action='store_true', default=value, help=f"default: {value}")
        elif isinstance(value, list):
            parser.add_argument(f"--{name}", nargs='+', default=value, help=f"default: {value}")
        else:
            parser.add_argument(f"--{name}", type=type(value), default=value, help=f"default: {value}")
    return parser


# check which GPU is available, if there is none run on the processor
def get_device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


# load the names and the labels of a split, the test data has the label -1
def load_metadata(split):
    if split == 'test':
        metadata = pd.read_csv('data/test.txt', header=None, names=['name'])
        metadata['label'] = -1
    else:
        metadata = pd.read_csv(f"data/{split}.txt", header=None, names=['name', 'label'])
    return metadata


def load_labels(split):
    return load_metadata(split)['label'].values.astype(np.int64)


# read the .wav files of a split
def read_waveforms(split, names):
    waveforms = np.zeros((len(names), clip_length), dtype=np.int16)
    for index, name in enumerate(names):
        waveform, rate = sf.read(f"data/{split}/{split}/{name}", dtype='int16')
        if rate != sample_rate:
            raise ValueError("Invalid sample rate")
        waveform = waveform[:clip_length]
        waveforms[index, :len(waveform)] = waveform
    return waveforms


# load the names, the labels and the waveforms of a split
def load_split(split):
    metadata = load_metadata(split)
    names = metadata['name'].values
    labels = metadata['label'].values.astype(np.int64)

    waveforms_path = f"results/cache/{split}_wav.npy"
    names_path = f"results/cache/{split}_names.npy"

    # use the saved waveforms if they are for the same files
    if os.path.exists(waveforms_path) and os.path.exists(names_path):
        saved_names = np.load(names_path, allow_pickle=True)
        if len(saved_names) == len(names) and (saved_names == names).all():
            return names, labels, np.load(waveforms_path)

    create_folders()
    waveforms = read_waveforms(split, names)
    np.save(waveforms_path, waveforms)
    np.save(names_path, names.astype(object))
    return names, labels, waveforms


# load all clips, in the order train, validation, test
# the position of a clip in this order is its index in all the other files
def load_all():
    split_names = []
    all_labels = []
    all_waveforms = []
    for split in splits:
        _, labels, waveforms = load_split(split)
        split_names += [split] * len(labels)
        all_labels.append(labels)
        all_waveforms.append(waveforms)
    return np.array(split_names), np.concatenate(all_labels), np.concatenate(all_waveforms)


# transform samples from integers into values between -1 and 1
def to_float(waveforms):
    return waveforms.astype(np.float32) / 32768.0


def to_tensor(waveforms, device):
    return torch.from_numpy(to_float(waveforms)).to(device)


# positions of the samples in each complete frame
def get_frame_indices(length, frame_length, hop_length):
    frame_count = 1 + (length - frame_length) // hop_length
    return np.arange(frame_length)[None, :] + hop_length * np.arange(frame_count)[:, None]


# average spectrum of each clip in dB
def calculate_ltas(waveforms, n_fft=512, hop_length=256, epsilon=1e-10, batch_size=500):
    waveforms = to_float(waveforms)
    window = np.hanning(n_fft).astype(np.float32)
    indices = get_frame_indices(waveforms.shape[1], n_fft, hop_length)

    ltas = np.zeros((len(waveforms), n_fft // 2 + 1), dtype=np.float32)
    for start in range(0, len(waveforms), batch_size):
        frames = waveforms[start:start + batch_size][:, indices] * window
        power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
        ltas[start:start + batch_size] = 10 * np.log10(power.mean(1) + epsilon)
    return ltas


# mean and standard deviation of the MFCC coefficients of each clip
def calculate_mfcc(waveforms, n_mfcc=20):
    mfcc = librosa.feature.mfcc(y=to_float(waveforms), sr=sample_rate, n_mfcc=n_mfcc,
                                n_fft=512, hop_length=160, n_mels=64, fmin=0)
    return np.concatenate([mfcc.mean(-1), mfcc.std(-1)], axis=1)


# calculate a feature from its name, for example ltas512, mfcc20 or mfccmean13
def calculate_feature(feature, waveforms):
    match = re.fullmatch(r'(ltas|mfccmean|mfcc)(\d+)', feature)
    if match is None:
        raise ValueError(f"Invalid feature name: {feature}")

    kind = match.group(1)
    size = int(match.group(2))
    if kind == 'ltas':
        return calculate_ltas(waveforms, size, size // 2)
    if kind == 'mfcc':
        return calculate_mfcc(waveforms, size)
    return calculate_mfcc(waveforms, size)[:, :size]


# load the features of all clips, several features are separated by +
def load_features(features, rebuild=False):
    values = []
    for feature in features.split('+'):
        path = f"results/cache/feat_{feature}.npy"
        if rebuild or not os.path.exists(path):
            create_folders()
            # each split is calculated separately, because librosa limits the
            # MFCC values using the maximum of all the clips it receives
            split_values = []
            for split in splits:
                _, _, waveforms = load_split(split)
                split_values.append(calculate_feature(feature, waveforms))
            np.save(path, np.concatenate(split_values))
        values.append(np.load(path))
    return np.concatenate(values, axis=1)


# median pitch of a clip, using only the loud frames
def calculate_f0(waveform, fmin, fmax):
    waveform = to_float(waveform)
    f0 = librosa.yin(waveform, fmin=fmin, fmax=fmax, sr=sample_rate, frame_length=1024, hop_length=256)
    volume = librosa.feature.rms(y=waveform, frame_length=1024, hop_length=256)[0][:len(f0)]

    loud = f0[volume > 0.5 * volume.max()]
    if len(loud) == 0:
        return np.nan
    return np.median(loud)


# load the pitch of each clip, missing values are replaced with the median of the split
def load_f0(split, fill=True):
    path = f"results/cache/{split}_f0.npy"
    if not os.path.exists(path):
        raise ValueError(f"{path} does not exist, run python src/data.py f0")

    f0 = np.load(path)
    if fill:
        f0 = np.where(np.isnan(f0), np.nanmedian(f0), f0)
    return f0


# features that describe the voice, but not the mask
# the mask changes the frequencies under 50Hz and over 3.5kHz, so they are not used
def calculate_voice_features(waveforms, f0):
    mel = librosa.feature.melspectrogram(y=to_float(waveforms), sr=sample_rate, n_fft=512, hop_length=160,
                                         n_mels=40, fmin=60, fmax=3400)
    mel = np.log(mel + 1e-8)
    mel = mel - mel.mean(1, keepdims=True) # remove the volume
    return np.concatenate([mel.mean(-1), mel.std(-1), np.log(f0)[:, None]], axis=1)


# transform waveforms into normalized spectrograms, directly on the GPU
# kind can be mel, stft (linear frequencies) or raw (the waveform is not changed)
class Frontend(nn.Module):
    def __init__(self, kind='mel', n_fft=512, win_length=0, hop_length=160, n_mels=64):
        super(Frontend, self).__init__()

        self.kind = kind
        if win_length == 0:
            win_length = n_fft

        if kind == 'mel':
            self.spectrogram = torchaudio.transforms.MelSpectrogram(
                sample_rate=sample_rate, n_fft=n_fft, win_length=win_length, hop_length=hop_length,
                f_min=0.0, f_max=8000, n_mels=n_mels, power=2.0, norm='slaney', mel_scale='slaney')
            # the center of a mel band is the frequency with the largest weight
            filters = self.spectrogram.mel_scale.fb
            frequencies = torch.linspace(0, 8000, filters.shape[0])[filters.argmax(0)]
        elif kind == 'stft':
            self.spectrogram = torchaudio.transforms.Spectrogram(
                n_fft=n_fft, win_length=win_length, hop_length=hop_length, power=2.0)
            frequencies = torch.linspace(0, 8000, n_fft // 2 + 1)
        elif kind == 'raw':
            self.spectrogram = None
            frequencies = torch.zeros(1)
        else:
            raise ValueError("Invalid front-end name")

        self.register_buffer('frequencies', frequencies.float())
        self.register_buffer('mean', torch.zeros(1))
        self.register_buffer('std', torch.ones(1))

    # spectrogram in dB, without normalization
    def transform(self, waveforms):
        if self.kind == 'raw':
            return waveforms.float().unsqueeze(1)

        with torch.autocast(waveforms.device.type, enabled=False):
            power = self.spectrogram(waveforms.float())
            return (10.0 * torch.log10(power + 1e-10)).unsqueeze(1)

    # calculate the mean and the standard deviation of each frequency over the training data
    # clips are not normalized separately, because that would remove the effect of the mask
    @torch.no_grad()
    def fit(self, waveforms, offsets=None, batch_size=500):
        if self.kind == 'raw':
            self.std = waveforms.float().std().reshape(1)
            return

        total = 0.0
        total_squared = 0.0
        count = 0
        for start in range(0, len(waveforms), batch_size):
            images = self.transform(waveforms[start:start + batch_size])
            if offsets is not None:
                images = images - offsets[start:start + batch_size, None, :, None]
            total = total + images.sum(dim=(0, 3), keepdim=True)
            total_squared = total_squared + (images ** 2).sum(dim=(0, 3), keepdim=True)
            count += images.shape[0] * images.shape[3]

        self.mean = total / count
        self.std = (total_squared / count - self.mean ** 2).clamp_min(1e-6).sqrt()

    def forward(self, waveforms, warp=0.0, offsets=None):
        images = self.transform(waveforms)
        if offsets is not None:
            images = images - offsets[:, None, :, None]
        if warp > 0 and self.kind != 'raw':
            images = self.warp_frequencies(images, warp)
        return (images - self.mean) / self.std

    # stretch or compress the frequencies between 100Hz and 3.5kHz, to imitate other voices
    # the other frequencies are not changed, because the mask affects them
    def warp_frequencies(self, images, warp, low=100.0, high=3500.0):
        batch_size, _, frequency_count, time_count = images.shape
        frequencies = self.frequencies[None]

        # random stretch for each clip
        stretch = 1.0 + (torch.rand(batch_size, 1, device=images.device) * 2 - 1) * warp

        # find which frequency has to be moved to each position
        # the last part of the interval is adjusted so that its end stays in the same place
        split = low + (high - low) * 0.8
        stretched_split = low + stretch * (split - low)
        source = torch.where(
            frequencies <= stretched_split,
            low + (frequencies - low) / stretch,
            split + (frequencies - stretched_split) * (high - split) / (high - stretched_split))
        inside = (frequencies > low) & (frequencies < high)
        source = torch.where(inside, source, frequencies.expand(batch_size, frequency_count))

        # interpolate between the two closest frequencies
        position = torch.searchsorted(self.frequencies.contiguous(), source.contiguous()).clamp(1, frequency_count - 1)
        previous = self.frequencies[position - 1]
        following = self.frequencies[position]
        weight = ((source - previous) / (following - previous).clamp_min(1e-6)).clamp(0, 1)

        previous_index = (position - 1)[:, None, :, None].expand(-1, 1, -1, time_count)
        following_index = position[:, None, :, None].expand(-1, 1, -1, time_count)
        weight = weight[:, None, :, None]
        return images.gather(2, previous_index) * (1 - weight) + images.gather(2, following_index) * weight


# shift each clip in time by a random amount, the end is moved to the beginning
def roll(waveforms, max_shift):
    if max_shift <= 0:
        return waveforms

    batch_size, length = waveforms.shape
    shifts = torch.randint(-max_shift, max_shift + 1, (batch_size, 1), device=waveforms.device)
    indices = (torch.arange(length, device=waveforms.device)[None, :] - shifts) % length
    return waveforms.gather(1, indices)


# random intervals, a different one for each clip
def get_random_intervals(batch_size, length, max_width, device):
    widths = torch.randint(0, max_width + 1, (batch_size, 1), device=device)
    starts = (torch.rand(batch_size, 1, device=device) * (length - widths)).long()
    positions = torch.arange(length, device=device)[None, :]
    return (positions >= starts) & (positions < starts + widths)


# hide random frequency bands and moments in time
def spec_augment(images, frequency_masks, frequency_width, time_masks, time_width):
    batch_size, _, frequency_count, time_count = images.shape
    mask = torch.zeros(batch_size, 1, frequency_count, time_count, dtype=torch.bool, device=images.device)

    for _ in range(frequency_masks):
        mask |= get_random_intervals(batch_size, frequency_count, frequency_width, images.device)[:, None, :, None]
    for _ in range(time_masks):
        mask |= get_random_intervals(batch_size, time_count, time_width, images.device)[:, None, None, :]

    # after normalization 0 is the mean value
    return images.masked_fill(mask, 0.0)


# replace a piece of a clip with a piece from another clip, at most half of it
# the label is mixed in the same proportion
def cutmix(waveforms, labels, probability):
    if probability <= 0:
        return waveforms, labels

    batch_size, length = waveforms.shape
    device = waveforms.device

    selected = torch.rand(batch_size, device=device) < probability
    other = torch.randperm(batch_size, device=device)
    widths = (torch.rand(batch_size, device=device) * 0.5 * length).long()
    starts = (torch.rand(batch_size, device=device) * (length - widths)).long()

    positions = torch.arange(length, device=device)[None, :]
    replaced = (positions >= starts[:, None]) & (positions < (starts + widths)[:, None]) & selected[:, None]
    proportion = replaced.float().mean(1)

    waveforms = torch.where(replaced, waveforms[other], waveforms)
    labels = (1 - proportion) * labels + proportion * labels[other]
    return waveforms, labels


# mix each clip and its label with another one, in a random proportion
def mixup(images, labels, alpha):
    if alpha <= 0:
        return images, labels

    proportion = torch.distributions.Beta(alpha, alpha).sample((len(images),)).to(images.device)
    proportion = torch.maximum(proportion, 1 - proportion)
    other = torch.randperm(len(images), device=images.device)

    image_proportion = proportion.view(-1, *([1] * (images.dim() - 1)))
    images = image_proportion * images + (1 - image_proportion) * images[other]
    labels = proportion * labels + (1 - proportion) * labels[other]
    return images, labels


# get the indices of the clips and the labels used for training, validation and testing
def build_sets(config):
    train_labels = load_labels('train')
    validation_labels = load_labels('validation')
    test_labels = load_labels('test')

    train_size = len(train_labels)
    validation_size = len(validation_labels)
    train_indices = np.arange(train_size)
    validation_indices = train_size + np.arange(validation_size)
    test_indices = train_size + validation_size + np.arange(len(test_labels))

    if config['trainval']:
        # train on the validation data too
        train_indices = np.concatenate([train_indices, validation_indices])
        train_labels = np.concatenate([train_labels, validation_labels])
    elif config['holdout']:
        # some groups of voices are used only for validation
        groups = [int(group) for group in config['holdout'].split(',')]
        train_held = np.isin(np.load(f"results/cache/{config['group_file']}.npy"), groups)
        validation_held = np.isin(np.load(f"results/cache/{config['group_file']}_val.npy"), groups)

        indices = np.concatenate([train_indices, validation_indices])
        labels = np.concatenate([train_labels, validation_labels])
        held = np.concatenate([train_held, validation_held])
        train_indices, train_labels = indices[~held], labels[~held]
        validation_indices, validation_labels = indices[held], labels[held]
        print(f"Voice groups {groups} kept for validation: {len(train_indices)} clips for training, {len(validation_indices)} for validation", flush=True)

    # add the clips labeled by other models
    for path, indices in [(config['pseudo_test'], test_indices), (config['pseudo_val'], validation_indices)]:
        if path:
            predictions = np.load(path)
            sure = (predictions > config['pseudo_thr']) | (predictions < 1 - config['pseudo_thr'])
            labels = (predictions[sure] > 0.5).astype(np.int64)
            train_indices = np.concatenate([train_indices, indices[sure]])
            train_labels = np.concatenate([train_labels, labels])
            print(f"Labels from {path}: {sure.sum()}/{len(predictions)} clips, {labels.mean():.3f} with mask", flush=True)

    return {
        'train': (train_indices, train_labels),
        'validation': (validation_indices, validation_labels),
        'test': (test_indices, test_labels),
    }


# average spectrum of the voice cluster each clip belongs to
@torch.no_grad()
def get_cluster_offsets(frontend, waveforms, cluster_count, device, batch_size=500):
    clusters = torch.from_numpy(np.load(f"results/cache/spk_clusters_{cluster_count}.npy")).long().to(device)

    spectrums = []
    for start in range(0, len(waveforms), batch_size):
        spectrums.append(frontend.transform(waveforms[start:start + batch_size]).mean(3)[:, 0])
    spectrums = torch.cat(spectrums)

    cluster_spectrums = torch.zeros(cluster_count, spectrums.shape[1], device=device).index_add_(0, clusters, spectrums)
    cluster_sizes = torch.bincount(clusters, minlength=cluster_count).clamp_min(1)
    cluster_spectrums /= cluster_sizes[:, None].float()
    return cluster_spectrums[clusters]


# save the group of each clip, one file for each split
def save_groups(name, groups, split_names):
    for split in splits:
        np.save(f"results/cache/{name}{split_endings[split]}.npy", groups[split_names == split])


# count the clips of each cluster in every split
def count_clips(clusters, cluster_count, split_names):
    counts = np.zeros((cluster_count, len(splits)), dtype=np.int64)
    for cluster in range(cluster_count):
        for index, split in enumerate(splits):
            counts[cluster, index] = np.sum((clusters == cluster) & (split_names == split))
    return counts


# how many test clips are in clusters with at least 90% test clips
# and how many training clips are in clusters with at most 10% test clips
def calculate_purity(counts):
    test_fractions = counts[:, 2] / counts.sum(1)
    test_purity = counts[test_fractions >= 0.9, 2].sum() / counts[:, 2].sum()
    train_purity = counts[test_fractions <= 0.1, 0].sum() / counts[:, 0].sum()
    return test_purity, train_purity


def save_waveforms(options):
    for split in splits:
        path = f"results/cache/{split}_wav.npy"
        if options['rebuild'] and os.path.exists(path):
            os.remove(path)
        _, labels, waveforms = load_split(split)

        # the test data has no labels
        message = f"{split}: {len(waveforms)} clips"
        if split != 'test':
            message += f", {np.sum(labels == 0)} without mask, {np.sum(labels == 1)} with mask"
        print(message)


def save_features(options):
    for feature in options['features'].split(','):
        values = load_features(feature, rebuild=True)
        print(f"{feature}: {values.shape[0]} clips, {values.shape[1]} values")


def save_f0(options):
    for split in splits:
        _, _, waveforms = load_split(split)
        f0 = Parallel(n_jobs=options['jobs'])(
            delayed(calculate_f0)(waveform, options['fmin'], options['fmax']) for waveform in waveforms)
        f0 = np.array(f0)
        np.save(f"results/cache/{split}_f0.npy", f0)
        print(f"{split:10s} median F0={np.nanmedian(f0):.0f} Hz")


def save_voice_groups(options):
    group_count = options['k']
    split_names, labels, waveforms = load_all()

    # calculate the features of each split
    features = []
    for split in splits:
        features.append(calculate_voice_features(waveforms[split_names == split], load_f0(split)))
    features = StandardScaler().fit_transform(np.concatenate(features))

    # reduce the number of features, the first one is mostly the pitch so it gets a larger weight
    features = PCA(options['pca'], random_state=options['seed']).fit_transform(features)
    features[:, 0] *= 3

    groups = KMeans(group_count, n_init=8, random_state=options['seed']).fit_predict(features)
    save_groups(options['out'], groups, split_names)

    # print the size of each group and how many training clips are with a mask
    counts = count_clips(groups, group_count, split_names)
    mask_rates = []
    print(f"{'grp':>3} {'train':>5} {'val':>4} {'test':>4}  P(mask|train)")
    for group in range(group_count):
        mask_rate = labels[(groups == group) & (split_names == 'train')].mean()
        mask_rates.append(mask_rate)
        print(f"{group:3d} {counts[group, 0]:5d} {counts[group, 1]:4d} {counts[group, 2]:4d}  {mask_rate:.2f}")
    print(f"label balance across groups: mean |P(mask)-0.5| = {np.abs(np.array(mask_rates) - 0.5).mean():.3f}")


# train the speaker encoder: two random crops of the same clip must be similar,
# and crops from different clips must be different
def train_speaker_encoder(waveforms, options, device):
    batch_size = options['bs']
    crop_length = options['crop']

    # only the frequencies that are not affected by the mask
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate, n_fft=1024, hop_length=160,
        f_min=options['fmin'], f_max=options['fmax'], n_mels=options['n_mels']).to(device)

    def transform(clips):
        images = torch.log(mel(clips) + 1e-6)
        return (images - images.mean(dim=(1, 2), keepdim=True)).unsqueeze(1) # remove the volume

    def crop(clips):
        starts = torch.randint(0, clips.shape[1] - crop_length + 1, (len(clips), 1), device=device)
        volume = 10 ** ((torch.rand(len(clips), 1, device=device) - 0.5) * 0.3)
        indices = starts + torch.arange(crop_length, device=device)[None]
        return clips.gather(1, indices) * volume

    # initialize model, optimizer and scheduler
    model = SpeakerEncoder().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options['lr'], weight_decay=0.0001)
    batch_count = len(waveforms) // batch_size
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, options['lr'], total_steps=options['epochs'] * batch_count)

    # the pair of each crop is in the other half of the batch
    pairs = torch.cat([torch.arange(batch_size, 2 * batch_size), torch.arange(0, batch_size)]).to(device)

    for epoch in range(options['epochs']):
        order = torch.randperm(len(waveforms), device=device)
        running_loss = 0.0
        for batch in range(batch_count):
            clips = waveforms[order[batch * batch_size:(batch + 1) * batch_size]]
            first = F.normalize(model(transform(crop(clips))), dim=1)
            second = F.normalize(model(transform(crop(clips))), dim=1)
            outputs = torch.cat([first, second])

            # a crop must not be compared with itself
            similarity = outputs @ outputs.t() / options['tau']
            similarity.fill_diagonal_(-1e9)
            loss = F.cross_entropy(similarity, pairs)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        if (epoch + 1) % 10 == 0 or epoch + 1 == options['epochs']:
            print(f"Training speaker encoder - epoch {epoch+1}/{options['epochs']} - loss: {running_loss / batch_count:.3f}", flush=True)

    # calculate the embedding of each clip
    model.eval()
    embeddings = []
    with torch.no_grad():
        for start in range(0, len(waveforms), 500):
            images = transform(waveforms[start:start + 500])
            embeddings.append(F.normalize(model.embed(images), dim=1))
    return torch.cat(embeddings).cpu().numpy()


def save_speaker_clusters(options):
    torch.manual_seed(options['seed'])
    device = get_device(options['device'])
    split_names, labels, waveforms = load_all()

    embeddings = train_speaker_encoder(to_tensor(waveforms, device), options, device)
    np.save('results/cache/spk_emb.npy', embeddings)

    for cluster_count in options['clusters'].split(','):
        cluster_count = int(cluster_count)
        clusters = KMeans(cluster_count, n_init=4, random_state=options['seed']).fit_predict(embeddings)
        np.save(f"results/cache/spk_clusters_{cluster_count}.npy", clusters)
        save_groups(f"groups_spk{cluster_count}", clusters, split_names)

        # if the clusters are speakers, about half of the clips in each one are with a mask
        counts = count_clips(clusters, cluster_count, split_names)
        test_purity, train_purity = calculate_purity(counts)
        differences = []
        for cluster in range(cluster_count):
            if counts[cluster, 0] > 20:
                mask_rate = labels[(clusters == cluster) & (split_names == 'train')].mean()
                differences.append(abs(mask_rate - 0.5))
        print(f"K={cluster_count}: test clips in >=90%-test clusters {test_purity:.3f} | train clips in <=10%-test clusters {train_purity:.3f} "
              f"| train-cluster P(mask) mean |P-.5| {np.mean(differences):.3f}, max {np.max(differences):.3f}")


# label the clips the models are most sure of
# in each pitch interval half of the clips are with a mask, like in the training data
def save_pseudo_labels(options):
    if not options['preds'] or not options['out']:
        raise ValueError("The options --preds and --out are required")

    # average the predictions of the models
    predictions = []
    for file in options['preds'].split(','):
        predictions.append(np.load(f"results/preds/{file}"))
    predictions = np.mean(predictions, axis=0)
    f0 = load_f0(options['split'])

    # 1 is with mask, 0 is without mask and 0.5 is for the clips that are not used
    labels = np.full(len(predictions), 0.5)
    for low, high in f0_bands:
        band = np.where((f0 >= low) & (f0 < high))[0]
        count = int(options['frac'] * len(band) / 2)

        # the clips with the largest and the smallest predictions
        positive = band[np.argsort(-predictions[band])][:count]
        negative = band[np.argsort(predictions[band])][:count]
        positive = positive[predictions[positive] > 0.5]
        negative = negative[predictions[negative] < 0.5]

        labels[positive] = 1.0
        labels[negative] = 0.0

        message = f"band {low}-{high}: n={len(band)} kept {len(positive)} mask + {len(negative)} no-mask"
        if len(positive) > 0 and len(negative) > 0:
            message += f"; min conf pos={predictions[positive].min():.2f} max neg={predictions[negative].max():.2f}"
        print(message)

    np.save(f"results/preds/{options['out']}", labels)
    print(f"saved {options['out']}: kept {np.sum(labels != 0.5)} / {len(labels)}")


# steps list, all runs the ones that do not need trained models
steps = {
    'wav': save_waveforms,
    'features': save_features,
    'f0': save_f0,
    'groups': save_voice_groups,
    'speakers': save_speaker_clusters,
    'pseudo': save_pseudo_labels,
}
all_steps = ['wav', 'features', 'f0', 'groups', 'speakers']


if __name__ == '__main__':
    step = sys.argv[1] if len(sys.argv) > 1 else ''
    if step not in steps and step != 'all':
        raise ValueError(f"Choose a step: {', '.join(steps)} or all")

    create_folders()
    if step == 'all':
        for name in all_steps:
            print(f"Running {name}", flush=True)
            steps[name](step_options[name])
    else:
        options = vars(create_parser(step_options[step]).parse_args(sys.argv[2:]))
        steps[step](options)
