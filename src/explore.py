import hashlib
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from data import (calculate_ltas, calculate_mfcc, calculate_purity, count_clips, create_folders, get_frame_indices,
                  load_all, load_f0, load_split, sample_rate, splits, to_float)

# usage: python src/explore.py <analysis> [<analysis> ...]
#        python src/explore.py overview f0
#        python src/explore.py all

# frequencies of the average spectrum
ltas_frequencies = np.fft.rfftfreq(512, 1 / sample_rate)

# frequency intervals in Hz
class_bands = [(0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000), (6000, 8000)]
low_bands = [(0, 20), (20, 50), (50, 80), (80, 150)]
split_bands = [(0, 50), (50, 300), (300, 1000), (1000, 2000), (2000, 3500), (3500, 4500), (4500, 6000), (6000, 7500), (7500, 8001)]

# chart colors for each split
split_colors = {
    'train': 'C0',
    'validation': 'C1',
    'test': 'C2',
}


# save an image and close it
def save_figure(figure, name, dpi=110):
    figure.tight_layout()
    figure.savefig(f"images/{name}.png", dpi=dpi)
    plt.close(figure)


# volume of each frame in dB
def calculate_frame_volume(waveforms, frame_length=400, hop_length=160):
    indices = get_frame_indices(waveforms.shape[1], frame_length, hop_length)
    frames = to_float(waveforms)[:, indices]
    return 10 * np.log10((frames ** 2).mean(-1) + 1e-10)


# find which frequencies are in an interval
def select_band(frequencies, band):
    low, high = band
    return (frequencies >= low) & (frequencies < high)


# print the volume, the peak and the silence of the clips in each split
def print_levels(split, labels, waveforms):
    samples = to_float(waveforms)
    volume = 10 * np.log10((samples ** 2).mean(1) + 1e-10)
    peak = np.abs(samples).max(1)

    # a frame is silent if it is 40dB under the loudest one
    frame_volume = calculate_frame_volume(waveforms)
    silent = (frame_volume < frame_volume.max(1, keepdims=True) - 40).mean(1)

    clipped = (np.abs(waveforms) >= 32767).any(1).mean()
    empty_end = (waveforms[:, -1600:] == 0).all(1).mean()
    has_labels = (labels >= 0).all()

    print(f"[{split}] n={len(waveforms)} labels={np.bincount(labels) if has_labels else '-'}")
    print(f"  rms dBFS mean={volume.mean():.1f} std={volume.std():.1f} min={volume.min():.1f} max={volume.max():.1f}")
    print(f"  peak mean={peak.mean():.3f}  clipped={clipped:.3f}  zero last 100ms={empty_end:.3f}  silent-frame frac={silent.mean():.3f}")
    print(f"  dc mean={samples.mean(1).mean():.2e}")

    if has_labels:
        for label in [0, 1]:
            selected = labels == label
            print(f"  class {label}: rms={volume[selected].mean():.2f}+-{volume[selected].std():.2f}  "
                  f"peak={peak[selected].mean():.3f}  silent={silent[selected].mean():.3f}")


# check if the same clip appears more than once
def print_duplicates(data):
    clips = {}
    for split in splits:
        names, _, waveforms = data[split]
        for name, waveform in zip(names, waveforms):
            code = hashlib.md5(waveform.tobytes()).hexdigest()
            if code not in clips:
                clips[code] = []
            clips[code].append((split, name))

    duplicates = [clip for clip in clips.values() if len(clip) > 1]
    print(f"exact duplicate groups: {len(duplicates)}", duplicates[:5])


# check if clips with consecutive names are from the same recording
def print_order(names, labels, waveforms):
    order = np.argsort([int(name.split('.')[0]) for name in names])
    labels = labels[order]
    waveforms = waveforms[order].astype(np.float32)

    same_label = (labels[1:] == labels[:-1]).mean()
    print(f"train: P(label[i]==label[i+1]) over sorted ids = {same_label:.3f} (random ~0.50)")

    # difference between the end of a clip and the start of the next one
    starts = waveforms[:, 0]
    ends = waveforms[:, -1]
    difference = np.abs(starts[1:] - ends[:-1]).mean()
    random_order = np.random.permutation(len(waveforms))[:len(waveforms) - 1]
    random_difference = np.abs(starts[random_order] - ends[:-1]).mean()
    print(f"train: mean |start(i+1)-end(i)| sorted={difference:.1f} vs random pairs={random_difference:.1f}")


# levels, duplicates, order of the files and average spectrum of each class
def explore_overview():
    data = {}
    for split in splits:
        data[split] = load_split(split)
        _, labels, waveforms = data[split]
        print_levels(split, labels, waveforms)

    print_duplicates(data)

    names, labels, waveforms = data['train']
    print_order(names, labels, waveforms)

    # average spectrum of each class
    ltas = calculate_ltas(waveforms)
    without_mask = ltas[labels == 0].mean(0)
    with_mask = ltas[labels == 1].mean(0)
    difference = with_mask - without_mask
    effect = difference / ltas.std(0)

    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    axes[0].plot(ltas_frequencies, without_mask, label='no mask (0)')
    axes[0].plot(ltas_frequencies, with_mask, label='mask (1)')
    axes[0].set_ylabel('LTAS dB')
    axes[0].legend()
    axes[1].plot(ltas_frequencies, effect)
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].set_ylabel('effect size (m1-m0)/std')
    axes[1].set_xlabel('Hz')
    save_figure(figure, 'ltas_train')

    for band in class_bands:
        selected = select_band(ltas_frequencies, band)
        print(f"  LTAS {band[0]:>4}-{band[1]:<4} Hz: m1-m0={difference[selected].mean():+.2f} dB  effect={effect[selected].mean():+.3f}")

    # the same without the volume of each clip
    normalized = ltas - ltas.mean(1, keepdims=True)
    effect = (normalized[labels == 1].mean(0) - normalized[labels == 0].mean(0)) / normalized.std(0)
    for band in class_bands:
        selected = select_band(ltas_frequencies, band)
        print(f"  level-normalised LTAS {band[0]:>4}-{band[1]:<4} Hz: effect={effect[selected].mean():+.3f}")


# low frequencies, noise and examples of spectrograms
def explore_low_frequencies():
    names, labels, waveforms = load_split('train')
    samples = to_float(waveforms)
    print('peak value distribution:', np.percentile(np.abs(samples).max(1), [0, 1, 50, 99, 100]))

    # average value of each clip
    offsets = samples.mean(1)
    for label in [0, 1]:
        selected = offsets[labels == label]
        print(f"class {label}: dc mean={selected.mean():+.2e} |dc| mean={np.abs(selected).mean():.2e}")

    # difference between classes at low frequencies
    frequencies, power = scipy.signal.welch(samples, fs=sample_rate, nperseg=4096, axis=-1)
    power = 10 * np.log10(power + 1e-12)
    difference = power[labels == 1].mean(0) - power[labels == 0].mean(0)
    effect = difference / power.std(0)
    for band in low_bands:
        selected = select_band(frequencies, band)
        print(f"  {band[0]:>3}-{band[1]:<3} Hz: m1-m0={difference[selected].mean():+.2f} dB effect={effect[selected].mean():+.3f}")

    # spectrum of the quietest and of the loudest frames in the first 2000 clips
    indices = get_frame_indices(samples.shape[1], 512, 256)
    frames = samples[:2000][:, indices] * np.hanning(512)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    order = np.argsort(power.sum(-1), axis=1)
    frame_count = len(indices)
    quiet = np.take_along_axis(power, order[:, :frame_count // 10, None], 1)
    loud = np.take_along_axis(power, order[:, -frame_count // 10:, None], 1)
    quiet = 10 * np.log10(quiet.mean(1) + 1e-12)
    loud = 10 * np.log10(loud.mean(1) + 1e-12)

    figure, axis = plt.subplots(figsize=(9, 4))
    axis.plot(ltas_frequencies, quiet.mean(0), label='quietest 10% frames')
    axis.plot(ltas_frequencies, loud.mean(0), label='loudest 10% frames')
    axis.legend()
    axis.set_xlabel('Hz')
    axis.set_ylabel('dB')
    save_figure(figure, 'noise_floor')

    # two examples from each class
    examples = np.concatenate([np.where(labels == 0)[0][:2], np.where(labels == 1)[0][:2]])
    figure, axes = plt.subplots(2, 2, figsize=(11, 6))
    for axis, index in zip(axes.flat, examples):
        axis.specgram(samples[index], NFFT=512, Fs=sample_rate, noverlap=384, cmap='magma')
        axis.set_title(f"{names[index]} label={labels[index]}")
    save_figure(figure, 'examples', dpi=100)


# check how well a classifier can tell two sets of clips apart, 0.5 means that it can not
def calculate_separation(first, second):
    # use the same number of clips from both sets
    generator = np.random.default_rng(0)
    count = min(len(first), len(second))
    first = first[generator.permutation(len(first))[:count]]
    second = second[generator.permutation(len(second))[:count]]

    features = np.concatenate([first, second])
    targets = np.concatenate([np.zeros(count), np.ones(count)])
    model = HistGradientBoostingClassifier(max_iter=300)
    predictions = cross_val_predict(model, features, targets, cv=5, method='predict_proba')[:, 1]
    return roc_auc_score(targets, predictions)


# compare the splits using a classifier
def explore_adversarial():
    features = {}
    for split in splits:
        _, _, waveforms = load_split(split)
        features[split] = np.concatenate([calculate_ltas(waveforms), calculate_mfcc(waveforms)], axis=1)

    print(f"train vs validation AUC = {calculate_separation(features['train'], features['validation']):.3f}")
    print(f"train vs test       AUC = {calculate_separation(features['train'], features['test']):.3f}")
    print(f"validation vs test  AUC = {calculate_separation(features['validation'], features['test']):.3f}")

    # two random halves of the training data must be the same
    order = np.random.default_rng(1).permutation(len(features['train']))
    middle = len(order) // 2
    first_half = features['train'][order[:middle]]
    second_half = features['train'][order[middle:]]
    print(f"train half A vs half B AUC = {calculate_separation(first_half, second_half):.3f}")


# compare the average spectrum and the noise of the splits
def explore_shift():
    ltas = {}
    quiet = {}
    loud = {}
    for split in splits:
        _, labels, waveforms = load_split(split)
        ltas[split] = calculate_ltas(waveforms)
        if split == 'train':
            train_labels = labels

        # average of the quietest 10% frames and the loudest frame
        frame_volume = calculate_frame_volume(waveforms)
        frame_count = frame_volume.shape[1]
        quiet[split] = np.sort(frame_volume, axis=1)[:, :frame_count // 10].mean(1)
        loud[split] = frame_volume.max(1)

    mean = ltas['train'].mean(0)
    deviation = ltas['train'].std(0)

    for split in ['validation', 'test']:
        difference = ltas[split].mean(0) - mean
        effect = difference / deviation
        print(f"--- {split} vs train: LTAS effect size per band")
        for band in split_bands:
            selected = select_band(ltas_frequencies, band)
            print(f"  {band[0]:>4}-{band[1]:<4} Hz: d={effect[selected].mean():+.3f}  delta={difference[selected].mean():+.2f} dB")
        print(f"  noise floor (quietest 10% frames) {quiet[split].mean():.1f} dB vs train {quiet['train'].mean():.1f};"
              f" loudest frame {loud[split].mean():.1f} vs {loud['train'].mean():.1f}")

    # average spectrum of each split
    figure, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for split in splits:
        axes[0].plot(ltas_frequencies, ltas[split].mean(0), split_colors[split], label=split)
    axes[0].legend()
    axes[0].set_ylabel('LTAS dB')

    # differences compared to the training data
    for split in ['validation', 'test']:
        axes[1].plot(ltas_frequencies, (ltas[split].mean(0) - mean) / deviation, split_colors[split], label=f"{split} - train")
    mask_difference = ltas['train'][train_labels == 1].mean(0) - ltas['train'][train_labels == 0].mean(0)
    axes[1].plot(ltas_frequencies, mask_difference / deviation, 'k--', lw=1, label='mask - no mask (train)')
    axes[1].axhline(0, color='k', lw=0.5)
    axes[1].legend()
    axes[1].set_ylabel('effect size')
    axes[1].set_xlabel('Hz')
    save_figure(figure, 'ltas_splits')


# check how well each feature separates the training data from the test data
def calculate_feature_separation(train_features, test_features):
    targets = np.concatenate([np.zeros(len(train_features)), np.ones(len(test_features))])
    separation = []
    for index in range(train_features.shape[1]):
        values = np.concatenate([train_features[:, index], test_features[:, index]])
        separation.append(roc_auc_score(targets, values))
    return np.array(separation)


# find the features that are the most different between the training data and the test data
def explore_features():
    _, train_labels, train_waveforms = load_split('train')
    _, _, test_waveforms = load_split('test')

    names = [f"ltas_{frequency:.0f}Hz" for frequency in ltas_frequencies]
    names += [f"mfcc_mean{index}" for index in range(20)]
    names += [f"mfcc_std{index}" for index in range(20)]

    train_features = np.concatenate([calculate_ltas(train_waveforms), calculate_mfcc(train_waveforms)], axis=1)
    test_features = np.concatenate([calculate_ltas(test_waveforms), calculate_mfcc(test_waveforms)], axis=1)
    separation = calculate_feature_separation(train_features, test_features)

    print('top single features (train vs test):')
    for index in np.argsort(-np.abs(separation - 0.5))[:20]:
        mask_separation = roc_auc_score(train_labels, train_features[:, index])
        print(f"  {names[index]:16s} AUC={separation[index]:.3f}   (train mask-vs-nomask AUC of same feature: {mask_separation:.3f})")

    # the same with more frequencies
    frequencies = np.fft.rfftfreq(2048, 1 / sample_rate)
    train_ltas = calculate_ltas(train_waveforms, 2048, 512, epsilon=1e-12, batch_size=250)
    test_ltas = calculate_ltas(test_waveforms, 2048, 512, epsilon=1e-12, batch_size=250)
    separation = calculate_feature_separation(train_ltas, test_ltas)
    best = np.argsort(-np.abs(separation - 0.5))[:10]
    print('top fine-resolution bins:', [(round(frequencies[index]), round(separation[index], 3)) for index in best])


# compare the pitch of the voices, the values are calculated by data.py
def explore_f0():
    figure, axis = plt.subplots(figsize=(9, 4))
    for split in splits:
        f0 = load_f0(split, fill=False)
        print(f"{split:10s} median F0={np.nanmedian(f0):.0f} Hz  frac<165Hz (male-like)={np.nanmean(f0 < 165):.3f}")
        axis.hist(f0, bins=np.linspace(60, 400, 69), density=True, histtype='step', lw=1.5, label=split)

    axis.set_xlabel('median F0 per clip (Hz)')
    axis.legend()
    save_figure(figure, 'f0_splits')


# distance from each clip to the most similar training clip
def explore_distances():
    features = {}
    for split in splits:
        _, _, waveforms = load_split(split)
        features[split] = np.concatenate([calculate_mfcc(waveforms), calculate_ltas(waveforms)[:, 2:120:2]], axis=1)

    scaler = StandardScaler().fit(features['train'])
    neighbors = NearestNeighbors(n_neighbors=2).fit(scaler.transform(features['train']))

    titles = {
        'train': 'train->train (LOO)',
        'validation': 'validation->train',
        'test': 'test->train',
    }
    for split in splits:
        distances, _ = neighbors.kneighbors(scaler.transform(features[split]))
        # the closest clip to a training clip is itself, so use the second one
        distances = distances[:, 1] if split == 'train' else distances[:, 0]
        print(f"{titles[split]:20s} median NN distance={np.median(distances):.2f}  p90={np.percentile(distances, 90):.2f}")


# group similar clips and check if the splits are in different groups
def explore_speakers():
    split_names, _, waveforms = load_all()

    # each split is calculated separately, like in data.py
    features = []
    for split in splits:
        split_waveforms = waveforms[split_names == split]
        features.append(np.concatenate([calculate_mfcc(split_waveforms), calculate_ltas(split_waveforms)[:, ::2]], axis=1))
    features = StandardScaler().fit_transform(np.concatenate(features))
    features = PCA(40, random_state=0).fit_transform(features)

    for cluster_count in [16, 32, 48]:
        clusters = KMeans(cluster_count, n_init=4, random_state=0).fit_predict(features)
        counts = count_clips(clusters, cluster_count, split_names)
        test_purity, train_purity = calculate_purity(counts)
        print(f"k={cluster_count}: test clips in >=90%-test clusters: {test_purity:.3f}; train clips in <=10%-test clusters: {train_purity:.3f}")

        if cluster_count == 32:
            test_fractions = counts[:, 2] / counts.sum(1)
            for cluster in np.argsort(-test_fractions):
                train_count, validation_count, test_count = counts[cluster]
                print(f"   cluster {cluster:2d}: train={train_count:4d} val={validation_count:3d} test={test_count:4d}  test-frac={test_fractions[cluster]:.2f}")


# analyses list
analyses = {
    'overview': explore_overview,
    'lowfreq': explore_low_frequencies,
    'adversarial': explore_adversarial,
    'shift': explore_shift,
    'feature_auc': explore_features,
    'f0': explore_f0,
    'nn_dist': explore_distances,
    'speakers': explore_speakers,
}


if __name__ == '__main__':
    selected = sys.argv[1:]
    if selected == ['all']:
        selected = list(analyses)

    if len(selected) == 0:
        raise ValueError(f"Choose an analysis: {', '.join(analyses)} or all")
    for name in selected:
        if name not in analyses:
            raise ValueError(f"Invalid analysis name: {name}")

    create_folders()
    for name in selected:
        print(f"=== {name}", flush=True)
        analyses[name]()
