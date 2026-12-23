import itertools
import json
import math
import os
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from data import (Frontend, build_sets, create_folders, create_parser, cutmix, get_cluster_offsets, get_device,
                  load_all, load_features, mixup, roll, spec_augment, to_tensor)
from models import classical_models, create_classical_model, networks

# usage: python src/train.py --name my_vgg --model vgg --epochs 40 --roll 16000
#        python src/train.py --exp e07_R                           a run or a group from experiments.txt
#        python src/train.py --exp e07_R --name e07_R_s3 --seed 3  the same run with other options
#        python src/train.py --name hp --model vgg --sweep lr=0.001,0.003 bs=32,64

# options for what to run, all of them can be given on the command line
launcher_options = {
    # runs or groups from the experiments file, separated by commas
    'exp': '',
    'exp_file': 'experiments.txt',
    # train a model for every combination: option=value,value (or ; if the values contain commas)
    'sweep': [],
    # added at the end of each name
    'suffix': '',
    # only print the runs
    'list': False,
    # wait for another process to finish first
    'wait_pid': 0,
    # only measure the training speed
    'bench': False,
}

# options for a model, all of them can be given on the command line
options = {
    # used for the names of all the files of the model
    'name': '',
    'seed': 0,
    # auto, cuda, mps or cpu
    'device': 'auto',

    # train on the training and validation data
    'trainval': False,
    # files with labels made by other models, and how sure they have to be
    'pseudo_test': '',
    'pseudo_val': '',
    'pseudo_thr': 0.9,
    # voice groups used only for validation, and the file with the groups
    'holdout': '',
    'group_file': 'groups',

    # tiny, vgg, resnet, crnn, wav1d, logreg, knn, svm or gbdt
    'model': 'tiny',

    # classical models
    'features': 'ltas512+mfcc20',
    # logreg and svm
    'C': 1.0,
    # svm: scale, auto, a number or a number divided by the number of features (0.3/d)
    'gamma': 'scale',
    # knn
    'k': 15,
    # gbdt
    'tree_lr': 0.1,
    'trees': 300,

    # input of the neural networks: mel, stft or raw
    'fe': 'mel',
    'n_fft': 512,
    # window length, 0 for the same value as n_fft
    'win': 0,
    'hop': 160,
    'n_mels': 64,
    # subtract the average spectrum of the voice cluster, the value is the number of clusters
    'spknorm': 0,

    # structure of the neural networks
    'widths': '32,64,128,256',
    'depth': '2,2,2,2',
    # gap or freq
    'head': 'gap',
    'dropout': 0.3,

    # training
    'epochs': 30,
    'bs': 64,
    'lr': 0.001,
    'wd': 0.0001,
    # none, onecycle or cosine
    'sched': 'none',
    # how much of the training is used to increase the learning rate
    'warmup': 0.05,
    # moving average of the weights, 0 if it is not used
    'ema': 0.0,
    # label smoothing
    'ls': 0.0,
    # 16 bit precision
    'amp': False,

    # augmentation, 0 or empty if it is not used
    # maximum shift in samples
    'roll': 0,
    # frequency masks, their width, time masks, their width
    'specaug': '',
    'mixup': 0.0,
    'cutmix': 0.0,
    'vtlp': 0.0,

    # number of shifted versions averaged when making predictions
    'tta': 1,
}


# transform a list like 32,64,128 into numbers
def parse_numbers(text):
    return [int(number) for number in text.split(',')]


# with mask is the positive class
def calculate_metrics(labels, predictions):
    predicted = (predictions > 0.5).astype(int)
    return {
        'accuracy': accuracy_score(labels, predicted),
        'precision': precision_score(labels, predicted, zero_division=0),
        'recall': recall_score(labels, predicted, zero_division=0),
        'f1': f1_score(labels, predicted, zero_division=0),
    }


# save the predictions and add the model to the runs file
def save_run(config, summary, validation_labels, validation_predictions, test_predictions):
    name = config['name']
    np.save(f"results/preds/{name}_last_test.npy", test_predictions)

    # models trained on the validation data have no validation predictions
    if validation_predictions is not None:
        np.save(f"results/preds/{name}_last_val.npy", validation_predictions)
        metrics = calculate_metrics(validation_labels, validation_predictions)
        summary['precision'] = metrics['precision']
        summary['recall'] = metrics['recall']
        summary['f1'] = metrics['f1']

    print('SUMMARY', json.dumps(summary), flush=True)

    # save the options, so that the model can be created again
    saved_config = config.copy()
    del saved_config['device']
    summary['config'] = json.dumps(saved_config)

    runs_file = pd.DataFrame([summary])
    if os.path.exists('results/runs.csv'):
        runs_file = pd.concat([pd.read_csv('results/runs.csv'), runs_file])
    runs_file.to_csv('results/runs.csv', index=False)


# get the predictions of a classical model
def predict_classical(model, features):
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(features)[:, 1]
    # the SVM returns the distance from the margin, positive values are with mask
    return 1 / (1 + np.exp(-model.decision_function(features)))


# parametrized classical model training
def train_classical_model(config):
    start_time = time.time()

    # load features and labels
    features = load_features(config['features'])
    sets = build_sets(config)
    train_indices, train_labels = sets['train']
    validation_indices, validation_labels = sets['validation']
    test_indices, _ = sets['test']

    # train and save the model
    model = create_classical_model(config['model'], features.shape[1], config['C'], config['gamma'], config['k'],
                                   config['tree_lr'], config['trees'], config['seed'])
    model.fit(features[train_indices], train_labels)
    joblib.dump(model, f"results/models/{config['name']}_last.joblib")

    # calculate metrics
    summary = {
        'name': config['name'],
        'last_train_acc': model.score(features[train_indices], train_labels)
    }
    validation_predictions = None
    if not config['trainval']:
        validation_predictions = predict_classical(model, features[validation_indices])
        summary['last_val'] = accuracy_score(validation_labels, validation_predictions > 0.5)
    test_predictions = predict_classical(model, features[test_indices])
    summary['time_s'] = round(time.time() - start_time)

    save_run(config, summary, validation_labels, validation_predictions, test_predictions)


# load the clips of each set on the device
# returns the waveforms, the labels and the offsets for each set, and the front-end
def load_data(config, device):
    sets = build_sets(config)
    _, _, all_waveforms = load_all()

    frontend = Frontend(config['fe'], config['n_fft'], config['win'], config['hop'], config['n_mels']).to(device)

    cluster_offsets = None
    if config['spknorm'] > 0:
        cluster_offsets = get_cluster_offsets(frontend, to_tensor(all_waveforms, device), config['spknorm'], device)

    waveforms = {}
    labels = {}
    offsets = {}
    for split in sets:
        split_indices, split_labels = sets[split]
        waveforms[split] = to_tensor(all_waveforms[split_indices], device)
        labels[split] = torch.from_numpy(split_labels).to(device)
        offsets[split] = None
        if cluster_offsets is not None:
            offsets[split] = cluster_offsets[torch.from_numpy(split_indices).to(device)]

    # the normalization uses only the training data
    frontend.fit(waveforms['train'], offsets['train'])
    return waveforms, labels, offsets, frontend


# create a neural network with the structure from the options
def create_network(config, frontend, waveforms):
    if config['model'] not in networks:
        raise ValueError(f"Invalid model name: {config['model']}")

    # the number of frequencies depends on the front-end
    n_freq = frontend.transform(waveforms[:2]).shape[2]
    return networks[config['model']](
        n_freq=n_freq,
        widths=parse_numbers(config['widths']),
        depth=parse_numbers(config['depth']),
        head=config['head'],
        dropout=config['dropout']
    )


# get the outputs of a neural network, averaged over several shifted versions of the clips
@torch.no_grad()
def predict(model, frontend, waveforms, offsets=None, tta=1, batch_size=500, amp=False):
    model.eval()

    outputs = torch.zeros(len(waveforms), device=waveforms.device)
    for version in range(tta):
        shift = int(round(version * waveforms.shape[1] / tta))
        for start in range(0, len(waveforms), batch_size):
            batch = waveforms[start:start + batch_size]
            batch_offsets = None if offsets is None else offsets[start:start + batch_size]
            if shift > 0:
                batch = torch.roll(batch, shift, dims=1)

            with torch.autocast(waveforms.device.type, dtype=torch.float16, enabled=amp):
                outputs[start:start + batch_size] += model(frontend(batch, offsets=batch_offsets)).float()

    # average the results
    return outputs / tta


# calculate the loss, the accuracy and the predictions on the validation data
def validate_model(model, frontend, waveforms, labels, offsets, config):
    outputs = predict(model, frontend, waveforms, offsets, config['tta'], amp=config['amp'])
    loss = nn.functional.binary_cross_entropy_with_logits(outputs, labels.float()).item()
    accuracy = ((outputs > 0).long() == labels).float().mean().item()
    return loss, accuracy, torch.sigmoid(outputs).cpu().numpy()


# initialize optimizer with given parameters
def create_optimizer(model, learning_rate, weight_decay):
    # weight decay is used only for weights, not for biases and batch normalization
    weights = []
    others = []
    for parameter in model.parameters():
        if parameter.ndim > 1:
            weights.append(parameter)
        else:
            others.append(parameter)

    return optim.AdamW([
        {'params': weights, 'weight_decay': weight_decay},
        {'params': others, 'weight_decay': 0.0}
    ], lr=learning_rate)


# initialize scheduler, the learning rate is changed after each batch
def create_scheduler(optimizer, scheduler_type, learning_rate, warmup, total_steps):
    if scheduler_type == 'none':
        return None

    if scheduler_type == 'onecycle':
        return optim.lr_scheduler.OneCycleLR(optimizer, max_lr=learning_rate, total_steps=total_steps, pct_start=max(warmup, 0.01))

    if scheduler_type == 'cosine':
        warmup_steps = max(1, int(warmup * total_steps))

        # increase to the maximum, then decrease to 0 along a cosine
        def get_factor(step):
            if step < warmup_steps:
                return (step + 1) / warmup_steps
            decrease_steps = max(1, total_steps - warmup_steps)
            return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / decrease_steps))

        return optim.lr_scheduler.LambdaLR(optimizer, get_factor)

    raise ValueError("Invalid scheduler name")


# parametrized neural network training
def train_network(config):
    name = config['name']
    epochs = config['epochs']
    batch_size = config['bs']

    # make the results reproducible
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    torch.backends.cudnn.benchmark = True

    # load all the data on the GPU, the batches are created there
    device = get_device(config['device'])
    waveforms, labels, offsets, frontend = load_data(config, device)
    train_waveforms = waveforms['train']
    train_labels = labels['train']
    train_offsets = offsets['train']
    training_data_size = len(train_waveforms)

    # initialize model and loss function
    model = create_network(config, frontend, train_waveforms).to(device)
    criterion = nn.BCEWithLogitsLoss()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model {name} has {parameter_count / 1e6:.2f}M parameters and the input {tuple(frontend(train_waveforms[:2]).shape)}", flush=True)

    # initialize optimizer and scheduler
    batch_count = math.ceil(training_data_size / batch_size)
    optimizer = create_optimizer(model, config['lr'], config['wd'])
    scheduler = create_scheduler(optimizer, config['sched'], config['lr'], config['warmup'], batch_count * epochs)
    scaler = torch.amp.GradScaler(enabled=config['amp'])

    # the model used for predictions, different only if the weights are averaged
    final_model = model
    averaged_model = None
    if config['ema'] > 0:
        averaged_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(config['ema']), use_buffers=True)
        final_model = averaged_model.module

    # the model with the best accuracy
    best_accuracy = -1
    best_epoch = 0

    # training data results
    results = []

    start_time = time.time()
    for epoch in range(epochs):
        # training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        # shuffle the training data
        order = torch.randperm(training_data_size, device=device)
        for batch in range(batch_count):
            indices = order[batch * batch_size:(batch + 1) * batch_size]
            # batch normalization needs at least 2 clips
            if len(indices) < 2:
                continue

            clips = train_waveforms[indices]
            clip_labels = train_labels[indices].float()
            clip_offsets = None if train_offsets is None else train_offsets[indices]

            # apply augmentation and transform the clips into spectrograms
            with torch.no_grad():
                clips = roll(clips, config['roll'])
                clips, targets = cutmix(clips, clip_labels, config['cutmix'])
                images = frontend(clips, warp=config['vtlp'], offsets=clip_offsets)
                if config['specaug']:
                    images = spec_augment(images, *parse_numbers(config['specaug']))
                images, targets = mixup(images, targets, config['mixup'])
                if config['ls'] > 0:
                    targets = targets * (1 - config['ls']) + 0.5 * config['ls']

            optimizer.zero_grad()
            with torch.autocast(device.type, dtype=torch.float16, enabled=config['amp']):
                outputs = model(images)
                loss = criterion(outputs.float(), targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            if averaged_model is not None:
                averaged_model.update_parameters(model)

            running_loss += loss.item() * len(indices)
            correct += ((outputs.detach() > 0).float() == clip_labels).sum().item()
            total += len(indices)

        # add training data to results array
        result = {
            'epoch': epoch + 1,
            'train_loss': running_loss / total,
            'train_acc': correct / total,
            'lr': optimizer.param_groups[0]['lr']
        }
        message = f"Training model {name} - epoch {epoch+1}/{epochs} - train_loss: {result['train_loss']:.4f} - train_acc: {result['train_acc']:.4f}"

        # validation phase
        if not config['trainval']:
            validation_loss, validation_accuracy, validation_predictions = validate_model(
                final_model, frontend, waveforms['validation'], labels['validation'], offsets['validation'], config)
            result['val_loss'] = validation_loss
            result['val_acc'] = validation_accuracy
            message += f" - val_loss: {validation_loss:.4f} - val_acc: {validation_accuracy:.4f}"

            # save the best model
            if validation_accuracy > best_accuracy:
                best_accuracy = validation_accuracy
                best_epoch = epoch + 1
                torch.save(final_model.state_dict(), f"results/models/{name}_best.pt")
                np.save(f"results/preds/{name}_best_val.npy", validation_predictions)

        print(f"{message} - {time.time() - start_time:.0f}s", flush=True)

        # save training results on each pass
        results.append(result)
        data_file = pd.DataFrame(results)
        data_file.to_csv(f"results/data/{name}.csv", index=False)

    # save the final model
    torch.save(final_model.state_dict(), f"results/models/{name}_last.pt")
    test_outputs = predict(final_model, frontend, waveforms['test'], offsets['test'], config['tta'], amp=config['amp'])
    test_predictions = torch.sigmoid(test_outputs).cpu().numpy()

    summary = {
        'name': name,
        'params_M': round(parameter_count / 1e6, 3),
        'time_s': round(time.time() - start_time)
    }
    validation_predictions = None
    if not config['trainval']:
        _, validation_accuracy, validation_predictions = validate_model(
            final_model, frontend, waveforms['validation'], labels['validation'], offsets['validation'], config)
        summary['best_val'] = best_accuracy
        summary['best_epoch'] = best_epoch
        summary['last_val'] = validation_accuracy
        summary['last5_val'] = round(data_file['val_acc'].tail(5).mean(), 4)
        summary['last_train_acc'] = round(data_file['train_acc'].iloc[-1], 4)
        summary['last_val_loss'] = round(data_file['val_loss'].iloc[-1], 4)

    save_run(config, summary, labels['validation'].cpu().numpy(), validation_predictions, test_predictions)


# measure the training speed of a model with random data
def measure_speed(config):
    device = get_device(config['device'])
    torch.backends.cudnn.benchmark = True

    # 16 bit precision is tested only on the GPU
    precisions = [False, True] if device.type == 'cuda' else [False]
    # the second memory format does not work on Apple GPUs
    memory_formats = {
        False: torch.contiguous_format,
    }
    if device.type != 'mps':
        memory_formats[True] = torch.channels_last

    for amp in precisions:
        for channels_last in memory_formats:
            for batch_size in [64, 128]:
                memory_format = memory_formats[channels_last]
                model = networks[config['model']](n_freq=64).to(device).to(memory_format=memory_format)
                criterion = nn.BCEWithLogitsLoss()
                optimizer = optim.AdamW(model.parameters(), lr=0.001)
                scaler = torch.amp.GradScaler(enabled=amp)
                images = torch.randn(batch_size, 1, 64, 101, device=device).to(memory_format=memory_format)
                labels = torch.randint(0, 2, (batch_size,), device=device).float()

                # the first 5 steps are not measured
                for step in range(25):
                    if step == 5:
                        if device.type == 'cuda':
                            torch.cuda.synchronize()
                        start_time = time.time()

                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        loss = criterion(model(images).float(), labels)
                    optimizer.zero_grad()
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

                if device.type == 'cuda':
                    torch.cuda.synchronize()
                step_time = (time.time() - start_time) / 20
                print(f"{config['model']} amp={amp} channels_last={channels_last} bs={batch_size}: "
                      f"{step_time * 1000:.1f} ms/step -> {8000 / batch_size * step_time:.1f} s/epoch", flush=True)


# read the options from a list of command line arguments
def read_config(arguments):
    return vars(create_parser(options).parse_args(arguments))


# read the experiments file, each group has a list of runs and each run is a list of arguments
def read_experiments(path):
    groups = {}
    group = None
    with open(path) as file:
        for line in file:
            line = line.strip()
            if line == '' or line.startswith('#'):
                continue
            if line.startswith('[') and line.endswith(']'):
                group = line[1:-1]
                groups[group] = []
            else:
                groups[group].append(line.split())
    return groups


# find the runs with the given names, if there are no names return all of them
def select_experiments(names, path):
    groups = read_experiments(path)

    runs = {}
    for group in groups:
        for arguments in groups[group]:
            runs[read_config(arguments)['name']] = arguments

    if names == '':
        return list(runs.values())

    selected = []
    for name in names.split(','):
        if name in groups:
            selected += groups[name]
        elif name in runs:
            selected.append(runs[name])
        else:
            raise ValueError(f"{name} is not a run or a group from {path}")
    return selected


# transform the sweep options into a list of (option, values)
def parse_sweep(sweep):
    parameters = []
    for item in sweep:
        option, values = item.split('=', 1)
        separator = ';' if ';' in values else ','
        parameters.append((option, values.split(separator)))
    return parameters


# create the list of models that have to be trained, each one is a list of arguments
def create_runs(launcher, extra_arguments):
    experiments = [[]]
    if launcher['exp'] or launcher['list']:
        experiments = select_experiments(launcher['exp'], launcher['exp_file'])

    parameters = parse_sweep(launcher['sweep'])
    parameter_names = [option for option, _ in parameters]
    parameter_values = [values for _, values in parameters]

    runs = []
    names = []
    for experiment in experiments:
        # loop through all combinations of parameters
        for values in itertools.product(*parameter_values):
            arguments = experiment + extra_arguments
            for option, value in zip(parameter_names, values):
                arguments = arguments + [f"--{option}", value]
            config = read_config(arguments)

            # add the parameters to the name
            name = config['name']
            for option, value in zip(parameter_names, values):
                name += f"_{option}{value}"
            name = name.replace('/', '-').replace(',', '-') + launcher['suffix']

            if name == '':
                raise ValueError("The option --name is required")
            if config['model'] not in networks and config['model'] not in classical_models:
                raise ValueError(f"Invalid model name: {config['model']}")
            if name in names:
                raise ValueError(f"More runs have the name {name}, use --suffix instead of --name")

            # do not replace the results of the initial experiment
            if experiment:
                initial_config = read_config(experiment)
                changed = [option for option in config if config[option] != initial_config[option] and option != 'device']
                if changed and name == initial_config['name']:
                    raise ValueError(f"{name} has other values for {', '.join(changed)}, use --name or --suffix to keep the initial results")

            names.append(name)
            runs.append(arguments + ['--name', name])
    return runs


# print the name and the options of each run
def print_runs(runs):
    for arguments in runs:
        name = arguments[-1]
        arguments = arguments[:-2]
        while '--name' in arguments:
            index = arguments.index('--name')
            arguments = arguments[:index] + arguments[index + 2:]
        print(name, ' '.join(arguments))


# train several models one after the other, each one in a separate process
# if one of them fails, the others are still trained
def run_all(runs):
    failed = []
    for arguments in runs:
        name = arguments[-1]
        print(f"Started {name} at {time.strftime('%H:%M:%S')}", flush=True)

        # the output of each process is saved to a file
        with open(f"results/logs/{name}.log", 'w') as log_file:
            process = subprocess.run([sys.executable, 'src/train.py'] + arguments, stdout=log_file, stderr=subprocess.STDOUT)
        with open(f"results/logs/{name}.log") as log_file:
            lines = log_file.read().splitlines()

        if process.returncode == 0:
            lines = [line for line in lines if line.startswith('SUMMARY')]
        else:
            lines = lines[-5:]
            failed.append(name)
        print('\n'.join(lines), flush=True)

    print(f"Finished {len(runs) - len(failed)}/{len(runs)} models at {time.strftime('%H:%M:%S')}", flush=True)
    if failed:
        print(f"Failed: {', '.join(failed)}")
        sys.exit(1)


# wait until a process is finished
def wait_for_process(pid):
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(10)


if __name__ == '__main__':
    if '-h' in sys.argv or '--help' in sys.argv:
        create_parser({**launcher_options, **options}).print_help()
        sys.exit()

    # separate the options for what to run from the options of the model
    launcher, model_arguments = create_parser(launcher_options).parse_known_args()
    launcher = vars(launcher)

    if launcher['bench']:
        measure_speed(read_config(model_arguments))
        sys.exit()

    runs = create_runs(launcher, model_arguments)
    if launcher['list']:
        print_runs(runs)
        sys.exit()

    if launcher['wait_pid'] > 0:
        wait_for_process(launcher['wait_pid'])

    create_folders()
    if len(runs) > 1:
        run_all(runs)
    else:
        config = read_config(runs[0])
        if config['model'] in classical_models:
            train_classical_model(config)
        else:
            train_network(config)
