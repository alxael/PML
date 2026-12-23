import copy
import glob
import json
import os
import shutil
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import confusion_matrix

from data import (build_sets, create_folders, create_parser, f0_bands, get_device, load_f0, load_features,
                  load_metadata, split_endings)
from models import classical_models, networks
from train import calculate_metrics, create_network, load_data, predict, predict_classical
from train import options as training_options

# usage: python src/evaluate.py <command> [options]
#        python src/evaluate.py submit --runs e07_R --out sub.csv               submission from one model
#        python src/evaluate.py submit --runs p_R,p_R_s1 --adabn --out sub.csv  submission from several models
#        python src/evaluate.py score --runs e07_R,p_R
#        python src/evaluate.py agree first=e07_R,e05_vgg_wd second=p_R,p_R_s1
#        python src/evaluate.py table e07 --plot

# options for how the predictions are made
prediction_options = {
    # last or best epoch
    'ckpt': 'last',
    # number of shifted versions that are averaged
    'tta': 1,
    # calculate the batch normalization statistics again on the data that is predicted
    'adabn': False,
    # make the predictions again even if they are saved
    'recompute': False,
    'device': 'auto',
}

# options for changing the predictions without using labels
correction_options = {
    # plain, global, group or cluster (only for score)
    'post': 'plain',
    # global: how many of the clips should be with a mask
    'rate': 0.51,
    # group: file with the voice groups
    'group_file': 'groups',
}

# clusters with voices that are only in the test data
unseen_options = {
    'unseen': '5,10,22,24,31',
}

# options for each command, all of them can be given on the command line
command_options = {
    # create the file with the answers for the test data, runs is a list of models separated by commas
    'submit': {
        'runs': '',
        'out': '',
        **prediction_options,
        **correction_options,
    },
    # make and save the predictions of the models
    'predict': {
        'runs': '',
        **prediction_options,
    },
    # calculate the metrics of the models, all of them if runs is empty
    'score': {
        'runs': '',
        # column used for sorting
        'sort': '',
        # cluster: number of clusters
        'clusters': 32,
        **prediction_options,
        **correction_options,
        **unseen_options,
    },
    # compare the answers of several groups of models
    'agree': {
        **prediction_options,
    },
    # print the trained models
    'table': {
        'plot': False,
    },
    # create the tables and the images of the report
    'report': {
        **unseen_options,
    },
}

# models from the report, the id of a model is its position in the three lists together
preliminary_models = ['e03_tiny', 'e04_tiny_cos', 'e04_vgg_gap', 'e04_vgg_freq', 'e04_res_gap']
first_generation = ['e05_vgg_roll', 'e05_vgg_spec', 'e05_vgg_mix', 'e05_vgg_wd', 'e05_vgg_all', 'e06_roll_s1', 'e06_roll_s2',
                    'e06_roll_ema', 'e06_roll_mix', 'e06_roll_mix_80', 'e07_R', 'e07_R_cutmix', 'e09_R_vtlp15', 'e12_R_spec']
second_generation = ['p_R', 'p_R_s1', 'p_wide']
report_models = preliminary_models + first_generation + second_generation

# models compared with and without adabn
adapted_models = ['e06_roll_mix_80', 'e07_R', 'e12_R_spec', 'p_R', 'p_R_s1', 'p_wide']

# models averaged together
ensembles = {
    'supervised': ['e06_roll_mix_80', 'e07_R', 'e09_R_vtlp15', 'e05_vgg_roll', 'e05_vgg_wd', 'e07_R_cutmix'],
    'self-trained': ['p_R', 'p_R_s1'],
}

# models with a training chart
chart_models = ['e04_tiny_cos', 'e04_vgg_gap', 'e04_res_gap', 'e05_vgg_roll', 'e06_roll_mix_80']

# models with a single different parameter
parameter_tests = [
    ('lr', '3e-4', 'hp_lr3e-4'),
    ('lr', '1e-3', 'e06_roll_mix'),
    ('lr', '3e-3', 'hp_lr3e-3'),
    ('lr', '1e-2', 'hp_lr1e-2'),
    ('batch_size', '32', 'hp_bs32'),
    ('batch_size', '64', 'e06_roll_mix'),
    ('batch_size', '128', 'hp_bs128'),
    ('label_smoothing', '0', 'e06_roll_mix'),
    ('label_smoothing', '0.1', 'hp_ls0.1'),
    ('dropout', '0.3', 'e06_roll_mix'),
    ('dropout', '0.5', 'hp_drop0.5'),
]

# chart colors
blue = '#4a9df8'
green = '#80d84f'
gray = '#919191'


# load the runs file, if a model was trained more than once keep the last one
def load_runs():
    if not os.path.exists('results/runs.csv'):
        return pd.DataFrame()
    runs = pd.read_csv('results/runs.csv')
    return runs.drop_duplicates('name', keep='last').set_index('name')


# load the options used for training a model
def load_config(name):
    runs = load_runs()
    if name not in runs.index:
        return None
    config = {**training_options, 'name': name}
    config.update(json.loads(runs.loc[name, 'config']))
    return config


# get the clips used for the evaluation of a model
# models trained with some voice groups left out are evaluated on those groups
def get_evaluation_sets(name):
    evaluation_config = training_options.copy()
    config = load_config(name)
    if config is not None and config['holdout']:
        evaluation_config['holdout'] = config['holdout']
        evaluation_config['group_file'] = config['group_file']
    return build_sets(evaluation_config)


# check if a model can be evaluated on the validation data
def has_official_validation(name):
    config = load_config(name)
    if config is None:
        return True
    return not config['trainval'] and not config['holdout']


# the kind of predictions, used in the names of the files
def get_kind(options):
    parts = []
    if options['ckpt'] != 'last':
        parts.append(options['ckpt'])
    if options['adabn']:
        parts.append('adabn')
    if options['tta'] > 1:
        parts.append(f"tta{options['tta']}")
    if len(parts) == 0:
        return 'last'
    return '_'.join(parts)


def get_predictions_path(name, kind, split):
    return f"results/preds/{name}_{kind}{split_endings[split]}.npy"


# calculate the batch normalization statistics again on other data, without using labels
@torch.no_grad()
def adapt_batch_normalization(model, frontend, waveforms, offsets, batch_size=100):
    torch.manual_seed(0)

    # delete the statistics from training
    model = copy.deepcopy(model)
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.reset_running_stats()
            module.momentum = None # simple average over all batches

    # the statistics are updated only in training mode
    model.train()
    order = torch.randperm(len(waveforms), device=waveforms.device)
    for start in range(0, len(waveforms), batch_size):
        indices = order[start:start + batch_size]
        batch_offsets = None if offsets is None else offsets[indices]
        model(frontend(waveforms[indices], offsets=batch_offsets))
    model.eval()
    return model


# make the predictions of a classical model
def make_classical_predictions(config, prediction_splits):
    model = joblib.load(f"results/models/{config['name']}_last.joblib")
    features = load_features(config['features'])
    sets = build_sets(config)

    predictions = {}
    for split in prediction_splits:
        indices, _ = sets[split]
        predictions[split] = predict_classical(model, features[indices])
    return predictions


# make the predictions of a neural network
def make_network_predictions(config, prediction_splits, options):
    device = get_device(options['device'])
    waveforms, _, offsets, frontend = load_data(config, device)

    # create model and load state from file
    model = create_network(config, frontend, waveforms['train']).to(device)
    state = torch.load(f"results/models/{config['name']}_{options['ckpt']}.pt", map_location=device)
    model.load_state_dict(state)
    # set model to evaluation mode
    model.eval()

    predictions = {}
    for split in prediction_splits:
        final_model = model
        if options['adabn']:
            final_model = adapt_batch_normalization(model, frontend, waveforms[split], offsets[split])
        outputs = predict(final_model, frontend, waveforms[split], offsets[split], options['tta'], batch_size=100)
        predictions[split] = torch.sigmoid(outputs).cpu().numpy()
    return predictions


# make and save the predictions of a trained model
def make_predictions(name, options):
    config = load_config(name)
    if config is None:
        raise ValueError(f"{name} is not in results/runs.csv")

    # validation predictions are not useful if the model was trained on the validation data
    prediction_splits = ['validation', 'test']
    if config['trainval']:
        prediction_splits = ['test']

    kind = get_kind(options)
    if config['model'] in classical_models:
        if kind != 'last':
            raise ValueError(f"{name} is a classical model, --ckpt, --tta and --adabn are only for neural networks")
        predictions = make_classical_predictions(config, prediction_splits)
    else:
        predictions = make_network_predictions(config, prediction_splits, options)

    for split in predictions:
        np.save(get_predictions_path(name, kind, split), predictions[split])
    return predictions


# load the saved predictions of a model
def load_predictions(name, options):
    predictions = {}
    for split in ['validation', 'test']:
        path = get_predictions_path(name, get_kind(options), split)
        if os.path.exists(path):
            predictions[split] = np.load(path)
    return predictions


# load the predictions of a model, if they are not saved make them
def get_predictions(name, options):
    if not options['recompute']:
        predictions = load_predictions(name, options)
        if 'test' in predictions:
            return predictions
    return make_predictions(name, options)


# transform probabilities into the outputs of the model
def to_outputs(probabilities):
    probabilities = np.clip(probabilities, 1e-6, 1 - 1e-6)
    return np.log(probabilities / (1 - probabilities))


def to_probabilities(outputs):
    return 1 / (1 + np.exp(-outputs))


# subtract the median output of each group
def center_groups(outputs, groups):
    centered = outputs.copy()
    for group in np.unique(groups):
        centered[groups == group] -= np.median(outputs[groups == group])
    return centered


# change the predictions without using labels
def correct_predictions(predictions, sets, options):
    correction = options['post']
    if correction == 'plain':
        return predictions

    outputs = {}
    for split in predictions:
        outputs[split] = to_outputs(predictions[split])

    if correction == 'global':
        # the proportion of clips with a mask becomes the one from the options
        for split in outputs:
            outputs[split] = outputs[split] - np.quantile(outputs[split], 1 - options['rate'])
    elif correction == 'group':
        # in each voice group half of the clips are with a mask
        groups = []
        for split in split_endings:
            groups.append(np.load(f"results/cache/{options['group_file']}{split_endings[split]}.npy"))
        groups = np.concatenate(groups)
        for split in outputs:
            indices, _ = sets[split]
            outputs[split] = center_groups(outputs[split], groups[indices])
    elif correction == 'cluster' and 'clusters' in options:
        # the same for the speaker clusters, but validation and test clips are used together
        clusters = np.load(f"results/cache/spk_clusters_{options['clusters']}.npy")
        indices = np.concatenate([sets[split][0] for split in outputs])
        centered = center_groups(np.concatenate([outputs[split] for split in outputs]), clusters[indices])
        start = 0
        for split in outputs:
            end = start + len(outputs[split])
            outputs[split] = centered[start:end]
            start = end
    else:
        raise ValueError("Invalid correction name")

    corrected = {}
    for split in outputs:
        corrected[split] = to_probabilities(outputs[split])
    return corrected


def calculate_accuracy(labels, predictions):
    return ((predictions > 0.5) == labels).mean()


def calculate_loss(labels, predictions):
    predictions = np.clip(predictions, 1e-7, 1 - 1e-7)
    return -np.mean(labels * np.log(predictions) + (1 - labels) * np.log(1 - predictions))


# how many clips have predictions close to 0 or 1
def calculate_confidence(predictions):
    return ((predictions > 0.9) | (predictions < 0.1)).mean()


# how many clips are predicted with a mask in each pitch interval
def calculate_band_rates(predictions, f0):
    rates = []
    for low, high in f0_bands:
        rates.append((predictions[(f0 >= low) & (f0 < high)] > 0.5).mean())
    return rates


# find the validation clips with voices that are not in the training data
def load_unseen(options):
    path = 'results/cache/groups_spk32_val.npy'
    if not os.path.exists(path):
        return None
    unseen_clusters = [int(cluster) for cluster in options['unseen'].split(',')]
    return np.isin(np.load(path), unseen_clusters)


# create the submission file from one or more models
def create_submission(options):
    if not options['runs'] or not options['out']:
        raise ValueError("The options --runs and --out are required")
    names = options['runs'].split(',')
    sets = build_sets(training_options)
    _, validation_labels = sets['validation']

    # load the predictions of each model
    test_predictions = []
    validation_predictions = []
    not_validated = []
    for name in names:
        predictions = get_predictions(name, options)
        test_predictions.append(predictions['test'])
        if 'validation' in predictions and has_official_validation(name):
            validation_predictions.append(predictions['validation'])
            print(f"{name:40s} val={calculate_accuracy(validation_labels, predictions['validation']):.4f}")
        else:
            not_validated.append(name)

    # calculate the accuracy of the models together
    if len(validation_predictions) > 1 or (len(validation_predictions) == 1 and options['post'] != 'plain'):
        average = {'validation': np.mean(validation_predictions, axis=0)}
        average = correct_predictions(average, sets, options)
        title = f"MEAN of {len(validation_predictions)}, post-processing: {options['post']}"
        print(f"{title:40s} val={calculate_accuracy(validation_labels, average['validation']):.4f}")
    if not_validated:
        print(f"no held-out validation score for: {', '.join(not_validated)}")

    # average the results of the models
    average = {'test': np.mean(test_predictions, axis=0)}
    average = correct_predictions(average, sets, options)
    predicted = (average['test'] > 0.5).astype(int)

    # save results
    path = f"results/submissions/{options['out']}"
    submission_file = pd.DataFrame({
        'name': load_metadata('test')['name'],
        'label': predicted
    })
    submission_file.to_csv(path, index=False)
    print(f"Saved {path}: {len(predicted)} clips, {len(names)} models ({get_kind(options)}), {predicted.mean():.3f} with mask")


# make the predictions of several models
def save_predictions(options):
    if not options['runs']:
        raise ValueError("The option --runs is required")

    for name in options['runs'].split(','):
        predictions = make_predictions(name, options)
        message = f"{name:30s} {get_kind(options)}: "
        if 'validation' in predictions:
            _, labels = get_evaluation_sets(name)['validation']
            message += f"val={calculate_accuracy(labels, predictions['validation']):.4f} "
        message += f"test mask rate={(predictions['test'] > 0.5).mean():.3f}"
        print(message, flush=True)


# find all models with saved validation predictions
def find_predicted_models(kind):
    ending = f"_{kind}_val.npy"
    names = []
    for path in glob.glob(f"results/preds/*{ending}"):
        name = os.path.basename(path)[:-len(ending)]
        if not name.startswith('tmp'):
            names.append(name)
    return sorted(names)


# print the metrics of several models
def score_models(options):
    kind = get_kind(options)
    names = options['runs'].split(',') if options['runs'] else find_predicted_models(kind)
    unseen = load_unseen(options)

    # the pitch is optional
    f0 = None
    if os.path.exists('results/cache/test_f0.npy'):
        f0 = load_f0('test', fill=False)

    results = []
    for name in names:
        predictions = make_predictions(name, options) if options['recompute'] else load_predictions(name, options)
        if len(predictions) == 0:
            print(f"{name}: no saved '{kind}' predictions (use --recompute)")
            continue

        sets = get_evaluation_sets(name)
        _, labels = sets['validation']
        if 'validation' in predictions and len(predictions['validation']) != len(labels):
            print(f"{name}: skipped, its predictions do not match the validation clips")
            continue

        predictions = correct_predictions(predictions, sets, options)
        result = {'run': name}

        if 'validation' in predictions:
            validation_predictions = predictions['validation']
            result.update(calculate_metrics(labels, validation_predictions))
            result['loss'] = calculate_loss(labels, validation_predictions)

            # voices from the training data and new voices
            if unseen is not None and has_official_validation(name):
                result['seen'] = calculate_accuracy(labels[~unseen], validation_predictions[~unseen])
                result['unseen'] = calculate_accuracy(labels[unseen], validation_predictions[unseen])
                result['rate_unseen'] = (validation_predictions[unseen] > 0.5).mean()

            result['rate_val'] = (validation_predictions > 0.5).mean()
            result['conf_val'] = calculate_confidence(validation_predictions)

        if 'test' in predictions:
            test_predictions = predictions['test']
            result['rate_test'] = (test_predictions > 0.5).mean()
            result['conf_test'] = calculate_confidence(test_predictions)
            if f0 is not None:
                rates = calculate_band_rates(test_predictions, f0)
                result['test_rate_per_f0_band'] = ' '.join([f"{rate:.2f}" for rate in rates])

        results.append(result)

    if len(results) == 0:
        raise ValueError("There are no predictions for these models")

    print(f"predictions: {kind}, post-processing: {options['post']}")
    print("acc/precision/recall/f1/loss: validation (held-out clips for --holdout runs); rate: predicted mask rate; conf: share with p > .9 or < .1")
    if unseen is not None:
        _, labels = build_sets(training_options)['validation']
        print(f"unseen-speaker validation clips: {unseen.sum()} (P(mask)={labels[unseen].mean():.2f})")

    results = pd.DataFrame(results)
    if options['sort'] in results:
        results = results.sort_values(options['sort'], ascending=False)
    print(results.to_string(index=False, float_format=lambda value: f"{value:.3f}"))


# print how many test clips have different answers for each pair of groups
def compare_answers(options):
    # each group is written as name=model,model
    answers = {}
    for group in options['values']:
        name, _, models = group.rpartition('=')
        predictions = []
        for model in models.split(','):
            predictions.append(get_predictions(model, options)['test'])
        answers[name or models] = np.mean(predictions, axis=0) > 0.5

    differences = pd.DataFrame(index=list(answers), columns=list(answers), dtype=float)
    for first in answers:
        for second in answers:
            differences.loc[first, second] = (answers[first] != answers[second]).mean()
    print(differences.to_string(float_format=lambda value: f"{value:.3f}"))


# save an image and close it
def save_figure(figure, path, dpi=150):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=dpi)
    plt.close(figure)
    print(f"Saved {path}")


# print the trained models, with the option to plot their training
def print_models(options):
    prefix = options['values'][0] if options['values'] else ''
    runs = pd.read_csv('results/runs.csv')
    runs = runs[runs['name'].str.startswith(prefix)]
    print(runs.drop(columns=['config']).dropna(axis=1, how='all').to_string(index=False))

    if not options['plot']:
        return

    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    index = 0
    for name in runs['name']:
        # classical models have no training data
        path = f"results/data/{name}.csv"
        if not os.path.exists(path):
            continue

        data = pd.read_csv(path)
        color = f"C{index % 10}"
        for axis, metric in zip(axes, ['loss', 'acc']):
            axis.plot(data['epoch'], data[f"train_{metric}"], color=color, linestyle='--', linewidth=1)
            if f"val_{metric}" in data:
                axis.plot(data['epoch'], data[f"val_{metric}"], color=color, label=name)
        index += 1

    axes[0].set_title('loss (dashed = train)')
    axes[1].set_title('accuracy (dashed = train)')
    axes[1].set_ylim(0.5, 1.0)
    axes[1].legend(fontsize=7)
    save_figure(figure, f"images/curves_{prefix or 'all'}.png", dpi=100)


# save the rows of a table for LaTeX
def save_table(name, rows):
    with open(f"report/tables/{name}.tex", 'w') as file:
        for row in rows:
            cells = []
            for cell in row:
                if isinstance(cell, float):
                    cells.append(f"{cell:.3f}")
                else:
                    cells.append(str(cell).replace('_', '\\_'))
            file.write(' & '.join(cells) + ' \\\\ \\hline\n')


def get_model_id(name):
    return report_models.index(name) + 1


# load the validation predictions of a model from the report
def load_report_predictions(name, kind='last'):
    path = get_predictions_path(name, kind, 'validation')
    if not os.path.exists(path):
        raise ValueError(f"{path} does not exist, train the model with python src/train.py --exp {name}"
                         f" (for adabn also run python src/evaluate.py predict --adabn --runs {name})")
    return np.load(path)


# average the validation predictions of several models
def load_ensemble_predictions(ensemble, kind):
    predictions = []
    for name in ensembles[ensemble]:
        predictions.append(load_report_predictions(name, kind))
    return np.mean(predictions, axis=0)


# the parameters of a classical model, as written in the report
def describe_classical_model(config):
    if config['model'] == 'logreg':
        return f"C={config['C']:g}"
    if config['model'] == 'knn':
        return f"k={config['k']}"
    if config['model'] == 'svm':
        return f"C={config['C']:g}, gamma={config['gamma']}"
    return f"lr={config['tree_lr']:g}, {config['trees']} trees"


# load the metrics of the classical models
def load_classical_results(runs):
    results = []
    for name in runs.index:
        if not name.startswith('classic_'):
            continue
        run = runs.loc[name]
        config = json.loads(run['config'])
        results.append({
            'model': classical_models[config['model']],
            'config': describe_classical_model(config),
            'train_acc': run['last_train_acc'],
            'accuracy': run['last_val'],
            'precision': run['precision'],
            'recall': run['recall'],
            'f1': run['f1']
        })

    if len(results) > 0:
        return pd.DataFrame(results)

    # file created by the previous version of the code
    if os.path.exists('results/classic_metrics.csv'):
        return pd.read_csv('results/classic_metrics.csv')
    raise ValueError("There are no classical models, run python src/train.py --exp classic")


# table with the best parameters for each classical model
def create_classical_table(results):
    rows = []
    for model in results['model'].unique():
        model_results = results[results['model'] == model]
        best = model_results.loc[model_results['accuracy'].idxmax()]
        rows.append([
            model,
            best['config'],
            float(best['train_acc']),
            float(best['accuracy']),
            float(best['precision']),
            float(best['recall']),
            float(best['f1'])
        ])
    save_table('classic', rows)


# the name of a neural network, as written in the report
def describe_network(config):
    names = {
        'tiny': 'TinyCNN',
        'vgg': 'VGG',
        'resnet': 'ResNet',
    }
    name = names[config['model']]
    if config['head'] == 'freq':
        name = f"{name} (freq. head)"
    if config['widths'].startswith('48'):
        name = f"wide {name}"
    return name


# the augmentation used for a neural network, as written in the report
def describe_augmentation(config):
    names = {
        'roll': 'roll',
        'mixup': 'mixup',
        'specaug': 'SpecAugment',
        'cutmix': 'cutmix',
        'vtlp': 'VTLP',
        'ema': 'EMA',
    }
    used = []
    for option in names:
        if config[option]:
            used.append(names[option])
    if len(used) == 0:
        return '-'
    return ', '.join(used)


# table with the models from the preliminary tests
def create_preliminary_table(runs, labels):
    rows = []
    for name in preliminary_models:
        run = runs.loc[name]
        config = json.loads(run['config'])
        rows.append([
            get_model_id(name),
            describe_network(config),
            config['sched'],
            config['epochs'],
            f"{run['params_M']:.2f}M",
            float(run['last_train_acc']),
            calculate_metrics(labels, load_report_predictions(name))['accuracy']
        ])
    save_table('preliminary', rows)


# table with the models from the first generation
def create_first_generation_table(runs, labels):
    rows = []
    for name in first_generation:
        run = runs.loc[name]
        config = json.loads(run['config'])
        rows.append([
            get_model_id(name),
            describe_network(config),
            describe_augmentation(config),
            config['seed'],
            f"{config['wd']:g}",
            config['epochs'],
            float(run['last_train_acc']),
            calculate_metrics(labels, load_report_predictions(name))['accuracy']
        ])
    save_table('first', rows)


# table with the models that have a single different parameter
def create_parameters_table(labels):
    rows = []
    for parameter, value, name in parameter_tests:
        metrics = calculate_metrics(labels, load_report_predictions(name))
        rows.append([parameter, value, metrics['accuracy'], metrics['precision'], metrics['recall'], metrics['f1']])
    save_table('sweep', rows)


# table with the models before and after adabn, for known voices and for new voices
def create_adaptation_table(runs, labels, unseen):
    rows = []
    for name in adapted_models:
        config = json.loads(runs.loc[name, 'config'])
        plain = load_report_predictions(name)
        adapted = load_report_predictions(name, 'adabn')
        rows.append([
            get_model_id(name),
            describe_network(config),
            'yes' if name in second_generation else 'no',
            float(calculate_accuracy(labels, plain)),
            float(calculate_accuracy(labels, adapted)),
            float(calculate_accuracy(labels[~unseen], adapted[~unseen])),
            float(calculate_accuracy(labels[unseen], adapted[unseen]))
        ])

    for ensemble in ensembles:
        plain = load_ensemble_predictions(ensemble, 'last')
        adapted = load_ensemble_predictions(ensemble, 'adabn')
        rows.append([
            '-',
            f"ensemble of {len(ensembles[ensemble])}",
            'yes' if ensemble == 'self-trained' else 'no',
            float(calculate_accuracy(labels, plain)),
            float(calculate_accuracy(labels, adapted)),
            float(calculate_accuracy(labels[~unseen], adapted[~unseen])),
            float(calculate_accuracy(labels[unseen], adapted[unseen]))
        ])
    save_table('adapt', rows)


# create an empty chart with horizontal lines
def create_chart(width, height):
    figure, axis = plt.subplots(figsize=(width, height))
    axis.grid(axis='y', color='#c8c8c8', linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[['left', 'right', 'top']].set_visible(False)
    axis.tick_params(length=0)
    return figure, axis


# add the legend at the top of a chart
def add_legend(axis):
    axis.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, columnspacing=6, handlelength=1)


# chart with the training of a model
def create_training_chart(name):
    data = pd.read_csv(f"results/data/{name}.csv")
    figure, axis = create_chart(11, 3.4)
    axis.plot(data['epoch'], data['train_loss'], color=blue, linewidth=2.8, label='training_loss')
    axis.plot(data['epoch'], data['val_loss'], color=green, linewidth=2.8, label='validation_loss')
    axis.plot(data['epoch'], data['val_acc'], color=gray, linewidth=2.8, label='validation_accuracy')

    epochs = len(data)
    maximum = data[['train_loss', 'val_loss', 'val_acc']].max().max()
    axis.set_xlim(0.5, epochs + 0.5)
    axis.set_xticks(range(1, epochs + 1, 3 if epochs > 40 else 2))
    axis.set_ylim(0, max(0.93, 1.03 * maximum))
    axis.set_yticks([0, 0.3, 0.6, 0.9])
    add_legend(axis)
    save_figure(figure, f"report/figures/training_{get_model_id(name)}.png", dpi=200)


# generate confusion matrix image for a model, with normalization
def create_confusion_matrix(name, labels, predictions):
    matrix = confusion_matrix(labels, (predictions > 0.5).astype(int), normalize='true')
    figure, axis = plt.subplots(figsize=(3.6, 3.4))
    axis.imshow(matrix, cmap='Blues', vmin=0, vmax=1)
    for row in range(2):
        for column in range(2):
            value = matrix[row, column]
            axis.text(column, row, f"{value:.2f}", ha='center', va='center', fontsize=15, color='white' if value > 0.5 else 'black')

    axis.set_xticks([0, 1], ['no mask', 'mask'])
    axis.set_yticks([0, 1], ['no mask', 'mask'], rotation=90, va='center')
    axis.set_xlabel('Predicted class', fontsize=12)
    axis.set_ylabel('True class', fontsize=12)
    save_figure(figure, f"report/figures/confusion_{name}.png", dpi=200)


# image with the accuracy of the SVM for each combination of C and gamma
def create_svm_image(results):
    results = results[results['model'] == 'SVM-RBF'].copy()
    results['C'] = results['config'].str.extract(r'C=([\d.]+)')[0].astype(float)
    results['gamma'] = results['config'].str.extract(r'gamma=([\d.]+)')[0].astype(float)
    grid = results.pivot(index='C', columns='gamma', values='accuracy')
    middle = (grid.values.min() + grid.values.max()) / 2

    figure, axis = plt.subplots(figsize=(4, 3.2))
    axis.imshow(grid.values, cmap='Blues')
    for row in range(grid.shape[0]):
        for column in range(grid.shape[1]):
            value = grid.values[row, column]
            axis.text(column, row, f"{value:.3f}", ha='center', va='center', fontsize=12, color='white' if value > middle else 'black')

    axis.set_xticks(range(len(grid.columns)), [f"{gamma:g}/d" for gamma in grid.columns])
    axis.set_yticks(range(len(grid.index)), [f"{C:g}" for C in grid.index])
    axis.set_xlabel('gamma')
    axis.set_ylabel('C')
    save_figure(figure, 'report/figures/svm_grid.png', dpi=200)


# chart with the training of the models with different learning rates
def create_learning_rate_chart():
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for parameter, value, name in parameter_tests:
        if parameter == 'lr':
            data = pd.read_csv(f"results/data/{name}.csv")
            axes[0].plot(data['epoch'], data['val_acc'], label=f"lr {value}")
            axes[1].plot(data['epoch'], data['val_loss'], label=f"lr {value}")

    axes[0].set_ylabel('validation accuracy')
    axes[1].set_ylabel('validation BCE loss')
    axes[1].set_ylim(0.2, 1.0)
    for axis in axes:
        axis.set_xlabel('epoch')
        axis.legend(fontsize=8)
    save_figure(figure, 'report/figures/lr_sweep.png')


# load how many test clips a model predicts with a mask in each pitch interval
def load_band_rates(name, kind):
    predictions = np.load(get_predictions_path(name, kind, 'test'))
    return calculate_band_rates(predictions, load_f0('test', fill=False))


# chart with the proportion of test clips predicted with a mask, by pitch
def create_bands_chart():
    positions = np.arange(len(f0_bands))
    figure, axis = create_chart(9, 3.4)
    axis.bar(positions - 0.27, load_band_rates('e07_R', 'last'), width=0.25, color=gray, label='first generation')
    axis.bar(positions, load_band_rates('e07_R', 'adabn'), width=0.25, color=green, label='first generation + AdaBN')
    axis.bar(positions + 0.27, load_band_rates('p_R', 'adabn'), width=0.25, color=blue, label='self-training + AdaBN')

    # proportion in the training data
    axis.axhline(0.51, color='black', linewidth=1, linestyle='--')

    axis.set_xticks(positions, ['< 100 Hz', '100-130 Hz', '130-165 Hz', '165-210 Hz', '> 210 Hz'])
    axis.set_ylim(0, 0.8)
    axis.set_ylabel('predicted mask rate')
    add_legend(axis)
    save_figure(figure, 'report/figures/mask_rate_bands.png', dpi=200)


# cut a tall diagram in half and put the halves next to each other
def split_diagram(path):
    from PIL import Image

    image = Image.open(path).convert('RGB')
    width, height = image.size

    # cut where there is almost nothing drawn, as close as possible to the middle
    dark_pixels = (np.asarray(image).min(2) < 200).sum(1)
    candidates = np.arange(int(height * 0.46), int(height * 0.54))
    candidates = candidates[dark_pixels[candidates] == dark_pixels[candidates].min()]
    cut = int(candidates[np.abs(candidates - height // 2).argmin()])

    result = Image.new('RGB', (2 * width + 80, max(cut, height - cut)), 'white')
    result.paste(image.crop((0, 0, width, cut)), (0, 0))
    result.paste(image.crop((0, cut, width, height)), (width + 80, 0))
    result.save(path)


# generate the diagram of a model, needs torchview and the dot program from Graphviz
def create_diagram(name, model, input_size, depth, split=False):
    from torchview import draw_graph

    model.eval()
    graph = draw_graph(model, input_size=input_size, depth=depth, expand_nested=True, device='cpu').visual_graph
    graph.graph_attr['dpi'] = '200'
    graph.render(f"report/figures/model_{name}", format='png', cleanup=True)
    if split:
        split_diagram(f"report/figures/model_{name}.png")
    print(f"Saved report/figures/model_{name}.png")


# create all the tables and the images of the report
def create_report(options):
    os.makedirs('report/tables', exist_ok=True)
    os.makedirs('report/figures', exist_ok=True)

    # load the results of the models
    runs = load_runs()
    _, labels = build_sets(training_options)['validation']
    unseen = load_unseen(options)
    if unseen is None:
        raise ValueError("The speaker clusters do not exist, run python src/data.py speakers")
    classical_results = load_classical_results(runs)

    # tables
    create_classical_table(classical_results)
    create_preliminary_table(runs, labels)
    create_first_generation_table(runs, labels)
    create_parameters_table(labels)
    create_adaptation_table(runs, labels, unseen)

    # charts
    create_svm_image(classical_results)
    create_learning_rate_chart()
    for name in chart_models:
        create_training_chart(name)
    create_bands_chart()

    # confusion matrices
    for name in second_generation:
        create_confusion_matrix(get_model_id(name), labels, load_report_predictions(name, 'adabn'))
    create_confusion_matrix('ensemble', labels, load_ensemble_predictions('supervised', 'adabn'))

    # diagrams
    create_diagram('tiny', networks['tiny'](n_freq=64), (1, 1, 64, 101), depth=5)
    create_diagram('vgg', networks['vgg'](n_freq=64), (1, 1, 64, 101), depth=5, split=True)
    create_diagram('resnet', networks['resnet'](n_freq=64), (1, 1, 64, 101), depth=2)
    create_diagram('wav1d', networks['wav1d'](), (1, 1, 16000), depth=5, split=True)

    # images made by explore.py
    for name in ['examples', 'ltas_train', 'ltas_splits', 'f0_splits']:
        shutil.copy(f"images/{name}.png", 'report/figures')


# commands list
commands = {
    'submit': create_submission,
    'predict': save_predictions,
    'score': score_models,
    'agree': compare_answers,
    'table': print_models,
    'report': create_report,
}


if __name__ == '__main__':
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    if command not in commands:
        raise ValueError(f"Choose a command: {', '.join(commands)}")

    parser = create_parser(command_options[command])
    if command in ['agree', 'table']:
        # these commands also receive values without a name
        parser.add_argument('values', nargs='*')
    options = vars(parser.parse_args(sys.argv[2:]))

    create_folders()
    commands[command](options)
