import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# the attribute names of the networks must not be changed, the saved models depend on them


# the smallest convolutional neural network, used in the preliminary tests
class TinyCNN(nn.Module):
    def __init__(self, n_freq, **unused):
        super(TinyCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1), # 1 input channel to 16 filters
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True), # nonlinear
            nn.MaxPool2d(2), # downsizing 64x101 -> 32x50

            nn.Conv2d(16, 32, kernel_size=3, padding=1), # 16 to 32 filters
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), # nonlinear
            nn.MaxPool2d(2), # downsizing 32x50 -> 16x25

            nn.Conv2d(32, 64, kernel_size=3, padding=1), # 32 to 64 filters
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), # nonlinear
            nn.MaxPool2d(2), # downsizing 16x25 -> 8x12
        )

        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3)) # average over frequency and time
        x = self.fc(x)
        return x.squeeze(1)


# convolution, batch normalization and activation for spectrograms
def convolution_2d(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv2d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(output_channels),
        nn.ReLU(inplace=True)
    )


# convolution, batch normalization and activation for waveforms
def convolution_1d(input_channels, output_channels):
    return nn.Sequential(
        nn.Conv1d(input_channels, output_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm1d(output_channels),
        nn.ReLU(inplace=True)
    )


# two convolutions followed by pooling, for every number of filters in widths
def vgg_blocks(widths):
    blocks = []
    input_channels = 1
    for output_channels in widths:
        blocks.append(nn.Sequential(
            convolution_2d(input_channels, output_channels),
            convolution_2d(output_channels, output_channels),
            nn.AvgPool2d(2) # downsizing to half
        ))
        input_channels = output_channels
    return nn.Sequential(*blocks)


# the last part of the spectrogram networks
# gap averages over frequency and time, freq keeps the position on the frequency axis
class Head(nn.Module):
    def __init__(self, channels, n_freq, kind='gap', dropout=0.3):
        super(Head, self).__init__()

        if kind not in ['gap', 'freq']:
            raise ValueError("Invalid head name")

        self.kind = kind
        self.drop = nn.Dropout(dropout)
        if kind == 'gap':
            self.fc = nn.Linear(channels, 1)
        else:
            self.fc = nn.Linear(2 * channels * n_freq, 1)

    def forward(self, x):
        if self.kind == 'gap':
            x = x.mean(dim=(2, 3))
        else:
            x = torch.cat([x.mean(3), x.amax(3)], 1).flatten(1)
        x = self.drop(x)
        x = self.fc(x)
        return x.squeeze(1)


# the main convolutional neural network structure
class VGG(nn.Module):
    def __init__(self, n_freq, widths=(32, 64, 128, 256), head='gap', dropout=0.3, **unused):
        super(VGG, self).__init__()

        self.blocks = vgg_blocks(widths)
        # every block halves the number of frequencies
        self.head = Head(widths[-1], n_freq // 2 ** len(widths), head, dropout)

    def forward(self, x):
        x = self.blocks(x)
        x = self.head(x)
        return x


# two convolutions whose result is added to the input
class BasicBlock(nn.Module):
    def __init__(self, input_channels, output_channels, stride):
        super(BasicBlock, self).__init__()

        self.c1 = nn.Conv2d(input_channels, output_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(output_channels)
        self.c2 = nn.Conv2d(output_channels, output_channels, kernel_size=3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(output_channels)

        # the input has to be resized if the output has another shape
        self.sc = None
        if stride != 1 or input_channels != output_channels:
            self.sc = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(output_channels)
            )

    def forward(self, x):
        output = F.relu(self.b1(self.c1(x)), inplace=True)
        output = self.b2(self.c2(output))
        if self.sc is not None:
            x = self.sc(x)
        return F.relu(output + x, inplace=True)


# residual neural network, depth is the number of blocks for each width
class ResNet(nn.Module):
    def __init__(self, n_freq, widths=(32, 64, 128, 256), depth=(2, 2, 2, 2), head='gap', dropout=0.3, **unused):
        super(ResNet, self).__init__()

        self.stem = convolution_2d(1, widths[0])

        layers = []
        input_channels = widths[0]
        for stage, (output_channels, block_count) in enumerate(zip(widths, depth)):
            for block in range(block_count):
                # the first block of each stage, except the first stage, is downsizing to half
                stride = 2 if block == 0 and stage > 0 else 1
                layers.append(BasicBlock(input_channels, output_channels, stride))
                input_channels = output_channels
        self.layers = nn.Sequential(*layers)

        for stage in range(len(widths) - 1):
            n_freq = (n_freq + 1) // 2
        self.head = Head(input_channels, n_freq, head, dropout)

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        x = self.head(x)
        return x


# convolutional blocks followed by a recurrent layer over time
class CRNN(nn.Module):
    def __init__(self, n_freq, widths=(32, 64, 128, 256), dropout=0.3, hidden_size=128, **unused):
        super(CRNN, self).__init__()

        self.blocks = vgg_blocks(widths)
        self.gru = nn.GRU(widths[-1] * (n_freq // 2 ** len(widths)), hidden_size, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * hidden_size, 1) # mean and maximum for both directions

    def forward(self, x):
        x = self.blocks(x)
        x = x.flatten(1, 2).transpose(1, 2) # one vector for each moment in time
        x, _ = self.gru(self.drop(x))
        x = torch.cat([x.mean(1), x.amax(1)], 1)
        x = self.fc(self.drop(x))
        return x.squeeze(1)


# convolutional neural network for the raw waveform
class Wav1D(nn.Module):
    def __init__(self, n_freq=None, widths=(64, 128, 256, 256), dropout=0.3, **unused):
        super(Wav1D, self).__init__()

        self.front = nn.Sequential(
            nn.Conv1d(1, widths[0], kernel_size=81, stride=4, padding=40, bias=False), # wide filters, 5ms
            nn.BatchNorm1d(widths[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(4)
        )

        blocks = []
        input_channels = widths[0]
        for output_channels in widths[1:]:
            blocks.append(nn.Sequential(
                convolution_1d(input_channels, output_channels),
                convolution_1d(output_channels, output_channels),
                nn.MaxPool1d(4)
            ))
            input_channels = output_channels
        self.blocks = nn.Sequential(*blocks)

        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * input_channels, 1) # mean and maximum

    def forward(self, x):
        x = self.front(x)
        x = self.blocks(x)
        x = torch.cat([x.mean(2), x.amax(2)], 1)
        x = self.fc(self.drop(x))
        return x.squeeze(1)


# learns to recognize similar voices, trained without labels in data.py
class SpeakerEncoder(nn.Module):
    def __init__(self):
        super(SpeakerEncoder, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        # used only during training
        self.projection = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 128)
        )

    # the 256 values that describe the voice
    def embed(self, x):
        x = self.features(x)
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], 1)

    def forward(self, x):
        x = self.embed(x)
        x = self.projection(x)
        return x


# neural networks list
networks = {
    'tiny': TinyCNN,
    'vgg': VGG,
    'resnet': ResNet,
    'crnn': CRNN,
    'wav1d': Wav1D,
}

# classical models list, with the names used in the report
classical_models = {
    'logreg': 'LogReg',
    'knn': 'k-NN',
    'svm': 'SVM-RBF',
    'gbdt': 'GBDT',
}


# gamma can be scale, auto, a number or a number divided by the number of features (0.3/d)
def parse_gamma(gamma, feature_count):
    if gamma in ['scale', 'auto']:
        return gamma
    if gamma.endswith('/d'):
        return float(gamma[:-2]) / feature_count
    return float(gamma)


# create a classical model, the features are standardized before they reach it
def create_classical_model(model_name, feature_count, C, gamma, k, tree_lr, trees, seed):
    if model_name == 'logreg':
        model = LogisticRegression(C=C, max_iter=5000)
    elif model_name == 'knn':
        model = KNeighborsClassifier(n_neighbors=k)
    elif model_name == 'svm':
        model = SVC(C=C, gamma=parse_gamma(gamma, feature_count))
    elif model_name == 'gbdt':
        model = HistGradientBoostingClassifier(learning_rate=tree_lr, max_iter=trees, random_state=seed)
    else:
        raise ValueError("Invalid model name")

    return make_pipeline(StandardScaler(), model)
