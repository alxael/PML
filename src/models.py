"""Model zoo. All models take [B, 1, F, T] spectrograms and return one logit per clip."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCNN(nn.Module):
    """Step-03 starting point: 3 conv layers + global average pooling."""

    def __init__(self, n_freq, **_):
        super().__init__()
        layers, c_in = [], 1
        for c in (16, 32, 64):
            layers += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(64, 1)

    def forward(self, x):
        return self.fc(self.features(x).mean(dim=(2, 3))).squeeze(1)


def conv_bn(ci, co, k=3, s=1):
    return nn.Sequential(nn.Conv2d(ci, co, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))


class Head(nn.Module):
    """'gap': global avg over (F,T). 'freq': avg+max over time, keep frequency positions, flatten."""

    def __init__(self, c, f_out, kind="gap", dropout=0.3):
        super().__init__()
        self.kind = kind
        d = c if kind == "gap" else 2 * c * f_out
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(d, 1)

    def forward(self, x):
        if self.kind == "gap":
            z = x.mean(dim=(2, 3))
        else:
            z = torch.cat([x.mean(3), x.amax(3)], 1).flatten(1)
        return self.fc(self.drop(z)).squeeze(1)


class VGG(nn.Module):
    """CNN14-style: blocks of 2x(conv-BN-ReLU) + 2x2 avg-pool."""

    def __init__(self, n_freq, widths=(32, 64, 128, 256), head="gap", dropout=0.3, **_):
        super().__init__()
        blocks, ci = [], 1
        for c in widths:
            blocks.append(nn.Sequential(conv_bn(ci, c), conv_bn(c, c), nn.AvgPool2d(2)))
            ci = c
        self.blocks = nn.Sequential(*blocks)
        self.head = Head(ci, n_freq // 2 ** len(widths), head, dropout)

    def forward(self, x):
        return self.head(self.blocks(x))


class BasicBlock(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm2d(co)
        self.c2 = nn.Conv2d(co, co, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm2d(co)
        self.sc = None
        if stride != 1 or ci != co:
            self.sc = nn.Sequential(nn.Conv2d(ci, co, 1, stride, bias=False), nn.BatchNorm2d(co))

    def forward(self, x):
        o = F.relu(self.b1(self.c1(x)), inplace=True)
        o = self.b2(self.c2(o))
        return F.relu(o + (x if self.sc is None else self.sc(x)), inplace=True)


class ResNet(nn.Module):
    def __init__(self, n_freq, widths=(32, 64, 128, 256), depth=(2, 2, 2, 2), head="gap", dropout=0.3, **_):
        super().__init__()
        self.stem = conv_bn(1, widths[0])
        layers, ci = [], widths[0]
        for i, (c, d) in enumerate(zip(widths, depth)):
            for j in range(d):
                layers.append(BasicBlock(ci, c, 2 if (j == 0 and i > 0) else 1))
                ci = c
        self.layers = nn.Sequential(*layers)
        f_out = n_freq
        for _ in range(len(widths) - 1):
            f_out = (f_out + 1) // 2
        self.head = Head(ci, f_out, head, dropout)

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


class CRNN(nn.Module):
    """VGG blocks pooling (2,2) then BiGRU over time on the flattened (C x F') features."""

    def __init__(self, n_freq, widths=(32, 64, 128, 256), head="gap", dropout=0.3, rnn=128, **_):
        super().__init__()
        blocks, ci = [], 1
        for c in widths:
            blocks.append(nn.Sequential(conv_bn(ci, c), conv_bn(c, c), nn.AvgPool2d(2)))
            ci = c
        self.blocks = nn.Sequential(*blocks)
        f_out = n_freq // 2 ** len(widths)
        self.gru = nn.GRU(ci * f_out, rnn, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * rnn, 1)

    def forward(self, x):
        z = self.blocks(x)
        z = z.flatten(1, 2).transpose(1, 2)
        z, _ = self.gru(self.drop(z))
        z = torch.cat([z.mean(1), z.amax(1)], 1)
        return self.fc(self.drop(z)).squeeze(1)


def conv1_bn(ci, co, k=3, s=1):
    return nn.Sequential(nn.Conv1d(ci, co, k, stride=s, padding=k // 2, bias=False), nn.BatchNorm1d(co), nn.ReLU(inplace=True))


class Wav1D(nn.Module):
    """Raw-waveform CNN: strided wide first conv (learned filterbank) + VGG-style 1-D blocks. Input [B,1,N]."""

    def __init__(self, n_freq=None, widths=(64, 128, 256, 256), dropout=0.3, **_):
        super().__init__()
        c0 = widths[0]
        self.front = nn.Sequential(nn.Conv1d(1, c0, 81, stride=4, padding=40, bias=False), nn.BatchNorm1d(c0),
                                   nn.ReLU(inplace=True), nn.MaxPool1d(4))
        blocks, ci = [], c0
        for c in widths[1:]:
            blocks.append(nn.Sequential(conv1_bn(ci, c), conv1_bn(c, c), nn.MaxPool1d(4)))
            ci = c
        self.blocks = nn.Sequential(*blocks)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * ci, 1)

    def forward(self, x):
        z = self.blocks(self.front(x))
        z = torch.cat([z.mean(2), z.amax(2)], 1)
        return self.fc(self.drop(z)).squeeze(1)


MODELS = {"tiny": TinyCNN, "vgg": VGG, "resnet": ResNet, "crnn": CRNN, "wav1d": Wav1D}


def build(name, n_freq, **kw):
    return MODELS[name](n_freq=n_freq, **kw)
