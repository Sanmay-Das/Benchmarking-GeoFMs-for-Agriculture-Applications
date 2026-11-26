"""Shared decoders. An adapter picks one by name in its recipe."""

import torch
from torch import nn
import torch.nn.functional as F


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class Pyramid(nn.Module):
    """Four same-size maps -> scales x4, x2, x1, x1/2 (as TerraTorch's
    LearnedInterpolateToPyramidal). Maps already at different sizes pass through."""

    def __init__(self, channels):
        super().__init__()
        c = channels
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(c[0], c[0] // 2, 2, 2), nn.BatchNorm2d(c[0] // 2), nn.GELU(),
            nn.ConvTranspose2d(c[0] // 2, c[0] // 4, 2, 2))
        self.up2 = nn.ConvTranspose2d(c[1], c[1] // 2, 2, 2)
        self.down2 = nn.MaxPool2d(2)
        self.out_channels = [c[0] // 4, c[1] // 2, c[2], c[3]]

    def forward(self, f):
        return [self.up4(f[0]), self.up2(f[1]), f[2], self.down2(f[3])]


class UNetDecoder(nn.Module):
    def __init__(self, in_channels, channels=(512, 256, 128, 64)):
        super().__init__()
        self.pyramid = Pyramid(in_channels)
        c = self.pyramid.out_channels[::-1]
        self.blocks = nn.ModuleList()
        prev = c[0]
        for i, ch in enumerate(channels):
            skip = c[i + 1] if i + 1 < len(c) else 0
            self.blocks.append(conv_block(prev + skip, ch))
            prev = ch
        self.out_channels = channels[-1]

    def forward(self, feats):
        f = self.pyramid(feats)[::-1]
        x = f[0]
        for i, block in enumerate(self.blocks):
            if i + 1 < len(f):
                x = F.interpolate(x, size=f[i + 1].shape[-2:], mode="bilinear", align_corners=False)
                x = torch.cat([x, f[i + 1]], 1)
            else:
                x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
            x = block(x)
        return x


class LinearDecoder(nn.Module):
    def __init__(self, in_channels, channels=None):
        super().__init__()
        self.out_channels = in_channels[-1]

    def forward(self, feats):
        return feats[-1]


DECODERS = {"unet": UNetDecoder, "linear": LinearDecoder}


class Segmenter(nn.Module):
    def __init__(self, adapter, encoder, recipe, num_classes):
        super().__init__()
        name = recipe["decoder"]
        if name not in DECODERS:
            raise SystemExit("decoder '{}' is not implemented yet; available: {}"
                             .format(name, sorted(DECODERS)))
        self.adapter = adapter
        self.encoder = encoder
        kw = {"channels": recipe["decoder_channels"]} if recipe["decoder_channels"] else {}
        self.decoder = DECODERS[name](list(adapter.out_channels), **kw)
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(self.decoder.out_channels, num_classes, 1))
        if recipe["freeze_encoder"]:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x):
        feats = self.adapter.forward(self.encoder, x)
        y = self.head(self.decoder(feats))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)


class ChangeDetector(nn.Module):
    """Siamese: encode each year, subtract features (2023 - 2024), decode."""

    def __init__(self, adapter, encoder, recipe, num_classes=2):
        super().__init__()
        self.adapter = adapter
        self.encoder = encoder
        s = adapter.chip_size
        with torch.no_grad():
            probe = adapter.forward(encoder, torch.zeros(1, 1, len(adapter.bands), s, s))
        channels = [f.shape[1] for f in probe]
        name = recipe["decoder"]
        if name not in DECODERS:
            raise SystemExit("decoder '{}' is not implemented yet; available: {}"
                             .format(name, sorted(DECODERS)))
        kw = {"channels": recipe["decoder_channels"]} if recipe["decoder_channels"] else {}
        self.decoder = DECODERS[name](channels, **kw)
        self.head = nn.Sequential(nn.Dropout2d(0.1), nn.Conv2d(self.decoder.out_channels, num_classes, 1))
        if recipe["freeze_encoder"]:
            for p in self.encoder.parameters():
                p.requires_grad = False

    def forward(self, x):
        f1 = self.adapter.forward(self.encoder, x[:, :1])
        f2 = self.adapter.forward(self.encoder, x[:, 1:])
        y = self.head(self.decoder([a - b for a, b in zip(f1, f2)]))
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear", align_corners=False)
