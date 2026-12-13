"""SA-UNet (Guo et al., ICPR 2020) for 1-channel vessel segmentation. Returns logits (N, 1, H, W)."""
import torch
import torch.nn as nn
from torchvision.ops import DropBlock2d

DIVISOR = 8   # H and W must be divisible by 2 ** depth


def conv_db(cin, cout, drop_prob, block_size):
    """3x3 conv -> DropBlock -> BN -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        DropBlock2d(drop_prob, block_size),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SpatialAttention(nn.Module):
    """Channel mean and max -> 7x7 conv -> sigmoid weight map, multiplied onto the input."""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True)
        mx = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class SAUNet(nn.Module):
    """3 down-samplings (16 -> 128 channels), DropBlock + BN, spatial attention at the bottleneck."""

    def __init__(self, in_ch=1, out_ch=1, base=16, depth=3, drop_prob=0.18, block_size=7):
        super().__init__()
        chs = [base * 2 ** i for i in range(depth + 1)]          # 16, 32, 64, 128
        blk = lambda a, b: conv_db(a, b, drop_prob, block_size)
        self.enc = nn.ModuleList()
        cin = in_ch
        for c in chs[:-1]:
            self.enc.append(nn.Sequential(blk(cin, c), blk(c, c)))
            cin = c
        self.pool = nn.MaxPool2d(2)
        self.mid1 = blk(chs[-2], chs[-1])
        self.sa = SpatialAttention(7)
        self.mid2 = blk(chs[-1], chs[-1])
        self.ups = nn.ModuleList(nn.ConvTranspose2d(chs[i + 1], chs[i], 3, stride=2, padding=1, output_padding=1)
                                 for i in reversed(range(depth)))
        self.dec = nn.ModuleList(nn.Sequential(blk(2 * chs[i], chs[i]), blk(chs[i], chs[i]))
                                 for i in reversed(range(depth)))
        self.head = nn.Conv2d(chs[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for enc in self.enc:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid2(self.sa(self.mid1(x)))
        for up, dec, skip in zip(self.ups, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
