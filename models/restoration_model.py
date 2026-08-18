import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):

    def __init__(self, channels):
        super().__init__()

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        residual = x

        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)

        return out + residual


class RestorationV2(nn.Module):

    def __init__(self, base_channels=64):
        super().__init__()

        C = base_channels

        self.input_conv = nn.Conv2d(
            1, C, kernel_size=3, padding=1
        )

        self.enc1 = nn.Sequential(
            ResidualBlock(C),
            ResidualBlock(C)
        )

        self.down1 = nn.Conv2d(
            C, C * 2,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.enc2 = nn.Sequential(
            ResidualBlock(C * 2),
            ResidualBlock(C * 2)
        )

        self.down2 = nn.Conv2d(
            C * 2, C * 4,
            kernel_size=3,
            stride=2,
            padding=1
        )

        self.bottleneck = nn.Sequential(
            ResidualBlock(C * 4),
            ResidualBlock(C * 4),
            ResidualBlock(C * 4)
        )

        self.dec2_conv = nn.Conv2d(
            C * 4, C * 2,
            kernel_size=3,
            padding=1
        )

        self.dec2 = nn.Sequential(
            ResidualBlock(C * 2),
            ResidualBlock(C * 2)
        )

        self.dec1_conv = nn.Conv2d(
            C * 2, C,
            kernel_size=3,
            padding=1
        )

        self.dec1 = nn.Sequential(
            ResidualBlock(C),
            ResidualBlock(C)
        )

        self.sr_conv = nn.Conv2d(
            C, C * 4,
            kernel_size=3,
            padding=1
        )

        self.pixel_shuffle = nn.PixelShuffle(2)

        self.residual_output = nn.Conv2d(
            C, 1,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        base = F.interpolate(
            x,
            scale_factor=2,
            mode="bicubic",
            align_corners=False
        )

        x0 = self.input_conv(x)

        e1 = self.enc1(x0)

        e2 = self.down1(e1)
        e2 = self.enc2(e2)

        e3 = self.down2(e2)

        b = self.bottleneck(e3)

        d2 = F.interpolate(
            b,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        d2 = self.dec2_conv(d2)
        d2 = d2 + e2
        d2 = self.dec2(d2)

        d1 = F.interpolate(
            d2,
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        d1 = self.dec1_conv(d1)
        d1 = d1 + e1
        d1 = self.dec1(d1)

        residual = self.sr_conv(d1)

        residual = self.pixel_shuffle(
            residual
        )

        residual = self.residual_output(
            residual
        )

        output = base + residual

        return output


def create_model():

    return RestorationV2(
        base_channels=64
    )


if __name__ == "__main__":

    model = create_model()

    parameters = sum(
        p.numel()
        for p in model.parameters()
    )

    print("=" * 60)
    print("RestoreAI-KLA V2 MODEL TEST")
    print("=" * 60)

    print()
    print(
        "Parameters:",
        f"{parameters:,}"
    )

    x = torch.randn(
        2, 1, 128, 128
    )

    with torch.no_grad():

        y = model(x)

    print(
        "Input :",
        tuple(x.shape)
    )

    print(
        "Output:",
        tuple(y.shape)
    )

    print()

    if parameters == 5_903_361:
        print("✓ PARAMETER COUNT VERIFIED")
    else:
        print(
            "✗ WRONG PARAMETER COUNT:",
            parameters
        )

    if tuple(y.shape) == (2, 1, 256, 256):
        print("✓ OUTPUT SHAPE VERIFIED")
    else:
        print("✗ WRONG OUTPUT SHAPE")

    print("=" * 60)
