import os
import time
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np

from models.restoration_model import RestorationV2


# ============================================================
# RestoreAI-KLA
# Training Script
# ============================================================

class KLAImageDataset(Dataset):

    def __init__(self, noisy_dir, gt_dir):

        self.noisy_dir = noisy_dir
        self.gt_dir = gt_dir

        noisy_files = {
            os.path.basename(f)
            for f in os.listdir(noisy_dir)
            if f.endswith(".npy")
        }

        gt_files = {
            os.path.basename(f)
            for f in os.listdir(gt_dir)
            if f.endswith(".npy")
        }

        self.files = sorted(
            noisy_files.intersection(gt_files)
        )

        if len(self.files) == 0:
            raise RuntimeError(
                "No matching NoisyLR/GT .npy pairs found."
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):

        filename = self.files[index]

        noisy = np.load(
            os.path.join(
                self.noisy_dir,
                filename
            ),
            allow_pickle=False
        ).astype(np.float32)

        gt = np.load(
            os.path.join(
                self.gt_dir,
                filename
            ),
            allow_pickle=False
        ).astype(np.float32)

        noisy = torch.from_numpy(
            noisy
        ).unsqueeze(0)

        gt = torch.from_numpy(
            gt
        ).unsqueeze(0)

        return noisy, gt


# ============================================================
# Charbonnier loss
# ============================================================

def charbonnier_loss(
    prediction,
    target,
    epsilon=1e-3
):

    difference = (
        prediction - target
    )

    return torch.mean(
        torch.sqrt(
            difference * difference
            + epsilon * epsilon
        )
    )


# ============================================================
# SSIM
# ============================================================

def ssim(
    prediction,
    target,
    window_size=11,
    sigma=1.5
):

    channels = prediction.shape[1]

    coords = torch.arange(
        window_size,
        device=prediction.device,
        dtype=prediction.dtype
    )

    coords = coords - (
        window_size - 1
    ) / 2

    gaussian = torch.exp(
        -(coords ** 2)
        / (2 * sigma * sigma)
    )

    gaussian = (
        gaussian / gaussian.sum()
    )

    window = (
        gaussian[:, None]
        * gaussian[None, :]
    )

    window = window.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    window = window.expand(
        channels,
        1,
        window_size,
        window_size
    ).contiguous()

    mu_x = torch.nn.functional.conv2d(
        prediction,
        window,
        padding=window_size // 2,
        groups=channels
    )

    mu_y = torch.nn.functional.conv2d(
        target,
        window,
        padding=window_size // 2,
        groups=channels
    )

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = (
        torch.nn.functional.conv2d(
            prediction * prediction,
            window,
            padding=window_size // 2,
            groups=channels
        )
        - mu_x_sq
    )

    sigma_y_sq = (
        torch.nn.functional.conv2d(
            target * target,
            window,
            padding=window_size // 2,
            groups=channels
        )
        - mu_y_sq
    )

    sigma_xy = (
        torch.nn.functional.conv2d(
            prediction * target,
            window,
            padding=window_size // 2,
            groups=channels
        )
        - mu_xy
    )

    C1 = 0.01 ** 2
    C2 = 0.03 ** 2

    numerator = (
        (2 * mu_xy + C1)
        * (2 * sigma_xy + C2)
    )

    denominator = (
        (mu_x_sq + mu_y_sq + C1)
        * (sigma_x_sq + sigma_y_sq + C2)
    )

    score = numerator / (
        denominator + 1e-8
    )

    return score.mean()


# ============================================================
# Gradient loss
# ============================================================

def gradient_loss(
    prediction,
    target
):

    pred_x = (
        prediction[:, :, :, 1:]
        - prediction[:, :, :, :-1]
    )

    pred_y = (
        prediction[:, :, 1:, :]
        - prediction[:, :, :-1, :]
    )

    target_x = (
        target[:, :, :, 1:]
        - target[:, :, :, :-1]
    )

    target_y = (
        target[:, :, 1:, :]
        - target[:, :, :-1, :]
    )

    loss_x = torch.mean(
        torch.abs(
            pred_x - target_x
        )
    )

    loss_y = torch.mean(
        torch.abs(
            pred_y - target_y
        )
    )

    return loss_x + loss_y


# ============================================================
# V2 training loss
# ============================================================

def restoration_loss(
    prediction,
    target
):

    prediction_ssim = prediction.clamp(
        0.0,
        1.0
    )

    target_ssim = target.clamp(
        0.0,
        1.0
    )

    charbonnier = charbonnier_loss(
        prediction,
        target
    )

    ssim_loss = (
        1.0
        - ssim(
            prediction_ssim,
            target_ssim
        )
    )

    grad_loss = gradient_loss(
        prediction,
        target
    )

    total = (
        charbonnier
        + 0.20 * ssim_loss
        + 0.10 * grad_loss
    )

    return (
        total,
        charbonnier,
        ssim_loss,
        grad_loss
    )


# ============================================================
# Training configuration
# ============================================================

DEVICE = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

NOISY_DIR = "train/NoisyLR"
GT_DIR = "train/GT"

CHECKPOINT_DIR = "checkpoints"

EPOCHS = 20
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-4


# ============================================================
# Main training
# ============================================================

def main():

    os.makedirs(
        CHECKPOINT_DIR,
        exist_ok=True
    )

    dataset = KLAImageDataset(
        NOISY_DIR,
        GT_DIR
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(
            DEVICE.type == "cuda"
        )
    )

    model = RestorationV2(
        base_channels=64
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_psnr = -float("inf")

    print("=" * 70)
    print("RestoreAI-KLA TRAINING")
    print("=" * 70)

    print()
    print("Device:", DEVICE)
    print("Training pairs:", len(dataset))
    print("Batch size:", BATCH_SIZE)
    print("Epochs:", EPOCHS)
    print("Learning rate:", LEARNING_RATE)

    print()
    print(
        "NOTE:"
    )
    print(
        "The repository training script documents the"
    )
    print(
        "training pipeline used to obtain the submitted"
    )
    print(
        "pre-trained model."
    )

    for epoch in range(
        1,
        EPOCHS + 1
    ):

        model.train()

        epoch_start = time.time()

        running_loss = 0.0

        for batch_idx, (
            noisy,
            target
        ) in enumerate(
            loader,
            start=1
        ):

            noisy = noisy.to(
                DEVICE,
                non_blocking=True
            )

            target = target.to(
                DEVICE,
                non_blocking=True
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            prediction = model(
                noisy
            )

            (
                loss,
                _,
                _,
                _
            ) = restoration_loss(
                prediction,
                target
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            running_loss += (
                loss.item()
            )

            if (
                batch_idx % 30 == 0
                or batch_idx == len(loader)
            ):

                print(
                    f"Epoch {epoch}/{EPOCHS} | "
                    f"Batch {batch_idx}/{len(loader)} | "
                    f"Loss {loss.item():.5f}"
                )

        average_loss = (
            running_loss
            / len(loader)
        )

        elapsed = (
            time.time()
            - epoch_start
        )

        checkpoint = {
            "epoch": epoch,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "training_loss":
                average_loss,
        }

        torch.save(
            checkpoint,
            os.path.join(
                CHECKPOINT_DIR,
                "latest.pth"
            )
        )

        print()
        print(
            f"Epoch {epoch} complete | "
            f"Loss {average_loss:.6f} | "
            f"Time {elapsed:.1f}s"
        )

    torch.save(
        {
            "epoch": EPOCHS,
            "model_state_dict":
                model.state_dict(),
            "optimizer_state_dict":
                optimizer.state_dict(),
            "best_psnr":
                best_psnr,
        },
        os.path.join(
            CHECKPOINT_DIR,
            "final.pth"
        )
    )

    print()
    print("=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
