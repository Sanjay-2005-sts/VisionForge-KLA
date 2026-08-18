import os
import sys
import numpy as np


def mse(prediction, target):

    return np.mean(
        (prediction - target) ** 2
    )


def psnr(prediction, target):

    error = mse(
        prediction,
        target
    )

    if error <= 0:
        return float("inf")

    return 10.0 * np.log10(
        1.0 / error
    )


def ssim_simple(
    prediction,
    target
):

    prediction = prediction.astype(
        np.float64
    )

    target = target.astype(
        np.float64
    )

    mu_x = prediction.mean()
    mu_y = target.mean()

    sigma_x = prediction.var()
    sigma_y = target.var()

    covariance = np.mean(
        (prediction - mu_x)
        * (target - mu_y)
    )

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (
        (2 * mu_x * mu_y + c1)
        * (2 * covariance + c2)
    )

    denominator = (
        (mu_x ** 2 + mu_y ** 2 + c1)
        * (sigma_x + sigma_y + c2)
    )

    return numerator / (
        denominator + 1e-12
    )


def evaluate(
    prediction_dir,
    target_dir
):

    prediction_files = sorted(
        f for f in os.listdir(
            prediction_dir
        )
        if f.endswith(".npy")
    )

    target_files = sorted(
        f for f in os.listdir(
            target_dir
        )
        if f.endswith(".npy")
    )

    common_files = sorted(
        set(prediction_files)
        & set(target_files)
    )

    if not common_files:

        raise RuntimeError(
            "No matching .npy files found."
        )

    psnr_values = []
    ssim_values = []

    print("=" * 70)
    print("RestoreAI-KLA EVALUATION")
    print("=" * 70)

    print()
    print(
        "Prediction directory:",
        prediction_dir
    )

    print(
        "Target directory:",
        target_dir
    )

    print(
        "Matching files:",
        len(common_files)
    )

    print()

    for filename in common_files:

        prediction = np.load(
            os.path.join(
                prediction_dir,
                filename
            ),
            allow_pickle=False
        )

        target = np.load(
            os.path.join(
                target_dir,
                filename
            ),
            allow_pickle=False
        )

        prediction = np.squeeze(
            prediction
        )

        target = np.squeeze(
            target
        )

        if prediction.shape != target.shape:

            raise ValueError(
                f"{filename}: "
                f"prediction {prediction.shape} "
                f"!= target {target.shape}"
            )

        current_psnr = psnr(
            prediction,
            target
        )

        current_ssim = ssim_simple(
            prediction,
            target
        )

        psnr_values.append(
            current_psnr
        )

        ssim_values.append(
            current_ssim
        )

        print(
            f"{filename:20s} "
            f"PSNR: {current_psnr:8.4f} dB | "
            f"SSIM: {current_ssim:.4f}"
        )

    print()
    print("-" * 70)

    print(
        f"Average PSNR: "
        f"{np.mean(psnr_values):.4f} dB"
    )

    print(
        f"Average SSIM: "
        f"{np.mean(ssim_values):.4f}"
    )

    print("-" * 70)

    print()
    print("=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)


def main():

    if len(sys.argv) != 3:

        print(
            "Usage:"
        )

        print(
            "python evaluation/evaluate.py "
            "<prediction-dir> <target-dir>"
        )

        sys.exit(1)

    prediction_dir = sys.argv[1]
    target_dir = sys.argv[2]

    evaluate(
        prediction_dir,
        target_dir
    )


if __name__ == "__main__":

    main()
