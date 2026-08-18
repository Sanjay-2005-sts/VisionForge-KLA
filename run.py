import os
import sys
import glob
import numpy as np
import torch

from models.restoration_model import RestorationV2


# ============================================================
# VisionForge
# AI-Based Restoration of Degraded Images
#
# Usage:
#     python run.py <input-dir> <output-dir>
# ============================================================


MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "weights",
    "restoration_model.pth"
)


def load_model(device):

    if not os.path.isfile(MODEL_PATH):

        raise FileNotFoundError(
            "Model weights not found:\n"
            + MODEL_PATH
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False
    )

    model = RestorationV2(
        base_channels=64
    )

    if "model_state_dict" in checkpoint:

        state_dict = checkpoint[
            "model_state_dict"
        ]

    else:

        state_dict = checkpoint

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model = model.to(device)

    model.eval()

    return model


def prepare_input(array):

    array = np.asarray(
        array
    )

    # --------------------------------------------------------
    # Reject invalid values
    # --------------------------------------------------------

    if not np.isfinite(array).all():

        raise ValueError(
            "Input contains NaN or Inf values."
        )

    # --------------------------------------------------------
    # Accept:
    #
    # (128,128)
    # (128,128,1)
    # (1,128,128)
    # --------------------------------------------------------

    if array.ndim == 3:

        if array.shape == (
            128,
            128,
            1
        ):

            array = array[:, :, 0]

        elif array.shape == (
            1,
            128,
            128
        ):

            array = array[0]

        else:

            raise ValueError(
                "Unsupported input shape: "
                + str(array.shape)
            )

    if array.ndim != 2:

        raise ValueError(
            "Expected a grayscale 2D array. "
            f"Got {array.shape}"
        )

    # --------------------------------------------------------
    # KLA NoisyLR input resolution
    # --------------------------------------------------------

    if array.shape != (
        128,
        128
    ):

        raise ValueError(
            "Expected input shape "
            "(128,128), "
            f"got {array.shape}"
        )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # Do NOT clamp input to [0,1].
    #
    # Actual KLA NoisyLR data can contain
    # values greater than 1.
    # --------------------------------------------------------

    array = array.astype(
        np.float32,
        copy=False
    )

    return array


def restore_file(
    model,
    input_path,
    output_path,
    device
):

    # --------------------------------------------------------
    # Load NPY
    # --------------------------------------------------------

    array = np.load(
        input_path,
        allow_pickle=False
    )

    # --------------------------------------------------------
    # Validate and prepare
    # --------------------------------------------------------

    array = prepare_input(
        array
    )

    # --------------------------------------------------------
    # Convert to tensor
    # --------------------------------------------------------

    tensor = torch.from_numpy(
        array
    )

    tensor = tensor.unsqueeze(
        0
    ).unsqueeze(
        0
    )

    tensor = tensor.to(
        device
    )

    # --------------------------------------------------------
    # Inference
    # --------------------------------------------------------

    with torch.inference_mode():

        prediction = model(
            tensor
        )

    # --------------------------------------------------------
    # Convert back to NumPy
    # --------------------------------------------------------

    prediction = prediction.squeeze(
        0
    ).squeeze(
        0
    )

    prediction = prediction.detach().cpu().numpy()

    # --------------------------------------------------------
    # Validate output
    # --------------------------------------------------------

    if not np.isfinite(
        prediction
    ).all():

        raise ValueError(
            "Model output contains NaN or Inf."
        )

    if prediction.shape != (
        256,
        256
    ):

        raise ValueError(
            "Model produced incorrect output "
            f"shape: {prediction.shape}"
        )

    # --------------------------------------------------------
    # KLA requirement:
    #
    # output values must be [0,1]
    # --------------------------------------------------------

    prediction = np.clip(
        prediction,
        0.0,
        1.0
    )

    prediction = prediction.astype(
        np.float32
    )

    # --------------------------------------------------------
    # Save using SAME filename
    # --------------------------------------------------------

    np.save(
        output_path,
        prediction
    )



def show_visual_results(
    input_files,
    output_dir
):

    # --------------------------------------------------------
    # Optional local visualization
    #
    # On a normal desktop this displays:
    # Degraded Input -> Restored Output
    #
    # On headless servers such as KLA evaluation systems,
    # visualization is automatically skipped.
    # --------------------------------------------------------

    try:

        import matplotlib

        # Only display when a graphical desktop is available.
        import os

        if os.name != "nt":
            if not os.environ.get("DISPLAY"):
                print()
                print(
                    "Headless environment detected."
                )
                print(
                    "Visual display skipped."
                )
                return

        import matplotlib.pyplot as plt

    except Exception as e:

        print()
        print(
            "Visualization unavailable:",
            str(e)
        )

        return

    display_count = min(
        5,
        len(input_files)
    )

    if display_count == 0:
        return

    print()
    print("=" * 70)
    print("VISUAL RESTORATION PREVIEW")
    print("=" * 70)
    print(
        f"Displaying {display_count} restored image(s)..."
    )

    for input_path in input_files[:display_count]:

        filename = os.path.basename(
            input_path
        )

        output_path = os.path.join(
            output_dir,
            filename
        )

        try:

            input_image = np.load(
                input_path,
                allow_pickle=False
            )

            restored_image = np.load(
                output_path,
                allow_pickle=False
            )

            input_image = np.nan_to_num(
                input_image
            )

            restored_image = np.nan_to_num(
                restored_image
            )

            plt.figure(
                figsize=(12, 5)
            )

            plt.subplot(
                1,
                2,
                1
            )

            plt.imshow(
                input_image,
                cmap="gray"
            )

            plt.title(
                "Degraded Input\n"
                + str(input_image.shape)
            )

            plt.axis("off")

            plt.subplot(
                1,
                2,
                2
            )

            plt.imshow(
                restored_image,
                cmap="gray",
                vmin=0,
                vmax=1
            )

            plt.title(
                "Restored Output\n"
                + str(restored_image.shape)
            )

            plt.axis("off")

            plt.suptitle(
                "VisionForge | " + filename
            )

            plt.tight_layout()

            plt.show()

        except Exception as e:

            print()
            print(
                f"Could not display {filename}: {e}"
            )

    print()
    print(
        "Visual preview complete."
    )


def main():

    # ========================================================
    # ARGUMENT CHECK
    # ========================================================

    if len(sys.argv) != 3:

        print(
            "Usage:"
        )

        print(
            "python run.py <input-dir> <output-dir>"
        )

        sys.exit(1)

    input_dir = os.path.abspath(
        sys.argv[1]
    )

    output_dir = os.path.abspath(
        sys.argv[2]
    )

    # ========================================================
    # INPUT DIRECTORY
    # ========================================================

    if not os.path.isdir(
        input_dir
    ):

        raise FileNotFoundError(
            "Input directory not found:\n"
            + input_dir
        )

    # ========================================================
    # CREATE OUTPUT DIRECTORY
    # ========================================================

    os.makedirs(
        output_dir,
        exist_ok=True
    )

    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 70)
    print(
        "VisionForge"
    )
    print(
        "AI-Based Restoration of Degraded Images"
    )
    print("=" * 70)

    print()
    print(
        "Device:",
        device
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print()
    print(
        "Loading model..."
    )

    model = load_model(
        device
    )

    print(
        "Model loaded successfully."
    )

    # ========================================================
    # FIND ALL NPY FILES
    # ========================================================

    input_files = sorted(
        glob.glob(
            os.path.join(
                input_dir,
                "*.npy"
            )
        )
    )

    if len(input_files) == 0:

        raise FileNotFoundError(
            "No .npy files found in:\n"
            + input_dir
        )

    print()
    print(
        "Input directory:",
        input_dir
    )

    print(
        "Output directory:",
        output_dir
    )

    print(
        "Input .npy files:",
        len(input_files)
    )

    print()
    print(
        "Starting restoration..."
    )

    # ========================================================
    # PROCESS EVERY FILE
    # ========================================================

    successful = 0

    for index, input_path in enumerate(
        input_files,
        start=1
    ):

        filename = os.path.basename(
            input_path
        )

        output_path = os.path.join(
            output_dir,
            filename
        )

        print(
            f"[{index}/{len(input_files)}] "
            f"{filename}"
        )

        restore_file(
            model,
            input_path,
            output_path,
            device
        )

        successful += 1

    # ========================================================
    # VISUAL PREVIEW
    # ========================================================

    show_visual_results(
        input_files,
        output_dir
    )

    # ========================================================
    # FINAL CHECK
    # ========================================================

    output_files = sorted(
        glob.glob(
            os.path.join(
                output_dir,
                "*.npy"
            )
        )
    )

    print()
    print("=" * 70)
    print(
        "INFERENCE COMPLETE"
    )
    print("=" * 70)

    print(
        "Input files processed :",
        successful
    )

    print(
        "Output files created  :",
        len(output_files)
    )

    print(
        "Output directory      :",
        output_dir
    )

    print("=" * 70)


if __name__ == "__main__":

    main()

