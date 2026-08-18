# VisionForge
## AI-Based Restoration of Degraded Images

VisionForge is a deep-learning image restoration system for the KLA
**AI-Based Restoration of Degraded Images** problem.

It converts degraded `128 × 128` grayscale `.npy` images into restored
`256 × 256` grayscale `.npy` images.

---

## Quick Test

### Step 1 — Add your `.npy` files

Put any compatible KLA test `.npy` files inside:

    test_input/

Example:

    test_input/
    ├── 000221.npy
    ├── 000222.npy
    └── 000223.npy

No filename changes are required.

---

### Step 2 — Run the model

From the project folder, run:

    python run.py test_input test_output

The program will automatically:

- Read all `.npy` files from `test_input`
- Restore every image
- Save the results in `test_output`
- Keep the original filenames
- Generate `256 × 256` grayscale outputs
- Display the degraded input and restored output images

---

### Step 3 — Check the results

The restored files will be available in:

    test_output/

Example:

    test_output/
    ├── 000221.npy
    ├── 000222.npy
    └── 000223.npy

A visual comparison of:

    Degraded Input  →  Restored Output

is also displayed automatically on a normal desktop system.

---

## Model

Architecture: Convolutional Encoder-Decoder with Residual Blocks and
2× Super-Resolution.

Parameters:

    5,903,361

Best validation PSNR:

    28.3702 dB

Model weights:

    weights/restoration_model.pth

---

## Input / Output

Input:

    128 × 128
    float32
    grayscale
    .npy

Output:

    256 × 256
    float32
    grayscale
    .npy
    values in [0, 1]

The model can process new compatible `.npy` files without retraining.

---

## Installation

Install the required dependencies:

    pip install -r requirements.txt

---

## Repository

    VisionForge-KLA/
    ├── run.py
    ├── README.md
    ├── requirements.txt
    ├── models/
    │   └── restoration_model.py
    ├── weights/
    │   └── restoration_model.pth
    ├── training/
    │   └── train.py
    ├── evaluation/
    │   └── evaluate.py
    └── outputs/

---

## Team

**VisionForge**

KLA Problem Statement:
**AI-Based Restoration of Degraded Images**

