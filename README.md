
# FinMatch-X: Spatially-Corrected Reference-Guided FinFET SEM Localization

## 1. Overview

FinMatch-X is a reference-guided deep-learning localization pipeline
for identifying the corresponding target region in FinFET SEM search images.

The system takes:

- a reference image
- a 1k x 1k search image

and predicts the target center coordinates:

- center_x
- center_y

A predicted bounding box is also produced.

---

## 2. Dataset

The dataset is divided into:

- Training: 350 original training pairs
- Validation: 150 pairs
- Test: 150 pairs

The training set contains the original images plus three augmentation
families:

1. Gaussian noise
2. Rotation
3. Grid distortion

Validation and test images were not augmented.

Final augmented training records:

- Original: 350 pairs
- Gaussian noise: 350 pairs
- Rotation: 350 pairs
- Grid distortion: 350 pairs
- Total: 1400 pair records/images are represented according to the
  generated metadata structure.

The augmentation metadata is provided in:

`docs/augmentation_metadata.csv`

---

## 3. Augmentation

### Gaussian Noise

Gaussian noise is applied independently to the image data using a
seeded NumPy random generator.

The augmentation implementation uses a noise standard-deviation
range of:

`0.1 to 0.9`

### Rotation

Rotation uses:

- angle range: ±25 degrees
- border mode: BORDER_REFLECT_101
- minimum bbox visibility: 0.2

The failed rotation cases were subsequently repaired using the same
replayed transformation for the image and bounding-box mask.

### Grid Distortion

Grid distortion uses:

- num_steps: 5
- distort_limit: 0.3
- border mode: BORDER_REFLECT_101
- minimum bbox visibility: 0.2

The exact implementation is provided in:

`code/dataset_generator.py`

---

## 4. Deep Learning Model

The spatially-corrected FinMatch-X model uses a ResNet-18 based
feature encoder.

The reference and search images are processed through the shared
feature encoder.

The model performs spatial reference-search feature matching and
predicts:

1. a center heatmap
2. target width
3. target height

The center location is decoded using a 2D soft-argmax operation.

The trained checkpoint is:

`model/finmatch_x_spatial_best.pth`

---

## 5. Image Preprocessing

Input images are:

1. loaded as grayscale images
2. converted to three channels
3. resized to 256 × 256
4. converted to tensors
5. normalized using ImageNet normalization:

Mean:

`[0.485, 0.456, 0.406]`

Standard deviation:

`[0.229, 0.224, 0.225]`

---

## 6. Training / Validation / Test

Training uses the augmented training metadata.

Validation is kept separate and is used for model selection.

The test set is kept untouched until final evaluation.

Training history:

`docs/finmatch_x_spatial_history.csv`

Final test results:

`docs/finmatch_x_spatial_test_results.csv`

---

## 7. Dataset Generation Code

The complete dataset augmentation implementation is:

`code/dataset_generator.py`

It contains the Gaussian-noise, rotation, grid-distortion and
bounding-box handling procedures used to generate the training data.

---

## 8. Center Prediction Code

The inference program is:

`code/predict_center_xy.py`

Example:

```bash
python predict_center_xy.py \
    --reference reference.png \
    --search search.png \
    --model ../model/finmatch_x_spatial_best.pth
