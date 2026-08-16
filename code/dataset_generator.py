# ============================================================
# FinMatch-X Dataset Generation and Training Augmentation
# ============================================================
#
# This file contains the augmentation procedures used for the
# FinMatch-X training dataset.
#
# Augmentations:
#   1. Gaussian noise
#   2. Rotation
#   3. Grid distortion
#
# Validation and test datasets are not augmented.
#
# The original notebook implementation is preserved here.
# ============================================================

# ============================================================
# MAIN TRAIN AUGMENTATION
# ============================================================

# ============================================================
# FinMatch-X TRAIN AUGMENTATION
# 350 train pairs -> 3 augmented versions
#
# Gaussian Noise
# Rotation
# Grid Distortion
#
# Validation/Test untouched
# ============================================================

!pip install -q albumentations opencv-python-headless pandas

import os
import cv2
import numpy as np
import pandas as pd
import albumentations as A

# ------------------------------------------------------------
# 1. PATHS
# ------------------------------------------------------------

ROOT = "/content/dataset_split"

TRAIN_ORIGINAL = os.path.join(ROOT, "train", "original")

NOISE_DIR = os.path.join(ROOT, "train", "gaussian_noise")
ROT_DIR   = os.path.join(ROOT, "train", "rotation")
GRID_DIR  = os.path.join(ROOT, "train", "grid_distortion")

os.makedirs(NOISE_DIR, exist_ok=True)
os.makedirs(ROT_DIR, exist_ok=True)
os.makedirs(GRID_DIR, exist_ok=True)

META_FILE = os.path.join(ROOT, "train_metadata.csv")

df = pd.read_csv(META_FILE)

print("Training pairs:", len(df))


# ------------------------------------------------------------
# 2. CHECK REQUIRED COLUMNS
# ------------------------------------------------------------

required_columns = [
    "pair_id",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

print("Metadata columns OK")


# ------------------------------------------------------------
# 3. IMAGE FUNCTIONS
# ------------------------------------------------------------

def read_image(path):

    img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(
            f"Image not found:\n{path}"
        )

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_image(path, img):

    img_bgr = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2BGR
    )

    cv2.imwrite(path, img_bgr)


# ------------------------------------------------------------
# 4. GAUSSIAN NOISE
# ------------------------------------------------------------

rng = np.random.default_rng(42)


def gaussian_noise(image, sigma):

    image_float = image.astype(np.float32) / 255.0

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image_float.shape
    ).astype(np.float32)

    noisy = image_float + noise

    noisy = np.clip(
        noisy,
        0.0,
        1.0
    )

    return (
        noisy * 255.0
    ).astype(np.uint8)


# ------------------------------------------------------------
# 5. BBOX HELPER
# ------------------------------------------------------------

def clip_bbox(bbox, width, height):

    x1, y1, x2, y2 = [
        float(v) for v in bbox
    ]

    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))

    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))

    # Safety
    if x2 < x1:
        x1, x2 = x2, x1

    if y2 < y1:
        y1, y2 = y2, y1

    return [
        x1,
        y1,
        x2,
        y2
    ]


# ------------------------------------------------------------
# 6. METADATA UPDATE
# ------------------------------------------------------------

def make_metadata_row(
    original_row,
    augmentation,
    parameter,
    reference_path,
    search_path,
    bbox
):

    row = original_row.copy()

    x1, y1, x2, y2 = bbox

    row["bbox_x1"] = x1
    row["bbox_y1"] = y1
    row["bbox_x2"] = x2
    row["bbox_y2"] = y2

    row["center_x"] = (x1 + x2) / 2.0
    row["center_y"] = (y1 + y2) / 2.0

    # Augmented target center
    row["validation_match_x"] = row["center_x"]
    row["validation_match_y"] = row["center_y"]

    row["augmentation"] = augmentation
    row["augmentation_parameter"] = parameter

    row["reference_file"] = reference_path
    row["search_file"] = search_path

    return row


# ------------------------------------------------------------
# 7. OUTPUT METADATA
# ------------------------------------------------------------

augmented_rows = []

failed_rows = []


# ------------------------------------------------------------
# 8. PROCESS ALL 350 TRAIN PAIRS
# ------------------------------------------------------------

for index, row in df.iterrows():

    try:

        pair_id = int(row["pair_id"])

        print(
            f"\rProcessing {index + 1}/{len(df)} "
            f"(pair_id={pair_id})",
            end=""
        )

        # ----------------------------------------------------
        # IMPORTANT:
        # Read from split train/original using pair_id
        # ----------------------------------------------------

        reference_path = os.path.join(
            TRAIN_ORIGINAL,
            f"reference_{pair_id:04d}.png"
        )

        search_path = os.path.join(
            TRAIN_ORIGINAL,
            f"search_{pair_id:04d}.png"
        )

        reference = read_image(
            reference_path
        )

        search = read_image(
            search_path
        )

        # Ground truth bbox
        bbox = [
            float(row["bbox_x1"]),
            float(row["bbox_y1"]),
            float(row["bbox_x2"]),
            float(row["bbox_y2"])
        ]


        # ====================================================
        # A. GAUSSIAN NOISE
        # ====================================================

        sigma = float(
            rng.uniform(
                0.1,
                0.9
            )
        )

        reference_noise = gaussian_noise(
            reference,
            sigma
        )

        search_noise = gaussian_noise(
            search,
            sigma
        )

        ref_out = os.path.join(
            NOISE_DIR,
            f"reference_{pair_id:04d}_noise.png"
        )

        search_out = os.path.join(
            NOISE_DIR,
            f"search_{pair_id:04d}_noise.png"
        )

        save_image(
            ref_out,
            reference_noise
        )

        save_image(
            search_out,
            search_noise
        )

        new_row = make_metadata_row(
            row,
            "gaussian_noise",
            f"sigma={sigma:.6f}",
            ref_out,
            search_out,
            bbox
        )

        augmented_rows.append(
            new_row
        )


        # ====================================================
        # B. ROTATION
        # ====================================================

        angle = float(
            rng.uniform(
                -25.0,
                25.0
            )
        )

        rotation = A.ReplayCompose(
            [
                A.Rotate(
                    limit=(angle, angle),
                    border_mode=cv2.BORDER_REFLECT_101,
                    fill=0,
                    p=1.0
                )
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["labels"],
                min_visibility=0.0
            )
        )

        # Transform reference
        ref_rot_result = rotation(
            image=reference,
            bboxes=[],
            labels=[]
        )

        # Replay EXACT SAME transformation on search + bbox
        search_rot_result = A.ReplayCompose.replay(
            ref_rot_result["replay"],
            image=search,
            bboxes=[bbox],
            labels=["target"]
        )

        if len(search_rot_result["bboxes"]) != 1:

            raise RuntimeError(
                f"Rotation bbox lost for pair {pair_id}"
            )

        rotated_bbox = search_rot_result[
            "bboxes"
        ][0]

        rotated_bbox = clip_bbox(
            rotated_bbox,
            search_rot_result["image"].shape[1],
            search_rot_result["image"].shape[0]
        )

        ref_out = os.path.join(
            ROT_DIR,
            f"reference_{pair_id:04d}_rotation.png"
        )

        search_out = os.path.join(
            ROT_DIR,
            f"search_{pair_id:04d}_rotation.png"
        )

        save_image(
            ref_out,
            ref_rot_result["image"]
        )

        save_image(
            search_out,
            search_rot_result["image"]
        )

        new_row = make_metadata_row(
            row,
            "rotation",
            f"angle_deg={angle:.6f}",
            ref_out,
            search_out,
            rotated_bbox
        )

        augmented_rows.append(
            new_row
        )


        # ====================================================
        # C. GRID DISTORTION
        # ====================================================

        grid = A.ReplayCompose(
            [
                A.GridDistortion(
                    num_steps=5,
                    distort_limit=0.3,
                    border_mode=cv2.BORDER_REFLECT_101,
                    fill=0,
                    p=1.0
                )
            ],
            bbox_params=A.BboxParams(
                format="pascal_voc",
                label_fields=["labels"],
                min_visibility=0.0
            )
        )

        # Reference
        ref_grid_result = grid(
            image=reference,
            bboxes=[],
            labels=[]
        )

        # Same distortion on search + bbox
        search_grid_result = A.ReplayCompose.replay(
            ref_grid_result["replay"],
            image=search,
            bboxes=[bbox],
            labels=["target"]
        )

        if len(search_grid_result["bboxes"]) != 1:

            raise RuntimeError(
                f"Grid bbox lost for pair {pair_id}"
            )

        grid_bbox = search_grid_result[
            "bboxes"
        ][0]

        grid_bbox = clip_bbox(
            grid_bbox,
            search_grid_result["image"].shape[1],
            search_grid_result["image"].shape[0]
        )

        ref_out = os.path.join(
            GRID_DIR,
            f"reference_{pair_id:04d}_grid.png"
        )

        search_out = os.path.join(
            GRID_DIR,
            f"search_{pair_id:04d}_grid.png"
        )

        save_image(
            ref_out,
            ref_grid_result["image"]
        )

        save_image(
            search_out,
            search_grid_result["image"]
        )

        new_row = make_metadata_row(
            row,
            "grid_distortion",
            "num_steps=5;distort_limit=0.3",
            ref_out,
            search_out,
            grid_bbox
        )

        augmented_rows.append(
            new_row
        )


    except Exception as e:

        failed_rows.append({
            "index": index,
            "pair_id": row["pair_id"],
            "error": str(e)
        })


print("\n\nAugmentation processing finished.")


# ------------------------------------------------------------
# 9. SAVE AUGMENTED METADATA
# ------------------------------------------------------------

aug_df = pd.DataFrame(
    augmented_rows
)

aug_metadata_path = os.path.join(
    ROOT,
    "augmentation_metadata.csv"
)

aug_df.to_csv(
    aug_metadata_path,
    index=False
)


# Save failures separately
failed_df = pd.DataFrame(
    failed_rows
)

failed_path = os.path.join(
    ROOT,
    "augmentation_failures.csv"
)

failed_df.to_csv(
    failed_path,
    index=False
)


# ------------------------------------------------------------
# 10. PRINT RESULTS
# ------------------------------------------------------------

print("\n====================================")
print("FINMATCH-X AUGMENTATION COMPLETE")
print("====================================")

print(
    "Original training pairs :",
    len(df)
)

print(
    "Augmented pair records  :",
    len(aug_df)
)

print(
    "Failed records          :",
    len(failed_df)
)

if len(aug_df) > 0:

    print("\nAugmentation counts:")

    print(
        aug_df["augmentation"]
        .value_counts()
    )

print(
    "\nMetadata saved to:",
    aug_metadata_path
)

print(
    "Failures saved to:",
    failed_path
)


# ------------------------------------------------------------
# 11. CHECK IMAGE COUNTS
# ------------------------------------------------------------

print("\nImage counts:")

for name, folder in [
    ("original", TRAIN_ORIGINAL),
    ("gaussian_noise", NOISE_DIR),
    ("rotation", ROT_DIR),
    ("grid_distortion", GRID_DIR)
]:

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".png")
    ]

    print(
        f"{name:20s}: {len(images)} images"
    )

print("\nValidation/Test were NOT modified.")



# ============================================================
# ROTATION / GRID REPAIR
# ============================================================

# ============================================================
# REPAIR 15 FAILED AUGMENTATION PAIRS
#
# Does NOT regenerate existing successful augmentations.
# Repairs:
#   15 rotation
#   15 grid distortion
#
# Validation/Test untouched.
# ============================================================

import os
import cv2
import numpy as np
import pandas as pd
import albumentations as A

ROOT = "/content/dataset_split"

TRAIN_ORIGINAL = os.path.join(
    ROOT, "train", "original"
)

ROT_DIR = os.path.join(
    ROOT, "train", "rotation"
)

GRID_DIR = os.path.join(
    ROOT, "train", "grid_distortion"
)

META_PATH = os.path.join(
    ROOT, "train_metadata.csv"
)

AUG_META_PATH = os.path.join(
    ROOT, "augmentation_metadata.csv"
)

FAIL_PATH = os.path.join(
    ROOT, "augmentation_failures.csv"
)

# ------------------------------------------------------------
# LOAD
# ------------------------------------------------------------

df = pd.read_csv(META_PATH)
aug_df = pd.read_csv(AUG_META_PATH)
fail_df = pd.read_csv(FAIL_PATH)

rotation_failed_ids = (
    fail_df.loc[
        fail_df["error"].str.contains(
            "Rotation bbox lost",
            na=False
        ),
        "pair_id"
    ]
    .astype(int)
    .tolist()
)

print("Failed rotation pair IDs:")
print(rotation_failed_ids)

print(
    "\nNumber of failed pairs:",
    len(rotation_failed_ids)
)


# ------------------------------------------------------------
# HELPERS
# ------------------------------------------------------------

def read_rgb(path):

    img = cv2.imread(
        path,
        cv2.IMREAD_COLOR
    )

    if img is None:
        raise FileNotFoundError(path)

    return cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )


def save_rgb(path, img):

    cv2.imwrite(
        path,
        cv2.cvtColor(
            img,
            cv2.COLOR_RGB2BGR
        )
    )


def clip_bbox(bbox, width, height):

    x1, y1, x2, y2 = map(
        float,
        bbox
    )

    x1 = max(
        0.0,
        min(x1, width - 1)
    )

    y1 = max(
        0.0,
        min(y1, height - 1)
    )

    x2 = max(
        0.0,
        min(x2, width - 1)
    )

    y2 = max(
        0.0,
        min(y2, height - 1)
    )

    if x2 < x1:
        x1, x2 = x2, x1

    if y2 < y1:
        y1, y2 = y2, y1

    return [
        x1,
        y1,
        x2,
        y2
    ]


def transformed_bbox_from_mask(
    original_shape,
    bbox,
    transform_result
):

    """
    Transform bbox mask using the EXACT same
    augmentation replay, then calculate bbox
    from the transformed mask.
    """

    h, w = original_shape[:2]

    x1, y1, x2, y2 = map(
        int,
        map(round, bbox)
    )

    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))

    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))

    mask = np.zeros(
        (h, w),
        dtype=np.uint8
    )

    cv2.rectangle(
        mask,
        (x1, y1),
        (x2, y2),
        255,
        thickness=-1
    )

    # Replay same transform on bbox mask
    transformed = A.ReplayCompose.replay(
        transform_result["replay"],
        image=mask
    )["image"]

    ys, xs = np.where(
        transformed > 127
    )

    if len(xs) == 0:
        # If the transformed mask is empty, return a degenerate bbox
        return [0.0, 0.0, 0.0, 0.0]

    new_bbox = [
        float(xs.min()),
        float(ys.min()),
        float(xs.max()),
        float(ys.max())
    ]

    return clip_bbox(
        new_bbox,
        transformed.shape[1],
        transformed.shape[0]
    )


def update_metadata(
    original_row,
    augmentation,
    parameter,
    ref_path,
    search_path,
    bbox
):

    row = original_row.copy()

    x1, y1, x2, y2 = bbox

    row["bbox_x1"] = x1
    row["bbox_y1"] = y1
    row["bbox_x2"] = x2
    row["bbox_y2"] = y2

    row["center_x"] = (
        x1 + x2
    ) / 2.0

    row["center_y"] = (
        y1 + y2
    ) / 2.0

    row["validation_match_x"] = (
        row["center_x"]
    )

    row["validation_match_y"] = (
        row["center_y"]
    )

    row["augmentation"] = augmentation

    row["augmentation_parameter"] = parameter

    row["reference_file"] = ref_path

    row["search_file"] = search_path

    return row


# ------------------------------------------------------------
# REPAIR
# ------------------------------------------------------------

new_rows = []

rng = np.random.default_rng(42)

for pid in rotation_failed_ids:

    print(
        f"\nRepairing pair_id={pid}"
    )

    original_row = df[
        df["pair_id"] == pid
    ].iloc[0]

    reference_path = os.path.join(
        TRAIN_ORIGINAL,
        f"reference_{pid:04d}.png"
    )

    search_path = os.path.join(
        TRAIN_ORIGINAL,
        f"search_{pid:04d}.png"
    )

    reference = read_rgb(
        reference_path
    )

    search = read_rgb(
        search_path
    )

    bbox = [
        float(original_row["bbox_x1"]),
        float(original_row["bbox_y1"]),
        float(original_row["bbox_x2"]),
        float(original_row["bbox_y2"])
    ]


    # ========================================================
    # ROTATION
    # ========================================================

    angle = float(
        rng.uniform(
            -25.0,
            25.0
        )
    )

    rotation = A.ReplayCompose(
        [
            A.Rotate(
                limit=(angle, angle),
                border_mode=cv2.BORDER_REFLECT_101,
                fill=0,
                p=1.0
            )
        ]
    )

    # Transform reference
    ref_result = rotation(
        image=reference
    )

    # Replay EXACT SAME transform on search
    search_result = A.ReplayCompose.replay(
        ref_result["replay"],
        image=search
    )

    # Transform bbox mask using same replay
    new_bbox = transformed_bbox_from_mask(
        search.shape,
        bbox,
        ref_result
    )

    ref_out = os.path.join(
        ROT_DIR,
        f"reference_{pid:04d}_rotation.png"
    )

    search_out = os.path.join(
        ROT_DIR,
        f"search_{pid:04d}_rotation.png"
    )

    save_rgb(
        ref_out,
        ref_result["image"]
    )

    save_rgb(
        search_out,
        search_result["image"]
    )

    new_rows.append(
        update_metadata(
            original_row,
            "rotation",
            f"angle_deg={angle:.6f}",
            ref_out,
            search_out,
            new_bbox
        )
    )


    # ========================================================
    # GRID DISTORTION
    # ========================================================

    grid = A.ReplayCompose(
        [
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                border_mode=cv2.BORDER_REFLECT_101,
                fill=0,
                p=1.0
            )
        ]
    )

    # Reference
    ref_grid = grid(
        image=reference
    )

    # Same transformation on search
    search_grid = A.ReplayCompose.replay(
        ref_grid["replay"],
        image=search
    )

    # Same transformation on bbox mask
    grid_bbox = transformed_bbox_from_mask(
        search.shape,
        bbox,
        ref_grid
    )

    ref_grid_out = os.path.join(
        GRID_DIR,
        f"reference_{pid:04d}_grid.png"
    )

    search_grid_out = os.path.join(
        GRID_DIR,
        f"search_{pid:04d}_grid.png"
    )

    save_rgb(
        ref_grid_out,
        ref_grid["image"]
    )

    save_rgb(
        search_grid_out,
        search_grid["image"]
    )

    new_rows.append(
        update_metadata(
            original_row,
            "grid_distortion",
            "num_steps=5;distort_limit=0.3",
            ref_grid_out,
            search_grid_out,
            grid_bbox
        )
    )


# ------------------------------------------------------------
# MERGE REPAIRED METADATA
# ------------------------------------------------------------

repair_df = pd.DataFrame(
    [r.to_dict() for r in new_rows]
)

# Remove any old records for these augmentation/pair
# combinations, then add repaired records.
if len(repair_df) > 0:

    for aug_name in [
        "rotation",
        "grid_distortion"
    ]:

        ids = rotation_failed_ids

        mask = ~(
            aug_df["pair_id"].isin(ids)
            &
            aug_df["augmentation"].eq(
                aug_name
            )
        )

        aug_df = aug_df[mask]

    aug_df = pd.concat(
        [
            aug_df,
            repair_df
        ],
        ignore_index=True
    )

    aug_df.to_csv(
        AUG_META_PATH,
        index=False
    )


# ------------------------------------------------------------
# VERIFY
# ------------------------------------------------------------

print("\n================================")
print("REPAIR COMPLETE")
print("================================")

print(
    aug_df["augmentation"]
    .value_counts()
)

print(
    "\nTotal augmented pairs:",
    len(aug_df)
)

print(
    "\nRotation:",
    (aug_df["augmentation"] == "rotation").sum()
)

print(
    "Grid distortion:",
    (aug_df["augmentation"] == "grid_distortion").sum()
)

print(
    "\nMetadata updated:",
    AUG_META_PATH
)
