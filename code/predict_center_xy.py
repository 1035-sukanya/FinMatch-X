
# ============================================================
# FinMatch-X Spatial Center Prediction
# ============================================================
#
# Input:
#   --reference : reference image
#   --search    : 1k x 1k search image
#
# Output:
#   predicted center_x
#   predicted center_y
#   predicted bounding box
#
# The implementation matches the trained SpatialFinMatchX
# architecture used in the training notebook.
# ============================================================

import argparse
import os

import cv2
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import transforms
from torchvision.models import resnet18


# ============================================================
# CONFIG
# ============================================================

IMAGE_SIZE = 256

DEFAULT_MODEL = (
    "/content/FinMatch-X_Submission/model/"
    "finmatch_x_spatial_best.pth"
)


# ============================================================
# MODEL
# ============================================================

class SpatialFinMatchX(nn.Module):

    def __init__(self):

        super().__init__()

        # No pretrained download is required during inference.
        # The checkpoint supplies the trained weights.
        backbone = resnet18(
            weights=None
        )

        self.encoder = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4
        )

        self.reduce = nn.Sequential(
            nn.Conv2d(
                512,
                256,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        self.match_conv = nn.Sequential(
            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                128,
                64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )

        self.center_head = nn.Sequential(
            nn.Conv2d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                1,
                kernel_size=1
            )
        )

        self.wh_head = nn.Sequential(
            nn.Conv2d(
                64,
                32,
                kernel_size=3,
                padding=1
            ),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                32,
                2,
                kernel_size=1
            ),
            nn.Sigmoid()
        )

        # Exact projection used during training.
        self.fusion_projection = nn.Sequential(
            nn.Conv2d(
                513,
                128,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                128,
                64,
                kernel_size=1
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )


    def forward(
        self,
        reference,
        search
    ):

        # ----------------------------------------------------
        # Reference features
        # ----------------------------------------------------

        ref = self.encoder(reference)
        ref = self.reduce(ref)

        # ----------------------------------------------------
        # Search features
        # ----------------------------------------------------

        search_feat = self.encoder(search)
        search_feat = self.reduce(search_feat)

        # ----------------------------------------------------
        # L2 normalization
        # ----------------------------------------------------

        ref_norm = F.normalize(
            ref,
            dim=1
        )

        search_norm = F.normalize(
            search_feat,
            dim=1
        )

        # ----------------------------------------------------
        # Reference global descriptor
        # ----------------------------------------------------

        ref_descriptor = F.adaptive_avg_pool2d(
            ref_norm,
            1
        )

        # ----------------------------------------------------
        # Spatial similarity
        # ----------------------------------------------------

        similarity = (
            search_norm *
            ref_descriptor
        ).sum(
            dim=1,
            keepdim=True
        )

        # ----------------------------------------------------
        # Reference-conditioned search
        # ----------------------------------------------------

        ref_broadcast = ref_descriptor.expand(
            -1,
            -1,
            search_norm.shape[2],
            search_norm.shape[3]
        )

        fused = torch.cat(
            [
                search_norm,
                ref_broadcast,
                similarity
            ],
            dim=1
        )

        # 256 + 256 + 1 = 513 channels
        fused = self.fusion_projection(
            fused
        )

        features = self.match_conv(
            fused
        )

        # ----------------------------------------------------
        # Center heatmap
        # ----------------------------------------------------

        center_logits = self.center_head(
            features
        )

        # ----------------------------------------------------
        # Width / height
        # ----------------------------------------------------

        wh = self.wh_head(
            features
        )

        return center_logits, wh


# ============================================================
# IMAGE PREPROCESSING
# ============================================================

transform = transforms.Compose([
    transforms.ToPILImage(),

    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[
            0.485,
            0.456,
            0.406
        ],
        std=[
            0.229,
            0.224,
            0.225
        ]
    )
])


def load_image(path):

    image = cv2.imread(
        path,
        cv2.IMREAD_GRAYSCALE
    )

    if image is None:
        raise FileNotFoundError(
            f"Could not read image: {path}"
        )

    # Grayscale -> RGB
    image = np.stack(
        [
            image,
            image,
            image
        ],
        axis=-1
    )

    tensor = transform(
        image
    )

    return tensor.unsqueeze(0)


# ============================================================
# SOFT ARGMAX
# ============================================================

def soft_argmax_2d(logits):

    batch_size, _, height, width = (
        logits.shape
    )

    probability = torch.sigmoid(
        logits
    )

    probability = probability.view(
        batch_size,
        -1
    )

    probability = (
        probability /
        (
            probability.sum(
                dim=1,
                keepdim=True
            ) + 1e-8
        )
    )

    ys = torch.linspace(
        0,
        1,
        height,
        device=logits.device
    )

    xs = torch.linspace(
        0,
        1,
        width,
        device=logits.device
    )

    yy, xx = torch.meshgrid(
        ys,
        xs,
        indexing="ij"
    )

    xx = xx.reshape(
        1,
        -1
    )

    yy = yy.reshape(
        1,
        -1
    )

    cx = (
        probability * xx
    ).sum(
        dim=1
    )

    cy = (
        probability * yy
    ).sum(
        dim=1
    )

    return torch.stack(
        [
            cx,
            cy
        ],
        dim=1
    )


# ============================================================
# PREDICTION
# ============================================================

def predict(
    model,
    reference,
    search
):

    center_logits, wh = model(
        reference,
        search
    )

    center = soft_argmax_2d(
        center_logits
    )

    # Same width/height decoding used in training.
    wh_global = F.adaptive_avg_pool2d(
        wh,
        1
    ).flatten(1)

    bw = wh_global[:, 0:1]
    bh = wh_global[:, 1:2]

    cx = center[:, 0:1]
    cy = center[:, 1:2]

    x1 = (
        cx - bw / 2
    ).clamp(0, 1)

    y1 = (
        cy - bh / 2
    ).clamp(0, 1)

    x2 = (
        cx + bw / 2
    ).clamp(0, 1)

    y2 = (
        cy + bh / 2
    ).clamp(0, 1)

    bbox = torch.cat(
        [
            x1,
            y1,
            x2,
            y2
        ],
        dim=1
    )

    return (
        center,
        bbox
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "FinMatch-X spatial center "
            "prediction for a reference/search pair."
        )
    )

    parser.add_argument(
        "--reference",
        required=True,
        help="Reference image path"
    )

    parser.add_argument(
        "--search",
        required=True,
        help="Search image path"
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Trained model checkpoint"
    )

    args = parser.parse_args()

    if not os.path.exists(args.reference):
        raise FileNotFoundError(
            args.reference
        )

    if not os.path.exists(args.search):
        raise FileNotFoundError(
            args.search
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = SpatialFinMatchX()

    model = model.to(
        device
    )

    # --------------------------------------------------------
    # Load checkpoint
    # --------------------------------------------------------

    checkpoint = torch.load(
        args.model,
        map_location=device
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint[
            "model_state_dict"
        ]
    else:
        state_dict = checkpoint

    model.load_state_dict(
        state_dict
    )

    model.eval()

    # --------------------------------------------------------
    # Load images
    # --------------------------------------------------------

    reference = load_image(
        args.reference
    ).to(device)

    search = load_image(
        args.search
    ).to(device)

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    with torch.no_grad():

        center, bbox = predict(
            model,
            reference,
            search
        )

    center = (
        center[0]
        .cpu()
        .numpy()
    )

    bbox = (
        bbox[0]
        .cpu()
        .numpy()
    )

    # --------------------------------------------------------
    # Convert normalized coordinates
    # to original search-image pixels
    # --------------------------------------------------------

    search_img = cv2.imread(
        args.search,
        cv2.IMREAD_GRAYSCALE
    )

    height, width = (
        search_img.shape[:2]
    )

    center_x = (
        float(center[0])
        * width
    )

    center_y = (
        float(center[1])
        * height
    )

    x1 = (
        float(bbox[0])
        * width
    )

    y1 = (
        float(bbox[1])
        * height
    )

    x2 = (
        float(bbox[2])
        * width
    )

    y2 = (
        float(bbox[3])
        * height
    )

    # --------------------------------------------------------
    # Final result
    # --------------------------------------------------------

    print("\n============================================")
    print("FINMATCH-X CENTER PREDICTION")
    print("============================================")

    print(
        f"center_x: {center_x:.3f}"
    )

    print(
        f"center_y: {center_y:.3f}"
    )

    print(
        f"bbox_x1: {x1:.3f}"
    )

    print(
        f"bbox_y1: {y1:.3f}"
    )

    print(
        f"bbox_x2: {x2:.3f}"
    )

    print(
        f"bbox_y2: {y2:.3f}"
    )

    print(
        f"search_width: {width}"
    )

    print(
        f"search_height: {height}"
    )


if __name__ == "__main__":
    main()
