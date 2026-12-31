"""Downloads, the fixed validation / test split, and the ResNet-18 features.

Every image has one number that never changes. For EuroSAT it is the place in the
sorted file list. For the other datasets, the official training images come first and
the official test images follow.
"""

import hashlib
import io
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch.nn import functional as F

from src.splits import DATASETS, PlainStop

EUROSAT_URL = ("https://huggingface.co/datasets/torchgeo/eurosat/resolve/"
               "c877bcd43f099cd0196738f714544e355477f3fd/EuroSAT.zip")
EUROSAT_SHA256 = "8ebea626349354c5328b142b96d0430e647051f26efc2dc974c843f25ecf70bd"

FEATURE_SIZE = 512
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
QUICK_TEST_IMAGES = 64


class ImageData:
    """One dataset: its images, its fixed split and, after prepare(), its model inputs."""

    def __init__(self, name, images, labels, class_names, n_official_test):
        self.name = name
        self.images = images            # whole numbers 0-255; colour channels come last
        self.labels = np.asarray(labels, dtype=np.int64)
        self.class_names = list(class_names)
        self.n_classes = DATASETS[name]["classes"]
        self.validation_ids, self.test_ids, self.candidates = fixed_split(
            name, self.labels, n_official_test)
        # Filled in by prepare():
        self.row_of_image = None        # image number -> row in the arrays below
        self.features = None            # one row of 512 numbers per needed image
        self.image_rows = None          # the images themselves, only for the small CNN
        self.label_rows = None

    def rows(self, image_ids):
        """Translate image numbers into rows of the prepared arrays."""
        rows = self.row_of_image[image_ids]
        if (rows < 0).any():
            raise RuntimeError("An image was needed that was not prepared in the data cell.")
        return rows


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def try_three_times(action, what):
    """Downloads sometimes fail for a moment, so try again before giving up."""
    for attempt in (1, 2, 3):
        try:
            return action()
        except Exception as error:
            problem = f"{type(error).__name__}: {error}"
            print(f"Attempt {attempt} to download {what} failed ({problem})")
            if attempt < 3:
                time.sleep(10 * attempt)
    raise PlainStop(f"{what} could not be downloaded. The website may be busy. Wait a few "
                    "minutes, then choose Runtime > Run all again.\nLast problem: " + problem)


def download_eurosat(folder):
    """Download EuroSAT.zip once and check that it is exactly the expected file."""
    path = Path(folder) / "EuroSAT.zip"
    if path.exists() and file_sha256(path) == EUROSAT_SHA256:
        return path

    def action():
        partial = path.with_suffix(".partial")
        request = urllib.request.Request(EUROSAT_URL, headers={"User-Agent": "python-download"})
        with urllib.request.urlopen(request, timeout=60) as source, open(partial, "wb") as target:
            shutil.copyfileobj(source, target)
        if file_sha256(partial) != EUROSAT_SHA256:
            raise RuntimeError("the file arrived incomplete or changed")
        os.replace(partial, path)
        return path

    return try_three_times(action, "EuroSAT")


def read_eurosat(folder):
    """Read all images straight from the zip, in sorted order."""
    from PIL import Image

    with zipfile.ZipFile(download_eurosat(folder)) as archive:
        # Group the images by the folder that contains their class folder.
        groups = {}
        for name in archive.namelist():
            parts = PurePosixPath(name).parts
            is_image = name.lower().endswith((".jpg", ".jpeg")) and not parts[-1].startswith(".")
            if is_image and len(parts) >= 2 and parts[0] != "__MACOSX":
                groups.setdefault(parts[:-2], {}).setdefault(parts[-2], []).append(name)
        groups = [group for group in groups.values() if len(group) == 10]
        if len(groups) != 1:
            raise PlainStop("EuroSAT.zip does not contain the ten class folders as expected. "
                            "Please tell the coding agent.")

        class_names = sorted(groups[0])
        images, labels = [], []
        for label, class_name in enumerate(class_names):
            for name in sorted(groups[0][class_name]):
                with Image.open(io.BytesIO(archive.read(name))) as picture:
                    images.append(np.asarray(picture.convert("RGB")))
                labels.append(label)
    return ImageData("EuroSAT", np.stack(images), labels, class_names, n_official_test=0)


def read_torchvision_dataset(name, folder):
    """CIFAR-10, CIFAR-100 or EMNIST, with the official test images placed last."""
    from torchvision import datasets

    def action():
        if name == "EMNIST Balanced":
            return [datasets.EMNIST(folder, split="balanced", train=is_train, download=True)
                    for is_train in (True, False)]
        kind = {"CIFAR-10": datasets.CIFAR10, "CIFAR-100": datasets.CIFAR100}[name]
        return [kind(folder, train=is_train, download=True) for is_train in (True, False)]

    train, test = try_three_times(action, name)
    images = np.concatenate([np.asarray(part.data) for part in (train, test)])
    labels = np.concatenate([np.asarray(part.targets) for part in (train, test)])
    if name == "EMNIST Balanced":
        images = images.transpose(0, 2, 1)     # EMNIST images come out transposed
    return ImageData(name, images, labels, train.classes, n_official_test=len(test.targets))


def load_dataset(name, folder):
    """Download a dataset if needed and read its images."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    if name == "EuroSAT":
        return read_eurosat(folder)
    return read_torchvision_dataset(name, folder)


# ---------------------------------------------------------------------------
# The fixed split
# ---------------------------------------------------------------------------

def fixed_split(name, labels, n_official_test):
    """Set validation and test images apart. This split is the same for every seed."""
    info = DATASETS[name]
    n_validation, n_test = info["validation_per_class"], info["test_per_class"] or 0
    n_not_test = len(labels) - n_official_test
    validation, test, candidates = [], [], []
    for class_number in range(info["classes"]):
        ids = np.flatnonzero(labels[:n_not_test] == class_number)
        ids = np.random.default_rng([20, class_number]).permutation(ids)
        validation.append(ids[:n_validation])
        test.append(ids[n_validation:n_validation + n_test])
        candidates.append(ids[n_validation + n_test:])
    test.append(np.arange(n_not_test, len(labels)))
    return np.concatenate(validation), np.concatenate(test), candidates


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def to_pictures(images):
    """Turn stored images into the shape PyTorch expects: image, channel, height, width."""
    pictures = torch.from_numpy(np.ascontiguousarray(images))
    if pictures.dim() == 3:                    # one grey channel: repeat it three times
        return pictures.unsqueeze(1).repeat(1, 3, 1, 1)
    return pictures.permute(0, 3, 1, 2)


def half_size(pictures):
    """Make images half as wide and high by averaging blocks of 2 x 2 pixels.

    The small CNN of E11 then needs about four times less work per image.
    """
    parts = [F.avg_pool2d(part.float(), 2).round().to(torch.uint8)
             for part in pictures.split(2000)]
    return torch.cat(parts)


def load_resnet(device):
    """The frozen ResNet-18, without its final layer."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = try_three_times(lambda: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1), "ResNet-18")
    model.fc = torch.nn.Identity()
    return model.eval().to(device)


@torch.no_grad()
def compute_features(images, device, batch_size=512):
    """Pass images once through ResNet-18 and keep 512 numbers per image."""
    resnet = load_resnet(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    parts = []
    for start in range(0, len(images), batch_size):
        batch = to_pictures(images[start:start + batch_size]).to(device).float() / 255
        batch = F.interpolate(batch, size=(96, 96), mode="bilinear", antialias=True,
                              align_corners=False)
        parts.append(resnet((batch - mean) / std).float().cpu())
    return torch.cat(parts)


def cached_features(data, needed, folder, device):
    """Load the features from this session's disk, or compute and store them."""
    key = hashlib.sha1(needed.tobytes()).hexdigest()[:12]
    path = Path(folder) / f"features_{data.name.replace(' ', '_')}_{key}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    features = compute_features(data.images[needed], device)
    # Write to a second file first, so that an interruption cannot leave a damaged file.
    partial = path.with_suffix(".partial")
    torch.save(features, partial)
    os.replace(partial, path)
    return features


def quick_test_features(data, needed, device):
    """Real features for 64 images and random numbers for all others."""
    generator = torch.Generator().manual_seed(0)
    features = torch.randn(len(needed), FEATURE_SIZE, generator=generator)
    features[:QUICK_TEST_IMAGES] = compute_features(data.images[needed[:QUICK_TEST_IMAGES]], device)
    return features


def prepare(data, training_ids, folder, device, quick, needs_features, needs_images):
    """Put the inputs and labels of all needed images on the GPU."""
    needed = np.unique(np.concatenate([data.validation_ids, data.test_ids, training_ids]))
    data.row_of_image = np.full(len(data.labels), -1, dtype=np.int64)
    data.row_of_image[needed] = np.arange(len(needed))
    data.label_rows = torch.from_numpy(data.labels[needed]).to(device)
    if needs_features or quick:
        features = (quick_test_features(data, needed, device) if quick
                    else cached_features(data, needed, folder, device))
        if features.shape != (len(needed), FEATURE_SIZE) or not torch.isfinite(features).all():
            raise PlainStop(f"The features of {data.name} are not usable. Choose Runtime > "
                            "Disconnect and delete runtime, then run everything again.")
        data.features = features.to(device)
    if needs_images:
        data.image_rows = half_size(to_pictures(data.images[needed])).to(device)
    return len(needed)
