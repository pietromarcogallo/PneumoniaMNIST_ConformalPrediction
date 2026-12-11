"""PneumoniaMNIST loading and preprocessing: one definition used by every script."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def data_root() -> Path:
    """Folder holding the MedMNIST .npz files: $PMNIST_DATA if set, else ~/.medmnist."""
    return Path(os.environ.get("PMNIST_DATA", Path.home() / ".medmnist"))


def load_arrays(split: str, size: int = 224, root: str | Path | None = None,
                download: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Raw images of one split as uint8 (N, H, W) and labels as int64 (N,)."""
    import medmnist

    root = Path(root) if root is not None else data_root()
    root.mkdir(parents=True, exist_ok=True)
    ds = medmnist.PneumoniaMNIST(split=split, size=size, root=str(root), download=download)
    imgs = np.asarray(ds.imgs, dtype=np.uint8)
    if imgs.ndim == 4:  # some MedMNIST files carry a trailing channel axis
        imgs = imgs[..., 0]
    return imgs, np.asarray(ds.labels).ravel().astype(np.int64)


def make_transform(size: int = 224):
    """uint8 (H, W) -> normalised float tensor (3, size, size).

    The grayscale channel is repeated three times to fit the standard ResNet stem and
    normalised with ImageNet statistics. The network itself is trained from scratch.
    """
    import torchvision.transforms as T

    return T.Compose([
        T.ToTensor(),
        T.Lambda(lambda x: x.repeat(3, 1, 1)),
        T.Resize(size, antialias=True),  # no-op when the files are already at `size`
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def make_loader(imgs: np.ndarray, labels: np.ndarray, size: int = 224, batch_size: int = 128,
                shuffle: bool = False, seed: int = 0):
    """DataLoader over in-memory arrays (single process, reproducible shuffling)."""
    import torch
    from torch.utils.data import DataLoader, Dataset

    tf = make_transform(size)

    class ArrayDataset(Dataset):
        def __len__(self):
            return len(labels)

        def __getitem__(self, i):
            return tf(imgs[i]), int(labels[i])

    gen = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(ArrayDataset(), batch_size=batch_size, shuffle=shuffle, generator=gen)
