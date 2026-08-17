"""Frozen phase graphs and XCAT image/mask loading for fair registration."""

from pathlib import Path
import hashlib

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

PHASES = tuple(range(10))
SLICES = 19
MOVING_PHASES = 9
BLOCK_SIZE = SLICES * MOVING_PHASES
SPLITS = {"train": (0, 1, 3, 5), "val": (2,), "test": (4,)}


def reference_edges():
    return tuple((phase, 0) for phase in range(1, 10))


def bidirectional_reference_relations():
    return tuple((0, phase) for phase in range(1, 10))


def sparse_relations():
    # Unordered relations. Their two directions are evaluated together.
    relations = {tuple(sorted((0, phase))) for phase in range(1, 10)}
    relations.update(tuple(sorted((phase, phase + 1))) for phase in range(9))
    return tuple(sorted(relations))


def directed_edges(mode):
    if mode == "reference_only":
        return reference_edges()
    relations = (bidirectional_reference_relations() if mode == "bidirectional_reference"
                 else sparse_relations())
    return tuple(edge for a, b in relations for edge in ((a, b), (b, a)))


def image_index(patient, phase, slice_id):
    if phase == 0:
        return patient * BLOCK_SIZE + slice_id, "fixed/fixed"
    return patient * BLOCK_SIZE + (phase - 1) * SLICES + slice_id, "moving/moving"


def load_image(root, patient, phase, slice_id):
    index, role = image_index(patient, phase, slice_id)
    path = Path(root) / role / f"{index:03d}.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    value = np.load(path).astype(np.float32)
    if value.ndim != 2:
        raise ValueError(f"{path} is not 2-D: {value.shape}")
    return value


def normalize_pair(source, target):
    minimum, maximum = float(target.min()), float(target.max())
    scale = maximum - minimum
    if scale <= 1e-6:
        raise ValueError("target image dynamic range is zero")
    return ((source - minimum) / scale).astype(np.float32), \
           ((target - minimum) / scale).astype(np.float32)


def load_mask(root, patient, phase, slice_id, organ, shape):
    path = Path(root) / f"patient_{patient}" / f"phase_{phase}" / f"y_{59+slice_id:03d}.npz"
    with np.load(path, allow_pickle=False) as payload:
        value = np.squeeze(payload[f"{organ}_mask"]) > 0
    if value.shape != tuple(shape):
        value = np.asarray(Image.fromarray(value.astype(np.uint8)).resize(
            (int(shape[1]), int(shape[0])), Image.NEAREST)) > 0
    return value


class XCATGraphSequenceDataset(Dataset):
    def __init__(self, data_root, split, flip=False):
        self.data_root = str(data_root)
        self.split = split
        self.flip = bool(flip)
        self.samples = [(patient, slice_id) for patient in SPLITS[split]
                        for slice_id in range(SLICES)]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        patient, slice_id = self.samples[index]
        images = np.stack([load_image(self.data_root, patient, phase, slice_id)
                           for phase in PHASES])
        # Per-sequence normalization avoids target-dependent intensity changes
        # when the target phase changes across graph edges.
        minimum, maximum = float(images[0].min()), float(images[0].max())
        images = (images - minimum) / max(maximum - minimum, 1e-6)
        if self.flip and np.random.rand() < 0.5:
            images = images[:, :, ::-1].copy()
        return torch.from_numpy(images[:, None]).float(), patient, slice_id


def collate_sequences(batch):
    return (torch.stack([item[0] for item in batch]),
            torch.tensor([item[1] for item in batch], dtype=torch.long),
            torch.tensor([item[2] for item in batch], dtype=torch.long))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_audit():
    return {
        "reference_only": {"directed_edges": list(reference_edges()), "count": 9},
        "bidirectional_reference": {
            "relations": list(bidirectional_reference_relations()),
            "directed_count": 18,
        },
        "sparse_phase_graph": {
            "relations": list(sparse_relations()),
            "directed_count": 2 * len(sparse_relations()),
        },
    }
