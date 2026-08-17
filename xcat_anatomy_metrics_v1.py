"""Mask loading, propagation and anatomy metrics for XCAT evaluation."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage


def load_mask(mask_root, patient, phase, slice_id, organ, shape):
    path = (Path(mask_root) / f"patient_{patient}" / f"phase_{phase}" /
            f"y_{59 + slice_id:03d}.npz")
    if not path.is_file():
        raise FileNotFoundError(path)
    key = f"{organ}_mask"
    with np.load(path, allow_pickle=False) as payload:
        if key not in payload.files:
            raise KeyError(f"{key} missing from {path}; keys={payload.files}")
        source = np.squeeze(payload[key]) > 0
    if source.ndim != 2:
        raise ValueError(f"{path}:{key} is not 2-D: {source.shape}")
    if source.shape != tuple(shape):
        source = np.asarray(
            Image.fromarray(source.astype(np.uint8)).resize(
                (int(shape[1]), int(shape[0])), Image.NEAREST
            )
        ) > 0
    return source


def dice(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    return float((2.0 * np.logical_and(a, b).sum()) /
                 max(float(a.sum() + b.sum()), 1.0))


def _surface(mask):
    mask = np.asarray(mask, bool)
    return mask & ~ndimage.binary_erosion(mask)


def surface_metrics(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return float("inf"), float("inf")
    sa, sb = _surface(a), _surface(b)
    da = ndimage.distance_transform_edt(~sa)
    db = ndimage.distance_transform_edt(~sb)
    distances = np.concatenate((db[sa], da[sb])).astype(np.float64)
    return float(distances.mean()), float(np.quantile(distances, 0.95))


def centroid_distance(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() or not b.any():
        return float("inf")
    return float(np.linalg.norm(np.asarray(ndimage.center_of_mass(a)) -
                                np.asarray(ndimage.center_of_mass(b))))


def anatomy_metrics(prediction, target):
    assd, hd95 = surface_metrics(prediction, target)
    return {
        "dice": dice(prediction, target),
        "assd_px": assd,
        "hd95_px": hd95,
        "centroid_px": centroid_distance(prediction, target),
    }


def warp_binary_mask(mask, displacement, transform):
    import torch

    value = torch.from_numpy(np.asarray(mask, np.float32))[None, None].to(
        displacement.device
    )
    _, warped = transform(value, displacement.permute(0, 2, 3, 1))
    return warped[0, 0].detach().cpu().numpy() >= 0.5
