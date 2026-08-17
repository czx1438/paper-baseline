"""Self-contained runtime helpers without legacy XCAT dataset imports."""
from __future__ import annotations

import random
import numpy as np
import torch
import torch.nn.functional as F

from utils.utils import jacobian_determinant_vxm
from xcat_geometry_descriptor_common_v1 import load_ldm as _load_ldm


def seed_everything(seed):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_ldm(config_path, checkpoint_path):
    return _load_ldm(config_path, checkpoint_path, torch.device("cuda"))


@torch.no_grad()
def extract_pair_scores(ldm_model, moving, fixed, t_enc=1):
    """Original LGCA feature extraction with shared pair noise."""
    moving_latent = ldm_model.get_first_stage_encoding(ldm_model.encode_first_stage(moving)).detach()
    fixed_latent = ldm_model.get_first_stage_encoding(ldm_model.encode_first_stage(fixed)).detach()
    timestep = torch.full((moving.shape[0],), int(t_enc), device=moving.device, dtype=torch.long)
    noise = torch.randn_like(moving_latent)
    moving_noisy = ldm_model.q_sample(moving_latent, t=timestep, noise=noise)
    fixed_noisy = ldm_model.q_sample(fixed_latent, t=timestep, noise=noise)
    moving_output = ldm_model.apply_model(moving_noisy, t=timestep, cond=None, return_ids=True)[1][0]
    fixed_output = ldm_model.apply_model(fixed_noisy, t=timestep, cond=None, return_ids=True)[1][0]
    taps = ((0, 2), (3, 5), (6, 8), (9, 11))
    return tuple(torch.cat((moving_output[a], moving_output[b], fixed_output[a], fixed_output[b]), dim=1) for a, b in taps)


def body_mask(image, threshold=0.05):
    from scipy.ndimage import binary_fill_holes, label

    array = image.detach().cpu().numpy()
    output = np.zeros_like(array, dtype=np.float32)
    for batch_index in range(array.shape[0]):
        mask = binary_fill_holes(array[batch_index, 0] > float(threshold))
        labels, count = label(mask)
        if count > 1:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = labels == int(sizes.argmax())
        output[batch_index, 0] = mask.astype(np.float32)
    return torch.from_numpy(output).to(image.device)


def masked_mse(prediction, target, mask):
    return (((prediction - target).square()) * mask).sum() / mask.sum().clamp(min=1.0)


def ncc_loss(fixed, moving, win_size=15, mask=None):
    if fixed.shape != moving.shape:
        raise ValueError(f"NCC shape mismatch: {fixed.shape} vs {moving.shape}")
    pad = int(win_size) // 2
    batch, channels, height, width = fixed.shape
    fixed_patch = F.pad(fixed, [pad] * 4, mode="reflect").unfold(2, win_size, 1).unfold(3, win_size, 1)
    moving_patch = F.pad(moving, [pad] * 4, mode="reflect").unfold(2, win_size, 1).unfold(3, win_size, 1)
    fixed_patch = fixed_patch.contiguous().view(batch, channels, height, width, -1)
    moving_patch = moving_patch.contiguous().view(batch, channels, height, width, -1)
    fixed_centered = fixed_patch - fixed_patch.mean(dim=-1, keepdim=True)
    moving_centered = moving_patch - moving_patch.mean(dim=-1, keepdim=True)
    covariance = (fixed_centered * moving_centered).mean(dim=-1)
    fixed_var = fixed_centered.square().mean(dim=-1)
    moving_var = moving_centered.square().mean(dim=-1)
    eps = 1e-8
    ncc = covariance / (torch.sqrt(fixed_var.clamp(min=eps)) * torch.sqrt(moving_var.clamp(min=eps)) + eps)
    if mask is None:
        return 1.0 - ncc.mean()
    mask = mask.to(ncc.dtype)
    return 1.0 - (ncc * mask).sum() / mask.sum().clamp(min=1.0)


def jacobian_values(displacement):
    values = []
    for index in range(displacement.shape[0]):
        dvf = displacement[index].detach().cpu().numpy().copy()
        height, width = dvf.shape[-2:]
        dvf[0] *= height / 2.0
        dvf[1] *= width / 2.0
        determinant = jacobian_determinant_vxm(dvf)
        values.append((
            float((determinant < 0).mean()),
            int((determinant < 0).sum()),
            float(determinant.min()),
        ))
    return values
