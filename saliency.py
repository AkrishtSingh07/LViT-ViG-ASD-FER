import numpy as np
import cv2
import torch
import tensorflow as tf
from config import ARCH_REGISTRY, SOFT_BLEND_ALPHA
from .backbone import get_hook_module


def compute_saliency_map(backbone, img_norm_hwc: np.ndarray,
                         arch_key: str, device: str = 'cuda') -> np.ndarray:
    activations, gradients = {}, {}

    def fwd(m, i, o): activations['f'] = o
    def bwd(m, gi, go): gradients['f'] = go[0]

    target = get_hook_module(backbone, ARCH_REGISTRY[arch_key]['gradcam_hook'])
    hf = target.register_forward_hook(fwd)
    hb = target.register_full_backward_hook(bwd)

    backbone.eval()
    backbone.zero_grad()

    with torch.enable_grad():
        img_pt = torch.from_numpy(
            img_norm_hwc.transpose(2, 0, 1)[np.newaxis]
        ).float().to(device)
        img_pt.requires_grad_(True)
        feats = backbone(img_pt)
        feats[0].sum().backward()

    hf.remove()
    hb.remove()

    act = activations['f'].detach().cpu().numpy()[0]
    grd = gradients['f'].detach().cpu().numpy()[0]

    if act.ndim == 3 and act.shape[0] != act.shape[1]:
        act = act.transpose(1, 2, 0)
        grd = grd.transpose(1, 2, 0)

    w   = grd.mean(axis=(0, 1))
    cam = np.maximum((act * w).sum(axis=-1), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.astype(np.float32)


def build_saliency_cache(backbone, samples: list, arch_key: str,
                         img_size: int, device: str = 'cuda',
                         normalize_fn=None) -> dict:
    from config import TIMM_MEAN, TIMM_STD

    def default_normalize(img):
        return (img.astype(np.float32) / 255.0 - TIMM_MEAN) / TIMM_STD

    norm = normalize_fn or default_normalize
    cache = {}
    backbone.eval()

    print(f"  Building saliency cache for {len(samples)} images...")
    for i, (fpath, _) in enumerate(samples):
        img = cv2.imread(fpath)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        cache[fpath] = compute_saliency_map(backbone, norm(img), arch_key, device)
        if (i + 1) % 100 == 0:
            print(f"    {i + 1}/{len(samples)}", end='\r')

    print(f"\n  Cache complete: {len(cache)} maps.")
    return cache


def apply_soft_vig_blend(img_uint8: np.ndarray, cam_hw: np.ndarray,
                         alpha: float = SOFT_BLEND_ALPHA) -> np.ndarray:
    cam_up      = cv2.resize(cam_hw, (img_uint8.shape[1], img_uint8.shape[0]))
    cam_up      = cam_up[:, :, np.newaxis]
    blend_w     = 1.0 - alpha * (1.0 - cam_up)
    return np.clip(img_uint8.astype(np.float32) * blend_w, 0, 255).astype(np.uint8)


def build_fer_edge_mask(feat_h: int = 7, feat_w: int = 7) -> tf.Tensor:
    mask          = np.zeros((feat_h, feat_w), dtype=np.float32)
    mask[0, :]    = 1.0
    mask[-1, :]   = 1.0
    mask[:, 0]    = 1.0
    mask[:, -1]   = 1.0
    return tf.constant(mask.flatten(), dtype=tf.float32)
