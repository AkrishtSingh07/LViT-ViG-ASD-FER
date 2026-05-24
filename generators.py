import os
import numpy as np
import cv2
import torch
from tensorflow import keras
from config import TIMM_MEAN, TIMM_STD, SOFT_BLEND_ALPHA
from .saliency import compute_saliency_map, apply_soft_vig_blend
import albumentations as A


BASE_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.3),
    A.Rotate(limit=20, p=0.4),
    A.CoarseDropout(
        num_holes_range=(4, 8),
        hole_height_range=(0.1, 0.2),
        hole_width_range=(0.1, 0.2),
        p=0.5,
    ),
    A.Blur(blur_limit=3, p=0.3),
])


def normalize(img: np.ndarray) -> np.ndarray:
    return (img.astype(np.float32) / 255.0 - TIMM_MEAN) / TIMM_STD


class FeatureGenerator(keras.utils.Sequence):
    def __init__(self, directory: str, class_indices: dict, backbone,
                 batch_size: int, img_size: int,
                 augment: bool = False, shuffle: bool = True,
                 device: str = 'cuda'):
        self.batch_size   = batch_size
        self.img_size     = img_size
        self.augment      = augment
        self.shuffle      = shuffle
        self.class_indices = class_indices
        self.num_classes  = len(class_indices)
        self.backbone     = backbone
        self.device       = device

        self.samples = []
        for cls, idx in class_indices.items():
            cls_dir = os.path.join(directory, cls)
            if not os.path.isdir(cls_dir):
                continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(cls_dir, f), idx))

        if not self.samples:
            raise ValueError(f"No images found in {directory}")

        self.on_epoch_end()
        print(f"  Generator: {len(self.samples)} images | "
              f"{self.num_classes} classes | aug={augment}")

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def on_epoch_end(self):
        self.indices = np.arange(len(self.samples))
        if self.shuffle:
            np.random.shuffle(self.indices)

    @property
    def classes(self):
        return np.array([s[1] for s in self.samples])

    def _read(self, fpath: str) -> np.ndarray:
        img = cv2.imread(fpath)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.img_size, self.img_size))

    def __getitem__(self, idx):
        idxs = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        imgs, labels = [], []
        for i in idxs:
            fpath, label = self.samples[i]
            img = self._read(fpath)
            if img is None:
                continue
            if self.augment:
                img = BASE_AUG(image=img)['image']
            imgs.append(normalize(img))
            labels.append(label)

        imgs_pt = torch.from_numpy(
            np.stack(imgs).transpose(0, 3, 1, 2)
        ).float().to(self.device)

        with torch.no_grad():
            feats = self.backbone(imgs_pt)

        return (
            feats.cpu().numpy(),
            keras.utils.to_categorical(labels, self.num_classes),
        )


class ViGFeatureGenerator(keras.utils.Sequence):
    def __init__(self, directory: str, class_indices: dict, backbone,
                 arch_key: str, batch_size: int, img_size: int,
                 shuffle: bool = True, saliency_cache: dict = None,
                 device: str = 'cuda'):
        self.batch_size     = batch_size
        self.img_size       = img_size
        self.shuffle        = shuffle
        self.class_indices  = class_indices
        self.num_classes    = len(class_indices)
        self.backbone       = backbone
        self.arch_key       = arch_key
        self.device         = device
        self.saliency_cache = saliency_cache or {}

        self.samples = []
        for cls, idx in class_indices.items():
            cls_dir = os.path.join(directory, cls)
            if not os.path.isdir(cls_dir):
                continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.samples.append((os.path.join(cls_dir, f), idx))

        if not self.samples:
            raise ValueError(f"No images found in {directory}")

        self.on_epoch_end()
        print(f"  ViG Generator: {len(self.samples)} images | "
              f"cache={len(self.saliency_cache)} maps")

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def on_epoch_end(self):
        self.indices = np.arange(len(self.samples))
        if self.shuffle:
            np.random.shuffle(self.indices)

    @property
    def classes(self):
        return np.array([s[1] for s in self.samples])

    def _read(self, fpath: str) -> np.ndarray:
        img = cv2.imread(fpath)
        if img is None:
            return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.img_size, self.img_size))

    def __getitem__(self, idx):
        idxs = self.indices[idx * self.batch_size:(idx + 1) * self.batch_size]
        imgs_norm, labels, spatial_maps = [], [], []

        for i in idxs:
            fpath, label = self.samples[i]
            img = self._read(fpath)
            if img is None:
                continue

            if fpath in self.saliency_cache:
                cam = self.saliency_cache[fpath]
            else:
                cam = compute_saliency_map(
                    self.backbone, normalize(img), self.arch_key, self.device)

            blended = apply_soft_vig_blend(img, cam, alpha=SOFT_BLEND_ALPHA)
            blended = BASE_AUG(image=blended)['image']

            imgs_norm.append(normalize(blended))
            labels.append(label)

            cam_flat = cam.flatten()
            if len(cam_flat) < 49:
                cam_flat = np.pad(cam_flat, (0, 49 - len(cam_flat)))
            spatial_maps.append(cam_flat[:49])

        imgs_pt = torch.from_numpy(
            np.stack(imgs_norm).transpose(0, 3, 1, 2)
        ).float().to(self.device)

        with torch.no_grad():
            feats = self.backbone(imgs_pt)

        return (
            feats.cpu().numpy(),
            keras.utils.to_categorical(labels, self.num_classes),
            np.stack(spatial_maps).astype(np.float32),
        )
