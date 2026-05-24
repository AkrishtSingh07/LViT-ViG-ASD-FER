import os
import numpy as np

# ── Architecture Registry ─────────────────────────────────────────────────────
ARCH_REGISTRY = {
    'swin': {
        'timm_model'  : 'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
        'feat_dim'    : 768,
        'gradcam_hook': 'layers.3',
        'stage2_keys' : ['layers.2', 'layers.3', 'norm'],
        'label'       : 'Swin-Tiny (Transformer)',
    },
    'densenet': {
        'timm_model'  : 'densenet121.tv_in1k',
        'feat_dim'    : 1024,
        'gradcam_hook': 'features.denseblock4',
        'stage2_keys' : ['features.denseblock4', 'features.norm5',
                         'features.transition3'],
        'label'       : 'DenseNet-121 (CNN)',
    },
}

ARCHS_TO_RUN = ['swin', 'densenet']

# ── Data ──────────────────────────────────────────────────────────────────────
IMG_SIZE   = 224
BATCH_SIZE = 8

# ── ImageNet normalisation ────────────────────────────────────────────────────
TIMM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
TIMM_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# ── Training schedule ─────────────────────────────────────────────────────────
FREEZE_EPOCHS  = 10   # Stage 1: head-only
PARTIAL_EPOCHS = 10   # Stage 2: top backbone layers
FULL_EPOCHS    = 10   # Stage 3: full backbone

INIT_LR  = 1e-3
MID_LR   = 5e-5
FINAL_LR = 1e-5

# ── ViG Bias Mitigation ───────────────────────────────────────────────────────
SALIENCY_LAMBDA  = 0.2   # weight of spatial edge penalty
SOFT_BLEND_ALPHA = 0.6   # blend weight for soft ViG masking
FOCAL_GAMMA      = 2.0   # focal loss exponent

# ── Paths ─────────────────────────────────────────────────────────────────────
KAGGLE_INPUT_DIR = '/kaggle/input/datasets/rajasreechaiti/ferac-dataset/FERAC Dataset'
TRAIN_DIR        = os.path.join(KAGGLE_INPUT_DIR, 'train')
VALID_DIR        = os.path.join(KAGGLE_INPUT_DIR, 'test')
OUTPUT_DIR       = '/kaggle/working'
