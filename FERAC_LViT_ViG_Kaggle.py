
# STEP 0 — Install dependencies
import subprocess, sys

def pip_install(pkg):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

for pkg, mod in [('timm','timm'), ('albumentations','albumentations'),
                 ('opencv-python','cv2')]:
    try: __import__(mod)
    except ImportError: pip_install(pkg)


# STEP 1 — Imports & Environment Detection
import os, gc, sys, socket
import numpy as np
import cv2
import torch
import timm
import albumentations as A
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             balanced_accuracy_score, f1_score)
from sklearn.utils import class_weight

# ---- Platform ----
IS_KAGGLE = os.path.exists('/kaggle/working')
IS_COLAB  = 'google.colab' in sys.modules or os.path.exists('/content')
PLATFORM  = 'Kaggle' if IS_KAGGLE else ('Colab' if IS_COLAB else 'Local')

# ---- Internet ----
def has_internet(host='8.8.8.8', port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False

INTERNET = has_internet()

# ---- GPU ----
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HAS_GPU  = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if HAS_GPU else 'CPU only'

print("=" * 60)
print(f"  Platform  : {PLATFORM}")
print(f"  Internet  : {'YES' if INTERNET else 'NO — pretrained=False fallback'}")
print(f"  Device    : {DEVICE}  ({GPU_NAME})")
print(f"  TensorFlow: {tf.__version__}")
print(f"  PyTorch   : {torch.__version__}")
print(f"  timm      : {timm.__version__}")
print("=" * 60)

if not HAS_GPU:
    print("\n  WARNING: No GPU detected — training will be very slow.")
    print(f"  {'Kaggle → Settings → Accelerator → GPU T4' if IS_KAGGLE else 'Colab → Runtime → Change runtime type → T4 GPU'}")

# STEP 2 — Dataset Path Resolution
KAGGLE_INPUT_DIR = '/kaggle/input/datasets/rajasreechaiti/ferac-dataset/FERAC Dataset'
TRAIN_DIR = os.path.join(KAGGLE_INPUT_DIR, 'train')
VALID_DIR = os.path.join(KAGGLE_INPUT_DIR, 'test')

# Auto-detect folder name if case differs
if not os.path.exists(TRAIN_DIR):
    for folder in os.listdir('/kaggle/input'):
        if 'ferac' in folder.lower():
            TRAIN_DIR = f'/kaggle/input/{folder}/train'
            VALID_DIR = f'/kaggle/input/{folder}/test'
            print(f"Found dataset at: {TRAIN_DIR}")
            break


OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else '/content'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# STEP 3 — Architecture Registry + Shared Hyperparameters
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

IMG_SIZE         = 224
BATCH_SIZE       = 8 if HAS_GPU else 4
PRETRAINED       = INTERNET

SALIENCY_LAMBDA  = 0.2    # weight of spatial saliency penalty in Run C loss

BASE_EPOCHS    = 30
FREEZE_EPOCHS  = 10
PARTIAL_EPOCHS = 10
FULL_EPOCHS    = 10

INIT_LR  = 1e-3
MID_LR   = 5e-5
FINAL_LR = 1e-5

TIMM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
TIMM_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def normalize_timm(img_uint8):
    return (img_uint8.astype(np.float32) / 255.0 - TIMM_MEAN) / TIMM_STD

def denormalize_timm(img_norm):
    img = (img_norm * TIMM_STD + TIMM_MEAN)
    return np.clip(img * 255, 0, 255).astype(np.uint8)

if not PRETRAINED:
    print("\n  WARNING: Offline — backbones load WITHOUT pretrained weights.")

print(f"\n  Batch size      : {BATCH_SIZE}")
print(f"  Soft blend α    : 0.6  (replaces hard ViG mask for FER)")
print(f"  Saliency λ      : {SALIENCY_LAMBDA}")
print(f"  Architectures   : {ARCHS_TO_RUN}")

# STEP 4 — ViG-Bias Utilities (FER-adapted)


def compute_saliency_map(backbone, img_norm_hwc, arch_key):
    activations, gradients = {}, {}
    def fwd(m, i, o): activations['f'] = o
    def bwd(m, gi, go): gradients['f'] = go[0]

    hook_path = ARCH_REGISTRY[arch_key]['gradcam_hook']
    target    = _get_hook_module(backbone, hook_path)
    hf = target.register_forward_hook(fwd)
    hb = target.register_full_backward_hook(bwd)

    backbone.eval()
    backbone.zero_grad()

    with torch.enable_grad():
        img_pt = torch.from_numpy(
            img_norm_hwc.transpose(2, 0, 1)[np.newaxis]
        ).float().to(DEVICE)
        img_pt.requires_grad_(True)
        feats_pt = backbone(img_pt)
        feats_pt[0].sum().backward()

    hf.remove(); hb.remove()

    act = activations['f'].detach().cpu().numpy()[0]
    grd = gradients['f'].detach().cpu().numpy()[0]
    if act.ndim == 3 and act.shape[0] != act.shape[1]:
        act = act.transpose(1, 2, 0)
        grd = grd.transpose(1, 2, 0)

    w   = grd.mean(axis=(0, 1))
    cam = np.maximum((act * w).sum(axis=-1), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.astype(np.float32)


def build_saliency_cache(backbone, samples, arch_key, img_size):
    print(f"\n  Building saliency cache for {len(samples)} training images...")
    cache = {}
    backbone.eval()
    for i, (fpath, _) in enumerate(samples):
        img = cv2.imread(fpath)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (img_size, img_size))
        img_norm = normalize_timm(img)
        cam = compute_saliency_map(backbone, img_norm, arch_key)
        cache[fpath] = cam
        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(samples)} done", end='\r')
    print(f"\n  Cache built: {len(cache)} maps stored.")
    return cache


def apply_soft_vig_blend(img_uint8, cam_hw, alpha=0.6):
    cam_resized  = cv2.resize(cam_hw, (img_uint8.shape[1], img_uint8.shape[0]))
    cam_resized  = cam_resized[:, :, np.newaxis]                  # HW → HW1
    blend_weight = 1.0 - alpha * (1.0 - cam_resized)             # ∈ [1-α, 1]
    blended      = img_uint8.astype(np.float32) * blend_weight
    return np.clip(blended, 0, 255).astype(np.uint8)


def build_fer_edge_mask(feat_h=7, feat_w=7):
    mask = np.zeros((feat_h, feat_w), dtype=np.float32)
    mask[0, :]  = 1.0   # top border
    mask[-1, :] = 1.0   # bottom border
    mask[:, 0]  = 1.0   # left border
    mask[:, -1] = 1.0   # right border
    return tf.constant(mask.flatten(), dtype=tf.float32)   # (49,)

EDGE_MASK = build_fer_edge_mask(7, 7)

# STEP 5 — Loss Functions
def make_crossentropy():
    """Plain CE — no weighting, no spatial penalty (Runs A & B)."""
    def ce_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        return tf.reduce_mean(
            -tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))
    ce_loss.__name__ = 'cross_entropy'
    return ce_loss


def make_vig_saliency_loss(weights_array, gamma=2.0,
                            lambda_spatial=SALIENCY_LAMBDA):
    wt = tf.constant(weights_array, dtype=tf.float32)

    def vig_loss(y_true, y_pred, feat_spatial=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Term 1: weighted focal loss
        ce    = -y_true * tf.math.log(y_pred)
        w     = tf.reduce_sum(wt * y_true, axis=1, keepdims=True)
        focal = tf.pow(1.0 - y_pred, gamma)
        base  = tf.reduce_mean(tf.reduce_sum(w * focal * ce, axis=1))

        # Term 2: conservative border-only edge penalty
        if feat_spatial is not None:
            s_min  = tf.reduce_min(feat_spatial, axis=1, keepdims=True)
            s_max  = tf.reduce_max(feat_spatial, axis=1, keepdims=True)
            s_norm = (feat_spatial - s_min) / (s_max - s_min + 1e-8)
            edge_p = tf.reduce_mean(
                tf.reduce_sum(s_norm * EDGE_MASK, axis=1))
            return base + lambda_spatial * edge_p

        return base

    vig_loss.__name__ = 'vig_saliency_loss'
    return vig_loss


# STEP 6 — Augmentation Pipelines
NO_AUG = None

BASE_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.3),
    A.Rotate(limit=20, p=0.4),
    A.CoarseDropout(
        num_holes_range=(4, 8),
        hole_height_range=(0.1, 0.2),
        hole_width_range=(0.1, 0.2),
        p=0.5
    ),
    A.Blur(blur_limit=3, p=0.3),
])

# STEP 8 — Fresh Backbone Loader
def load_fresh_backbone(arch_key):
    cfg   = ARCH_REGISTRY[arch_key]
    model = timm.create_model(
        cfg['timm_model'], pretrained=PRETRAINED, num_classes=0)
    model = model.to(DEVICE).eval()
    print(f"  Loaded {cfg['label']} | feat_dim={cfg['feat_dim']} | "
          f"pretrained={PRETRAINED}")
    return model, cfg['feat_dim']

# STEP 9 — Hook Utility (shared by saliency map + grad-cam)
def _get_hook_module(backbone, dotted_path):
    module = backbone
    for part in dotted_path.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module

# STEP 10 — Feature Generators
class FeatureGenerator(keras.utils.Sequence):
    """Standard generator for Runs A & B."""
    def __init__(self, directory, class_indices, backbone,
                 batch_size, img_size,
                 augment_pipeline=None, shuffle=True):
        self.batch_size       = batch_size
        self.img_size         = img_size
        self.augment_pipeline = augment_pipeline
        self.shuffle          = shuffle
        self.class_indices    = class_indices
        self.num_classes      = len(class_indices)
        self.backbone         = backbone

        self.samples = []
        for cls, idx in class_indices.items():
            cls_dir = os.path.join(directory, cls)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    self.samples.append((os.path.join(cls_dir, f), idx))

        if not self.samples:
            raise ValueError(f"No images in {directory}")
        self.on_epoch_end()
        aug_lbl = 'augmented' if augment_pipeline else 'NO aug'
        print(f"  Generator: {len(self.samples)} images | "
              f"{self.num_classes} classes | {aug_lbl}")

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def on_epoch_end(self):
        self.indices = np.arange(len(self.samples))
        if self.shuffle: np.random.shuffle(self.indices)

    @property
    def classes(self):
        return np.array([s[1] for s in self.samples])

    def _read(self, fpath):
        img = cv2.imread(fpath)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.img_size, self.img_size))

    def __getitem__(self, idx):
        idxs = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        imgs, labels = [], []
        for i in idxs:
            fpath, label = self.samples[i]
            img = self._read(fpath)
            if img is None: continue
            if self.augment_pipeline:
                img = self.augment_pipeline(image=img)['image']
            imgs.append(normalize_timm(img))
            labels.append(label)

        imgs_np = np.stack(imgs, axis=0)
        imgs_pt = torch.from_numpy(
            imgs_np.transpose(0,3,1,2)).float().to(DEVICE)
        with torch.no_grad():
            feats = self.backbone(imgs_pt)
        return (feats.cpu().numpy(),
                keras.utils.to_categorical(labels, self.num_classes))


class ViGFeatureGenerator(keras.utils.Sequence):
    def __init__(self, directory, class_indices, backbone, arch_key,
                 batch_size, img_size, shuffle=True,
                 saliency_cache=None):
        self.batch_size      = batch_size
        self.img_size        = img_size
        self.shuffle         = shuffle
        self.class_indices   = class_indices
        self.num_classes     = len(class_indices)
        self.backbone        = backbone
        self.arch_key        = arch_key
        self.saliency_cache  = saliency_cache or {}   # fpath → cam (H_f, W_f)

        self.samples = []
        for cls, idx in class_indices.items():
            cls_dir = os.path.join(directory, cls)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    self.samples.append((os.path.join(cls_dir, f), idx))

        if not self.samples:
            raise ValueError(f"No images in {directory}")
        self.on_epoch_end()
        cache_status = f"{len(self.saliency_cache)} cached" \
                       if self.saliency_cache else "no cache yet"
        print(f"  ViG Generator: {len(self.samples)} images | "
              f"{self.num_classes} classes | soft-blend aug | {cache_status}")

    def __len__(self):
        return int(np.ceil(len(self.samples) / self.batch_size))

    def on_epoch_end(self):
        self.indices = np.arange(len(self.samples))
        if self.shuffle: np.random.shuffle(self.indices)

    @property
    def classes(self):
        return np.array([s[1] for s in self.samples])

    def _read(self, fpath):
        img = cv2.imread(fpath)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.img_size, self.img_size))

    def __getitem__(self, idx):
        idxs = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        imgs_norm, labels, spatial_maps = [], [], []

        for i in idxs:
            fpath, label = self.samples[i]
            img = self._read(fpath)
            if img is None: continue

            # Get saliency — from cache if available, else compute live
            if fpath in self.saliency_cache:
                cam_small = self.saliency_cache[fpath]
            else:
                img_norm  = normalize_timm(img)
                cam_small = compute_saliency_map(
                    self.backbone, img_norm, self.arch_key)

            # FIX 2: soft blend instead of hard binary mask
            blended = apply_soft_vig_blend(img, cam_small, alpha=0.6)

            # Augment the softly-blended image
            blended = BASE_AUG(image=blended)['image']

            imgs_norm.append(normalize_timm(blended))
            labels.append(label)

            # Flatten cam → (49,) for spatial penalty
            cam_flat = cam_small.flatten()
            if len(cam_flat) < 49:
                cam_flat = np.pad(cam_flat, (0, 49 - len(cam_flat)))
            spatial_maps.append(cam_flat[:49])

        imgs_np    = np.stack(imgs_norm, axis=0)
        spatial_np = np.stack(spatial_maps, axis=0).astype(np.float32)
        imgs_pt    = torch.from_numpy(
            imgs_np.transpose(0,3,1,2)).float().to(DEVICE)

        with torch.no_grad():
            feats = self.backbone(imgs_pt)

        return (feats.cpu().numpy(),
                keras.utils.to_categorical(labels, self.num_classes),
                spatial_np)

# STEP 11 — Classifier Head Builder
def build_classifier(feat_dim, num_classes, dropout=0.4):
    return keras.Sequential([
        layers.Input(shape=(feat_dim,)),
        layers.LayerNormalization(),
        layers.Dense(512, activation='gelu'),
        layers.Dropout(dropout),
        layers.Dense(256, activation='gelu'),
        layers.Dropout(dropout / 2),
        layers.Dense(num_classes, activation='softmax'),
    ], name='ferac_classifier')

# STEP 12 — Backbone Freeze Helpers
def freeze_all(backbone):
    for p in backbone.parameters():
        p.requires_grad = False
    print("  [Freeze] Backbone fully frozen.")

def unfreeze_last_stages(backbone, arch_key):
    freeze_all(backbone)
    for name, p in backbone.named_parameters():
        if any(name.startswith(k)
               for k in ARCH_REGISTRY[arch_key]['stage2_keys']):
            p.requires_grad = True
    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"  [Freeze] Unfrozen {n:,} params "
          f"({ARCH_REGISTRY[arch_key]['stage2_keys']}).")

def unfreeze_all(backbone):
    for p in backbone.parameters():
        p.requires_grad = True
    n = sum(p.numel() for p in backbone.parameters())
    print(f"  [Freeze] Full backbone — {n:,} params.")

def make_pt_optimizer(backbone, lr):
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    return (torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
            if trainable else None)

# STEP 13 — Training Routines

def _raw_batch_standard(generator, step):
    idxs = generator.indices[
        step*generator.batch_size:(step+1)*generator.batch_size]
    imgs, labels = [], []
    for i in idxs:
        fpath, label = generator.samples[i]
        img = cv2.imread(fpath)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (generator.img_size, generator.img_size))
        if generator.augment_pipeline:
            img = generator.augment_pipeline(image=img)['image']
        imgs.append(normalize_timm(img))
        labels.append(label)
    return (np.stack(imgs, axis=0),
            keras.utils.to_categorical(labels, generator.num_classes))


def _raw_batch_vig(generator, step):
    idxs = generator.indices[
        step*generator.batch_size:(step+1)*generator.batch_size]
    imgs, labels, spatial = [], [], []
    for i in idxs:
        fpath, label = generator.samples[i]
        img = cv2.imread(fpath)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (generator.img_size, generator.img_size))

        # Use cached saliency if available, else compute live
        if fpath in generator.saliency_cache:
            cam_small = generator.saliency_cache[fpath]
        else:
            img_norm  = normalize_timm(img)
            cam_small = compute_saliency_map(
                generator.backbone, img_norm, generator.arch_key)

        # Soft blend then augment
        blended = apply_soft_vig_blend(img, cam_small, alpha=0.6)
        blended = BASE_AUG(image=blended)['image']
        imgs.append(normalize_timm(blended))
        labels.append(label)

        cam_flat = cam_small.flatten()
        if len(cam_flat) < 49: cam_flat = np.pad(cam_flat,(0,49-len(cam_flat)))
        spatial.append(cam_flat[:49])
    return (np.stack(imgs, axis=0),
            keras.utils.to_categorical(labels, generator.num_classes),
            np.stack(spatial, axis=0).astype(np.float32))


def keras_fit_stage(classifier, backbone, train_gen, valid_gen,
                    loss_fn, class_weights_dict,
                    epochs, lr, ckpt_keras, ckpt_pt, label):
    backbone.eval()
    classifier.compile(
        optimizer=keras.optimizers.Adam(lr),
        loss=loss_fn, metrics=['accuracy'])
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            ckpt_keras, save_best_only=True,
            monitor='val_loss', save_weights_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, verbose=1),
    ]
    print(f"\n  [{label}] Keras .fit() | epochs={epochs} | LR={lr}")
    return classifier.fit(
        train_gen, validation_data=valid_gen,
        epochs=epochs, callbacks=callbacks,
        class_weight=class_weights_dict)


def vig_stage1(classifier, backbone, vig_train_gen, valid_gen,
               loss_fn, class_weights_dict,
               epochs, lr, ckpt_keras, ckpt_pt, label):
    
    backbone.eval()
    keras_opt = keras.optimizers.Adam(lr)
    classifier.compile(optimizer=keras_opt, loss=loss_fn,
                       metrics=['accuracy'])

    best_val, patience_ctr, patience = np.inf, 0, 5
    hist = {'loss':[],'accuracy':[],'val_loss':[],'val_accuracy':[]}

    for epoch in range(epochs):
        print(f"\n  [{label}] Epoch {epoch+1}/{epochs}")
        t_loss, t_acc = [], []
        vig_train_gen.on_epoch_end()

        for step in range(len(vig_train_gen)):
            f_np, l_oh, s_np = vig_train_gen[step]
            feats_tf   = tf.Variable(f_np,  dtype=tf.float32)
            labels_tf  = tf.constant(l_oh,  dtype=tf.float32)
            spatial_tf = tf.constant(s_np,  dtype=tf.float32)

            with tf.GradientTape() as tape:
                preds    = classifier(feats_tf, training=True)
                loss_val = loss_fn(labels_tf, preds,
                                   feat_spatial=spatial_tf)
            grads = tape.gradient(loss_val, classifier.trainable_variables)
            keras_opt.apply_gradients(
                zip(grads, classifier.trainable_variables))
            del tape

            acc = np.mean(np.argmax(preds.numpy(),1) == np.argmax(l_oh,1))
            t_loss.append(float(loss_val)); t_acc.append(acc)
            if step % 50 == 0:
                print(f"    step {step}/{len(vig_train_gen)} | "
                      f"loss={np.mean(t_loss):.4f} "
                      f"acc={np.mean(t_acc):.4f}", end='\r')

        # Validation (standard valid_gen, no spatial maps needed)
        v_loss, v_acc = [], []
        for step in range(len(valid_gen)):
            f_np, l_oh = valid_gen[step]
            p  = classifier(tf.constant(f_np, dtype=tf.float32), training=False)
            vl = loss_fn(tf.constant(l_oh, dtype=tf.float32), p,
                         feat_spatial=None)
            v_loss.append(float(vl))
            v_acc.append(np.mean(np.argmax(p.numpy(),1) == np.argmax(l_oh,1)))

        el,ea = np.mean(t_loss), np.mean(t_acc)
        vl,va = np.mean(v_loss), np.mean(v_acc)
        hist['loss'].append(el);      hist['accuracy'].append(ea)
        hist['val_loss'].append(vl);  hist['val_accuracy'].append(va)
        print(f"\n    loss={el:.4f} acc={ea:.4f} | "
              f"val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val:
            best_val = vl
            classifier.save_weights(ckpt_keras)
            torch.save(backbone.state_dict(), ckpt_pt)
            patience_ctr = 0; print("    ✓ Best model saved")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stopping at epoch {epoch+1}"); break

    return hist


def manual_stage(classifier, backbone, train_gen, valid_gen,
                 loss_fn, epochs, keras_lr, pt_lr,
                 ckpt_keras, ckpt_pt, label, use_vig=False):
    
    backbone.train()
    keras_opt = keras.optimizers.Adam(keras_lr)
    classifier.compile(optimizer=keras_opt, loss=loss_fn,
                       metrics=['accuracy'])
    pt_opt = make_pt_optimizer(backbone, pt_lr)

    best_val, patience_ctr, patience = np.inf, 0, 5
    hist = {'loss':[],'accuracy':[],'val_loss':[],'val_accuracy':[]}

    for epoch in range(epochs):
        print(f"\n  [{label}] Epoch {epoch+1}/{epochs}")
        t_loss, t_acc = [], []
        train_gen.on_epoch_end()

        for step in range(len(train_gen)):
            if use_vig:
                imgs_np, labels_oh, spatial_np = _raw_batch_vig(
                    train_gen, step)
                spatial_tf = tf.constant(spatial_np, dtype=tf.float32)
            else:
                imgs_np, labels_oh = _raw_batch_standard(train_gen, step)
                spatial_tf = None

            imgs_pt   = torch.from_numpy(
                imgs_np.transpose(0,3,1,2)).float().to(DEVICE)
            labels_tf = tf.constant(labels_oh, dtype=tf.float32)

            if pt_opt: pt_opt.zero_grad()

            feats_pt  = backbone(imgs_pt)
            feats_var = tf.Variable(
                feats_pt.detach().cpu().numpy(), dtype=tf.float32)

            # persistent=True: two .gradient() calls on same tape
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(feats_var)
                preds    = classifier(feats_var, training=True)
                loss_val = loss_fn(labels_tf, preds,
                                   feat_spatial=spatial_tf) \
                           if use_vig else loss_fn(labels_tf, preds)

            # 1st gradient: Keras head
            keras_grads = tape.gradient(
                loss_val, classifier.trainable_variables)
            keras_opt.apply_gradients(
                zip(keras_grads, classifier.trainable_variables))

            # 2nd gradient: backbone via chain rule
            if pt_opt:
                feat_grads = tape.gradient(loss_val, feats_var)
                if feat_grads is not None:
                    feats_pt.backward(
                        torch.from_numpy(
                            feat_grads.numpy()).float().to(DEVICE))
                    pt_opt.step()

            del tape

            acc = np.mean(np.argmax(preds.numpy(),1) == np.argmax(labels_oh,1))
            t_loss.append(float(loss_val)); t_acc.append(acc)
            if step % 50 == 0:
                print(f"    step {step}/{len(train_gen)} | "
                      f"loss={np.mean(t_loss):.4f} "
                      f"acc={np.mean(t_acc):.4f}", end='\r')

        # Validation
        backbone.eval()
        v_loss, v_acc = [], []
        for step in range(len(valid_gen)):
            f_np, l_oh = valid_gen[step]
            p  = classifier(
                tf.constant(f_np, dtype=tf.float32), training=False)
            vl_val = loss_fn(tf.constant(l_oh, dtype=tf.float32), p,
                             feat_spatial=None) \
                     if use_vig else loss_fn(
                         tf.constant(l_oh, dtype=tf.float32), p)
            v_loss.append(float(vl_val))
            v_acc.append(np.mean(
                np.argmax(p.numpy(),1) == np.argmax(l_oh,1)))
        backbone.train()

        el,ea = np.mean(t_loss), np.mean(t_acc)
        vl,va = np.mean(v_loss), np.mean(v_acc)
        hist['loss'].append(el);      hist['accuracy'].append(ea)
        hist['val_loss'].append(vl);  hist['val_accuracy'].append(va)
        print(f"\n    loss={el:.4f} acc={ea:.4f} | "
              f"val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val:
            best_val = vl
            classifier.save_weights(ckpt_keras)
            torch.save(backbone.state_dict(), ckpt_pt)
            patience_ctr = 0; print("    ✓ Best model saved")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stopping at epoch {epoch+1}"); break

    return hist

# STEP 14 — Shared Evaluation & Metrics
class_names   = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])
class_indices = {name: i for i, name in enumerate(class_names)}
num_classes   = len(class_names)
UNIFORM_WEIGHTS = {i: 1.0 for i in range(num_classes)}
print(f"\n  Classes ({num_classes}): {class_names}")

def evaluate(classifier, backbone, valid_gen):
    backbone.eval()
    all_preds, all_trues = [], []
    for step in range(len(valid_gen)):
        f_np, l_oh = valid_gen[step]
        p = classifier(
            tf.constant(f_np, dtype=tf.float32), training=False).numpy()
        all_preds.extend(np.argmax(p,1))
        all_trues.extend(np.argmax(l_oh,1))
    return np.array(all_trues), np.array(all_preds)

def compute_metrics(y_true, y_pred):
    return {
        'accuracy'          : np.mean(y_true == y_pred),
        'balanced_accuracy' : balanced_accuracy_score(y_true, y_pred),
        'macro_f1'          : f1_score(y_true, y_pred,
                                       average='macro', zero_division=0),
        'weighted_f1'       : f1_score(y_true, y_pred,
                                       average='weighted', zero_division=0),
    }

# STEP 15 — Grad-CAM for Audit
def compute_gradcam(backbone, classifier, img_norm, arch_key):
    """Full Grad-CAM for visual audit (torch.enable_grad fix applied)."""
    activations, gradients = {}, {}
    def fwd(m,i,o): activations['f'] = o
    def bwd(m,gi,go): gradients['f'] = go[0]

    target = _get_hook_module(backbone,
                              ARCH_REGISTRY[arch_key]['gradcam_hook'])
    hf = target.register_forward_hook(fwd)
    hb = target.register_full_backward_hook(bwd)

    backbone.eval(); backbone.zero_grad()

    with torch.enable_grad():
        img_pt = torch.from_numpy(
            img_norm.transpose(2,0,1)[np.newaxis]).float().to(DEVICE)
        img_pt.requires_grad_(True)
        feats_pt = backbone(img_pt)
        logits   = classifier(
            tf.constant(feats_pt.detach().cpu().numpy(), dtype=tf.float32),
            training=False)
        feats_pt[0].sum().backward()

    hf.remove(); hb.remove()

    act = activations['f'].detach().cpu().numpy()[0]
    grd = gradients['f'].detach().cpu().numpy()[0]
    if act.ndim == 3 and act.shape[0] != act.shape[1]:
        act = act.transpose(1,2,0); grd = grd.transpose(1,2,0)
    w   = grd.mean(axis=(0,1))
    cam = np.maximum((act*w).sum(axis=-1), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, int(np.argmax(logits.numpy()))

# STEP 16 — Visualisation Helpers
def plot_run_curves(histories, stage_ends, run_label, color):
    def extract(h):
        if hasattr(h,'history'):
            return (list(h.history['accuracy']),
                    list(h.history['val_accuracy']),
                    list(h.history['loss']),
                    list(h.history['val_loss']))
        return (list(h['accuracy']),list(h['val_accuracy']),
                list(h['loss']),list(h['val_loss']))

    acc,val_acc,loss,val_loss = [],[],[],[]
    for h in histories:
        a,va,l,vl = extract(h)
        acc+=a; val_acc+=va; loss+=l; val_loss+=vl

    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(14,4))
    fig.suptitle(f'{run_label} Training Curves', fontsize=12)
    ax1.plot(acc,     color=color, linestyle='--', label='Train Acc')
    ax1.plot(val_acc, color=color, linewidth=2,    label='Val Acc')
    for i,e in enumerate(stage_ends,2):
        ax1.axvline(e-0.5, color='gray', linestyle=':',
                    label=f'Stage {i}' if i==2 else '')
    ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(loss,    color=color, linestyle='--', label='Train Loss')
    ax2.plot(val_loss,color=color, linewidth=2,    label='Val Loss')
    for e in stage_ends: ax2.axvline(e-0.5, color='gray', linestyle=':')
    ax2.set_title('Loss'); ax2.legend(); ax2.grid(alpha=0.3)
    plt.tight_layout(); plt.show()


def display_triple_gradcam(runs_dict, arch_key, samples_per_class=2):
    print(f"\n--- Grad-CAM Audit [{ARCH_REGISTRY[arch_key]['label']}] ---")
    ref_gen = runs_dict['A'][2]
    counts, selected = {c:0 for c in class_names}, []
    for fpath,label_idx in ref_gen.samples:
        emo = class_names[label_idx]
        if counts[emo] < samples_per_class:
            selected.append((fpath,label_idx)); counts[emo]+=1
        if all(v>=samples_per_class for v in counts.values()): break

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4*n_rows))
    if n_rows == 1: axes = [axes]
    for ax,t in zip(axes[0],['Original','Run A','Run B','Run C (ViG)']):
        ax.set_title(t, fontsize=10, fontweight='bold')

    for row,(fpath,label_idx) in enumerate(selected):
        img     = cv2.imread(fpath)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE,IMG_SIZE))
        img_norm = normalize_timm(img_rgb)
        axes[row][0].imshow(img_rgb)
        axes[row][0].set_ylabel(f"True: {class_names[label_idx]}", fontsize=9)
        axes[row][0].axis('off')

        for col,run_key in enumerate(['A','B','C'],1):
            bb,clf,_ = runs_dict[run_key]
            cam,pred_idx = compute_gradcam(bb,clf,img_norm,arch_key)
            cam_big = cv2.resize(cam,(IMG_SIZE,IMG_SIZE))
            axes[row][col].imshow(img_rgb)
            axes[row][col].imshow(cam_big, cmap='jet', alpha=0.4)
            color = 'green' if pred_idx==label_idx else 'red'
            axes[row][col].set_xlabel(
                f"Pred: {class_names[pred_idx]}", color=color, fontsize=9)
            axes[row][col].axis('off')

    plt.suptitle(
        f'Grad-CAM [{ARCH_REGISTRY[arch_key]["label"]}] — '
        f'Green=Correct  Red=Wrong', fontsize=12)
    plt.tight_layout(); plt.show()

# STEP 17 — Main Architecture Loop
all_arch_results = {}

for arch_key in ARCHS_TO_RUN:
    cfg        = ARCH_REGISTRY[arch_key]
    arch_label = cfg['label']
    feat_dim   = cfg['feat_dim']

    print("\n\n" + "█" * 65)
    print(f"  ARCHITECTURE : {arch_label}")
    print(f"  timm model   : {cfg['timm_model']}")
    print(f"  Feature dim  : {feat_dim}")
    print(f"  Grad-CAM at  : {cfg['gradcam_hook']}")
    print("█" * 65)

    arch_runs    = {}
    arch_metrics = {}

    # ----------------------------------------------------------
    # RUN A — BASE CASE
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  [{arch_label}] RUN A — BASE CASE")
    print("  · No augmentation | Uniform weights")
    print("  · CE loss | Backbone fully frozen")
    print("=" * 60)

    bb_A, _  = load_fresh_backbone(arch_key)
    clf_A    = build_classifier(feat_dim, num_classes)
    ce_A     = make_crossentropy()
    ck_A_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runA_clf.weights.h5')
    ck_A_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runA_bb.pt')

    tg_A = FeatureGenerator(TRAIN_DIR, class_indices, bb_A,
                             BATCH_SIZE, IMG_SIZE, NO_AUG, True)
    vg_A = FeatureGenerator(VALID_DIR, class_indices, bb_A,
                             BATCH_SIZE, IMG_SIZE, NO_AUG, False)
    freeze_all(bb_A)

    hA = keras_fit_stage(clf_A, bb_A, tg_A, vg_A,
                         ce_A, UNIFORM_WEIGHTS, BASE_EPOCHS, INIT_LR,
                         ck_A_k, ck_A_pt, f'{arch_label} RUN A')

    clf_A.load_weights(ck_A_k)
    y_true_A, y_pred_A = evaluate(clf_A, bb_A, vg_A)
    arch_metrics['A']  = compute_metrics(y_true_A, y_pred_A)
    arch_runs['A']     = (bb_A, clf_A, vg_A)
    print(f"\n  [{arch_label} RUN A] Classification Report:")
    print(classification_report(y_true_A, y_pred_A,
          target_names=class_names, zero_division=0))

    # ----------------------------------------------------------
    # RUN B — UPDATED BASE (progressive unfreezing, no mitigation)
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  [{arch_label}] RUN B — UPDATED BASE")
    print("  · No augmentation | Uniform weights")
    print("  · CE loss | Progressive 3-stage fine-tuning")
    print("=" * 60)

    bb_B, _  = load_fresh_backbone(arch_key)
    clf_B    = build_classifier(feat_dim, num_classes)
    ce_B     = make_crossentropy()
    ck_B_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runB_clf.weights.h5')
    ck_B_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runB_bb.pt')

    tg_B = FeatureGenerator(TRAIN_DIR, class_indices, bb_B,
                             BATCH_SIZE, IMG_SIZE, NO_AUG, True)
    vg_B = FeatureGenerator(VALID_DIR, class_indices, bb_B,
                             BATCH_SIZE, IMG_SIZE, NO_AUG, False)

    freeze_all(bb_B)
    hB1 = keras_fit_stage(clf_B, bb_B, tg_B, vg_B,
                          ce_B, UNIFORM_WEIGHTS, FREEZE_EPOCHS, INIT_LR,
                          ck_B_k, ck_B_pt, f'{arch_label} RUN B S1')

    unfreeze_last_stages(bb_B, arch_key)
    hB2 = manual_stage(clf_B, bb_B, tg_B, vg_B, ce_B,
                        PARTIAL_EPOCHS, MID_LR, MID_LR/5,
                        ck_B_k, ck_B_pt, f'{arch_label} RUN B S2',
                        use_vig=False)

    unfreeze_all(bb_B)
    hB3 = manual_stage(clf_B, bb_B, tg_B, vg_B, ce_B,
                        FULL_EPOCHS, FINAL_LR, FINAL_LR/5,
                        ck_B_k, ck_B_pt, f'{arch_label} RUN B S3',
                        use_vig=False)

    clf_B.load_weights(ck_B_k)
    bb_B.load_state_dict(torch.load(ck_B_pt, map_location=DEVICE))
    y_true_B, y_pred_B = evaluate(clf_B, bb_B, vg_B)
    arch_metrics['B']  = compute_metrics(y_true_B, y_pred_B)
    arch_runs['B']     = (bb_B, clf_B, vg_B)
    print(f"\n  [{arch_label} RUN B] Classification Report:")
    print(classification_report(y_true_B, y_pred_B,
          target_names=class_names, zero_division=0))

    # ----------------------------------------------------------
    # RUN C — ViG-BIAS MITIGATED (FER-adapted)
    # ----------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"  [{arch_label}] RUN C — ViG-BIAS MITIGATED")
    print("  · Soft ViG blend aug  (α=0.6, no pixel destruction)")
    print("  · Saliency-Driven Loss (focal + conservative edge penalty)")
    print("  · Balanced class weights")
    print("  · Progressive 3-stage fine-tuning")
    print("  · Saliency cache built once after stage 1 (stable maps)")
    print("=" * 60)

    bb_C, _  = load_fresh_backbone(arch_key)
    clf_C    = build_classifier(feat_dim, num_classes)
    ck_C_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runC_clf.weights.h5')
    ck_C_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runC_bb.pt')

    # Stage 1 generator: no cache yet — falls back to live saliency
    # (stage 1 backbone is frozen so maps are stable enough for blending)
    vig_tg_C = ViGFeatureGenerator(
        TRAIN_DIR, class_indices, bb_C, arch_key,
        BATCH_SIZE, IMG_SIZE, shuffle=True,
        saliency_cache=None)

    # Standard generator for validation (no augmentation, no masking)
    vg_C = FeatureGenerator(VALID_DIR, class_indices, bb_C,
                             BATCH_SIZE, IMG_SIZE, NO_AUG, False)

    # Balanced class weights
    cw_c       = class_weight.compute_class_weight(
        'balanced', classes=np.unique(vig_tg_C.classes),
        y=vig_tg_C.classes)
    bw_c       = dict(enumerate(cw_c))
    vig_loss_c = make_vig_saliency_loss(cw_c)
    print(f"\n  Class weights: "
          f"{ {class_names[k]: round(v,3) for k,v in bw_c.items()} }")

    # Stage 1: frozen backbone + ViG saliency loss
    freeze_all(bb_C)
    hC1 = vig_stage1(clf_C, bb_C, vig_tg_C, vg_C,
                     vig_loss_c, bw_c, FREEZE_EPOCHS, INIT_LR,
                     ck_C_k, ck_C_pt, f'{arch_label} RUN C S1')

    # FIX 1: Build saliency cache AFTER stage 1 using the now-stable
    
    print(f"\n  Stage 1 complete — building saliency cache...")
    sal_cache = build_saliency_cache(
        bb_C, vig_tg_C.samples, arch_key, IMG_SIZE)

    # Rebuild generator with populated cache for stages 2 & 3
    vig_tg_C = ViGFeatureGenerator(
        TRAIN_DIR, class_indices, bb_C, arch_key,
        BATCH_SIZE, IMG_SIZE, shuffle=True,
        saliency_cache=sal_cache)

    # Stage 2: last stages unfrozen + cached ViG
    unfreeze_last_stages(bb_C, arch_key)
    hC2 = manual_stage(clf_C, bb_C, vig_tg_C, vg_C, vig_loss_c,
                        PARTIAL_EPOCHS, MID_LR, MID_LR/5,
                        ck_C_k, ck_C_pt, f'{arch_label} RUN C S2',
                        use_vig=True)

    # Stage 3: full backbone + cached ViG
    unfreeze_all(bb_C)
    hC3 = manual_stage(clf_C, bb_C, vig_tg_C, vg_C, vig_loss_c,
                        FULL_EPOCHS, FINAL_LR, FINAL_LR/5,
                        ck_C_k, ck_C_pt, f'{arch_label} RUN C S3',
                        use_vig=True)

    clf_C.load_weights(ck_C_k)
    bb_C.load_state_dict(torch.load(ck_C_pt, map_location=DEVICE))
    y_true_C, y_pred_C = evaluate(clf_C, bb_C, vg_C)
    arch_metrics['C']  = compute_metrics(y_true_C, y_pred_C)
    arch_runs['C']     = (bb_C, clf_C, vg_C)
    print(f"\n  [{arch_label} RUN C] Classification Report:")
    print(classification_report(y_true_C, y_pred_C,
          target_names=class_names, zero_division=0))

    # ----------------------------------------------------------
    # Per-architecture 3-run comparison table
    # ----------------------------------------------------------
    mA,mB,mC = arch_metrics['A'], arch_metrics['B'], arch_metrics['C']
    print("\n" + "=" * 70)
    print(f"  [{arch_label}] ABLATION COMPARISON")
    print("=" * 70)
    print(f"  {'Metric':<22} {'Run A (Base)':>13} "
          f"{'Run B (Prog)':>13} {'Run C (ViG)':>13}")
    print("  " + "-" * 64)
    for key in mA:
        a,b,c = mA[key],mB[key],mC[key]
        db,dc = b-a, c-b
        ab = '▲' if db>0 else('▼' if db<0 else'—')
        ac = '▲' if dc>0 else('▼' if dc<0 else'—')
        print(f"  {key:<22} {a:>13.4f} "
              f"{b:>10.4f}{ab}{abs(db):.3f} "
              f"{c:>10.4f}{ac}{abs(dc):.3f}")
    print("=" * 70)

    # ----------------------------------------------------------
    # Per-class F1 bar chart
    # ----------------------------------------------------------
    f1_A = f1_score(y_true_A, y_pred_A, average=None, zero_division=0)
    f1_B = f1_score(y_true_B, y_pred_B, average=None, zero_division=0)
    f1_C = f1_score(y_true_C, y_pred_C, average=None, zero_division=0)
    x, w = np.arange(num_classes), 0.25

    fig, ax = plt.subplots(figsize=(max(10, num_classes*1.8), 5))
    bA_ = ax.bar(x-w, f1_A, w, label='Run A — Base',
                 color='steelblue', alpha=0.85)
    bB_ = ax.bar(x,   f1_B, w, label='Run B — Prog CE',
                 color='darkorange', alpha=0.85)
    bC_ = ax.bar(x+w, f1_C, w, label='Run C — ViG Mitigated',
                 color='tomato', alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_ylabel('F1 Score')
    ax.set_title(f'Per-class F1 [{arch_label}] — 3-Run ViG Ablation')
    ax.set_ylim(0, 1.1); ax.legend(); ax.grid(axis='y', alpha=0.3)
    for bars, col in [(bA_,'steelblue'),(bB_,'darkorange'),(bC_,'tomato')]:
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f'{bar.get_height():.2f}',
                    ha='center', va='bottom', fontsize=7, color=col)
    plt.tight_layout(); plt.show()

    # Confusion matrices
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for ax,yt,yp,title in zip(
            axes,
            [y_true_A, y_true_B, y_true_C],
            [y_pred_A, y_pred_B, y_pred_C],
            ['Run A — Base\n(frozen, CE)',
             'Run B — Progressive\n(CE, no mitigation)',
             'Run C — ViG Mitigated\n(saliency loss + masked aug)']):
        sns.heatmap(confusion_matrix(yt,yp), annot=True, fmt='d',
                    cmap='viridis', xticklabels=class_names,
                    yticklabels=class_names, ax=ax)
        ax.set_title(title, fontsize=11)
        ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
    plt.suptitle(f'Confusion Matrices [{arch_label}] ({PLATFORM})',
                 fontsize=13, y=1.01)
    plt.tight_layout(); plt.show()

    # Training curves
    plot_run_curves([hA], [],
        f'[{arch_label}] Run A — Base', 'steelblue')
    plot_run_curves([hB1,hB2,hB3],
        [len(hB1.history['accuracy']),
         len(hB1.history['accuracy'])+len(hB2['accuracy'])],
        f'[{arch_label}] Run B — Progressive CE', 'darkorange')
    plot_run_curves([hC1,hC2,hC3],
        [len(hC1['accuracy']),
         len(hC1['accuracy'])+len(hC2['accuracy'])],
        f'[{arch_label}] Run C — ViG Mitigated', 'tomato')

    # Grad-CAM audit
    display_triple_gradcam(arch_runs, arch_key, samples_per_class=2)

    # Save results for cross-arch comparison
    all_arch_results[arch_key] = {
        'metrics': arch_metrics,
        'y_true' : {'A':y_true_A,'B':y_true_B,'C':y_true_C},
        'y_pred' : {'A':y_pred_A,'B':y_pred_B,'C':y_pred_C},
        'label'  : arch_label,
    }

    # Free GPU memory before next architecture
    del bb_A, bb_B, bb_C
    gc.collect()
    if HAS_GPU: torch.cuda.empty_cache()

# ================================================================
# STEP 18 — Cross-Architecture Comparison
# ================================================================
print("\n\n" + "█" * 70)
print("  CROSS-ARCHITECTURE COMPARISON — Swin-Tiny vs DenseNet-121")
print("  Each column shows metric value for that architecture.")
print("█" * 70)

metric_keys = list(list(all_arch_results.values())[0]['metrics']['A'].keys())
run_info    = {'A':'Run A (Base)','B':'Run B (Prog)','C':'Run C (ViG)'}

for rk, rname in run_info.items():
    print(f"\n  {rname}")
    print(f"  {'Metric':<22}", end='')
    for ak in ARCHS_TO_RUN:
        print(f"  {all_arch_results[ak]['label']:>24}", end='')
    print()
    print("  " + "-" * (22 + 27*len(ARCHS_TO_RUN)))
    for mk in metric_keys:
        print(f"  {mk:<22}", end='')
        for ak in ARCHS_TO_RUN:
            v = all_arch_results[ak]['metrics'][rk][mk]
            print(f"  {v:>24.4f}", end='')
        print()

# Cross-arch grouped bar charts
arch_colors = {'swin':'steelblue', 'densenet':'tomato'}
run_keys    = ['A','B','C']
run_names   = ['Base (A)','Prog CE (B)','ViG Mitig (C)']
x     = np.arange(len(run_keys))
width = 0.35

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Cross-Architecture: Swin-Tiny vs DenseNet-121', fontsize=13)

for ax, metric_key in zip(axes, ['macro_f1', 'balanced_accuracy']):
    for i, (ak, info) in enumerate(all_arch_results.items()):
        vals   = [info['metrics'][rk][metric_key] for rk in run_keys]
        offset = (i - len(ARCHS_TO_RUN)/2 + 0.5) * width
        bars   = ax.bar(x+offset, vals, width,
                        label=info['label'],
                        color=arch_colors.get(ak,'gray'), alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x()+bar.get_width()/2,
                    bar.get_height()+0.005,
                    f'{bar.get_height():.3f}',
                    ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(run_names)
    ax.set_ylabel(metric_key.replace('_',' ').title())
    ax.set_title(metric_key.replace('_',' ').title())
    ax.set_ylim(0,1.1); ax.legend(); ax.grid(axis='y', alpha=0.3)

plt.tight_layout(); plt.show()
print(f"\n  All checkpoints saved to: {OUTPUT_DIR}")


# ----------------------------------------------------------------
# STEP 0 — Install dependencies
# ----------------------------------------------------------------
import subprocess, sys

def pip_install(pkg):
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

for pkg, mod in [('timm','timm'), ('albumentations','albumentations'),
                 ('opencv-python','cv2')]:
    try: __import__(mod)
    except ImportError: pip_install(pkg)

# ----------------------------------------------------------------
# STEP 1 — Imports & Environment Detection
# ----------------------------------------------------------------
import os, gc, sys, socket
import numpy as np
import cv2
import torch
import torch.nn as nn
import timm
import albumentations as A
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (classification_report, confusion_matrix,
                             balanced_accuracy_score, f1_score)
from sklearn.utils import class_weight

# ---- Platform ----
IS_KAGGLE = os.path.exists('/kaggle/working')
IS_COLAB  = 'google.colab' in sys.modules or os.path.exists('/content')
PLATFORM  = 'Kaggle' if IS_KAGGLE else ('Colab' if IS_COLAB else 'Local')

# ---- Internet ----
def has_internet(host='8.8.8.8', port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except Exception:
        return False

INTERNET = has_internet()

# ---- GPU ----
DEVICE   = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
HAS_GPU  = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if HAS_GPU else 'CPU only'

print("=" * 60)
print(f"  Platform  : {PLATFORM}")
print(f"  Internet  : {'YES' if INTERNET else 'NO — pretrained=False'}")
print(f"  Device    : {DEVICE}  ({GPU_NAME})")
print(f"  TensorFlow: {tf.__version__}")
print(f"  PyTorch   : {torch.__version__}")
print(f"  timm      : {timm.__version__}")
print("=" * 60)

if not HAS_GPU:
    print("\n  WARNING: No GPU detected — training will be very slow.")
    print(f"  {'Kaggle → Settings → Accelerator → GPU T4' if IS_KAGGLE else 'Colab → Runtime → Change runtime type → T4 GPU'}")

# ----------------------------------------------------------------
# STEP 2 — Dataset Path Resolution
# ----------------------------------------------------------------
KAGGLE_INPUT_DIR = '/kaggle/input/datasets/rajasreechaiti/ferac-dataset/FERAC Dataset'
TRAIN_DIR = os.path.join(KAGGLE_INPUT_DIR, 'train')
VALID_DIR = os.path.join(KAGGLE_INPUT_DIR, 'test')

# Auto-detect folder name if case differs
if not os.path.exists(TRAIN_DIR):
    for folder in os.listdir('/kaggle/input'):
        if 'ferac' in folder.lower():
            TRAIN_DIR = f'/kaggle/input/{folder}/train'
            VALID_DIR = f'/kaggle/input/{folder}/test'
            print(f"Found dataset at: {TRAIN_DIR}")
            break


OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else '/content'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ----------------------------------------------------------------
# STEP 3 — Hyperparameters & Architecture Config
# ----------------------------------------------------------------
IMG_SIZE   = 224
PRETRAINED = INTERNET

# Batch size: hybrid loads TWO backbones simultaneously → halve batch
# to stay within T4 16GB VRAM budget
BATCH_SIZE      = 4 if HAS_GPU else 2
SOLO_BATCH_SIZE = 8 if HAS_GPU else 4   # individual models use larger batch

# Feature dimensions — must match timm model outputs exactly
DENSENET_DIM = 1024   # densenet121 with num_classes=0 → (B, 1024)
SWIN_DIM     = 768    # swin_tiny   with num_classes=0 → (B, 768)
HYBRID_DIM   = DENSENET_DIM + SWIN_DIM   # 1792 — simple concat, no conflict

# Progressive training epochs
FREEZE_EPOCHS  = 10   # Stage 1: head only
PARTIAL_EPOCHS = 10   # Stage 2: last stages unfrozen
FULL_EPOCHS    = 10   # Stage 3: full fine-tune

INIT_LR  = 1e-3
MID_LR   = 5e-5
FINAL_LR = 1e-5

# ImageNet normalization — identical for both backbones
TIMM_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
TIMM_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def normalize_timm(img_uint8):
    return (img_uint8.astype(np.float32) / 255.0 - TIMM_MEAN) / TIMM_STD

if not PRETRAINED:
    print("\n  WARNING: Offline — backbones load WITHOUT pretrained weights.")

print(f"\n  Hybrid feat dim : {HYBRID_DIM} = {DENSENET_DIM} (DenseNet) + {SWIN_DIM} (Swin)")
print(f"  Batch (hybrid)  : {BATCH_SIZE}")
print(f"  Batch (solo)    : {SOLO_BATCH_SIZE}")

# ================================================================
# STEP 4 — Augmentation & Loss
# ================================================================
FULL_AUG = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.3),
    A.Rotate(limit=20, p=0.4),
    A.CoarseDropout(
        num_holes_range=(4, 8),
        hole_height_range=(0.1, 0.2),
        hole_width_range=(0.1, 0.2),
        p=0.5),
    A.Blur(blur_limit=3, p=0.3),
])

def make_focal_loss(weights_array, gamma=2.0):
    """Weighted focal loss — handles FERAC class imbalance."""
    wt = tf.constant(weights_array, dtype=tf.float32)
    def focal_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        ce     = -y_true * tf.math.log(y_pred)
        w      = tf.reduce_sum(wt * y_true, axis=1, keepdims=True)
        focal  = tf.pow(1.0 - y_pred, gamma)
        return tf.reduce_mean(tf.reduce_sum(w * focal * ce, axis=1))
    focal_loss.__name__ = 'focal_loss'
    return focal_loss

# ================================================================
# STEP 5 — Backbone Loaders
#
# Each loader returns a fresh model to avoid weight bleed between
# solo and hybrid experiments.
# ================================================================
def load_densenet(pretrained=PRETRAINED):
    """
    DenseNet-121 backbone.
    num_classes=0 → removes classifier, outputs (B, 1024) via global avg pool.
    """
    model = timm.create_model(
        'densenet121.tv_in1k', pretrained=pretrained, num_classes=0)
    model = model.to(DEVICE).eval()
    # Verify output dimension
    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
        out   = model(dummy)
        assert out.shape[1] == DENSENET_DIM, \
            f"DenseNet dim mismatch: expected {DENSENET_DIM}, got {out.shape[1]}"
    print(f"  DenseNet-121 loaded | out={DENSENET_DIM} | pretrained={pretrained}")
    return model


def load_swin(pretrained=PRETRAINED):
    """
    Swin-Tiny backbone.
    num_classes=0 → removes head, outputs (B, 768) via global avg pool.
    """
    model = timm.create_model(
        'swin_tiny_patch4_window7_224.ms_in22k_ft_in1k',
        pretrained=pretrained, num_classes=0)
    model = model.to(DEVICE).eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
        out   = model(dummy)
        assert out.shape[1] == SWIN_DIM, \
            f"Swin dim mismatch: expected {SWIN_DIM}, got {out.shape[1]}"
    print(f"  Swin-Tiny loaded    | out={SWIN_DIM} | pretrained={pretrained}")
    return model

# ================================================================
# STEP 6 — Hybrid Backbone (PyTorch module)
#
# Wraps both backbones into a single nn.Module so they can be
# jointly frozen/unfrozen and optimised with one AdamW call.
#
# Forward pass:
#   x (B,3,H,W)
#   → densenet(x) → f_cnn   (B, 1024)
#   → swin(x)     → f_trans (B, 768)
#   → concat      → f_fused (B, 1792)
#
# No projection layers needed — raw concatenation of global-pooled
# feature vectors is sufficient and avoids additional parameters
# that could overfit on the small FERAC dataset.
# ================================================================
class HybridBackbone(nn.Module):
    def __init__(self, densenet, swin):
        super().__init__()
        self.densenet = densenet
        self.swin     = swin

    def forward(self, x):
        f_cnn   = self.densenet(x)   # (B, 1024)
        f_trans = self.swin(x)       # (B, 768)
        return torch.cat([f_cnn, f_trans], dim=1)   # (B, 1792)

    def named_cnn_parameters(self):
        return self.densenet.named_parameters()

    def named_swin_parameters(self):
        return self.swin.named_parameters()


def load_hybrid_backbone():
    d = load_densenet()
    s = load_swin()
    h = HybridBackbone(d, s).to(DEVICE)
    # Verify fused output shape
    with torch.no_grad():
        dummy = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE).to(DEVICE)
        out   = h(dummy)
        assert out.shape[1] == HYBRID_DIM, \
            f"Hybrid dim mismatch: expected {HYBRID_DIM}, got {out.shape[1]}"
    print(f"  Hybrid backbone     | out={HYBRID_DIM} ({DENSENET_DIM}+{SWIN_DIM})")
    return h

# ================================================================
# STEP 7 — Backbone Freeze Helpers
#
# Three levels per backbone type:
#   freeze_all        — all params frozen (Stage 1)
#   unfreeze_last     — only last CNN block + last Swin stage (Stage 2)
#   unfreeze_all      — everything trainable (Stage 3)
#
# For the hybrid, both sub-backbones are treated together but their
# stage2 layer names differ — handled separately.
# ================================================================
DENSENET_STAGE2_KEYS = ['features.denseblock4', 'features.norm5',
                         'features.transition3']
SWIN_STAGE2_KEYS     = ['layers.2', 'layers.3', 'norm']


def freeze_backbone(backbone):
    """Freeze all parameters in backbone (HybridBackbone or plain model)."""
    for p in backbone.parameters():
        p.requires_grad = False
    print("  [Freeze] All params frozen.")


def unfreeze_last_stages(backbone, mode):
    """
    mode = 'densenet' | 'swin' | 'hybrid'
    Freezes all then selectively unfreezes the last feature stage(s).
    """
    freeze_backbone(backbone)

    if mode == 'densenet':
        keys = DENSENET_STAGE2_KEYS
        for name, p in backbone.named_parameters():
            if any(name.startswith(k) for k in keys):
                p.requires_grad = True

    elif mode == 'swin':
        keys = SWIN_STAGE2_KEYS
        for name, p in backbone.named_parameters():
            if any(name.startswith(k) for k in keys):
                p.requires_grad = True

    elif mode == 'hybrid':
        # DenseNet portion: prefix is 'densenet.*'
        for name, p in backbone.named_parameters():
            bare = name.split('.', 1)[1] if '.' in name else name
            sub  = name.split('.')[0]   # 'densenet' or 'swin'
            if sub == 'densenet' and any(
                    bare.startswith(k) for k in DENSENET_STAGE2_KEYS):
                p.requires_grad = True
            elif sub == 'swin' and any(
                    bare.startswith(k) for k in SWIN_STAGE2_KEYS):
                p.requires_grad = True

    n = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"  [Freeze] Stage 2 unfrozen: {n:,} params ({mode}).")


def unfreeze_backbone(backbone):
    for p in backbone.parameters():
        p.requires_grad = True
    n = sum(p.numel() for p in backbone.parameters())
    print(f"  [Freeze] Full backbone: {n:,} params.")


def make_pt_optimizer(backbone, lr):
    trainable = [p for p in backbone.parameters() if p.requires_grad]
    return (torch.optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
            if trainable else None)

# ================================================================
# STEP 8 — Classifier Head Builder
#
# Input dimension is parameterised so the SAME function works for:
#   Solo DenseNet : feat_dim = 1024
#   Solo Swin     : feat_dim = 768
#   Hybrid        : feat_dim = 1792
#
# Head depth scales with input richness:
#   Solo:   1024/768 → 512 → 256 → num_classes
#   Hybrid: 1792 → 1024 → 512 → 256 → num_classes (extra bottleneck)
# ================================================================
def build_head(feat_dim, num_classes, dropout=0.4):
    """
    Build a classification head that works for any feat_dim.
    An extra Dense(1024) bottleneck is added automatically for
    the hybrid (feat_dim=1792) to compress before the shared layers.
    """
    model_layers = [
        layers.Input(shape=(feat_dim,)),
        layers.LayerNormalization(),
    ]
    if feat_dim > 1400:   # hybrid only
        model_layers += [
            layers.Dense(1024, activation='gelu'),
            layers.Dropout(dropout),
        ]
    model_layers += [
        layers.Dense(512, activation='gelu'),
        layers.Dropout(dropout),
        layers.Dense(256, activation='gelu'),
        layers.Dropout(dropout / 2),
        layers.Dense(num_classes, activation='softmax'),
    ]
    return keras.Sequential(model_layers, name='ferac_head')

# ================================================================
# STEP 9 — Data Generators
#
# ImageDataGenerator: loads images, applies augmentation,
# runs the PyTorch backbone(s) to extract features,
# returns (features, one-hot labels) for Keras head.
#
# Works for solo and hybrid:
#   Solo    : backbone is a single timm model
#   Hybrid  : backbone is HybridBackbone — same interface
# ================================================================
class FeatureGenerator(keras.utils.Sequence):
    def __init__(self, directory, class_indices, backbone,
                 batch_size, img_size, augment=False, shuffle=True):
        self.batch_size    = batch_size
        self.img_size      = img_size
        self.augment       = augment
        self.shuffle       = shuffle
        self.class_indices = class_indices
        self.num_classes   = len(class_indices)
        self.backbone      = backbone

        self.samples = []
        for cls, idx in class_indices.items():
            cls_dir = os.path.join(directory, cls)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png')):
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
        if self.shuffle: np.random.shuffle(self.indices)

    @property
    def classes(self):
        return np.array([s[1] for s in self.samples])

    def _read(self, fpath):
        img = cv2.imread(fpath)
        if img is None: return None
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return cv2.resize(img, (self.img_size, self.img_size))

    def __getitem__(self, idx):
        idxs = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        imgs, labels = [], []
        for i in idxs:
            fpath, label = self.samples[i]
            img = self._read(fpath)
            if img is None: continue
            if self.augment:
                img = FULL_AUG(image=img)['image']
            imgs.append(normalize_timm(img))
            labels.append(label)

        imgs_np = np.stack(imgs, axis=0)                    # (B,H,W,C)
        imgs_pt = torch.from_numpy(
            imgs_np.transpose(0,3,1,2)).float().to(DEVICE)  # (B,C,H,W)

        with torch.no_grad():
            feats = self.backbone(imgs_pt)                   # (B, feat_dim)

        return (feats.cpu().numpy(),
                keras.utils.to_categorical(labels, self.num_classes))

# ================================================================
# STEP 10 — Training Routines
#
# Stage 1: backbone frozen → standard Keras .fit()
# Stages 2,3: backbone partially/fully unfrozen → manual loop
#             GradientTape persistent=True fix applied throughout
# ================================================================

def _raw_batch(generator, step):
    """Re-read augmented images for the manual backbone training loop."""
    idxs = generator.indices[
        step*generator.batch_size:(step+1)*generator.batch_size]
    imgs, labels = [], []
    for i in idxs:
        fpath, label = generator.samples[i]
        img = cv2.imread(fpath)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (generator.img_size, generator.img_size))
        if generator.augment:
            img = FULL_AUG(image=img)['image']
        imgs.append(normalize_timm(img))
        labels.append(label)
    return (np.stack(imgs, axis=0),
            keras.utils.to_categorical(labels, generator.num_classes))


def stage1_frozen(head, backbone, train_gen, valid_gen,
                  loss_fn, class_weights_dict,
                  epochs, lr, ckpt_keras, ckpt_pt, label):
    """Stage 1: backbone fully frozen → pure Keras .fit()."""
    backbone.eval()
    head.compile(optimizer=keras.optimizers.Adam(lr),
                 loss=loss_fn, metrics=['accuracy'])
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(
            ckpt_keras, save_best_only=True,
            monitor='val_loss', save_weights_only=True),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=3, verbose=1),
    ]
    print(f"\n  [{label}] Stage 1 — frozen backbone | epochs={epochs} LR={lr}")
    return head.fit(train_gen, validation_data=valid_gen,
                    epochs=epochs, callbacks=callbacks,
                    class_weight=class_weights_dict)


def stage_unfrozen(head, backbone, train_gen, valid_gen,
                   loss_fn, epochs, keras_lr, pt_lr,
                   ckpt_keras, ckpt_pt, label):
    """
    Stages 2 & 3: backbone partially/fully unfrozen.
    Manual loop: forward through backbone (PT) → head (Keras) →
    gradients for both via persistent GradientTape.
    """
    backbone.train()
    keras_opt = keras.optimizers.Adam(keras_lr)
    head.compile(optimizer=keras_opt, loss=loss_fn, metrics=['accuracy'])
    pt_opt = make_pt_optimizer(backbone, pt_lr)

    best_val, patience_ctr, patience = np.inf, 0, 5
    hist = {'loss':[],'accuracy':[],'val_loss':[],'val_accuracy':[]}

    for epoch in range(epochs):
        print(f"\n  [{label}] Epoch {epoch+1}/{epochs}")
        t_loss, t_acc = [], []
        train_gen.on_epoch_end()

        for step in range(len(train_gen)):
            imgs_np, labels_oh = _raw_batch(train_gen, step)
            imgs_pt   = torch.from_numpy(
                imgs_np.transpose(0,3,1,2)).float().to(DEVICE)
            labels_tf = tf.constant(labels_oh, dtype=tf.float32)

            if pt_opt: pt_opt.zero_grad()

            feats_pt  = backbone(imgs_pt)
            feats_var = tf.Variable(
                feats_pt.detach().cpu().numpy(), dtype=tf.float32)

            # persistent=True: two .gradient() calls allowed
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(feats_var)
                preds    = head(feats_var, training=True)
                loss_val = loss_fn(labels_tf, preds)

            # Update Keras head
            keras_grads = tape.gradient(loss_val, head.trainable_variables)
            keras_opt.apply_gradients(
                zip(keras_grads, head.trainable_variables))

            # Update backbone via chain rule
            if pt_opt:
                feat_grads = tape.gradient(loss_val, feats_var)
                if feat_grads is not None:
                    feats_pt.backward(
                        torch.from_numpy(
                            feat_grads.numpy()).float().to(DEVICE))
                    pt_opt.step()

            del tape

            acc = np.mean(
                np.argmax(preds.numpy(),1) == np.argmax(labels_oh,1))
            t_loss.append(float(loss_val)); t_acc.append(acc)

            if step % 50 == 0:
                print(f"    step {step}/{len(train_gen)} | "
                      f"loss={np.mean(t_loss):.4f} "
                      f"acc={np.mean(t_acc):.4f}", end='\r')

        # Validation
        backbone.eval()
        v_loss, v_acc = [], []
        for step in range(len(valid_gen)):
            f_np, l_oh = valid_gen[step]
            p  = head(tf.constant(f_np, dtype=tf.float32), training=False)
            vl = loss_fn(tf.constant(l_oh, dtype=tf.float32), p)
            v_loss.append(float(vl))
            v_acc.append(np.mean(
                np.argmax(p.numpy(),1) == np.argmax(l_oh,1)))
        backbone.train()

        el, ea = np.mean(t_loss), np.mean(t_acc)
        vl, va = np.mean(v_loss), np.mean(v_acc)
        hist['loss'].append(el);      hist['accuracy'].append(ea)
        hist['val_loss'].append(vl);  hist['val_accuracy'].append(va)
        print(f"\n    loss={el:.4f} acc={ea:.4f} | "
              f"val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val:
            best_val = vl
            head.save_weights(ckpt_keras)
            torch.save(backbone.state_dict(), ckpt_pt)
            patience_ctr = 0; print("    ✓ Best weights saved")
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"    Early stopping at epoch {epoch+1}"); break

    return hist

# ================================================================
# STEP 11 — Full 3-Stage Training Runner
# Wraps stages 1→2→3 into a single callable per experiment.
# ================================================================
def run_experiment(label, backbone, mode, feat_dim,
                   train_dir, valid_dir,
                   class_indices, class_names, num_classes,
                   batch_size, ckpt_prefix):
    """
    Runs all 3 progressive fine-tuning stages for one experiment.
    Returns (head, backbone, y_true, y_pred, histories).

    mode: 'densenet' | 'swin' | 'hybrid'
    """
    ckpt_keras = os.path.join(OUTPUT_DIR, f'{ckpt_prefix}_head.weights.h5')
    ckpt_pt    = os.path.join(OUTPUT_DIR, f'{ckpt_prefix}_backbone.pt')

    # Build head (auto-adds bottleneck for hybrid feat_dim=1792)
    head = build_head(feat_dim, num_classes)
    head.summary()

    # Compute balanced class weights from training set
    train_gen_cw = FeatureGenerator(
        train_dir, class_indices, backbone,
        batch_size, IMG_SIZE, augment=True, shuffle=False)
    cw  = class_weight.compute_class_weight(
        'balanced', classes=np.unique(train_gen_cw.classes),
        y=train_gen_cw.classes)
    cw_dict = dict(enumerate(cw))
    loss_fn = make_focal_loss(cw)
    print(f"\n  [{label}] Class weights: "
          f"{ {class_names[k]: round(v,3) for k,v in cw_dict.items()} }")

    # Build train/valid generators
    train_gen = FeatureGenerator(
        train_dir, class_indices, backbone,
        batch_size, IMG_SIZE, augment=True, shuffle=True)
    valid_gen = FeatureGenerator(
        valid_dir, class_indices, backbone,
        batch_size, IMG_SIZE, augment=False, shuffle=False)

    # ---- Stage 1: frozen backbone ----
    freeze_backbone(backbone)
    h1 = stage1_frozen(head, backbone, train_gen, valid_gen,
                       loss_fn, cw_dict,
                       FREEZE_EPOCHS, INIT_LR,
                       ckpt_keras, ckpt_pt, f'{label} S1')

    # ---- Stage 2: last stages unfrozen ----
    unfreeze_last_stages(backbone, mode)
    h2 = stage_unfrozen(head, backbone, train_gen, valid_gen,
                         loss_fn,
                         PARTIAL_EPOCHS, MID_LR, MID_LR/5,
                         ckpt_keras, ckpt_pt, f'{label} S2')

    # ---- Stage 3: full backbone ----
    unfreeze_backbone(backbone)
    h3 = stage_unfrozen(head, backbone, train_gen, valid_gen,
                         loss_fn,
                         FULL_EPOCHS, FINAL_LR, FINAL_LR/5,
                         ckpt_keras, ckpt_pt, f'{label} S3')

    # ---- Evaluate ----
    print(f"\n  [{label}] Loading best weights for evaluation...")
    head.load_weights(ckpt_keras)
    backbone.load_state_dict(
        torch.load(ckpt_pt, map_location=DEVICE))
    backbone.eval()

    all_preds, all_trues = [], []
    for step in range(len(valid_gen)):
        f_np, l_oh = valid_gen[step]
        p = head(tf.constant(f_np, dtype=tf.float32),
                  training=False).numpy()
        all_preds.extend(np.argmax(p, 1))
        all_trues.extend(np.argmax(l_oh, 1))

    y_true = np.array(all_trues)
    y_pred = np.array(all_preds)

    print(f"\n  [{label}] Classification Report:")
    print(classification_report(y_true, y_pred,
          target_names=class_names, zero_division=0))

    return head, backbone, y_true, y_pred, (h1, h2, h3)

# ================================================================
# STEP 12 — Grad-CAM Utilities (for hybrid audit)
#
# For the hybrid, Grad-CAM is computed on BOTH sub-backbones
# separately so we can see what each branch attends to.
# ================================================================
def _get_hook_module(backbone, dotted_path):
    module = backbone
    for part in dotted_path.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def compute_gradcam_single(backbone, head, img_norm, hook_path):
    """
    Grad-CAM for a single backbone (DenseNet or Swin branch).
    hook_path: dotted path to the target layer within the backbone.
    Works even when backbone is wrapped inside HybridBackbone.
    """
    activations, gradients = {}, {}
    def fwd(m, i, o): activations['f'] = o
    def bwd(m, gi, go): gradients['f'] = go[0]

    target = _get_hook_module(backbone, hook_path)
    hf = target.register_forward_hook(fwd)
    hb = target.register_full_backward_hook(bwd)

    backbone.eval(); backbone.zero_grad()

    with torch.enable_grad():
        img_pt = torch.from_numpy(
            img_norm.transpose(2,0,1)[np.newaxis]).float().to(DEVICE)
        img_pt.requires_grad_(True)
        feats_pt = backbone(img_pt)
        logits   = head(
            tf.constant(feats_pt.detach().cpu().numpy(), dtype=tf.float32),
            training=False)
        feats_pt[0].sum().backward()

    hf.remove(); hb.remove()

    act = activations['f'].detach().cpu().numpy()[0]
    grd = gradients['f'].detach().cpu().numpy()[0]

    # Normalise layout → (H, W, C) for both NHWC (Swin) and NCHW (DenseNet)
    if act.ndim == 3 and act.shape[0] != act.shape[1]:
        act = act.transpose(1,2,0); grd = grd.transpose(1,2,0)

    w   = grd.mean(axis=(0,1))
    cam = np.maximum((act*w).sum(axis=-1), 0)
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, int(np.argmax(logits.numpy()))


def compute_gradcam_for_model(backbone, head, img_norm, mode):
    """
    Returns a dict of CAM arrays keyed by branch name.
    Solo:   {'main': cam}
    Hybrid: {'densenet': cam_cnn, 'swin': cam_swin}
    """
    if mode == 'densenet':
        cam, pred = compute_gradcam_single(
            backbone, head, img_norm,
            'features.denseblock4')
        return {'DenseNet': cam}, pred

    elif mode == 'swin':
        cam, pred = compute_gradcam_single(
            backbone, head, img_norm,
            'layers.3')
        return {'Swin': cam}, pred

    elif mode == 'hybrid':
        # Hook into each sub-backbone inside HybridBackbone
        cam_cnn, pred_cnn = compute_gradcam_single(
            backbone.densenet, head, img_norm,
            'features.denseblock4')
        cam_swin, pred_swin = compute_gradcam_single(
            backbone.swin, head, img_norm,
            'layers.3')
        # For final prediction re-run full hybrid forward
        with torch.no_grad():
            img_pt   = torch.from_numpy(
                img_norm.transpose(2,0,1)[np.newaxis]).float().to(DEVICE)
            feats_pt = backbone(img_pt)
        logits = head(
            tf.constant(feats_pt.cpu().numpy(), dtype=tf.float32),
            training=False)
        pred = int(np.argmax(logits.numpy()))
        return {'CNN branch': cam_cnn, 'Transformer branch': cam_swin}, pred

# ================================================================
# STEP 13 — Shared Classes & Metrics
# ================================================================
class_names   = sorted([
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d))
])
class_indices = {name: i for i, name in enumerate(class_names)}
num_classes   = len(class_names)
print(f"\n  Classes ({num_classes}): {class_names}")

def compute_metrics(y_true, y_pred):
    return {
        'accuracy'         : np.mean(y_true == y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'macro_f1'         : f1_score(y_true, y_pred,
                                      average='macro', zero_division=0),
        'weighted_f1'      : f1_score(y_true, y_pred,
                                      average='weighted', zero_division=0),
    }

# ================================================================
# STEP 14 — Run All Three Experiments
# ================================================================
results = {}   # mode → {metrics, y_true, y_pred, histories, label}

# ---- Experiment 1: Solo DenseNet-121 ----
print("\n\n" + "█" * 65)
print("  EXPERIMENT 1 — Solo DenseNet-121 (CNN)")
print("  Feature dim: 1024")
print("█" * 65)

bb_dns = load_densenet()
head_dns, bb_dns, yt_dns, yp_dns, hs_dns = run_experiment(
    label      = 'DenseNet-121',
    backbone   = bb_dns,
    mode       = 'densenet',
    feat_dim   = DENSENET_DIM,
    train_dir  = TRAIN_DIR,
    valid_dir  = VALID_DIR,
    class_indices = class_indices,
    class_names   = class_names,
    num_classes   = num_classes,
    batch_size    = SOLO_BATCH_SIZE,
    ckpt_prefix   = 'solo_densenet',
)
results['densenet'] = {
    'label'    : 'DenseNet-121 (CNN)',
    'metrics'  : compute_metrics(yt_dns, yp_dns),
    'y_true'   : yt_dns, 'y_pred': yp_dns,
    'histories': hs_dns,
}

# Free DenseNet GPU memory before loading Swin
del bb_dns; gc.collect()
if HAS_GPU: torch.cuda.empty_cache()

# ---- Experiment 2: Solo Swin-Tiny ----
print("\n\n" + "█" * 65)
print("  EXPERIMENT 2 — Solo Swin-Tiny (Transformer)")
print("  Feature dim: 768")
print("█" * 65)

bb_swin = load_swin()
head_swin, bb_swin, yt_swin, yp_swin, hs_swin = run_experiment(
    label      = 'Swin-Tiny',
    backbone   = bb_swin,
    mode       = 'swin',
    feat_dim   = SWIN_DIM,
    train_dir  = TRAIN_DIR,
    valid_dir  = VALID_DIR,
    class_indices = class_indices,
    class_names   = class_names,
    num_classes   = num_classes,
    batch_size    = SOLO_BATCH_SIZE,
    ckpt_prefix   = 'solo_swin',
)
results['swin'] = {
    'label'    : 'Swin-Tiny (Transformer)',
    'metrics'  : compute_metrics(yt_swin, yp_swin),
    'y_true'   : yt_swin, 'y_pred': yp_swin,
    'histories': hs_swin,
}

del bb_swin; gc.collect()
if HAS_GPU: torch.cuda.empty_cache()

# ---- Experiment 3: Hybrid CNN + Transformer ----
print("\n\n" + "█" * 65)
print("  EXPERIMENT 3 — Hybrid DenseNet-121 + Swin-Tiny")
print(f"  Feature dim: {HYBRID_DIM} = {DENSENET_DIM} (CNN) + {SWIN_DIM} (Transformer)")
print("  Both backbones process the SAME input image independently.")
print("  Features are concatenated before the classification head.")
print("█" * 65)

bb_hyb = load_hybrid_backbone()
head_hyb, bb_hyb, yt_hyb, yp_hyb, hs_hyb = run_experiment(
    label      = 'Hybrid CNN+Swin',
    backbone   = bb_hyb,
    mode       = 'hybrid',
    feat_dim   = HYBRID_DIM,
    train_dir  = TRAIN_DIR,
    valid_dir  = VALID_DIR,
    class_indices = class_indices,
    class_names   = class_names,
    num_classes   = num_classes,
    batch_size    = BATCH_SIZE,    # smaller for hybrid (two backbones in VRAM)
    ckpt_prefix   = 'hybrid',
)
results['hybrid'] = {
    'label'    : f'Hybrid CNN+Swin ({HYBRID_DIM}d)',
    'metrics'  : compute_metrics(yt_hyb, yp_hyb),
    'y_true'   : yt_hyb, 'y_pred': yp_hyb,
    'histories': hs_hyb,
}

# ================================================================
# STEP 15 — Comparison Table
# ================================================================
print("\n\n" + "=" * 70)
print("  FINAL COMPARISON — DenseNet-121 vs Swin-Tiny vs Hybrid")
print("=" * 70)
keys   = list(results['densenet']['metrics'].keys())
models = list(results.keys())

print(f"  {'Metric':<22}", end='')
for m in models:
    print(f"  {results[m]['label']:>24}", end='')
print()
print("  " + "-" * (22 + 27*len(models)))

best = {}
for k in keys:
    vals = {m: results[m]['metrics'][k] for m in models}
    best[k] = max(vals, key=vals.get)

for k in keys:
    print(f"  {k:<22}", end='')
    for m in models:
        v     = results[m]['metrics'][k]
        star  = ' ★' if m == best[k] else '  '
        print(f"  {v:>22.4f}{star}", end='')
    print()

print("=" * 70)
print("  ★ = best score for that metric")
print("=" * 70)

# ================================================================
# STEP 16 — Visualisations
# ================================================================

# ---- 16a. Per-class F1 grouped bar chart ----
model_colors = {
    'densenet': 'steelblue',
    'swin'    : 'darkorange',
    'hybrid'  : 'tomato',
}
x     = np.arange(num_classes)
width = 0.25

fig, ax = plt.subplots(figsize=(max(10, num_classes*2), 5))
for i, (mk, info) in enumerate(results.items()):
    f1s  = f1_score(info['y_true'], info['y_pred'],
                    average=None, zero_division=0)
    off  = (i - len(results)/2 + 0.5) * width
    bars = ax.bar(x + off, f1s, width,
                  label=info['label'],
                  color=model_colors[mk], alpha=0.85)
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f'{bar.get_height():.2f}',
                ha='center', va='bottom', fontsize=7,
                color=model_colors[mk])

ax.set_xticks(x)
ax.set_xticklabels(class_names, rotation=30, ha='right')
ax.set_ylabel('F1 Score')
ax.set_title('Per-class F1: DenseNet-121 vs Swin-Tiny vs Hybrid')
ax.set_ylim(0, 1.1)
ax.legend(); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.show()

# ---- 16b. Overall metric comparison (macro F1 & balanced accuracy) ----
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Overall Metric Comparison', fontsize=13)

for ax, metric in zip(axes, ['macro_f1', 'balanced_accuracy']):
    labels_plot = [results[m]['label'] for m in models]
    vals_plot   = [results[m]['metrics'][metric] for m in models]
    colors_plot = [model_colors[m] for m in models]
    bars = ax.bar(labels_plot, vals_plot, color=colors_plot, alpha=0.85,
                  edgecolor='white', linewidth=0.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace('_',' ').title())
    ax.set_title(metric.replace('_',' ').title())
    ax.grid(axis='y', alpha=0.3)
    for bar, v in zip(bars, vals_plot):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.01,
                f'{v:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout(); plt.show()

# ---- 16c. Confusion matrices side by side ----
fig, axes = plt.subplots(1, 3, figsize=(24, 7))
for ax, mk in zip(axes, models):
    info = results[mk]
    sns.heatmap(confusion_matrix(info['y_true'], info['y_pred']),
                annot=True, fmt='d', cmap='viridis',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(info['label'], fontsize=11)
    ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
plt.suptitle(f'Confusion Matrices ({PLATFORM})', fontsize=13, y=1.01)
plt.tight_layout(); plt.show()

# ---- 16d. Training curves per model ----
def plot_curves(hs, model_label, color):
    def extract(h):
        if hasattr(h, 'history'):
            return (list(h.history['accuracy']),
                    list(h.history['val_accuracy']),
                    list(h.history['loss']),
                    list(h.history['val_loss']))
        return (list(h['accuracy']), list(h['val_accuracy']),
                list(h['loss']),     list(h['val_loss']))

    h1, h2, h3 = hs
    acc, val_acc, loss, val_loss = [], [], [], []
    for h in (h1, h2, h3):
        a, va, l, vl = extract(h)
        acc+=a; val_acc+=va; loss+=l; val_loss+=vl

    e1 = len(extract(h1)[0])
    e2 = e1 + len(extract(h2)[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f'{model_label} — Training Curves', fontsize=12)

    ax1.plot(acc,     color=color, linestyle='--', label='Train Acc')
    ax1.plot(val_acc, color=color, linewidth=2,    label='Val Acc')
    ax1.axvline(e1-0.5, color='gray',  linestyle=':', label='Stage 2')
    ax1.axvline(e2-0.5, color='black', linestyle=':', label='Stage 3')
    ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(loss,     color=color, linestyle='--', label='Train Loss')
    ax2.plot(val_loss, color=color, linewidth=2,    label='Val Loss')
    ax2.axvline(e1-0.5, color='gray',  linestyle=':')
    ax2.axvline(e2-0.5, color='black', linestyle=':')
    ax2.set_title('Focal Loss'); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout(); plt.show()

for mk in models:
    plot_curves(results[mk]['histories'],
                results[mk]['label'],
                model_colors[mk])

# ================================================================
# STEP 17 — Grad-CAM Audit
#
# For each model, show 2 images per class with attention overlay.
# For the hybrid, shows BOTH the CNN branch and Transformer branch
# attention maps side by side so you can see what each captures.
# ================================================================
def display_gradcam_audit(backbone, head, mode, model_label,
                          samples_per_class=1):
    """
    Displays Grad-CAM for a model.
    Solo: 3 columns (original | CAM | blank)
    Hybrid: 4 columns (original | CNN CAM | Swin CAM | overlay)
    """
    print(f"\n--- Grad-CAM Audit: {model_label} ---")

    # Collect samples
    valid_gen_audit = FeatureGenerator(
        VALID_DIR, class_indices, backbone,
        batch_size=1, img_size=IMG_SIZE, augment=False, shuffle=False)
    counts, selected = {c:0 for c in class_names}, []
    for fpath, label_idx in valid_gen_audit.samples:
        emo = class_names[label_idx]
        if counts[emo] < samples_per_class:
            selected.append((fpath, label_idx)); counts[emo] += 1
        if all(v >= samples_per_class for v in counts.values()): break

    n_rows = len(selected)
    n_cols = 4 if mode == 'hybrid' else 3
    col_titles = (
        ['Original', 'CNN (DenseNet)', 'Transformer (Swin)', 'Overlay (avg)']
        if mode == 'hybrid' else
        ['Original', f'{model_label} CAM', 'Prediction']
    )

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1: axes = [axes]

    for ax, t in zip(axes[0], col_titles):
        ax.set_title(t, fontsize=10, fontweight='bold')

    for row, (fpath, label_idx) in enumerate(selected):
        img     = cv2.imread(fpath)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_norm = normalize_timm(img_rgb)
        true_name = class_names[label_idx]

        cams, pred_idx = compute_gradcam_for_model(
            backbone, head, img_norm, mode)

        color = 'green' if pred_idx == label_idx else 'red'
        pred_name = class_names[pred_idx]

        # Column 0: original
        axes[row][0].imshow(img_rgb)
        axes[row][0].set_ylabel(f"True: {true_name}", fontsize=9)
        axes[row][0].axis('off')

        cam_list = list(cams.items())

        if mode == 'hybrid':
            # Col 1: CNN CAM
            cam1 = cv2.resize(cam_list[0][1], (IMG_SIZE, IMG_SIZE))
            axes[row][1].imshow(img_rgb)
            axes[row][1].imshow(cam1, cmap='Blues', alpha=0.5)
            axes[row][1].axis('off')
            # Col 2: Swin CAM
            cam2 = cv2.resize(cam_list[1][1], (IMG_SIZE, IMG_SIZE))
            axes[row][2].imshow(img_rgb)
            axes[row][2].imshow(cam2, cmap='Reds', alpha=0.5)
            axes[row][2].axis('off')
            # Col 3: Average overlay
            cam_avg = (cam1 + cam2) / 2.0
            axes[row][3].imshow(img_rgb)
            axes[row][3].imshow(cam_avg, cmap='jet', alpha=0.4)
            axes[row][3].set_xlabel(
                f"Pred: {pred_name}", color=color, fontsize=9)
            axes[row][3].axis('off')
        else:
            cam = cv2.resize(cam_list[0][1], (IMG_SIZE, IMG_SIZE))
            axes[row][1].imshow(img_rgb)
            axes[row][1].imshow(cam, cmap='jet', alpha=0.4)
            axes[row][1].set_xlabel(
                f"Pred: {pred_name}", color=color, fontsize=9)
            axes[row][1].axis('off')
            axes[row][2].axis('off')

    plt.suptitle(
        f'Grad-CAM: {model_label} — Green=Correct  Red=Wrong',
        fontsize=12)
    plt.tight_layout(); plt.show()


# Re-load best weights for audit
print("\n  Re-loading best weights for Grad-CAM audit...")

bb_dns2  = load_densenet()
head_dns2 = build_head(DENSENET_DIM, num_classes)
head_dns2.build((None, DENSENET_DIM))
head_dns2.load_weights(
    os.path.join(OUTPUT_DIR, 'solo_densenet_head.weights.h5'))
bb_dns2.load_state_dict(
    torch.load(os.path.join(OUTPUT_DIR, 'solo_densenet_backbone.pt'),
               map_location=DEVICE))
display_gradcam_audit(bb_dns2, head_dns2, 'densenet',
                      'Solo DenseNet-121', samples_per_class=1)
del bb_dns2; gc.collect()
if HAS_GPU: torch.cuda.empty_cache()

bb_swin2 = load_swin()
head_swin2 = build_head(SWIN_DIM, num_classes)
head_swin2.build((None, SWIN_DIM))
head_swin2.load_weights(
    os.path.join(OUTPUT_DIR, 'solo_swin_head.weights.h5'))
bb_swin2.load_state_dict(
    torch.load(os.path.join(OUTPUT_DIR, 'solo_swin_backbone.pt'),
               map_location=DEVICE))
display_gradcam_audit(bb_swin2, head_swin2, 'swin',
                      'Solo Swin-Tiny', samples_per_class=1)
del bb_swin2; gc.collect()
if HAS_GPU: torch.cuda.empty_cache()

bb_hyb2  = load_hybrid_backbone()
head_hyb2 = build_head(HYBRID_DIM, num_classes)
head_hyb2.build((None, HYBRID_DIM))
head_hyb2.load_weights(
    os.path.join(OUTPUT_DIR, 'hybrid_head.weights.h5'))
bb_hyb2.load_state_dict(
    torch.load(os.path.join(OUTPUT_DIR, 'hybrid_backbone.pt'),
               map_location=DEVICE))
display_gradcam_audit(bb_hyb2, head_hyb2, 'hybrid',
                      'Hybrid CNN+Swin', samples_per_class=1)
del bb_hyb2; gc.collect()
if HAS_GPU: torch.cuda.empty_cache()

print(f"\n  All checkpoints saved to: {OUTPUT_DIR}")
print("  Done.")

#part-1
# FINAL SWIN-TINY TRANSFORMER(L=3 & B=4) FERAC TRAINING PIPELINE

# STEP 0: Install required packages
!pip install -q transformers albumentations opencv-python

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import albumentations as A
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.utils import class_weight
from transformers import TFAutoModel
import shutil
import random

print("TensorFlow Version:", tf.__version__)

# ------------------------------------------------------------
# STEP 1: Define Paths and Hyperparameters
# ------------------------------------------------------------
TRAIN_DIR = '/content/FERAC Dataset/train'
VALID_DIR = '/content/FERAC Dataset/test'

MODEL_CHECKPOINT = "microsoft/swin-tiny-patch4-window7-224"
IMG_SIZE = 224
BATCH_SIZE = 4

FREEZE_EPOCHS = 10
PARTIAL_UNFREEZE_EPOCHS = 10
FULL_UNFREEZE_EPOCHS = 10

INIT_LR = 1e-3       # Stage 1: classifier head only
MID_LR = 5e-5        # Stage 2: partial unfreeze
FINAL_LR = 1e-5      # Stage 3: full fine-tune

TARGET_COUNT_PER_CLASS = 200  # Minimum images per class after balancing

# ------------------------------------------------------------
# STEP 2: Balance Dataset by Oversampling Minority Classes
# ------------------------------------------------------------
def balance_dataset(train_dir, target_count=TARGET_COUNT_PER_CLASS):
    """
    Oversample minority classes by duplicating them until target_count is reached.
    """
    for class_name in os.listdir(train_dir):
        class_path = os.path.join(train_dir, class_name)
        images = os.listdir(class_path)
        if len(images) < target_count:
            print(f"Oversampling class: {class_name}")
            while len(os.listdir(class_path)) < target_count:
                img_to_copy = random.choice(images)
                src = os.path.join(class_path, img_to_copy)
                dst = os.path.join(class_path, f"aug_{len(os.listdir(class_path))}_{img_to_copy}")
                shutil.copy(src, dst)

balance_dataset(TRAIN_DIR, target_count=TARGET_COUNT_PER_CLASS)

# ------------------------------------------------------------
# STEP 3: Albumentations Advanced Augmentations
# ------------------------------------------------------------
train_augment = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.2),
    A.RandomBrightnessContrast(p=0.3),
    A.GaussNoise(p=0.2),
    A.Rotate(limit=15, p=0.3),
    A.ElasticTransform(p=0.2),
   # Updated CoarseDropout for Albumentations 1.4+
    A.CoarseDropout(
        num_holes_range=(1, 1),
        hole_height_range=(0.1, 0.2),
        hole_width_range=(0.1, 0.2),
        p=0.3
    ),
])

def albumentations_generator(generator):
    for batch_x, batch_y in generator:
        batch_x_aug = np.zeros_like(batch_x)
        for i in range(batch_x.shape[0]):
            img = (batch_x[i] * 255).astype(np.uint8)
            augmented = train_augment(image=img)['image']
            batch_x_aug[i] = augmented / 255.0
        yield batch_x_aug, batch_y

# ------------------------------------------------------------
# STEP 4: Data Generators
# ------------------------------------------------------------
train_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
valid_datagen = tf.keras.preprocessing.image.ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=True
)

valid_generator = valid_datagen.flow_from_directory(
    VALID_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

class_names = list(train_generator.class_indices.keys())
num_classes = len(class_names)
print(f"\nDetected Classes: {class_names}")

# Wrap training generator with Albumentations
train_augmented_generator = albumentations_generator(train_generator)

# ------------------------------------------------------------
# STEP 5: Compute Class Weights
# ------------------------------------------------------------
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(train_generator.classes),
    y=train_generator.classes
)
class_weights_dict = dict(enumerate(class_weights))
print(f"\nClass Weights: {class_weights_dict}")

# ------------------------------------------------------------
# STEP 6: Custom Weighted Focal Loss (no tensorflow-addons needed)
# ------------------------------------------------------------
def weighted_focal_loss(class_weights, gamma=2.0):
    """
    Custom focal loss with built-in class weights.
    Works with custom Python generators.
    """
    class_weights_tensor = tf.constant(class_weights, dtype=tf.float32)

    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, tf.keras.backend.epsilon(), 1. - tf.keras.backend.epsilon())

        # Calculate cross-entropy
        cross_entropy = -y_true * tf.math.log(y_pred)

        # Apply per-class weights
        weights = tf.reduce_sum(class_weights_tensor * y_true, axis=1, keepdims=True)

        # Focal scaling
        focal_factor = tf.pow((1 - y_pred), gamma)

        # Final loss
        loss = weights * focal_factor * cross_entropy
        return tf.reduce_mean(tf.reduce_sum(loss, axis=1))

    return loss_fn

loss_fn = weighted_focal_loss(class_weights)

# ------------------------------------------------------------
# STEP 7: Mixup Regularization
# ------------------------------------------------------------
def sample_beta_distribution(size, concentration_0=0.2, concentration_1=0.2):
    gamma_1_sample = tf.random.gamma(shape=[size], alpha=concentration_0)
    gamma_2_sample = tf.random.gamma(shape=[size], alpha=concentration_1)
    return gamma_1_sample / (gamma_1_sample + gamma_2_sample)

def mixup(batch_images, batch_labels, alpha=0.2):
    batch_size = tf.shape(batch_images)[0]
    lam = sample_beta_distribution(batch_size, alpha, alpha)
    lam_x = tf.reshape(lam, (batch_size, 1, 1, 1))
    lam_y = tf.reshape(lam, (batch_size, 1))

    index = tf.random.shuffle(tf.range(batch_size))
    mixed_images = batch_images * lam_x + tf.gather(batch_images, index) * (1 - lam_x)
    mixed_labels = batch_labels * lam_y + tf.gather(batch_labels, index) * (1 - lam_y)
    return mixed_images, mixed_labels


# STEP 8: Build Swin Transformer Model
# ------------------------------------------------------------
class SwinFERModel(keras.Model):
    def __init__(self, num_classes, **kwargs):
        super().__init__(**kwargs)
        self.swin_base = TFAutoModel.from_pretrained(MODEL_CHECKPOINT, from_pt=True)
        self.permute = layers.Permute((3, 1, 2))  # (H, W, C) -> (C, H, W)
        self.global_pool = layers.GlobalAveragePooling1D()
        self.classifier = layers.Dense(num_classes, activation='softmax')

    def call(self, inputs, training=False):
        x = self.permute(inputs)
        outputs = self.swin_base(x, training=training).last_hidden_state
        x = self.global_pool(outputs)
        return self.classifier(x)

model = SwinFERModel(num_classes=num_classes)

# ------------------------------------------------------------
# STEP 9: Progressive Fine-Tuning
# ------------------------------------------------------------
def set_trainable_layers(stage):
    if stage == 1:
        # Stage 1: Freeze backbone
        for layer in model.swin_base.layers:
            layer.trainable = False
    elif stage == 2:
        # Stage 2: Unfreeze last 40 layers
        for layer in model.swin_base.layers[:-40]:
            layer.trainable = False
        for layer in model.swin_base.layers[-40:]:
            layer.trainable = True
    elif stage == 3:
        # Stage 3: Unfreeze everything
        for layer in model.swin_base.layers:
            layer.trainable = True

# ------------------------------------------------------------
# STEP 10: Callbacks
# ------------------------------------------------------------
checkpoint_path = "best_swin_model.keras"
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(checkpoint_path, save_best_only=True, monitor='val_loss')
]

# ------------------------------------------------------------
# STEP 11: Training Function
# ------------------------------------------------------------
def train_stage(stage, epochs, lr):
    set_trainable_layers(stage)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=['accuracy'],
        run_eagerly=True
    )
    print(f"\n[Stage {stage}] Training with LR={lr}, Epochs={epochs}")
    return model.fit(
        train_augmented_generator,
        steps_per_epoch=len(train_generator),
        validation_data=valid_generator,
        epochs=epochs,
        callbacks=callbacks
    )

# Stage 1: Frozen backbone
history1 = train_stage(stage=1, epochs=FREEZE_EPOCHS, lr=INIT_LR)

# Stage 2: Partial unfreeze
history2 = train_stage(stage=2, epochs=PARTIAL_UNFREEZE_EPOCHS, lr=MID_LR)

# Stage 3: Full fine-tuning
history3 = train_stage(stage=3, epochs=FULL_UNFREEZE_EPOCHS, lr=FINAL_LR)

print("\nTraining completed. Loading best weights...")
model.load_weights(checkpoint_path)

# ------------------------------------------------------------
# STEP 12: Evaluation
# ------------------------------------------------------------
predictions = model.predict(valid_generator)
y_pred = np.argmax(predictions, axis=1)
y_true = valid_generator.classes

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=class_names, zero_division=0))

# Per-class metrics
precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred)
for i, cls in enumerate(class_names):
    print(f"{cls}: Precision={precision[i]:.2f}, Recall={recall[i]:.2f}, F1={f1[i]:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.show()

# ------------------------------------------------------------
# STEP 13: Training Curves
# ------------------------------------------------------------
def plot_history(histories):
    plt.figure(figsize=(12, 5))
    acc = histories[0].history['accuracy'] + histories[1].history['accuracy'] + histories[2].history['accuracy']
    val_acc = histories[0].history['val_accuracy'] + histories[1].history['val_accuracy'] + histories[2].history['val_accuracy']
    loss = histories[0].history['loss'] + histories[1].history['loss'] + histories[2].history['loss']
    val_loss = histories[0].history['val_loss'] + histories[1].history['val_loss'] + histories[2].history['val_loss']

    # Accuracy plot
    plt.subplot(1, 2, 1)
    plt.plot(acc, label='Train Accuracy')
    plt.plot(val_acc, label='Validation Accuracy')
    plt.legend()
    plt.title('Accuracy Over Epochs')

    # Loss plot
    plt.subplot(1, 2, 2)
    plt.plot(loss, label='Train Loss')
    plt.plot(val_loss, label='Validation Loss')
    plt.legend()
    plt.title('Loss Over Epochs')
    plt.show()

plot_history([history1, history2, history3])