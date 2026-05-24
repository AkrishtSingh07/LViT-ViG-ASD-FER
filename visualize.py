import numpy as np
import cv2
import torch
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score, confusion_matrix
from config import ARCH_REGISTRY, IMG_SIZE
from .backbone import get_hook_module
from .generators import normalize


def compute_gradcam(backbone, classifier, img_norm: np.ndarray,
                    arch_key: str, device: str = 'cuda'):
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
            img_norm.transpose(2, 0, 1)[np.newaxis]
        ).float().to(device)
        img_pt.requires_grad_(True)
        feats_pt = backbone(img_pt)
        classifier(
            tf.constant(feats_pt.detach().cpu().numpy(), dtype=tf.float32),
            training=False)
        feats_pt[0].sum().backward()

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

    logits    = classifier(
        tf.constant(backbone(img_pt.detach()).detach().cpu().numpy(),
                    dtype=tf.float32), training=False)
    pred_idx  = int(np.argmax(logits.numpy()))
    return cam, pred_idx


def plot_run_curves(histories: list, stage_ends: list,
                    run_label: str, color: str):
    def extract(h):
        if hasattr(h, 'history'):
            return (h.history['accuracy'], h.history['val_accuracy'],
                    h.history['loss'],     h.history['val_loss'])
        return h['accuracy'], h['val_accuracy'], h['loss'], h['val_loss']

    acc, val_acc, loss, val_loss = [], [], [], []
    for h in histories:
        a, va, l, vl = extract(h)
        acc += list(a); val_acc += list(va)
        loss += list(l); val_loss += list(vl)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4))
    fig.suptitle(f'{run_label} Training Curves', fontsize=12)

    ax1.plot(acc,     color=color, linestyle='--', label='Train')
    ax1.plot(val_acc, color=color, linewidth=2,    label='Val')
    for i, e in enumerate(stage_ends, 2):
        ax1.axvline(e - 0.5, color='gray', linestyle=':',
                    label=f'Stage {i}' if i == 2 else '')
    ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(loss,    color=color, linestyle='--', label='Train')
    ax2.plot(val_loss,color=color, linewidth=2,    label='Val')
    for e in stage_ends:
        ax2.axvline(e - 0.5, color='gray', linestyle=':')
    ax2.set_title('Loss'); ax2.legend(); ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


def display_triple_gradcam(runs_dict: dict, arch_key: str,
                           class_names: list, samples_per_class: int = 2,
                           device: str = 'cuda'):
    print(f"\n--- Grad-CAM Audit [{ARCH_REGISTRY[arch_key]['label']}] ---")
    ref_gen = runs_dict['A'][2]
    counts  = {c: 0 for c in class_names}
    selected = []
    for fpath, label_idx in ref_gen.samples:
        emo = class_names[label_idx]
        if counts[emo] < samples_per_class:
            selected.append((fpath, label_idx))
            counts[emo] += 1
        if all(v >= samples_per_class for v in counts.values()):
            break

    n_rows = len(selected)
    fig, axes = plt.subplots(n_rows, 4, figsize=(16, 4 * n_rows))
    if n_rows == 1:
        axes = [axes]

    for ax, t in zip(axes[0], ['Original', 'Run A', 'Run B', 'Run C (ViG)']):
        ax.set_title(t, fontsize=10, fontweight='bold')

    for row, (fpath, label_idx) in enumerate(selected):
        img     = cv2.imread(fpath)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        img_norm = normalize(img_rgb)

        axes[row][0].imshow(img_rgb)
        axes[row][0].set_ylabel(f"True: {class_names[label_idx]}", fontsize=9)
        axes[row][0].axis('off')

        for col, run_key in enumerate(['A', 'B', 'C'], 1):
            bb, clf, _ = runs_dict[run_key]
            cam, pred_idx = compute_gradcam(bb, clf, img_norm, arch_key, device)
            cam_big = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
            axes[row][col].imshow(img_rgb)
            axes[row][col].imshow(cam_big, cmap='jet', alpha=0.4)
            color = 'green' if pred_idx == label_idx else 'red'
            axes[row][col].set_xlabel(
                f"Pred: {class_names[pred_idx]}", color=color, fontsize=9)
            axes[row][col].axis('off')

    plt.suptitle(
        f'Grad-CAM [{ARCH_REGISTRY[arch_key]["label"]}] — '
        f'Green=Correct  Red=Wrong', fontsize=12)
    plt.tight_layout()
    plt.show()


def plot_per_class_f1(y_trues: dict, y_preds: dict,
                      class_names: list, arch_label: str):
    f1 = {run: f1_score(y_trues[run], y_preds[run],
                        average=None, zero_division=0)
          for run in ['A', 'B', 'C']}

    x, w   = np.arange(len(class_names)), 0.25
    colors = {'A': 'steelblue', 'B': 'darkorange', 'C': 'tomato'}
    labels = {'A': 'Run A — Base', 'B': 'Run B — Protocol',
              'C': 'Run C — ViG Mitigated'}

    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 1.8), 5))
    offsets = {'A': -w, 'B': 0, 'C': w}

    for run in ['A', 'B', 'C']:
        bars = ax.bar(x + offsets[run], f1[run], w,
                      label=labels[run], color=colors[run], alpha=0.85)
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.01,
                    f'{bar.get_height():.2f}',
                    ha='center', va='bottom', fontsize=7, color=colors[run])

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha='right')
    ax.set_ylabel('F1 Score')
    ax.set_title(f'Per-Class F1 [{arch_label}]')
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrices(y_trues: dict, y_preds: dict,
                            class_names: list, arch_label: str):
    titles = {
        'A': 'Run A — Base\n(frozen, CE)',
        'B': 'Run B — Protocol\n(progressive, CE)',
        'C': 'Run C — ViG Mitigated\n(saliency loss + blend)',
    }
    fig, axes = plt.subplots(1, 3, figsize=(24, 7))
    for ax, run in zip(axes, ['A', 'B', 'C']):
        sns.heatmap(
            confusion_matrix(y_trues[run], y_preds[run]),
            annot=True, fmt='d', cmap='viridis',
            xticklabels=class_names, yticklabels=class_names, ax=ax)
        ax.set_title(titles[run], fontsize=11)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    plt.suptitle(f'Confusion Matrices [{arch_label}]', fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()
