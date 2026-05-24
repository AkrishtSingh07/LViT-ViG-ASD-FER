"""
LViT-ViG: Fairness-Aware Lightweight Visual Computing Framework
for Imbalanced Facial Expression Analysis in Low-Resource Clinical Settings

Three-run ablation per architecture:
  Run A — Frozen baseline (head-only, CE loss)
  Run B — Three-stage progressive fine-tuning (CE loss)
  Run C — Protocol + ViG Bias Mitigation (saliency loss + soft blend)

Usage:
    python train.py                        # both architectures
    python train.py --arch swin            # Swin-Tiny only
    python train.py --arch densenet        # DenseNet-121 only
    python train.py --arch swin --runs BC  # skip Run A
"""

import os
import gc
import argparse
import socket
import sys

import numpy as np
import torch
from sklearn.utils import class_weight

import config as cfg
from src import (
    load_fresh_backbone, freeze_all, unfreeze_last_stages, unfreeze_all,
    build_classifier,
    FeatureGenerator, ViGFeatureGenerator,
    make_crossentropy, make_vig_saliency_loss,
    build_saliency_cache,
    keras_fit_stage, vig_stage1, manual_stage,
    evaluate, compute_metrics,
    plot_run_curves, display_triple_gradcam,
)
from src.evaluate import print_report, print_ablation_table
from src.visualize import plot_per_class_f1, plot_confusion_matrices


# ── environment ───────────────────────────────────────────────────────────────

IS_KAGGLE = os.path.exists('/kaggle/working')
IS_COLAB  = 'google.colab' in sys.modules or os.path.exists('/content')
PLATFORM  = 'Kaggle' if IS_KAGGLE else ('Colab' if IS_COLAB else 'Local')

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
HAS_GPU = torch.cuda.is_available()
GPU_NAME = torch.cuda.get_device_name(0) if HAS_GPU else 'CPU'

def has_internet():
    try:
        socket.setdefaulttimeout(3)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(('8.8.8.8', 53))
        return True
    except Exception:
        return False

PRETRAINED = has_internet()

OUTPUT_DIR = '/kaggle/working' if IS_KAGGLE else (
    '/content' if IS_COLAB else './checkpoints')
os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 8 if HAS_GPU else 4

# ── dataset paths ─────────────────────────────────────────────────────────────

TRAIN_DIR = cfg.TRAIN_DIR
VALID_DIR = cfg.VALID_DIR

if not os.path.exists(TRAIN_DIR) and IS_KAGGLE:
    for folder in os.listdir('/kaggle/input'):
        if 'ferac' in folder.lower():
            TRAIN_DIR = f'/kaggle/input/{folder}/train'
            VALID_DIR = f'/kaggle/input/{folder}/test'
            break

class_names   = sorted(
    d for d in os.listdir(TRAIN_DIR)
    if os.path.isdir(os.path.join(TRAIN_DIR, d)))
class_indices = {name: i for i, name in enumerate(class_names)}
num_classes   = len(class_names)
UNIFORM_WEIGHTS = {i: 1.0 for i in range(num_classes)}


# ── per-architecture training ─────────────────────────────────────────────────

def run_architecture(arch_key: str, runs_to_run: str = 'ABC'):
    arch_cfg   = cfg.ARCH_REGISTRY[arch_key]
    arch_label = arch_cfg['label']
    feat_dim   = arch_cfg['feat_dim']

    print(f"\n{'█' * 65}")
    print(f"  ARCHITECTURE : {arch_label}")
    print(f"  Runs         : {runs_to_run}")
    print(f"{'█' * 65}")

    arch_runs    = {}
    arch_metrics = {}
    y_trues, y_preds = {}, {}

    # ── Run A ─────────────────────────────────────────────────────────────────
    if 'A' in runs_to_run:
        print(f"\n{'=' * 60}")
        print(f"  [{arch_label}] RUN A — FROZEN BASELINE")
        print(f"{'=' * 60}")

        bb_A, _  = load_fresh_backbone(arch_key, PRETRAINED, DEVICE)
        clf_A    = build_classifier(feat_dim, num_classes)
        ck_A_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runA_clf.weights.h5')
        ck_A_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runA_bb.pt')

        tg_A = FeatureGenerator(TRAIN_DIR, class_indices, bb_A,
                                 BATCH_SIZE, cfg.IMG_SIZE, augment=False, device=DEVICE)
        vg_A = FeatureGenerator(VALID_DIR, class_indices, bb_A,
                                 BATCH_SIZE, cfg.IMG_SIZE, augment=False, shuffle=False, device=DEVICE)
        freeze_all(bb_A)

        hA = keras_fit_stage(clf_A, bb_A, tg_A, vg_A,
                             make_crossentropy(), UNIFORM_WEIGHTS,
                             cfg.FREEZE_EPOCHS + cfg.PARTIAL_EPOCHS + cfg.FULL_EPOCHS,
                             cfg.INIT_LR, ck_A_k, ck_A_pt, f'{arch_label} A')

        clf_A.load_weights(ck_A_k)
        y_trues['A'], y_preds['A'] = evaluate(clf_A, bb_A, vg_A, DEVICE)
        arch_metrics['A'] = compute_metrics(y_trues['A'], y_preds['A'])
        arch_runs['A']    = (bb_A, clf_A, vg_A)
        print_report(y_trues['A'], y_preds['A'], class_names, f'{arch_label} A')

    # ── Run B ─────────────────────────────────────────────────────────────────
    if 'B' in runs_to_run:
        print(f"\n{'=' * 60}")
        print(f"  [{arch_label}] RUN B — THREE-STAGE PROTOCOL")
        print(f"{'=' * 60}")

        bb_B, _  = load_fresh_backbone(arch_key, PRETRAINED, DEVICE)
        clf_B    = build_classifier(feat_dim, num_classes)
        ce_B     = make_crossentropy()
        ck_B_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runB_clf.weights.h5')
        ck_B_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runB_bb.pt')

        tg_B = FeatureGenerator(TRAIN_DIR, class_indices, bb_B,
                                 BATCH_SIZE, cfg.IMG_SIZE, augment=False, device=DEVICE)
        vg_B = FeatureGenerator(VALID_DIR, class_indices, bb_B,
                                 BATCH_SIZE, cfg.IMG_SIZE, augment=False, shuffle=False, device=DEVICE)

        freeze_all(bb_B)
        hB1 = keras_fit_stage(clf_B, bb_B, tg_B, vg_B,
                               ce_B, UNIFORM_WEIGHTS, cfg.FREEZE_EPOCHS,
                               cfg.INIT_LR, ck_B_k, ck_B_pt, f'{arch_label} B S1')

        unfreeze_last_stages(bb_B, arch_key)
        hB2 = manual_stage(clf_B, bb_B, tg_B, vg_B, ce_B,
                            cfg.PARTIAL_EPOCHS, cfg.MID_LR, cfg.MID_LR / 5,
                            ck_B_k, ck_B_pt, f'{arch_label} B S2', device=DEVICE)

        unfreeze_all(bb_B)
        hB3 = manual_stage(clf_B, bb_B, tg_B, vg_B, ce_B,
                            cfg.FULL_EPOCHS, cfg.FINAL_LR, cfg.FINAL_LR / 5,
                            ck_B_k, ck_B_pt, f'{arch_label} B S3', device=DEVICE)

        clf_B.load_weights(ck_B_k)
        bb_B.load_state_dict(torch.load(ck_B_pt, map_location=DEVICE))
        y_trues['B'], y_preds['B'] = evaluate(clf_B, bb_B, vg_B, DEVICE)
        arch_metrics['B'] = compute_metrics(y_trues['B'], y_preds['B'])
        arch_runs['B']    = (bb_B, clf_B, vg_B)
        print_report(y_trues['B'], y_preds['B'], class_names, f'{arch_label} B')

    # ── Run C ─────────────────────────────────────────────────────────────────
    if 'C' in runs_to_run:
        print(f"\n{'=' * 60}")
        print(f"  [{arch_label}] RUN C — PROTOCOL + ViG BIAS MITIGATION")
        print(f"{'=' * 60}")

        bb_C, _  = load_fresh_backbone(arch_key, PRETRAINED, DEVICE)
        clf_C    = build_classifier(feat_dim, num_classes)
        ck_C_k   = os.path.join(OUTPUT_DIR, f'{arch_key}_runC_clf.weights.h5')
        ck_C_pt  = os.path.join(OUTPUT_DIR, f'{arch_key}_runC_bb.pt')

        vig_tg_C = ViGFeatureGenerator(
            TRAIN_DIR, class_indices, bb_C, arch_key,
            BATCH_SIZE, cfg.IMG_SIZE, saliency_cache=None, device=DEVICE)
        vg_C = FeatureGenerator(VALID_DIR, class_indices, bb_C,
                                 BATCH_SIZE, cfg.IMG_SIZE, augment=False,
                                 shuffle=False, device=DEVICE)

        cw_c       = class_weight.compute_class_weight(
            'balanced', classes=np.unique(vig_tg_C.classes), y=vig_tg_C.classes)
        vig_loss_c = make_vig_saliency_loss(cw_c)
        bw_c       = dict(enumerate(cw_c))
        print(f"  Class weights: { {class_names[k]: round(v, 3) for k, v in bw_c.items()} }")

        freeze_all(bb_C)
        hC1 = vig_stage1(clf_C, bb_C, vig_tg_C, vg_C,
                         vig_loss_c, bw_c, cfg.FREEZE_EPOCHS, cfg.INIT_LR,
                         ck_C_k, ck_C_pt, f'{arch_label} C S1')

        print("\n  Building saliency cache after stage 1...")
        sal_cache = build_saliency_cache(bb_C, vig_tg_C.samples,
                                         arch_key, cfg.IMG_SIZE, DEVICE)
        vig_tg_C = ViGFeatureGenerator(
            TRAIN_DIR, class_indices, bb_C, arch_key,
            BATCH_SIZE, cfg.IMG_SIZE, saliency_cache=sal_cache, device=DEVICE)

        unfreeze_last_stages(bb_C, arch_key)
        hC2 = manual_stage(clf_C, bb_C, vig_tg_C, vg_C, vig_loss_c,
                            cfg.PARTIAL_EPOCHS, cfg.MID_LR, cfg.MID_LR / 5,
                            ck_C_k, ck_C_pt, f'{arch_label} C S2',
                            use_vig=True, device=DEVICE)

        unfreeze_all(bb_C)
        hC3 = manual_stage(clf_C, bb_C, vig_tg_C, vg_C, vig_loss_c,
                            cfg.FULL_EPOCHS, cfg.FINAL_LR, cfg.FINAL_LR / 5,
                            ck_C_k, ck_C_pt, f'{arch_label} C S3',
                            use_vig=True, device=DEVICE)

        clf_C.load_weights(ck_C_k)
        bb_C.load_state_dict(torch.load(ck_C_pt, map_location=DEVICE))
        y_trues['C'], y_preds['C'] = evaluate(clf_C, bb_C, vg_C, DEVICE)
        arch_metrics['C'] = compute_metrics(y_trues['C'], y_preds['C'])
        arch_runs['C']    = (bb_C, clf_C, vg_C)
        print_report(y_trues['C'], y_preds['C'], class_names, f'{arch_label} C')

    # ── results ───────────────────────────────────────────────────────────────
    if len(arch_metrics) > 1:
        print_ablation_table(arch_label, arch_metrics)

    if len(arch_runs) > 1:
        plot_per_class_f1(y_trues, y_preds, class_names, arch_label)
        plot_confusion_matrices(y_trues, y_preds, class_names, arch_label)
        display_triple_gradcam(arch_runs, arch_key, class_names, device=DEVICE)

    for bb, _, _ in arch_runs.values():
        del bb
    gc.collect()
    if HAS_GPU:
        torch.cuda.empty_cache()

    return arch_metrics


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='LViT-ViG FERAC Training')
    parser.add_argument('--arch', choices=['swin', 'densenet', 'both'],
                        default='both', help='Architecture to train')
    parser.add_argument('--runs', default='ABC',
                        help='Runs to execute, e.g. "BC" to skip Run A')
    args = parser.parse_args()

    archs = cfg.ARCHS_TO_RUN if args.arch == 'both' else [args.arch]

    print("=" * 60)
    print(f"  Platform  : {PLATFORM}")
    print(f"  Device    : {DEVICE}  ({GPU_NAME})")
    print(f"  Pretrained: {PRETRAINED}")
    print(f"  Classes   : {class_names}")
    print(f"  Archs     : {archs}  |  Runs: {args.runs}")
    print("=" * 60)

    all_results = {}
    for arch_key in archs:
        all_results[arch_key] = run_architecture(arch_key, runs_to_run=args.runs)

    print("\n\nAll runs complete. Checkpoints saved to:", OUTPUT_DIR)


if __name__ == '__main__':
    main()
