import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    balanced_accuracy_score, f1_score, classification_report, confusion_matrix
)


def evaluate(classifier, backbone, valid_gen, device: str = 'cuda'):
    backbone.eval()
    all_preds, all_trues = [], []
    for step in range(len(valid_gen)):
        f_np, l_oh = valid_gen[step]
        p = classifier(
            tf.constant(f_np, dtype=tf.float32), training=False
        ).numpy()
        all_preds.extend(np.argmax(p, 1))
        all_trues.extend(np.argmax(l_oh, 1))
    return np.array(all_trues), np.array(all_preds)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        'accuracy'          : float(np.mean(y_true == y_pred)),
        'balanced_accuracy' : float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1'          : float(f1_score(y_true, y_pred, average='macro',    zero_division=0)),
        'weighted_f1'       : float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
    }


def print_report(y_true: np.ndarray, y_pred: np.ndarray,
                 class_names: list, label: str = ''):
    if label:
        print(f"\n  [{label}] Classification Report:")
    print(classification_report(y_true, y_pred,
                                target_names=class_names, zero_division=0))


def print_ablation_table(arch_label: str, metrics: dict):
    mA, mB, mC = metrics['A'], metrics['B'], metrics['C']
    print("\n" + "=" * 70)
    print(f"  [{arch_label}] ABLATION COMPARISON")
    print("=" * 70)
    print(f"  {'Metric':<22} {'Run A':>10} {'Run B':>13} {'Run C':>13}")
    print("  " + "-" * 64)
    for key in mA:
        a, b, c = mA[key], mB[key], mC[key]
        db, dc  = b - a, c - b
        ab = '▲' if db > 0 else ('▼' if db < 0 else '—')
        ac = '▲' if dc > 0 else ('▼' if dc < 0 else '—')
        print(f"  {key:<22} {a:>10.4f} "
              f"{b:>10.4f}{ab}{abs(db):.3f} "
              f"{c:>10.4f}{ac}{abs(dc):.3f}")
    print("=" * 70)
