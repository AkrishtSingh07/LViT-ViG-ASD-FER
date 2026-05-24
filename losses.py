import tensorflow as tf
import numpy as np
from .saliency import build_fer_edge_mask
from config import SALIENCY_LAMBDA, FOCAL_GAMMA

EDGE_MASK = build_fer_edge_mask(7, 7)


def make_crossentropy():
    def ce_loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        return tf.reduce_mean(-tf.reduce_sum(y_true * tf.math.log(y_pred), axis=1))

    ce_loss.__name__ = 'cross_entropy'
    return ce_loss


def make_vig_saliency_loss(weights_array: np.ndarray,
                           gamma: float = FOCAL_GAMMA,
                           lambda_spatial: float = SALIENCY_LAMBDA):
    wt = tf.constant(weights_array, dtype=tf.float32)

    def vig_loss(y_true, y_pred, feat_spatial=None):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        ce     = -y_true * tf.math.log(y_pred)
        w      = tf.reduce_sum(wt * y_true, axis=1, keepdims=True)
        focal  = tf.pow(1.0 - y_pred, gamma)
        base   = tf.reduce_mean(tf.reduce_sum(w * focal * ce, axis=1))

        if feat_spatial is not None:
            s_min  = tf.reduce_min(feat_spatial, axis=1, keepdims=True)
            s_max  = tf.reduce_max(feat_spatial, axis=1, keepdims=True)
            s_norm = (feat_spatial - s_min) / (s_max - s_min + 1e-8)
            edge_p = tf.reduce_mean(tf.reduce_sum(s_norm * EDGE_MASK, axis=1))
            return base + lambda_spatial * edge_p

        return base

    vig_loss.__name__ = 'vig_saliency_loss'
    return vig_loss
