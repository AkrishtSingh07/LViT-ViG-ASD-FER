from tensorflow import keras
from tensorflow.keras import layers


def build_classifier(feat_dim: int, num_classes: int, dropout: float = 0.4):
    return keras.Sequential([
        layers.Input(shape=(feat_dim,)),
        layers.LayerNormalization(),
        layers.Dense(512, activation='gelu'),
        layers.Dropout(dropout),
        layers.Dense(256, activation='gelu'),
        layers.Dropout(dropout / 2),
        layers.Dense(num_classes, activation='softmax'),
    ], name='ferac_classifier')
