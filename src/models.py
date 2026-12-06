"""Keras Functional API model builders for the two capstone notebooks.

Both models are built with tf.keras.Model(inputs=..., outputs=...) - the
Sequential API is never used.

Used by:
    notebooks/01_stroke_classification.ipynb
    notebooks/02_used_cars_regression.ipynb
"""

from __future__ import annotations

from tensorflow import keras
from tensorflow.keras import layers, regularizers


def build_used_cars_resnet(num_features: int = 34) -> keras.Model:
    """Tabular ResNet for used-car price regression (log target).

    Input projection to 128, one 128-wide residual block with a skip
    connection, one bottleneck block to 64 with a projected shortcut, linear
    output. L2(1e-4) everywhere, BatchNorm and swish, Dropout 0.3 then 0.2.
    """
    inputs = layers.Input(shape=(num_features,), name="tabular_input")

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), name="proj_dense")(inputs)
    x = layers.BatchNormalization(name="proj_bn")(x)
    x = layers.Activation("swish", name="proj_act")(x)

    shortcut_1 = x
    r1 = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), name="res1_dense_a")(x)
    r1 = layers.BatchNormalization(name="res1_bn_a")(r1)
    r1 = layers.Activation("swish", name="res1_act_a")(r1)
    r1 = layers.Dropout(0.3, name="res1_drop_a")(r1)
    r1 = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4), name="res1_dense_b")(r1)
    r1 = layers.BatchNormalization(name="res1_bn_b")(r1)
    x = layers.Add(name="res1_add")([shortcut_1, r1])
    x = layers.Activation("swish", name="res1_out_act")(x)

    shortcut_2 = layers.Dense(64, name="shortcut_proj_2")(x)
    r2 = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4), name="res2_dense_a")(x)
    r2 = layers.BatchNormalization(name="res2_bn_a")(r2)
    r2 = layers.Activation("swish", name="res2_act_a")(r2)
    r2 = layers.Dropout(0.2, name="res2_drop_a")(r2)
    r2 = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4), name="res2_dense_b")(r2)
    r2 = layers.BatchNormalization(name="res2_bn_b")(r2)
    x = layers.Add(name="res2_add")([shortcut_2, r2])
    x = layers.Activation("swish", name="res2_out_act")(x)

    outputs = layers.Dense(1, activation="linear", name="pred_price")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Tabular_ResNet_Craigslist")


def build_stroke_model(num_features: int = 16) -> keras.Model:
    """Imbalanced binary classifier for stroke risk.

    64 -> 64 with a projected skip connection from the input, then 32, then a
    sigmoid head. L2(0.001), BatchNorm and Dropout 0.3. 9,025 parameters.

    Note: the notebook builds this model with default layer names. The names
    below are added here because the brief asks for semantic naming; the layer
    configuration, order and parameter count are identical.
    """
    inputs = layers.Input(shape=(num_features,), name="clinical_input")

    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001), name="block1_dense")(inputs)
    x = layers.BatchNormalization(name="block1_bn")(x)
    x = layers.Dropout(0.3, name="block1_drop")(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(0.001), name="block2_dense")(x)
    x = layers.BatchNormalization(name="block2_bn")(x)
    x = layers.Dropout(0.3, name="block2_drop")(x)

    shortcut = layers.Dense(64, use_bias=False, name="skip_proj")(inputs)
    x = layers.Add(name="skip_add")([x, shortcut])
    x = layers.Activation("relu", name="skip_act")(x)

    x = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(0.001), name="block3_dense")(x)
    x = layers.BatchNormalization(name="block3_bn")(x)
    x = layers.Dropout(0.3, name="block3_drop")(x)

    outputs = layers.Dense(1, activation="sigmoid", name="pred_stroke_prob")(x)
    return keras.Model(inputs=inputs, outputs=outputs, name="Stroke_model")


def used_cars_callbacks(checkpoint_path: str = "best_craigslist_resnet.keras") -> list:
    """EarlyStopping(10) with weight restoration, LR halving, best-checkpoint saving."""
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]


def stroke_callbacks(checkpoint_path: str = "best_stroke_model.keras") -> list:
    """Same protocol as the regression run; validation loss is the monitor."""
    return [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
        keras.callbacks.ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]
