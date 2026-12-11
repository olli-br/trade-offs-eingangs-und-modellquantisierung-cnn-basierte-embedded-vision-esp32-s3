# =============================================================================
# Bachelorarbeit | Embedded Vision auf dem ESP32-S3
# =============================================================================
#
# Arbeit:
#   Systematische Analyse der Trade-offs zwischen Eingangs- und
#   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
#   auf einem ESP32-S3-Mikrocontroller
#
# Teilbereich:
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/src/modeling.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



from __future__ import annotations
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import numpy as np
import tensorflow as tf
from . import eingang

def build_grayscale_mobilenetv2(alpha, dropout, seed, input_shape=None, imagenet_weights=True):
    if input_shape is None:
        input_shape = eingang.form_hwc()
    if tuple(input_shape) != eingang.form_hwc():
        raise ValueError(f"Laut Konfiguration wird {eingang.form_hwc()} erwartet, erhalten: {input_shape}")
    tf.keras.utils.set_random_seed(seed)
    rgb_weights = "imagenet" if imagenet_weights else None
    rgb = tf.keras.applications.MobileNetV2(
        input_shape=(input_shape[0], input_shape[1], 3),
        alpha=alpha,
        include_top=False,
        weights=rgb_weights,
    )
    gray = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        alpha=alpha,
        include_top=False,
        weights=None,
    )
    for gray_layer in gray.layers:
        if not gray_layer.weights:
            continue
        rgb_layer = rgb.get_layer(gray_layer.name)
        rgb_weights_values = rgb_layer.get_weights()
        if gray_layer.name == "Conv1":
            gray_layer.set_weights([rgb_weights_values[0].sum(axis=2, keepdims=True)])
        else:
            gray_weights = gray_layer.get_weights()
            if [x.shape for x in gray_weights] != [x.shape for x in rgb_weights_values]:
                raise RuntimeError(f"Layerform abweichend: {gray_layer.name}")
            gray_layer.set_weights(rgb_weights_values)
    inp = tf.keras.Input(input_shape, name="image")
    x = gray(inp, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
    x = tf.keras.layers.Dropout(dropout, seed=seed, name="dropout")(x)
    out = tf.keras.layers.Dense(
        3,
        activation="sigmoid",
        kernel_initializer=tf.keras.initializers.GlorotUniform(seed=seed),
        bias_initializer="zeros",
        name="presence",
    )(x)
    return tf.keras.Model(inp, out, name="mobilenetv2_gray_multilabel"), gray, rgb

def verify_gray_projection(gray, rgb, seed=123):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, (4, *eingang.form_hwc())).astype(np.float32)
    a = gray(x, training=False).numpy()
    b = rgb(np.repeat(x, 3, axis=-1), training=False).numpy()
    diff = np.abs(a - b)
    return {
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
    }

def compile_model(model, learning_rate):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_accuracy", threshold=0.5)],
    )

def set_head_only(model):
    model.layers[1].trainable = False

def set_finetune(model, from_name):
    backbone = model.layers[1]
    backbone.trainable = True
    seen = False
    found = False
    for layer in backbone.layers:
        if layer.name == from_name:
            seen = True
            found = True
        layer.trainable = bool(seen)
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    if not found:
        raise ValueError(f"Fine-Tune-Layer fehlt: {from_name}")