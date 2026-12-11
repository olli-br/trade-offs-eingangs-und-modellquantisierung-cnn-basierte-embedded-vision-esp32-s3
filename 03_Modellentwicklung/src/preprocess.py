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
#   03_Modellentwicklung/src/preprocess.py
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
import numpy as np
from .augmentation import deterministic_augment_u8
from .dataset import (
    load_u8,
    load_variant_u8,
    quantize_4bit_u8,
    quantize_4bit_cut_u8,
    quantize_floyd_steinberg_u8,
)

def requantize_from_master(image_u8, bit_depth):
    if bit_depth == 8:
        return np.asarray(image_u8, dtype=np.uint8)
    if bit_depth in (4, "4bit_round"):
        return quantize_4bit_u8(image_u8)
    if bit_depth == "4bit_cut":
        return quantize_4bit_cut_u8(image_u8)
    if bit_depth == "4bit_dithered":
        return quantize_floyd_steinberg_u8(image_u8)
    if bit_depth == "4bit_cut_dithered":
        return quantize_floyd_steinberg_u8(image_u8, "4bit_cut")
    raise ValueError(f"Unbekannte Eingangsvariante: {bit_depth!r}")

def training_image_u8(row, bit_depth, seed, augmentation_cfg):
    master = load_u8(row.path8)
    augmented = deterministic_augment_u8(master, row.image_id, seed, augmentation_cfg)
    return requantize_from_master(augmented, bit_depth)

def split_image_u8(row, bit_depth, split, seed, augmentation_cfg, training_view="original"):
    if split == "training" and training_view == "augmented":
        return training_image_u8(row, bit_depth, seed, augmentation_cfg)
    if training_view != "original":
        raise ValueError(f"Unzulässige Ansicht für Split {split}: {training_view}")
    return load_variant_u8(row, bit_depth)

def real_input_from_u8(a):
    return (a.astype(np.float32) - 128.0) / 128.0