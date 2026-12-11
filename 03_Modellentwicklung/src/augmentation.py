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
#   03_Modellentwicklung/src/augmentation.py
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
import math
import random
import numpy as np
from PIL import Image, ImageOps
from .utils import stable_int_seed

def _border_median(a):
    border = np.concatenate([a[0, :], a[-1, :], a[:, 0], a[:, -1]])
    return int(np.median(border))

def augmentation_parameters(image_id, seed, cfg):
    rng = random.Random(stable_int_seed(seed, f"augment:{image_id}"))
    return {
        "derived_seed": stable_int_seed(seed, f"augment:{image_id}"),
        "rotation_deg": rng.uniform(-float(cfg["rotation_deg"]), float(cfg["rotation_deg"])),
        "translate_x_fraction": rng.uniform(-float(cfg["translate_fraction"]), float(cfg["translate_fraction"])),
        "translate_y_fraction": rng.uniform(-float(cfg["translate_fraction"]), float(cfg["translate_fraction"])),
        "scale": rng.uniform(float(cfg["scale_min"]), float(cfg["scale_max"])),
        "horizontal_flip": rng.random() < float(cfg["horizontal_flip_probability"]),
        "vertical_flip": rng.random() < float(cfg["vertical_flip_probability"]),
    }

def deterministic_augment_u8(a, image_id, seed, cfg):
    params = augmentation_parameters(image_id, seed, cfg)
    rotation = params["rotation_deg"]
    translate_x = params["translate_x_fraction"]
    translate_y = params["translate_y_fraction"]
    scale = params["scale"]
    horizontal_flip = params["horizontal_flip"]
    vertical_flip = params["vertical_flip"]
    image = Image.fromarray(a)
    width, height = image.size
    fill = _border_median(a)
    if horizontal_flip:
        image = ImageOps.mirror(image)
    if vertical_flip:
        image = ImageOps.flip(image)
    theta = math.radians(rotation)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    inverse_scale = 1.0 / scale
    aa = cos_t * inverse_scale
    bb = sin_t * inverse_scale
    dd = -sin_t * inverse_scale
    ee = cos_t * inverse_scale
    cx = width / 2
    cy = height / 2
    tx = translate_x * width
    ty = translate_y * height
    cc = cx - aa * (cx + tx) - bb * (cy + ty)
    ff = cy - dd * (cx + tx) - ee * (cy + ty)
    image = image.transform(
        (width, height),
        Image.Transform.AFFINE,
        (aa, bb, cc, dd, ee, ff),
        resample=Image.Resampling.BILINEAR,
        fillcolor=fill,
    )
    return np.asarray(image, dtype=np.uint8)