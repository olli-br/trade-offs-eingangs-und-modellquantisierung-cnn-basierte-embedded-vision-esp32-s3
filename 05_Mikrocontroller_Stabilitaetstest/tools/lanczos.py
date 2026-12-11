#!/usr/bin/env python3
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
#   Mikrocontroller-Stabilitaetstest (Kamera-Dauertest)
#
# Projektpfad:
#   05_Mikrocontroller_Stabilitaetstest/tools/lanczos.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT AND MIT-CMU
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



# Drittanbieter-Hinweis (angepasste Lanczos-Implementierung):
# Grundlage: Pillow 11.3.0, src/libImaging/Resample.c (MIT-CMU).
# Copyright (c) 1997-2011 by Secret Labs AB
# Copyright (c) 1995-2011 by Fredrik Lundh and contributors
# Copyright (c) 2010 by Jeffrey A. Clark and contributors
# Vollstaendiger Lizenztext ab Repository-Stamm:
# LICENSES/LICENSE-Pillow-11.3.0.txt
# Der obige Copyright-Vermerk gilt fuer die eigenen Anteile.

import math

PRECISION_BITS = 32 - 8 - 2
SUPPORT = 3.0

def _sinc(x):
    if x == 0.0:
        return 1.0
    x = x * math.pi
    return math.sin(x) / x

def _lanczos(x):
    if -SUPPORT <= x < SUPPORT:
        return _sinc(x) * _sinc(x / 3.0)
    return 0.0

def koeffizienten(in_size, out_size):
    """Gibt (ksize, bounds, coeffs) zurueck, bounds als Liste (xmin, anzahl)."""
    scale = filterscale = float(in_size) / out_size
    if filterscale < 1.0:
        filterscale = 1.0
    support = SUPPORT * filterscale
    ksize = int(math.ceil(support)) * 2 + 1
    bounds = []
    coeffs = []
    for xx in range(out_size):
        center = (xx + 0.5) * scale
        ss = 1.0 / filterscale
        xmin = int(center - support + 0.5)
        if xmin < 0:
            xmin = 0
        xmax = int(center + support + 0.5)
        if xmax > in_size:
            xmax = in_size
        xmax -= xmin
        k = []
        ww = 0.0
        for x in range(xmax):
            w = _lanczos((x + xmin - center + 0.5) * ss)
            k.append(w)
            ww += w
        if ww != 0.0:
            k = [w / ww for w in k]
        fixed = []
        for w in k:
            if w < 0:
                fixed.append(int(-0.5 + w * (1 << PRECISION_BITS)))
            else:
                fixed.append(int(0.5 + w * (1 << PRECISION_BITS)))
        bounds.append((xmin, xmax))
        coeffs.append(fixed + [0] * (ksize - xmax))
    return ksize, bounds, coeffs

def _clip8(v):
    if v >= (1 << PRECISION_BITS << 8):
        return 255
    if v <= 0:
        return 0
    return v >> PRECISION_BITS

def referenz(gray, width, height, out_size):
    """Langsame, reine Python-Referenz der Firmware-Rechnung (fuer Tests)."""
    side = min(width, height)
    x0 = (width - side) // 2
    y0 = (height - side) // 2
    ksize, bounds, coeffs = koeffizienten(side, out_size)
    first = bounds[0][0]
    last = bounds[-1][0] + bounds[-1][1]
    start = 1 << (PRECISION_BITS - 1)
    tmp = []
    for r in range(last - first):
        row = gray[(y0 + first + r) * width + x0:(y0 + first + r) * width + x0 + side]
        tmp.append([_clip8(start + sum(row[xmin + x] * coeffs[xx][x] for x in range(n)))
                    for xx, (xmin, n) in enumerate(bounds)])
    out = bytearray(out_size * out_size)
    for yy, (ymin, n) in enumerate(bounds):
        for xx in range(out_size):
            out[yy * out_size + xx] = _clip8(
                start + sum(tmp[ymin - first + y][xx] * coeffs[yy][y] for y in range(n)))
    return bytes(out)