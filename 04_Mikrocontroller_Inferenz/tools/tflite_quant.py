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
#   Mikrocontroller-Inferenz
#
# Projektpfad:
#   04_Mikrocontroller_Inferenz/tools/tflite_quant.py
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



import struct

def output_quantization(path):
    b = path.read_bytes()
    if b[4:8] != b'TFL3':
        raise ValueError('Kein TFLite-FlatBuffer: ' + str(path))

    def u32(p):
        return struct.unpack_from('<I', b, p)[0]

    def i32(p):
        return struct.unpack_from('<i', b, p)[0]

    def field(table, index):
        vt = table - i32(table)
        size = struct.unpack_from('<H', b, vt)[0]
        slot = vt + 4 + 2 * index
        if slot + 2 > vt + size:
            return None
        delta = struct.unpack_from('<H', b, slot)[0]
        return table + delta if delta else None

    def offset(p):
        return p + u32(p)

    def vec_element(p, n):
        v = offset(p)
        if n >= u32(v):
            raise ValueError('TFLite-Vector zu kurz')
        position = v + 4 + 4 * n
        return offset(position)

    def vec_scalar(p, index, fmt):
        v = offset(p)
        if index >= u32(v):
            raise ValueError('TFLite-Skalar-Vector zu kurz')
        size = struct.calcsize(fmt)
        return struct.unpack_from('<' + fmt, b, v + 4 + index * size)[0]

    model = u32(0)
    sub = vec_element(field(model, 2), 0)
    outputs = field(sub, 2)
    tensor_index = int(vec_scalar(outputs, 0, 'i'))
    tensor = vec_element(field(sub, 0), tensor_index)
    quant_field = field(tensor, 4)
    if quant_field is None:
        return (0.0, 0)
    quant = offset(quant_field)
    scale_field = field(quant, 2)
    zero_field = field(quant, 3)
    if scale_field is None or zero_field is None:
        return (0.0, 0)
    return (float(vec_scalar(scale_field, 0, 'f')), int(vec_scalar(zero_field, 0, 'q')))