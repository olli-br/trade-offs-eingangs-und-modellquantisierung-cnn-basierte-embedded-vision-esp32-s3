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
#   03_Modellentwicklung/src/tflite_bias.py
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
import struct
import numpy as np
INT32_MIN = -(2 ** 31)
INT32_MAX = 2 ** 31 - 1
BIAS_LIMIT = 2 ** 30
OPS_WITH_BIAS = {3: "CONV_2D", 4: "DEPTHWISE_CONV_2D", 9: "FULLY_CONNECTED"}
TYPE_INT8, TYPE_INT32 = 9, 2

class _Flatbuffer:
    def __init__(self, data):
        self.data = data

    def _get(self, fmt, pos):
        return struct.unpack_from(fmt, self.data, pos)[0]

    def deref(self, pos):
        return pos + self._get("<I", pos)

    def field(self, table, index):
        vtable = table - self._get("<i", table)
        offset = 4 + 2 * index
        if offset >= self._get("<H", vtable):
            return 0
        relative = self._get("<H", vtable + offset)
        return table + relative if relative else 0

    def scalar(self, table, index, fmt, default=0):
        pos = self.field(table, index)
        return self._get(fmt, pos) if pos else default

    def vector(self, table, index):
        pos = self.field(table, index)
        if not pos:
            return 0, 0
        start = self.deref(pos)
        return start + 4, self._get("<I", start)

    def tables(self, table, index):
        start, count = self.vector(table, index)
        return [self.deref(start + 4 * i) for i in range(count)]

    def string(self, table, index):
        start, count = self.vector(table, index)
        return bytes(self.data[start:start + count]).decode("utf-8", "replace") if start else ""

    def int32s(self, table, index):
        start, count = self.vector(table, index)
        return [self._get("<i", start + 4 * i) for i in range(count)]

def _layout(data):
    if bytes(data[4:8]) != b"TFL3":
        raise ValueError("Keine TFLite-Datei (Kennung TFL3 fehlt)")
    fb = _Flatbuffer(data)
    model = fb.deref(0)
    codes = [max(fb.scalar(code, 0, "<b"), fb.scalar(code, 3, "<i")) for code in fb.tables(model, 1)]
    buffers = []
    for buffer in fb.tables(model, 4):
        start, count = fb.vector(buffer, 0)
        buffers.append({"start": start, "count": count, "offset": fb.scalar(buffer, 1, "<Q")})
    subgraphs = fb.tables(model, 2)
    if len(subgraphs) != 1:
        raise ValueError(f"Erwartet genau einen Subgraphen, gefunden: {len(subgraphs)}")
    subgraph = subgraphs[0]
    tensors = []
    for tensor in fb.tables(subgraph, 0):
        quant = None
        qpos = fb.field(tensor, 4)
        if qpos:
            qtable = fb.deref(qpos)
            scale_start, scale_count = fb.vector(qtable, 2)
            quant = {"scale_start": scale_start, "scale_count": scale_count,
                     "zero_points": [int(v) for v in np.frombuffer(
                         bytes(data[slice(*_span(fb.vector(qtable, 3), 8))]), dtype="<i8")],
                     "axis": fb.scalar(qtable, 6, "<i")}
        tensors.append({"name": fb.string(tensor, 3), "type": fb.scalar(tensor, 1, "<b"),
                        "buffer": fb.scalar(tensor, 2, "<I"), "shape": fb.int32s(tensor, 0), "quant": quant})
    operators = []
    for operator in fb.tables(subgraph, 3):
        operators.append({"code": codes[fb.scalar(operator, 0, "<I")],
                          "inputs": fb.int32s(operator, 1), "outputs": fb.int32s(operator, 2)})
    return tensors, buffers, operators

def _span(vector, item_size):
    start, count = vector
    return (start, start + count * item_size) if start else (0, 0)

def _scales(data, tensor):
    quant = tensor["quant"]
    if quant is None or quant["scale_count"] == 0:
        return np.zeros(0)
    return np.frombuffer(bytes(data[quant["scale_start"]:quant["scale_start"] + 4 * quant["scale_count"]]),
                         dtype="<f4").astype(np.float64)

def _buffer_view(data, buffers, tensor, dtype):
    buffer = buffers[tensor["buffer"]]
    if buffer["count"] == 0:
        raise ValueError(f"Tensor ohne eingebettete Daten: {tensor['name']}")
    size = int(np.prod(tensor["shape"])) * np.dtype(dtype).itemsize
    if size != buffer["count"]:
        raise ValueError(f"Puffergröße passt nicht zur Tensorform: {tensor['name']}")
    return buffer["start"], np.frombuffer(bytes(data[buffer["start"]:buffer["start"] + size]),
                                          dtype=dtype).reshape(tensor["shape"])

def find_saturated_biases(data):
    tensors, buffers, operators = _layout(data)
    found = []
    for index, operator in enumerate(operators):
        if operator["code"] not in OPS_WITH_BIAS or len(operator["inputs"]) < 3 or operator["inputs"][2] < 0:
            continue
        bias_tensor = tensors[operator["inputs"][2]]
        if bias_tensor["type"] != TYPE_INT32:
            continue
        _, bias = _buffer_view(data, buffers, bias_tensor, "<i4")
        channels = np.flatnonzero((bias.astype(np.int64) >= INT32_MAX) | (bias.astype(np.int64) <= INT32_MIN + 1))
        if channels.size == 0:
            continue
        weight_tensor = tensors[operator["inputs"][1]]
        _, weights = _buffer_view(data, buffers, weight_tensor, "<i1")
        axis = weight_tensor["quant"]["axis"] if len(_scales(data, weight_tensor)) > 1 else (
            3 if operator["code"] == 4 else 0)
        reduce_axes = tuple(i for i in range(weights.ndim) if i != axis)
        zero = np.abs(weights.astype(np.int32)).max(axis=reduce_axes) == 0
        found.append({
            "operator_index": index, "operator": OPS_WITH_BIAS[operator["code"]],
            "input_name": tensors[operator["inputs"][0]]["name"],
            "weight_name": weight_tensor["name"], "bias_name": bias_tensor["name"],
            "output_name": tensors[operator["outputs"][0]]["name"],
            "channels": [int(c) for c in channels], "n_channels": int(bias.size),
            "weights_zero": [bool(zero[c]) for c in channels],
        })
    return found

def repair_saturated_biases(data, real_bias_for):
    if not isinstance(data, bytearray):
        raise TypeError("repair_saturated_biases erwartet ein bytearray")
    found = find_saturated_biases(data)
    report = {"saturated_operators": len(found),
              "saturated_channels": int(sum(len(item["channels"]) for item in found)),
              "patched": [], "verified_channels": 0, "bias_limit": BIAS_LIMIT}
    if not found:
        return report
    tensors, buffers, operators = _layout(data)
    plans = []
    for item in found:
        operator = operators[item["operator_index"]]
        inp, weight_tensor, bias_tensor = (tensors[i] for i in operator["inputs"][:3])
        s_in = _scales(data, inp)
        s_w = _scales(data, weight_tensor)
        s_b = _scales(data, bias_tensor)
        n = item["n_channels"]
        if len(s_in) != 1 or len(s_w) != n or len(s_b) != n:
            raise RuntimeError(
                f"Bias-Korrektur: Operator {item['operator_index']} ({item['operator']}) ist nicht kanalweise "
                f"quantisiert (Skalen Eingang/Gewicht/Bias: {len(s_in)}/{len(s_w)}/{len(s_b)}) und kann so "
                "nicht korrigiert werden")
        if any(z != 0 for z in weight_tensor["quant"]["zero_points"]):
            raise RuntimeError(f"Bias-Korrektur: Gewichte nicht symmetrisch quantisiert: {item['weight_name']}")
        s_in = float(s_in[0])
        bias_start, bias = _buffer_view(data, buffers, bias_tensor, "<i4")
        weight_start, weights = _buffer_view(data, buffers, weight_tensor, "<i1")
        axis = int(weight_tensor["quant"]["axis"])
        real = np.asarray(real_bias_for(item), dtype=np.float64).reshape(-1)
        if real.shape != (n,) or not np.isfinite(real).all():
            raise RuntimeError(f"Bias-Korrektur: echte Bias-Werte für Operator {item['operator_index']} "
                               f"haben die Form {real.shape} statt ({n},)")
        saturated = np.zeros(n, dtype=bool)
        saturated[item["channels"]] = True
        stored = bias.astype(np.float64) * s_b
        tolerance = 0.5 * s_b + 1e-4 * (1.0 + np.abs(real))
        mismatch = np.flatnonzero(~saturated & (np.abs(stored - real) > tolerance))
        if (~saturated).sum() == 0 or mismatch.size:
            raise RuntimeError(
                f"Bias-Korrektur: Bias aus Keras passt nicht zur TFLite-Datei (Operator {item['operator_index']}, "
                f"{item['weight_name']}); abweichende Kanäle: {mismatch[:10].tolist()}. Export abgebrochen.")
        report["verified_channels"] += int((~saturated).sum())
        plans.append((item, real, s_in, s_w, s_b, weight_tensor, bias_tensor, bias_start, bias, weight_start, weights, axis))
    for item, real, s_in, s_w, s_b, weight_tensor, bias_tensor, bias_start, bias, weight_start, weights, axis in plans:
        for channel in item["channels"]:
            b = float(real[channel])
            old_scale = float(s_w[channel])
            wanted = max(old_scale, abs(b) / (s_in * BIAS_LIMIT))
            new_scale = np.float32(wanted)
            if float(new_scale) < wanted:
                new_scale = np.nextafter(new_scale, np.float32(np.inf))
            new_bias_scale = np.float32(np.float64(s_in) * np.float64(new_scale))
            effective = np.float64(s_in) * np.float64(new_scale)
            new_bias = int(np.round(b / effective))
            if abs(new_bias) > BIAS_LIMIT:
                raise RuntimeError(f"Bias-Korrektur: Bias passt auch nach Anpassung nicht ({new_bias})")
            channel_weights = np.take(weights, channel, axis=axis).astype(np.float64)
            new_weights = np.clip(np.round(channel_weights * old_scale / float(new_scale)), -127, 127).astype(np.int8)
            struct.pack_into("<f", data, weight_tensor["quant"]["scale_start"] + 4 * channel, float(new_scale))
            struct.pack_into("<f", data, bias_tensor["quant"]["scale_start"] + 4 * channel, float(new_bias_scale))
            struct.pack_into("<i", data, bias_start + 4 * channel, new_bias)
            changed_weights = int(np.count_nonzero(new_weights != channel_weights.astype(np.int8)))
            if changed_weights:
                index = np.indices(weights.shape)
                flat_positions = np.ravel_multi_index(
                    tuple(np.take(i, channel, axis=axis).ravel() for i in index), weights.shape)
                for pos, value in zip(flat_positions, new_weights.ravel()):
                    struct.pack_into("<b", data, weight_start + int(pos), int(value))
            report["patched"].append({
                "operator_index": item["operator_index"], "operator": item["operator"],
                "layer": item["weight_name"].split(";")[0], "channel": int(channel),
                "weights_zero": bool(np.all(channel_weights == 0)), "real_bias": b,
                "bias_int32_before": int(bias[channel]), "bias_int32_after": new_bias,
                "effective_bias_before": float(bias[channel]) * float(s_b[channel]),
                "weight_scale_before": old_scale, "weight_scale_after": float(new_scale),
                "weights_changed": changed_weights,
            })
    if find_saturated_biases(data):
        raise RuntimeError("Bias-Korrektur: Nach der Korrektur sind weiterhin Bias-Werte gekappt")
    return report