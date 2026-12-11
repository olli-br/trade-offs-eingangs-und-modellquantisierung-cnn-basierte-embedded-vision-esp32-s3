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
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/05_ptq_diagnose/aktivierungsdiagnose.py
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
from difflib import SequenceMatcher
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from src.dataset import load_variant_u8, state_to_labels
from src.preprocess import real_input_from_u8

MODES = ("320_mit_randpixeln", "320_ohne_randpixel", "640_mit_randpixeln")
SUPPORTED_FLOAT = (np.dtype("float32"), np.dtype("float64"))
SUPPORTED_INT = (np.dtype("int8"), np.dtype("uint8"))

def trace_interpreter(path, integer):
    kwargs = {"model_path": str(path), "experimental_preserve_all_tensors": True}
    if integer:
        resolver = getattr(tf.lite.experimental.OpResolverType, "BUILTIN_REF", None)
        if resolver is None:
            raise RuntimeError("BUILTIN_REF-Kernel fehlen: Aktivierungsvergleich kann nicht identisch zur Hauptdiagnose laufen")
        kwargs["experimental_op_resolver_type"] = resolver
    else:
        resolver = getattr(tf.lite.experimental.OpResolverType, "BUILTIN_WITHOUT_DEFAULT_DELEGATES", None)
        if resolver is not None:
            kwargs["experimental_op_resolver_type"] = resolver
    interpreter = tf.lite.Interpreter(**kwargs)
    interpreter.allocate_tensors()
    if not hasattr(interpreter, "_get_ops_details"):
        raise RuntimeError("TFLite-Interpreter stellt keine Operatorliste bereit")
    details = {int(item["index"]): item for item in interpreter.get_tensor_details()}
    ops = []
    for index, item in enumerate(interpreter._get_ops_details()):
        op = str(item.get("op_name", "")).upper()
        if op in ("QUANTIZE", "DEQUANTIZE", "DELEGATE"):
            continue
        candidates = []
        for tensor_index in item.get("outputs", []):
            t = details.get(int(tensor_index))
            if t is None:
                continue
            dt = np.dtype(t["dtype"])
            if (dt in SUPPORTED_INT if integer else dt in SUPPORTED_FLOAT):
                shape = tuple(int(a) for a in t["shape"])
                if shape and np.prod(shape) > 0:
                    candidates.append((int(tensor_index), shape))
        if not candidates:
            continue
        output_index, shape = candidates[0]
        ops.append({"op": op, "index": index, "output": output_index, "shape": shape,
                    "tensor_name": str(details[output_index]["name"])})
    return interpreter, details, ops

def map_operators(float_ops, int_ops):
    a = [(op["op"], op["shape"]) for op in float_ops]
    b = [(op["op"], op["shape"]) for op in int_ops]
    match = SequenceMatcher(a=a, b=b, autojunk=False)
    pairs = []
    for block in match.get_matching_blocks():
        for offset in range(block.size):
            pairs.append((float_ops[block.a + offset], int_ops[block.b + offset]))
    if len(pairs) < 15 or len(pairs) < 0.35 * min(len(float_ops), len(int_ops)):
        raise RuntimeError(f"Zu wenige eindeutig strukturell zugeordnete Operationen: "
                           f"{len(pairs)} von {len(float_ops)} FP32 / {len(int_ops)} PTQ")
    return pairs

def dequantize(tensor, detail):
    array = np.asarray(tensor)
    dtype = np.dtype(detail["dtype"])
    if dtype in SUPPORTED_FLOAT:
        return array.astype(np.float64), float("nan")
    if dtype not in SUPPORTED_INT:
        raise ValueError(f"Unerwarteter Aktivierungstyp {dtype}")
    params = detail.get("quantization_parameters", {})
    scales = np.asarray(params.get("scales", []), dtype=np.float64)
    zero = np.asarray(params.get("zero_points", []), dtype=np.float64)
    if scales.size == 0:
        scale, offset = detail["quantization"]
        scales, zero = np.array([scale]), np.array([offset])
    if scales.size == 0 or np.any(~np.isfinite(scales)) or np.any(scales <= 0):
        raise ValueError(f"Fehlende/ungültige Aktivierungsquantisierung: {detail['name']}")
    if zero.size != scales.size:
        raise ValueError(f"Fehlender Zero-Point bei {detail['name']}")
    if scales.size == 1:
        result = (array.astype(np.float64) - zero[0]) * scales[0]
    else:
        axis = int(params.get("quantized_dimension", 0))
        if not 0 <= axis < array.ndim or array.shape[axis] != len(scales):
            raise ValueError(f"Per-Channel-Skalen passen nicht zu {detail['name']}")
        new_shape = [1] * array.ndim
        new_shape[axis] = len(scales)
        result = (array.astype(np.float64) - zero.reshape(new_shape)) * scales.reshape(new_shape)
    info = np.iinfo(dtype)
    saturation = np.mean((array == info.min) | (array == info.max))
    return result, float(saturation)

def prepare_input(interpreter, image, integer):
    inp = interpreter.get_input_details()[0]
    x = real_input_from_u8(image)[None, ..., None].astype(np.float32)
    if integer:
        scale, zero_point = inp["quantization"]
        if scale <= 0:
            raise RuntimeError("PTQ-Eingangsquantisierung unzulässig")
        dtype = np.dtype(inp["dtype"])
        lim = np.iinfo(dtype)
        x = np.clip(np.round(x / scale + zero_point), lim.min, lim.max).astype(dtype)
    if x.shape != tuple(int(dim) for dim in inp["shape"]):
        raise RuntimeError(f"Falsche Inferenz-Eingabeform: {x.shape} != {inp['shape']}")
    interpreter.set_tensor(int(inp["index"]), x)
    interpreter.invoke()
    output = interpreter.get_output_details()[0]
    real_output, _ = dequantize(interpreter.get_tensor(int(output["index"])), output)
    if not np.all(np.isfinite(real_output)):
        raise RuntimeError("Nicht-endliche PTQ-/FP32-Ausgabe")
    return real_output.reshape(-1)

def select_images(validation, original_cut_fp32, original_cut_ptq, threshold):
    basic = []
    for state in sorted(validation.state.unique()):
        subset = validation[validation.state == state].sort_values("image_id").head(2)
        if len(subset) != 2:
            raise RuntimeError(f"Zu wenige Validierungsbilder für Zustand {state}")
        basic.extend(subset.image_id.astype(str))
    chosen = set(basic)
    labels = np.stack([state_to_labels(state) for state in validation.state])
    base = np.asarray(original_cut_fp32, dtype=np.float64)
    converted = np.asarray(original_cut_ptq, dtype=np.float64)
    if base.shape != (len(validation), 3) or converted.shape != base.shape:
        raise RuntimeError("Cut-Hauptlaufvorhersagen passen nicht zu den Validierungsbildern")
    selected = []
    scores = converted[:, 2] - base[:, 2]
    unwanted = ((labels[:, 2] == 0) & (base[:, 2] < threshold) & (converted[:, 2] >= threshold))
    order = np.argsort(-scores)
    for i in order:
        image_id = str(validation.iloc[int(i)].image_id)
        if unwanted[i] and image_id not in chosen:
            selected.append(image_id)
            chosen.add(image_id)
        if len(selected) >= 8:
            break
    chosen_ids = basic + selected
    selected_frame = validation.set_index("image_id", drop=False).loc[chosen_ids].reset_index(drop=True)
    selected_frame["auswahlgrund"] = ["zustandsabdeckung"] * len(basic) + ["cut_ptq_falschpositive_unterlegscheibe"] * len(selected)
    selected_frame["cut_delta_p_unterlegscheibe"] = [
        float(scores[int(validation.index[validation.image_id == image_id][0])])
        for image_id in chosen_ids
    ]
    return selected_frame

def _aggregator():
    return {"n": 0, "sum_sq_err": 0.0, "sum_abs_err": 0.0, "sum_sq_ref": 0.0,
            "max_abs_err": 0.0, "saturated": 0.0, "saturation_n": 0, "changed_label_images": 0}

def compare_one_variant(variant, mode, selected_frame, model_dir):
    fp32_path = model_dir / "fp32_reference.tflite"
    ptq_path = model_dir / f"ptq_{mode}.tflite"
    fp32, float_details, float_ops = trace_interpreter(fp32_path, False)
    quant, quant_details, int_ops = trace_interpreter(ptq_path, True)
    pairs = map_operators(float_ops, int_ops)
    stats = [_aggregator() for _ in pairs]
    outputs = []
    for row in selected_frame.itertuples(index=False):
        image = load_variant_u8(row, variant)
        f_out = prepare_input(fp32, image, False)
        q_out = prepare_input(quant, image, True)
        outputs.append({"variant": variant, "calibration": mode, "image_id": str(row.image_id),
                        "auswahlgrund": str(row.auswahlgrund),
                        "mean_abs_output_error": float(np.mean(np.abs(f_out - q_out))),
                        "max_abs_output_error": float(np.max(np.abs(f_out - q_out))),
                        "signed_output_error_washer": float(q_out[2] - f_out[2]),
                        "fp32_p_washer": float(f_out[2]), "ptq_p_washer": float(q_out[2])})
        for j, (float_op, int_op) in enumerate(pairs):
            f = np.asarray(fp32.get_tensor(float_op["output"]), dtype=np.float64)
            q_raw = quant.get_tensor(int_op["output"])
            q, saturation = dequantize(q_raw, quant_details[int_op["output"]])
            if f.shape != q.shape:
                raise RuntimeError(f"Ungleiche Aktivierungsformen für {float_op['op']} #{j}: {f.shape}, {q.shape}")
            if not np.all(np.isfinite(f)) or not np.all(np.isfinite(q)):
                raise RuntimeError(f"Nicht-endliche Aktivierung bei Operation {j}")
            delta = q - f
            st = stats[j]
            st["n"] += f.size
            st["sum_sq_err"] += float(np.sum(delta * delta))
            st["sum_abs_err"] += float(np.sum(np.abs(delta)))
            st["sum_sq_ref"] += float(np.sum(f * f))
            st["max_abs_err"] = max(st["max_abs_err"], float(np.max(np.abs(delta))))
            st["saturated"] += float(saturation * f.size)
            st["saturation_n"] += f.size
    rows = []
    for j, ((f, q), st) in enumerate(zip(pairs, stats)):
        n = st["n"]
        rmse = float(np.sqrt(st["sum_sq_err"] / n))
        ref_rms = float(np.sqrt(st["sum_sq_ref"] / n))
        rows.append({"variant": variant, "calibration": mode, "operator_position": j + 1,
                     "fp32_op_index": int(f["index"]), "ptq_op_index": int(q["index"]),
                     "operator_name": f["op"], "tensor_shape": str(f["shape"]),
                     "fp32_tensor_name": f["tensor_name"], "ptq_tensor_name": q["tensor_name"],
                     "rmse": rmse, "mae": float(st["sum_abs_err"] / n),
                     "relative_rmse": float(rmse / max(ref_rms, 1e-6)),
                     "fp32_activation_rms": ref_rms,
                     "max_abs_error": float(st["max_abs_err"]),
                     "quantized_boundary_fraction_pct": 100 * st["saturated"] / st["saturation_n"],
                     "n_images": len(selected_frame), "compared_values": n,
                     "fp32_ops_available": len(float_ops), "ptq_ops_available": len(int_ops),
                     "matched_ops": len(pairs)})
    return rows, outputs

def write_activation_report(out, layer_frame, image_frame, selected_frame):
    sections = [
        "## Schichtweise PTQ-Aktivierungsdiagnose", "",
        "FP32 und PTQ werden auf identischen Validierungsbildern verglichen; jede PTQ-Variante verwendet dieselben ursprünglichen FP32-Gewichte.",
        "Abgebildet werden automatisch strukturell zugeordnete TFLite-Operatorausgaben (gleicher Op-Typ und gleiche Ausgabeform, monotone Zuordnung). Diese Zuordnung kann bei wiederholten Operatoren mehrdeutig sein und muss bei Schlüsselbefunden geprüft werden.",
        "Nicht zugeordnete oder durch Konvertierungsfusion abweichende Operatoren bleiben ausdrücklich unverglichen.",
        "Die relative RMSE ist der RMSE der Aktivierungsabweichung, dividiert durch den RMS-Wert der zugehörigen FP32-Aktivierung.",
        "Die Grenzwertquote zählt INT8-Extremcodes und ist nur ein Sättigungsindikator, kein alleiniger Beweis für Clipping.",
        "Die erste auffällige Operation zeigt die früheste **beobachtete** Abweichung, nicht zwingend die ursächliche Operation.", "",
        f"Verwendete Validierungsbilder: {len(selected_frame)} (zustandsabdeckende Stichprobe sowie gezielt ausgewählte falsche positive Unterlegscheiben beim Cut-PTQ).",
        "Die gezielte Auswahl ist diagnostisch und **keine** repräsentative Schätzung der Fehlerraten.", "",
    ]
    for variant in ("4bit_round", "4bit_cut"):
        sections.extend([f"### {variant}", "", "| Kalibrierung | Zuordenbare Ops | Früheste Op mit relativer RMSE ≥ 0,10 | Größte relative RMSE | Fehler der Unterlegscheiben-Ausgabe (Mittelbetrag) |", "|---|---:|---|---:|---:|"])
        for mode in MODES:
            subset = layer_frame[(layer_frame.variant == variant) & (layer_frame.calibration == mode)]
            sampled = image_frame[(image_frame.variant == variant) & (image_frame.calibration == mode)]
            if len(subset) == 0:
                raise RuntimeError(f"Aktivierungsanalyse fehlt: {variant}/{mode}")
            early = subset[subset.relative_rmse >= 0.1].sort_values("operator_position")
            first = f"{early.iloc[0].operator_position}: {early.iloc[0].operator_name}" if len(early) else "keine"
            sections.append(f"| {mode} | {len(subset)} | {first} | {subset.relative_rmse.max():.3f} | {sampled.signed_output_error_washer.abs().mean():.4f} |")
        sections.append("")
    baseline = layer_frame[layer_frame.calibration.eq("320_mit_randpixeln")]
    round_base = baseline[baseline.variant.eq("4bit_round")][["operator_name", "operator_position", "tensor_shape", "relative_rmse"]]
    cut_base = baseline[baseline.variant.eq("4bit_cut")][["operator_name", "operator_position", "tensor_shape", "relative_rmse"]]
    comparable = round_base.merge(cut_base, on=["operator_name", "operator_position", "tensor_shape"], suffixes=("_round", "_cut"))
    if len(comparable):
        comparable["cut_minus_round_relative_rmse"] = comparable.relative_rmse_cut - comparable.relative_rmse_round
        comparable.to_csv(out / "aktivierungen_cut_minus_round.csv", index=False)
        strongest = comparable.sort_values("cut_minus_round_relative_rmse", ascending=False).head(8)
        sections.extend(["### Größere Aktivierungsabweichung bei Cut als bei Round", "",
                         "Nur nach Op-Position, Operatorart und Ausgabeform vergleichbare Punkte; **nicht** dieselben trainierten Gewichte.", "",
                         "| Position | Operator | Rel. RMSE Round | Rel. RMSE Cut | Differenz |",
                         "|---:|---|---:|---:|---:|"])
        for row in strongest.itertuples(index=False):
            sections.append(f"| {int(row.operator_position)} | {row.operator_name} | {row.relative_rmse_round:.3f} | {row.relative_rmse_cut:.3f} | {row.cut_minus_round_relative_rmse:+.3f} |")
        sections.append("")
        high = comparable[(comparable.cut_minus_round_relative_rmse > 0.10)
                          & (comparable.relative_rmse_cut > 1.5 * comparable.relative_rmse_round)]
        if len(high):
            earliest = high.sort_values("operator_position").iloc[0]
            sections.append(f"- **Erster verstärkter Cut-Quantisierungsfehler nach dieser Suchregel:** Operatorposition {int(earliest.operator_position)} ({earliest.operator_name}); relative RMSE Cut {earliest.relative_rmse_cut:.3f}, Round {earliest.relative_rmse_round:.3f}. Die Position ist ein diagnostischer Ansatzpunkt, kein Ursachenbeweis.")
        else:
            sections.append("- **Suchregel ohne Treffer:** Keine gemeinsam zugeordnete Operation zeigte gleichzeitig >0,10 zusätzlichen relativen RMSE und einen Fehlerfaktor über 1,5 bei Cut. Einzelabweichungen stehen in der CSV.")
        sections.append("")
    else:
        sections.append("Kein ausreichend klarer positionsgleicher Rundung/Cut-Vergleich möglich; Details stehen pro Variante in `zwischenaktivierungen.csv`.")
    standard = layer_frame[layer_frame.calibration.eq("320_mit_randpixeln")]
    sections.extend(["### Hinweise zur möglichen Ursache", ""])
    for variant in ("4bit_round", "4bit_cut"):
        subset = standard[standard.variant.eq(variant)]
        largest = subset.nlargest(3, "quantized_boundary_fraction_pct")
        relevant = largest[largest.quantized_boundary_fraction_pct >= 1.0]
        if len(relevant):
            top = ", ".join(f"Op {int(row.operator_position)} {row.operator_name}: {row.quantized_boundary_fraction_pct:.2f} %"
                            for row in relevant.itertuples(index=False))
            sections.append(f"- {variant}: auffällige Belegung der numerischen INT8-Endcodes bei {top}. Das kann auf Sättigung hindeuten, etwa bei begrenzten Aktivierungsfunktionen jedoch auch regulär auftreten.")
        else:
            sections.append(f"- {variant}: keine INT8-Op-Ausgabe mit mindestens 1 % numerischen Extremcodes im geprüften Bildsatz. Das schließt lokale Clippingeffekte nicht aus.")
    sections.extend(["", "Die neuen Messungen können eine Aktivierungsabweichung nach Operatorposition eingrenzen. Sie unterscheiden aber nicht eindeutig, ob Gewichtsquantisierung, Aktivierungsskalierung, eine Fusionsentscheidung oder vorgelagerte Fehler die beobachtete Abweichung verursacht.", "",
                     "### Interpretation und Grenzen", "",
                     "- Eine früh auftretende Aktivierungsabweichung kann Fehler verstärken, aber auch durch eine spätere Fehlerskalierung oder Gewichtsquantisierung verursacht sein.",
                     "- Die Konvertierung verändert sowohl Gewichte als auch Aktivierungen. Dieser Vergleich isoliert **nicht** die Wirkung der Gewichtsquantisierung.",
                     "- Wenn Cut deutlich stärkere Abweichungen bei gleicher oder ähnlicher Kalibrierung zeigt, ist dies ein Indiz für höhere Empfindlichkeit gegenüber der INT8-Konvertierung, nicht automatisch ein Codefehler.",
                     "- Eindeutige Ursachenzuordnung erfordert gegebenenfalls kontrollierte Änderungen der Quantisierungsstrategie mit denselben Modellgewichten und eine unabhängige Prüfung des Konverters.",
                     "", "Dateien: `zwischenaktivierungen.csv`, `aktivierungsausgaben_bilder.csv`, `aktivierungsbilder.csv`, gegebenenfalls `aktivierungen_cut_minus_round.csv`.", ""])
    with (out / "befund.md").open("a", encoding="utf-8") as handle:
        handle.write("\n" + "\n".join(sections))

def run_activation_diagnosis(out, validation, cut_original_fp32, cut_original_ptq, threshold):
    selected = select_images(validation, cut_original_fp32, cut_original_ptq, threshold)
    selected[["image_id", "state", "auswahlgrund", "cut_delta_p_unterlegscheibe"]].to_csv(out / "aktivierungsbilder.csv", index=False)
    rows, images = [], []
    for variant in ("4bit_round", "4bit_cut"):
        for mode in MODES:
            print(f"----- Aktivierungen: {variant} / {mode} -----", flush=True)
            layer, output = compare_one_variant(variant, mode, selected, out / "modelle" / variant)
            rows.extend(layer)
            images.extend(output)
    layer_frame = pd.DataFrame(rows)
    image_frame = pd.DataFrame(images)
    if layer_frame.empty or image_frame.empty:
        raise RuntimeError("Aktivierungsanalyse lieferte keine Ergebnisse")
    layer_frame.to_csv(out / "zwischenaktivierungen.csv", index=False)
    image_frame.to_csv(out / "aktivierungsausgaben_bilder.csv", index=False)
    write_activation_report(out, layer_frame, image_frame, selected)
    return {"n_images": len(selected), "n_operator_rows": len(layer_frame),
            "compared_layers_min": int(layer_frame.groupby(["variant", "calibration"]).size().min()),
            "most_negative_cut_washer_output_shift": float(image_frame[image_frame.variant.eq("4bit_cut")].signed_output_error_washer.min())}