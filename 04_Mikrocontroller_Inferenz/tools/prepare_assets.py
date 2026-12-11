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
#   04_Mikrocontroller_Inferenz/tools/prepare_assets.py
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



import argparse
import csv
import json
import shutil
from pathlib import Path
import numpy as np
from common import dump_json, work_root
from tflite_quant import output_quantization

METHODS = ('FP32', 'PTQ', 'QAT')
BASE = ('8bit', '4bit_round', '4bit_cut')
DITHER = ('4bit_dithered', '4bit_cut_dithered')
CODES = {'8bit': '8', '4bit_round': '4r', '4bit_cut': '4c',
         '4bit_dithered': '4rd', '4bit_cut_dithered': '4cd'}
SUFFIX = {'FP32': 'fp32', 'PTQ': 'ptq', 'QAT': 'qat'}

def names(variants):
    return {CODES[v] + SUFFIX[m]: f'{v}_{m}' for v in variants for m in METHODS}

def find_summary(run):
    root = Path(run).expanduser().resolve()
    candidates = (root, root/'seed_summary', root/'seed_series'/'seed_summary')
    matches = [p for p in candidates if (p/'golden_vectors_manifest.json').is_file()]
    if len(matches) != 1:
        raise SystemExit(f'Genau ein abgeschlossener seed_summary-Ordner erwartet: {run}')
    return matches[0]

def load_vectors(npz, key):
    with np.load(npz, allow_pickle=False) as v:
        ids = [str(x) for x in v['image_id']]
        states = [str(x) for x in v['state']]
        images = np.asarray(v['input_u8'])
        if images.ndim == 4 and images.shape[-1] == 1:
            images = images[..., 0]
        tensors = np.asarray(v['input_tensor'])
        probabilities = np.asarray(v['output_probability'], dtype=np.float32)
    if len(ids) != 24 or len(set(ids)) != 24 or images.ndim != 3 or images.shape[0] != 24:
        raise SystemExit(f'Ungueltiger Verifikationssatz: {key}')
    if images.shape[1] != images.shape[2] or images.shape[1] not in (96, 128):
        raise SystemExit(f'Ungueltige Aufloesung: {key}')
    if images.dtype != np.uint8 or probabilities.shape != (24, 3) or not np.isfinite(probabilities).all():
        raise SystemExit(f'Ungueltige Bild-/Ausgabewerte: {key}')
    return ids, states, images, tensors, probabilities

def reconstruction(images, variant):
    if variant == '8bit':
        return np.asarray(images, dtype=np.uint8)
    if variant in ('4bit_round', '4bit_dithered'):
        if np.any(images % 17):
            raise SystemExit(f'Nicht-zulaessige Round-Werte: {variant}')
        return (images // 17).astype(np.uint8)
    if variant in ('4bit_cut', '4bit_cut_dithered'):
        if np.any(images < 8) or np.any((images - 8) % 16):
            raise SystemExit(f'Nicht-zulaessige Cut-Werte: {variant}')
        return ((images.astype(np.int16) - 8) // 16).astype(np.uint8)
    raise SystemExit(f'Ungueltige Bildvariante: {variant}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--training-run', required=True)
    ap.add_argument('--work-root', required=True)
    ap.add_argument('--dithering-run')
    a = ap.parse_args()
    summary = find_summary(a.training_run)
    manifest = json.loads((summary/'golden_vectors_manifest.json').read_text(encoding='utf-8'))
    if float(manifest.get('threshold', -1)) != 0.5 or list(manifest.get('class_order', [])) != ['screw', 'nut', 'washer']:
        raise SystemExit('Klassenausgabe oder Schwelle im Modellmanifest ungueltig')
    seed = int(manifest['representative_seed'])
    variants = DITHER if a.dithering_run else BASE
    primary = names(variants)
    if not a.dithering_run and set(manifest.get('main_variants', [])) != set(primary.values()):
        raise SystemExit('Neun Hauptmodelle fehlen oder das Manifest stammt aus einer anderen Pipeline')
    cross = {}
    if not a.dithering_run and manifest.get('cross_input_variants'):
        for key, link in manifest['cross_input_variants'].items():
            source = str(link.get('input_variant'))
            method = str(link.get('method'))
            model_key = str(link.get('model_key'))
            if method not in METHODS or source not in BASE or model_key not in primary.values() or link.get('unchanged_model') is not True:
                raise SystemExit(f'Ungueltiger Cross-Feeding-Verweis: {key}')
            if key not in manifest['vectors'] or (key != f'{model_key}_on_{source}'):
                raise SystemExit(f'Cross-Feeding-Referenz nicht eindeutig: {key}')
            if (source == '8bit') == model_key.startswith('8bit_'):
                raise SystemExit(f'Cross-Feeding ohne Eingabewechsel: {key}')
            if (source == '8bit' and int(link['input_bit_depth']) != 8) or (source != '8bit' and int(link['input_bit_depth']) != 4):
                raise SystemExit(f'Cross-Feeding-Bitbreite falsch: {key}')
            srcmodel = {v: k for k, v in primary.items()}[model_key]
            alias = f'{srcmodel}_on{CODES[source]}'
            cross[alias] = (key, model_key, source)
        expected = {f'{model}_{meth}_on_{src}' for src in ('4bit_round', '4bit_cut') for meth in METHODS for model in ('8bit',)}
        expected |= {f'{src}_{meth}_on_8bit' for src in ('4bit_round', '4bit_cut') for meth in METHODS}
        if set(manifest['cross_input_variants']) != expected:
            raise SystemExit('Zwoelf 96x96-Kreuzversuche erwartet')
    dither_summary = None
    if a.dithering_run:
        dither_root = Path(a.dithering_run).expanduser().resolve()
        dither_summary = dither_root/'auswertung'
        metadata = json.loads((dither_summary/'metadaten.json').read_text(encoding='utf-8'))
        if int(metadata['reference_seed']) != seed:
            raise SystemExit('Dithering-Referenzseed stimmt nicht mit dem Hauptlauf ueberein')
        original_main = Path(metadata['source_hauptlauf'])
        if original_main.name != summary.parent.parent.name:
            raise SystemExit('Dithering-Zusatzversuch referenziert einen anderen Hauptlauf')
        if set(metadata.get('training_new_variants_only', [])) != set(DITHER):
            raise SystemExit('Dithering-Zusatzversuch enthaelt nicht beide erwarteten Varianten')
    wr = work_root(a.work_root)
    temporary = wr/'assets_new'
    if temporary.exists():
        shutil.rmtree(temporary)
    (temporary/'models').mkdir(parents=True)
    (temporary/'reference').mkdir()
    records, buffers = {}, {}
    canonical_ids = canonical_states = baseline = None
    dims = None
    jobs = [(alias, model_key, model_key, model_key, model_key.rsplit('_', 1)[0], 'main')
            for alias, model_key in primary.items()]
    jobs += [(alias, original, model_key, model_key, source, 'cross') for alias, (original, model_key, source) in cross.items()]
    for alias, ref_key, model_key, _, source, role in jobs:
        method = model_key.rsplit('_', 1)[-1]
        if method not in METHODS:
            raise SystemExit(f'Ungueltiges Modellverfahren: {model_key}')
        source_dir = (dither_summary if a.dithering_run else summary)
        vec_info = manifest['vectors'].get(ref_key) if not a.dithering_run else None
        vec_path = (source_dir / ('golden_vectors/' + ref_key + '.npz')) if a.dithering_run else summary / vec_info['path']
        if not vec_path.is_file():
            raise SystemExit(f'Golden Vectors fehlen: {ref_key} ({vec_path})')
        ids, states, images, tensor, probabilities = load_vectors(vec_path, ref_key)
        if canonical_ids is None:
            canonical_ids, canonical_states, dims = ids, states, tuple(images.shape[1:])
        elif ids != canonical_ids or states != canonical_states or tuple(images.shape[1:]) != dims:
            raise SystemExit(f'Bildidentitaeten oder Bildgroessen unterscheiden sich: {alias}')
        h, w = dims
        if (h, w) == (128, 128) and manifest.get('seed_selection_mode') != 'shared_96x96_mcu_seed':
            raise SystemExit('128x128-Modelle muessen den 96x96-Messseed verwenden')
        if a.dithering_run and (h, w) != (96, 96):
            raise SystemExit('Dithering-MCU-Messungen nur 96x96')
        expected = ((images.astype(np.float32)-np.float32(128))/np.float32(128)) if method == 'FP32' else (images.astype(np.int16)-128).astype(np.int8)
        if tensor.dtype != expected.dtype or not np.array_equal(tensor.reshape((24, h, w)), expected):
            raise SystemExit(f'Golden-Eingabetensor widerspricht Bildrekonstruktion: {alias}')
        reconstruction(images, source)
        if source != '8bit':
            with np.load(vec_path, allow_pickle=False) as raw:
                if 'input_packed_4bit' not in raw:
                    raise SystemExit(f'Gepackte Golden-Vector-Bilder fehlen: {alias}')
                q = reconstruction(images, source).reshape(24, -1)
                repacked = ((q[:, ::2] << 4) | q[:, 1::2]).astype(np.uint8)
                if not np.array_equal(repacked, raw['input_packed_4bit']):
                    raise SystemExit(f'Bitpacking widerspricht Modellreferenz: {alias}')
        if source not in buffers:
            buffers[source] = images.copy()
        elif not np.array_equal(buffers[source], images):
            raise SystemExit(f'Bildvariante unterscheidet sich zwischen Modellen: {alias}')
        if role == 'cross' and model_key not in primary.values():
            raise SystemExit(f'Unbekanntes Kreuzbetriebsmodell: {alias}')
        model_base = {v: k for k, v in primary.items()}[model_key]
        out_model = temporary/'models'/f'{model_base}.tflite'
        modelpath = ((dither_summary/'mcu_modelle'/f'{model_key}.tflite') if a.dithering_run else summary / manifest['mcu_models'][model_key]['file'])
        if not modelpath.is_file():
            raise SystemExit(f'Modelldatei fehlt: {modelpath}')
        model_bytes = modelpath.read_bytes()
        if not out_model.is_file():
            out_model.write_bytes(model_bytes)
        elif out_model.read_bytes() != model_bytes:
            raise SystemExit(f'Kreuzbetrieb und Hauptlauf referenzieren verschiedene Modellbytes: {alias}')
        refout = temporary/'reference'/f'{alias}.csv'
        with refout.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['image_index', 'image_id', 'state_id', 'p_screw', 'p_nut', 'p_washer', 'd_screw', 'd_nut', 'd_washer'])
            for i, (image_id, state, p) in enumerate(zip(ids, states, probabilities)):
                writer.writerow([i, image_id, state, *(f'{float(x):.10g}' for x in p), *(int(x >= .5) for x in p)])
        if a.dithering_run:
            out_scale, out_zero = output_quantization(modelpath)
        else:
            out_scale, out_zero = vec_info['output_quantization']
            measured_scale, measured_zero = output_quantization(modelpath)
            if abs(float(out_scale)-measured_scale) > 1e-7 or int(out_zero) != measured_zero:
                raise SystemExit(f'Ausgangsquantisierung im Modell und Manifest widerspricht sich: {alias}')
        records[alias] = {
            'key': ref_key, 'model': f'models/{model_base}.tflite',
            'golden': f'reference/{alias}.csv', 'model_bytes': out_model.stat().st_size,
            'method': method,
            'output_scale': float(out_scale), 'output_zero_point': int(out_zero),
            'input_bit_depth': 8 if source == '8bit' else 4,
            'input_variant': source, 'model_variant': model_base, 'role': role,
            'source_model': str(modelpath), 'source_golden': str(vec_path)
        }
    if baseline is None:
        if a.dithering_run:
            source8 = summary / manifest['vectors']['8bit_FP32']['path']
            ref_ids, ref_states, baseline, _, _ = load_vectors(source8, '8bit_FP32')
            if ref_ids != canonical_ids or ref_states != canonical_states:
                raise SystemExit('Dithering-Bilder entsprechen nicht den Hauptverifikationsbildern')
        else:
            baseline = buffers.get('8bit')
    if baseline is None:
        raise SystemExit('8-Bit-Ausgangsbilder fehlen')
    for variant, images in buffers.items():
        if variant == '8bit':
            continue
        if variant == '4bit_round':
            want = (((baseline.astype(np.uint16)*15+127)//255)*17).astype(np.uint8)
            if not np.array_equal(images, want):
                raise SystemExit('Round-Bilder stimmen nicht mit der Originalvorschrift ueberein')
        if variant == '4bit_cut':
            want = ((baseline >> 4) << 4) | 8
            if not np.array_equal(images, want):
                raise SystemExit('Cut-Bilder stimmen nicht mit der Originalvorschrift ueberein')
    if a.dithering_run:
        main_images = summary / manifest['vectors']['4bit_round_FP32']['path']
        ref_ids, _, ref_images, _, _ = load_vectors(main_images, '4bit_round_FP32')
        if ref_ids != canonical_ids:
            raise SystemExit('Dithering-Bildern fehlen identische Bild-IDs')
    for variant, images in {'8bit': baseline, **buffers}.items():
        dirname = ('8bit' if variant == '8bit' else variant + '_packed')
        folder = temporary/'verification'/dirname
        folder.mkdir(parents=True, exist_ok=True)
        q = reconstruction(images, variant) if variant != '8bit' else None
        for i in range(24):
            raw = images[i].tobytes() if variant == '8bit' else ((q[i].reshape(-1)[::2] << 4) | q[i].reshape(-1)[1::2]).astype(np.uint8).tobytes()
            (folder / f'{i:02d}.bin').write_bytes(raw)
    if not a.dithering_run and dims == (96, 96) and len(cross) != 12:
        raise SystemExit('12 Cross-Feeding-Referenzen erforderlich')
    if not a.dithering_run and dims == (128, 128) and cross:
        raise SystemExit('128x128 wird ohne MCU-Cross-Feeding ausgefuehrt')
    asset_manifest = {
        'schema': 3, 'seed': seed, 'resolution': [dims[1], dims[0]],
        'seed_selection_mode': manifest.get('seed_selection_mode'),
        'local_validation_median_seed': manifest.get('local_validation_median_seed', seed),
        'training_run': str(summary.parent),
        'reference_runtime': manifest.get('reference_runtime', 'TFLite BUILTIN_REF'),
        'threshold': 0.5, 'image_ids': canonical_ids, 'states': canonical_states,
        'variants': records, 'main_variants': list(primary),
        'cross_input_variants': list(cross), 'num_verification_images': 24,
        'experiment_type': 'dithering' if a.dithering_run else 'main',
    }
    dump_json(asset_manifest, temporary/'manifest.json')
    target = wr/'assets'
    if target.exists():
        shutil.rmtree(target)
    temporary.rename(target)
    print(f'ASSETS_OK resolution={dims[1]}x{dims[0]} main={len(primary)} cross={len(cross)} images=24 seed={seed}')

if __name__ == '__main__':
    main()