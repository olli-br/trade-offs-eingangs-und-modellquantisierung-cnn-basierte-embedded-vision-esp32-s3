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
#   03_Modellentwicklung/scripts/export_4bit_bilder.py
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
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import (load_dataset_index, load_u8, load_variant_u8, pack_4bit_u8,
                         reconstruct_4bit_codes, quantize_4bit_cut_u8,
                         quantize_floyd_steinberg_u8)

def export_images(dataset, target, variant, expected_size=96):
    dataset, target = Path(dataset).resolve(), Path(target).resolve()
    if target.exists():
        raise FileExistsError(f'Datensatzexport existiert bereits: {target}')
    if variant not in ('4bit_cut', '4bit_cut_dithered'):
        raise ValueError(f'Unbekannte Variante: {variant}')
    index = load_dataset_index(dataset, strict_schema=True)
    frame = index.frame.sort_values('image_id').reset_index(drop=True)
    if frame.empty or frame.image_id.duplicated().any():
        raise ValueError('Leerer Datensatz oder doppelte Bildidentitaeten')
    splits = Counter()
    manifest = []
    for k, row in enumerate(frame.itertuples(index=False), 1):
        rel = Path(row.path8).relative_to(index.eight_root)
        with Image.open(row.path8) as original:
            if original.format != 'PNG' or original.mode != 'L' or original.size != (expected_size, expected_size):
                raise ValueError(f'Falsche Bildquelle: {row.path8}')
            master = np.asarray(original, dtype=np.uint8)
        pixels = np.asarray(load_variant_u8(row, variant), dtype=np.uint8)
        if variant == '4bit_cut':
            expected = quantize_4bit_cut_u8(master)
        else:
            round_dither = quantize_floyd_steinberg_u8(master, '4bit_round')
            stored_round_dither = load_variant_u8(row, '4bit_dithered')
            if not np.array_equal(round_dither, stored_round_dither):
                raise RuntimeError(f'Round-Dithering weicht vom Originaldatensatz ab: {row.image_id}')
            expected = quantize_floyd_steinberg_u8(master, '4bit_cut')
        if pixels.shape != master.shape or not np.array_equal(pixels, expected):
            raise AssertionError(f'Export und Training widersprechen einander: {row.image_id}')
        png = target / rel
        binary = target / 'packed' / rel.with_suffix('.bin')
        png.parent.mkdir(parents=True, exist_ok=True)
        binary.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(pixels, mode='L').save(png, format='PNG')
        packed = pack_4bit_u8(pixels, variant)
        binary.write_bytes(packed)
        with Image.open(png) as reread:
            if not np.array_equal(np.asarray(reread, dtype=np.uint8), pixels):
                raise AssertionError(f'PNG nicht pixelidentisch: {png}')
        b = np.frombuffer(packed, dtype=np.uint8)
        codes = np.empty(expected_size * expected_size, dtype=np.uint8)
        codes[0::2], codes[1::2] = b >> 4, b & 15
        if (len(packed) != expected_size * expected_size // 2 or
                not np.array_equal(reconstruct_4bit_codes(codes, variant).reshape(pixels.shape), pixels)):
            raise AssertionError(f'BIN-Konsistenz fehlgeschlagen: {binary}')
        splits[str(row.split)] += 1
        manifest.append({'image_id': str(row.image_id), 'split': str(row.split),
                         'state': str(row.state), 'group_id': str(row.group_id),
                         'verification': int(bool(row.verification)),
                         'png': png.relative_to(target).as_posix(),
                         'bin': binary.relative_to(target).as_posix(),
                         'bytes_bin': len(packed)})
        if k % 200 == 0 or k == len(frame):
            print(f'{variant} {expected_size}x{expected_size}: {k}/{len(frame)}')
    with (target / 'index.csv').open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    metadata = {'variant': variant, 'resolution': [expected_size, expected_size],
                'count': len(frame), 'splits': dict(sorted(splits.items())),
                'source': str(dataset), 'source_variant': 'dataset_8bit_master',
                'cut_formula': 'q=x>>4; reconstruction=(q<<4)|8',
                'floyd_steinberg': variant == '4bit_cut_dithered',
                'dithering_parameters': 'links-rechts 7/16,3/16,5/16,1/16; Intervalle 16q+8' if variant == '4bit_cut_dithered' else None,
                'round_dithering_pixel_identity_checked': variant == '4bit_cut_dithered',
                'verification': 'exact input, PNG, packed BIN, split and image IDs'}
    (target / 'export_info.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    return metadata

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--variant', choices=('4bit_cut', '4bit_cut_dithered'), required=True)
    parser.add_argument('--size', type=int, default=96)
    args = parser.parse_args()
    export_images(args.dataset, args.output, args.variant, args.size)

if __name__ == '__main__':
    main()