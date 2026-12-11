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
#   04_Mikrocontroller_Inferenz/tools/resolve_model_runs.py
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
import numpy as np
from pathlib import Path

def completed(root, kind):
    if not (root / 'abgeschlossen.txt').is_file():
        raise SystemExit(f'Nicht abgeschlossener {kind}-Lauf: {root}')
    if kind in ('96x96', '128x128') and not (root / 'seed_series' / 'seed_summary' / 'golden_vectors_manifest.json').is_file():
        raise SystemExit(f'Golden-Vectors-Manifest fehlt: {root}')
    if kind == 'Dithering' and not (root / 'auswertung' / 'metadaten.json').is_file():
        raise SystemExit(f'Dithering-Metadaten fehlen: {root}')
    return root

def manifest(run):
    path = run / 'seed_series' / 'seed_summary' / 'golden_vectors_manifest.json'
    return json.loads(path.read_text(encoding='utf-8'))

def resolve(path):
    path = Path(path).expanduser().resolve()
    if not path.is_dir():
        raise SystemExit(f'Modellentwicklung-Ergebnisordner nicht gefunden: {path}')
    if path.name == 'seed_summary':
        path = path.parent.parent
    if path.name == 'seed_series':
        path = path.parent
    if path.parent.name == '02_hauptvergleich_96x96' and path.name.startswith('durchlauf_'):
        main = completed(path, '96x96')
        results = main.parent.parent
    else:
        results = path
        base = results / '02_hauptvergleich_96x96'
        candidates = sorted((p for p in base.glob('durchlauf_*') if p.is_dir() and
                             (p / 'abgeschlossen.txt').is_file() and
                             (p / 'seed_series' / 'seed_summary' / 'golden_vectors_manifest.json').is_file()),
                            key=lambda p: p.name)
        if not candidates:
            raise SystemExit(f'Kein abgeschlossener 96x96-Hauptlauf unter {base}')
        main = completed(candidates[-1], '96x96')
    extra128 = completed(results / '03_zusatzvergleich_128x128' / main.name, '128x128')
    dither = completed(results / '04_zusatzvergleich_dithering' / main.name, 'Dithering')
    m96 = manifest(main)
    m128 = manifest(extra128)
    selpath = main / 'seed_series' / 'seed_summary' / 'selected_seed.json'
    selected = json.loads(selpath.read_text(encoding='utf-8'))
    seed = int(m96['representative_seed'])
    if seed != int(selected['selected_seed']) or selected.get('selection_mode') != 'own_validation_median':
        raise SystemExit('96x96-Seed entspricht nicht der dokumentierten Validierungs-Median-Auswahl')
    if selected.get('selection_uses_test') is not False:
        raise SystemExit('Seed-Auswahl darf nicht anhand des Testsets erfolgt sein')
    if (m96.get('seed_selection_mode') != 'own_validation_median' or
        m128.get('seed_selection_mode') != 'shared_96x96_mcu_seed' or
        int(m128['representative_seed']) != seed):
        raise SystemExit('128x128 muss den repraesentativen 96x96-Seed verwenden')
    if int(m96.get('local_validation_median_seed', -1)) != seed:
        raise SystemExit('96x96-Validierungsmedian stimmt nicht')
    if set(m96.get('main_variants', [])) != set(m128.get('main_variants', [])) or len(m96['main_variants']) != 9:
        raise SystemExit('96x96- und 128x128-Modellfamilien unterscheiden sich')
    meta = json.loads((dither / 'auswertung' / 'metadaten.json').read_text(encoding='utf-8'))
    if int(meta['reference_seed']) != seed:
        raise SystemExit('Dithering-Referenzseed widerspricht dem Hauptlauf')
    if Path(meta['source_hauptlauf']).name != main.name:
        raise SystemExit('Dithering verweist auf einen anderen 96x96-Hauptdurchlauf')
    if set(meta.get('training_new_variants_only', [])) != {'4bit_dithered', '4bit_cut_dithered'}:
        raise SystemExit('Dithering-Versuchsvarianten unvollstaendig')
    for size, m in ((96, m96), (128, m128)):
        if any(int(info.get('width', -1)) != size or int(info.get('height', -1)) != size
               for info in m['mcu_models'].values()):
            raise SystemExit(f'MCU-Modellauflosung stimmt nicht: {size}x{size}')
    vectors = [
        (main / 'seed_series' / 'seed_summary' / m96['vectors']['8bit_FP32']['path'], main, '96x96'),
        (extra128 / 'seed_series' / 'seed_summary' / m128['vectors']['8bit_FP32']['path'], extra128, '128x128'),
        (dither / 'auswertung' / 'golden_vectors' / '4bit_dithered_FP32.npz', dither, 'Dithering'),
    ]
    expected_ids = None
    expected_states = None
    for vec_path, experiment_root, name in vectors:
        if not vec_path.is_file():
            raise SystemExit(f'24 Golden Vectors fehlen: {name}: {vec_path}')
        with np.load(vec_path, allow_pickle=False) as golden:
            ids = [str(x) for x in golden['image_id']]
            states = [str(x) for x in golden['state']]
        if len(ids) != 24 or len(set(ids)) != 24 or len(states) != 24:
            raise SystemExit(f'Ungueltiger Verifikationssatz: {name}')
        if expected_ids is None:
            expected_ids, expected_states = ids, states
        elif ids != expected_ids or states != expected_states:
            raise SystemExit(f'Abweichende Verifikationsbild-IDs oder Zustandslabels: {name}')
        split_path = experiment_root / 'seed_series' / 'image_split.csv'
        if not split_path.is_file():
            raise SystemExit(f'Bildsplit-Metadaten fehlen: {name}')
        with split_path.open(newline='', encoding='utf-8') as source:
            index = {row['image_id']: row for row in csv.DictReader(source)}
        for image_id in ids:
            item = index.get(image_id)
            if (item is None or item.get('split') != 'validation'
                    or str(item.get('verification', '')).lower() != 'true'):
                raise SystemExit(f'Verifikationsbild ist kein festes Validierungsbild: {name}: {image_id}')
    return main, extra128, dither

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('results_or_main_run')
    args = ap.parse_args()
    for path in resolve(args.results_or_main_run):
        print(path)

if __name__ == '__main__':
    main()