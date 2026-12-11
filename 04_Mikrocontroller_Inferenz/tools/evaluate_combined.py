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
#   04_Mikrocontroller_Inferenz/tools/evaluate_combined.py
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
from datetime import datetime, timezone
from pathlib import Path
from common import dump_json, work_root

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work-root', required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    wr = work_root(a.work_root)
    datasets = (
        ('96x96', wr, 9, 12, 6),
        ('128x128', wr / '128x128', 9, 0, 0),
        ('dithering', wr / 'dithering', 6, 0, 0),
    )
    rows = []
    reports = {}
    seeds = set()
    expected = 0
    common_image_ids = None
    common_states = None
    for name, folder, main_count, cross_count, sram_count in datasets:
        asset_path = folder / 'assets' / 'manifest.json'
        if not asset_path.is_file():
            raise SystemExit(f'Modellmanifest fehlt fuer {name}: {asset_path}')
        assets = json.loads(asset_path.read_text(encoding='utf-8'))
        ids, states = assets.get('image_ids'), assets.get('states')
        required_type = 'dithering' if name == 'dithering' else 'main'
        required_size = [128, 128] if name == '128x128' else [96, 96]
        if (assets.get('experiment_type') != required_type or assets.get('resolution') != required_size
                or not isinstance(ids, list) or len(ids) != 24 or len(set(ids)) != 24
                or not isinstance(states, list) or len(states) != 24):
            raise SystemExit(f'Ungueltige 24 Verifikationsbilder oder Aufloesung: {name}')
        if common_image_ids is None:
            common_image_ids, common_states = ids, states
        elif ids != common_image_ids or states != common_states:
            raise SystemExit(f'Bildidentitaeten oder Belegungszustaende stimmen bei {name} nicht ueberein')
        path = folder / 'results' / 'benchmark_runs' / a.run_id
        run_path = path / 'run.json'
        if not run_path.is_file():
            raise SystemExit(f'Fehlender abgeschlossener Teilbenchmark: {name}: {run_path}')
        run = json.loads(run_path.read_text(encoding='utf-8'))
        if len(run.get('variants', [])) != main_count or len(run.get('cross_input_variants', [])) != cross_count or len(run.get('sram_variants', [])) != sram_count:
            raise SystemExit(f'Unvollstaendige Variantenliste im Teilbenchmark: {name}')
        if int(run['seed']) != int(assets['seed']):
            raise SystemExit(f'Seed in Benchmarkergebnis und Modellmanifest unterscheidet sich: {name}')
        seeds.add(int(run['seed']))
        reports[name] = str(run_path)
        for table, count, category in (
            ('summary.csv', main_count, 'main'),
            ('cross_input_summary.csv', cross_count, 'cross_input'),
            ('sram_summary.csv', sram_count, 'sram'),
        ):
            if not count:
                continue
            with (path / table).open(newline='', encoding='utf-8') as f:
                items = list(csv.DictReader(f))
            if len(items) != count:
                raise SystemExit(f'Falsche Ergebniszeilenzahl: {name}/{table}: {len(items)} statt {count}')
            for item in items:
                rows.append({'experiment': name, 'condition': category, **item})
            expected += count
    if len(seeds) != 1 or len(rows) != expected or expected != 42:
        raise SystemExit(f'Inkonsistente Seed-Auswahl oder Benchmarkanzahl: seeds={seeds}, n={len(rows)}')
    result_dir = wr / 'results' / 'benchmark_runs' / a.run_id
    result_dir.mkdir(parents=True, exist_ok=True)
    with (result_dir / 'combined_summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    dump_json({
        'run_id': a.run_id,
        'completed_utc': datetime.now(timezone.utc).isoformat(),
        'seed': seeds.pop(),
        'benchmark_conditions': expected,
        'model_families': {'96x96': 9, '128x128': 9, 'dithering': 6},
        'cross_input_conditions': 12,
        'sram_conditions': 6,
        'stability_included': False,
        'shared_verification_image_ids': common_image_ids,
        'shared_verification_states': common_states,
        'partial_runs': reports,
        'combined_summary': 'combined_summary.csv',
    }, result_dir / 'combined_run.json')
    print(f'COMBINED_EVALUATION_OK run_id={a.run_id} conditions={expected}')

if __name__ == '__main__':
    main()