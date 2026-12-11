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
#   05_Mikrocontroller_Stabilitaetstest/tools/prepare_assets.py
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
from common import MAIN_96, SRAM_96, MAIN_128, VARIANTS, dump_json, load_config, work_root

RESTORE_KEYS = (
    'framesize', 'quality',
    'brightness', 'contrast', 'saturation', 'sharpness', 'denoise', 'special_effect',
    'wb_mode', 'awb_gain', 'aec2', 'ae_level', 'aec_value', 'agc_gain', 'gainceiling',
    'bpc', 'wpc', 'raw_gma', 'lenc', 'hmirror', 'vflip', 'dcw', 'colorbar',
    'reg_gain', 'reg_wb_r', 'reg_wb_g', 'reg_wb_b',
)

def read_dataset(dataset, image):
    cfg_path = dataset / 'configuration' / 'dataset_config.json'
    plan_path = dataset / 'capture_plan.csv'
    meta_path = dataset / 'image_metadata.csv'
    ver_path = dataset / 'verification_24.csv'
    for p in (cfg_path, plan_path, meta_path, ver_path):
        if not p.is_file():
            raise SystemExit(f'Datensatzdatei fehlt: {p}')
    cfg = json.loads(cfg_path.read_text(encoding='utf-8'))
    if not cfg.get('locked'):
        raise SystemExit('dataset_config.json ist nicht gesperrt (locked=false)')
    cam = cfg['camera']
    if cam.get('transport_format') != 'GRAYSCALE_Y8' or cam.get('transport_frame') != 'UXGA 1600x1200':
        raise SystemExit('Kameraformat der Datensatzkonfiguration ist nicht Y8 UXGA 1600x1200')
    frozen = cam['frozen_status']
    missing = [k for k in RESTORE_KEYS if k not in frozen]
    if missing:
        raise SystemExit('Eingefrorene Kamerawerte unvollstaendig: ' + ', '.join(missing))
    restore = [int(str(frozen[k]), 0) for k in RESTORE_KEYS]
    if frozen.get('reg_manual_ok') != '1' or frozen.get('aec') != '0' or frozen.get('agc') != '0' or frozen.get('awb') != '0':
        raise SystemExit('Eingefrorener Kamerastatus ist nicht manuell fixiert')
    pre = cfg['preprocessing']
    if ('1200x1200' not in pre.get('square_crop', '') or 'Lanczos' not in pre.get('resize', '')
            or '96x96' not in pre.get('resize', '') or pre.get('q4_formula') != 'q4(x)=round(15*x/255)'):
        raise SystemExit('Vorverarbeitung der Datensatzkonfiguration weicht vom erwarteten Pfad ab')
    with plan_path.open(encoding='utf-8', newline='') as f:
        plan = list(csv.DictReader(f))
    ref = next((r for r in plan if r['output_filename'] == image), None)
    if ref is None:
        raise SystemExit(f'Szenenbild {image} nicht in capture_plan.csv gefunden')
    group = ref['group_id']
    with meta_path.open(encoding='utf-8', newline='') as f:
        captured = {r['filename'] for r in csv.DictReader(f) if r['group_id'] == group}
    if image not in captured:
        raise SystemExit(f'Szenenbild {image} fehlt in image_metadata.csv')
    with ver_path.open(encoding='utf-8', newline='') as f:
        verification = [r['output_filename'] for r in csv.DictReader(f)]
    # Die Szene soll aus dem technischen Verifikationssatz stammen und damit
    # weder aus dem Training noch aus dem Testsplit.
    if image not in verification or ref['split'] != 'validation' or ref['verification'] != '1':
        raise SystemExit(f'{image} ist kein Bild des Verifikationssatzes (verification_24.csv)')
    state = ref['state_id']
    if len(state) != 4 or state[0] != 'S' or any(c not in '01' for c in state[1:]):
        raise SystemExit(f'Unerwarteter Zustand {state}')
    group_rows = sorted((r for r in plan if r['group_id'] == group), key=lambda r: int(r['image_number']))
    scene = {
        'image': image,
        'group': group,
        'split': ref['split'],
        'verification_subset': True,
        'verification_index': verification.index(image),
        'state_id': state,
        'state_name': ref['state_name'],
        'expected_decisions': [int(c) for c in state[1:]],
        'class_order': ['screw', 'nut', 'washer'],
        'part_id': ref['part_id'],
        'part_description': ref['part_description'],
        'placement_id': ref['placement_id'],
        'placement_description': ref['placement_description'],
        'placement_turntable_angle_deg': float(group_rows[0]['turntable_angle_deg']),
        'camera_id': ref['camera_id'],
        'camera_angle_deg': float(ref['camera_angle']),
        'turntable_id': ref['turntable_id'],
        'turntable_angle_deg': float(ref['turntable_angle_deg']),
        'light_id': ref['light_id'],
        'light_command': ref['light_command'],
        'light_description': ref['light_description'],
        'other_images_of_group': [r['output_filename'] for r in group_rows if r['output_filename'] != image],
        'reference_camera_gray': f'dataset_camera_gray/verification/{image}',
        'reference_8bit_96x96': f'dataset_8bit_master/verification/{image}',
    }
    camera = {
        'frozen_status_line': cam['frozen_status_line'],
        'frozen_status': frozen,
        'restore_keys': list(RESTORE_KEYS),
        'restore_values': restore,
        'rig_frozen_status_line': cfg['rig']['frozen_status_line'],
        'turn_settle_s': float(cfg['acquisition']['turn_settle_s']),
        'light_settle_s': float(cfg['acquisition']['light_settle_s']),
        'preprocessing': pre,
    }
    return cfg_path, scene, camera

def read_mcu(mcu_root, assets):
    roots = {'96': mcu_root, '128': mcu_root / '128x128'}
    manifests = {}
    for label, base in roots.items():
        source = base / 'assets' / 'manifest.json'
        if not source.is_file():
            raise SystemExit(f'MCU-Modellpaket fehlt: {source}. Erst den MCU-Gesamtlauf abschliessen.')
        manifest = json.loads(source.read_text(encoding='utf-8'))
        expected = [96, 96] if label == '96' else [128, 128]
        if manifest.get('resolution') != expected or manifest.get('experiment_type') != 'main':
            raise SystemExit(f'Falsches MCU-Modellpaket: {source}')
        if len(manifest.get('main_variants', [])) != 9:
            raise SystemExit(f'Neun Hauptmodelle fehlen: {source}')
        manifests[label] = manifest
    first, second = manifests['96'], manifests['128']
    if int(first['seed']) != int(second['seed']) or first['image_ids'] != second['image_ids'] or first['states'] != second['states']:
        raise SystemExit('96/128: Messseed und 24 feste Verifikationsbilder stimmen nicht ueberein')
    if len(first['image_ids']) != 24 or len(set(first['image_ids'])) != 24:
        raise SystemExit('24 eindeutige MCU-Verifikationsbilder erforderlich')
    if first.get('seed_selection_mode') not in (None, 'own_validation_median'):
        raise SystemExit('96x96-Modellwahl stammt nicht vom Validierungsmedian')
    if second.get('seed_selection_mode') not in (None, 'shared_96x96_mcu_seed'):
        raise SystemExit('128x128 muss denselben 96x96-Messseed verwenden')
    models = assets / 'models'
    models.mkdir(parents=True, exist_ok=True)
    variants = {}
    reference = {}
    for name in MAIN_96 + MAIN_128:
        label = '128' if name.startswith('128_') else '96'
        base = roots[label]
        info = manifests[label]
        alias = name.removeprefix('128_')
        src = info['variants'].get(alias)
        if not src or src.get('role') != 'main' or alias not in info['main_variants']:
            raise SystemExit(f'Hauptmodell fehlt oder ist kein trainiertes Modell: {name}')
        model_path = base / 'assets' / src['model']
        if not model_path.is_file() or model_path.stat().st_size != int(src['model_bytes']):
            raise SystemExit(f'Modellartefakt fehlt oder hat falsche Groesse: {model_path}')
        dst = models / f'{name}.tflite'
        dst.write_bytes(model_path.read_bytes())
        variants[name] = {
            'model': f'models/{name}.tflite', 'model_bytes': dst.stat().st_size,
            'method': src['method'], 'input_bit_depth': int(src['input_bit_depth']),
            'input_variant': src['input_variant'], 'resolution': info['resolution'],
            'arena_location': 'psram', 'source_key': src['key'], 'source_variant': alias,
        }
        ref_csv = base / 'assets' / src['golden']
        if not ref_csv.is_file():
            raise SystemExit(f'Golden-Vector-Referenz fehlt: {ref_csv}')
        with ref_csv.open(encoding='utf-8', newline='') as file:
            for row in csv.DictReader(file):
                reference.setdefault(row['image_id'], {})[name] = {
                    'p': [float(row[k]) for k in ('p_screw','p_nut','p_washer')],
                    'd': [int(row[k]) for k in ('d_screw','d_nut','d_washer')],
                }
    for name in SRAM_96:
        base = name.removesuffix('_sram')
        variants[name] = dict(variants[base], arena_location='internal')
    return manifests, variants, reference

def scene_name(cfg, dataset, manifest):
    requested = cfg.get('scene_image', 'auto')
    allowed = {x + '.png' for x in manifest['image_ids']}
    if requested and requested != 'auto':
        if requested not in allowed:
            raise SystemExit(f'Szene {requested} liegt nicht in den 24 Verifikationsbildern')
        return requested
    plan = dataset / 'capture_plan.csv'
    if not plan.is_file():
        raise SystemExit(f'Aufnahmeplan fehlt: {plan}')
    with plan.open(encoding='utf-8', newline='') as file:
        refs = {row['output_filename']:row for row in csv.DictReader(file)}
    candidates = [name for name in allowed if name in refs]
    if not candidates:
        raise SystemExit('Keine gemeinsamen Szenen zwischen Datensatz und MCU-Verifikationsbildern')
    preferred = [x for x in candidates if refs[x].get('state_id') == 'S111' and refs[x].get('camera_angle','') in ('0','0.0')]
    return sorted(preferred or candidates)[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--mcu-root', required=True)
    ap.add_argument('--work-root', required=True)
    a = ap.parse_args()
    wr = work_root(a.work_root)
    cfg = load_config()
    dataset = Path(a.dataset).expanduser().resolve()
    mcu_root = Path(a.mcu_root).expanduser().resolve()
    assets = wr / 'assets_new'
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    manifests, variants, reference = read_mcu(mcu_root, assets)
    chosen = scene_name(cfg, dataset, manifests['96'])
    cfg_path, scene, camera = read_dataset(dataset, chosen)
    image_id = scene['image'].rsplit('.', 1)[0]
    m = manifests['96']
    if image_id not in m['image_ids']:
        raise SystemExit(f'Szenenbild fehlt im MCU-Verifikationssatz: {image_id}')
    if scene['state_id'] != m['states'][m['image_ids'].index(image_id)]:
        raise SystemExit('Szenenzustand widerspricht dem MCU-Verifikationsmanifest')
    scene['pc_reference'] = reference.get(image_id, {})
    scene['mcu_verification_position'] = m['image_ids'].index(image_id)
    scene['reference_camera_gray'] = f'dataset_camera_gray/verification/{chosen}'
    dump_json({
        'schema': 2,
        'seed': m['seed'],
        'seed_selection_mode': m.get('seed_selection_mode'),
        'resolution': 'per_model',
        'verification_image_ids': m['image_ids'],
        'threshold': m.get('threshold', cfg['threshold']),
        'variants': variants,
        'scene': scene,
        'camera': camera,
        'sources': {
            'dataset_root': str(dataset),
            'dataset_config': str(cfg_path),
            'mcu_root': str(mcu_root),
            'mcu_manifest_96': str(mcu_root / 'assets' / 'manifest.json'),
            'mcu_manifest_128': str(mcu_root / '128x128' / 'assets' / 'manifest.json'),
            'mcu_training_run': m.get('training_run'),
        },
    }, assets / 'manifest.json')
    final = wr / 'assets'
    if final.exists():
        shutil.rmtree(final)
    assets.rename(final)
    print(f"ASSETS_OK seed={m['seed']} scene={scene['image']} group={scene['group']} state={scene['state_id']} "
          f"light='{scene['light_command']}' turntable={scene['turntable_angle_deg']}")
    print(f"SZENE Teile: {scene['part_description']}")
    print(f"SZENE Platzierung {scene['placement_id']} bei Drehteller {scene['placement_turntable_angle_deg']:.0f} Grad: "
          f"{scene['placement_description']}")
    print(f"SZENE Kamera {scene['camera_id']} ({scene['camera_angle_deg']:.0f} Grad). Drehteller ({scene['turntable_angle_deg']:.0f} Grad) "
          f"und Licht stellt das Skript ein.")

if __name__ == '__main__':
    main()