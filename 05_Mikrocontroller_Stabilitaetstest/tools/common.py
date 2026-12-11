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
#   05_Mikrocontroller_Stabilitaetstest/tools/common.py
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



import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAIN_96 = tuple(f'{bits}{method}' for bits in ('8','4r','4c') for method in ('fp32','ptq','qat'))
SRAM_96 = tuple(f'{v}_sram' for v in MAIN_96 if not v.endswith('fp32'))
MAIN_128 = tuple('128_' + v for v in MAIN_96)
VARIANTS = MAIN_96 + SRAM_96 + MAIN_128
SELECTED = ('8qat_sram', '4rqat_sram', '4cqat_sram', '8qat', '4rqat', '4cqat',
            '128_8qat', '128_4rqat', '128_4cqat')

def work_root(root):
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if root == ROOT or ROOT in root.parents:
        raise SystemExit('Ergebnisordner muss ausserhalb des Projektordners liegen.')
    return root

def load_config():
    return json.loads((ROOT / 'config' / 'stability.json').read_text(encoding='utf-8'))

def dump_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def kv(line, first_field=1):
    """Zerlegt 'NAME,a=1,b=2' in ein Dictionary."""
    return dict(x.split('=', 1) for x in line.split(',')[first_field:] if '=' in x)

def status_kv(line):
    """Zerlegt eine STATUS-Zeile 'OK STATUS a=1 b=2' der Kamera."""
    return dict(x.split('=', 1) for x in line.split() if '=' in x)

def check_crc(line):
    """Gibt die Nutzdaten ohne ',crc32=...' zurueck oder None bei Fehler."""
    payload, sep, crc = line.rpartition(',crc32=')
    if not sep or len(crc) != 8:
        return None
    try:
        expected = int(crc, 16)
    except ValueError:
        return None
    if zlib.crc32(payload.encode('utf-8')) != expected:
        return None
    return payload