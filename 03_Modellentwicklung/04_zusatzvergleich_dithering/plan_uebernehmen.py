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
#   03_Modellentwicklung/04_zusatzvergleich_dithering/plan_uebernehmen.py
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
import copy
import sys
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.pilot_protocol import validate_frozen

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--ziel', required=True)
    args = parser.parse_args()
    quelle = Path(args.plan).expanduser().resolve()
    ziel = Path(args.ziel).expanduser().resolve()
    cfg = yaml.safe_load(quelle.read_text(encoding='utf-8'))
    validate_frozen(cfg)
    if cfg['dithering_experiment']['enabled']:
        raise RuntimeError('Dithering ist im Hauptplan bereits aktiviert')
    cfg = copy.deepcopy(cfg)
    cfg['dithering_experiment']['enabled'] = True
    cfg['pilot_provenance']['plan_uebernommen_fuer_dithering'] = True
    cfg['pilot_provenance']['plan_quelle'] = str(quelle)
    validate_frozen(cfg)
    if ziel.exists():
        raise FileExistsError(ziel)
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding='utf-8')

if __name__ == '__main__':
    main()