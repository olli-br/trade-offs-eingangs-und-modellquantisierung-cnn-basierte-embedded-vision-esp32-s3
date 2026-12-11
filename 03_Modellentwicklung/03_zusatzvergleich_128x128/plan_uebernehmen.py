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
#   03_Modellentwicklung/03_zusatzvergleich_128x128/plan_uebernehmen.py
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
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pilot_protocol import validate_frozen

def main():
    parser = argparse.ArgumentParser(description="Trainingsplan für eine andere Eingangsgröße übernehmen.")
    parser.add_argument("--plan", required=True, help="frozen_experiment.yaml des 96 x 96-Durchlaufs")
    parser.add_argument("--ziel", required=True, help="Ausgabedatei des übernommenen Plans")
    parser.add_argument("--groesse", type=int, default=128)
    args = parser.parse_args()
    quelle = Path(args.plan).expanduser().resolve()
    ziel = Path(args.ziel).expanduser().resolve()
    cfg = yaml.safe_load(quelle.read_text(encoding="utf-8"))
    validate_frozen(cfg)
    alt = [int(cfg["input"]["height"]), int(cfg["input"]["width"])]
    neu = [int(args.groesse), int(args.groesse)]
    if alt == neu:
        sys.exit(f"ABBRUCH: Der Plan hat bereits die Eingangsgröße {neu}")
    cfg["input"]["height"], cfg["input"]["width"] = neu
    cfg["pilot_provenance"]["plan_uebernommen_fuer_eingang"] = neu
    cfg["pilot_provenance"]["plan_quelle"] = str(quelle)
    cfg["pilot_provenance"]["plan_quelle_eingang"] = alt
    validate_frozen(cfg)
    if ziel.exists():
        sys.exit(f"ABBRUCH: {ziel} existiert bereits")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    ziel.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"Plan übernommen: {alt[0]}x{alt[1]} -> {neu[0]}x{neu[1]}, sonst unverändert: {ziel}")

if __name__ == "__main__":
    main()