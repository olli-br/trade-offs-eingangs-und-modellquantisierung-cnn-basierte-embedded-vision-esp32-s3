#!/bin/bash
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
#   03_Modellentwicklung/02_hauptvergleich_96x96/starten.sh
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



set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo 'Nutzung: ./02_hauptvergleich_96x96/starten.sh "<Datensatz>" "<Ergebnisse>"' >&2
  exit 1
fi
source "$(dirname "$0")/../scripts/gemeinsam.sh"
DATASET="$(pfad "$1")"
ZIEL="$(pfad "$2" neu)/02_hauptvergleich_96x96/durchlauf_$ZEITSTEMPEL"
pruefe_neu "$ZIEL"
mkdir -p "$ZIEL"
cd "$ROOT"

echo "===== 02 Hauptvergleich 96 x 96 ====="
echo "Ergebnisordner: $ZIEL"
python "$ROOT/scripts/system_check.py"
python "$ROOT/scripts/validate_dataset.py" --dataset "$DATASET"
echo "----- 4-Bit-Cut-Datensatz (PNG und BIN) -----"
python "$ROOT/scripts/export_4bit_bilder.py" --dataset "$DATASET" \
  --output "$ZIEL/datensatz_4bit_cut" --variant 4bit_cut --size 96
echo "----- Pilotstudie -----"
python "$ROOT/scripts/run_pilot.py" --dataset "$DATASET" --output-dir "$ZIEL/pilot"
echo "----- Hauptserie -----"
hauptserie "$DATASET" "$ZIEL/pilot/frozen_experiment.yaml" "$ZIEL/seed_series"
abschliessen "$ZIEL"
echo "FERTIG 02 Hauptvergleich 96 x 96: $ZIEL"
