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
#   03_Modellentwicklung/05_ptq_diagnose/starten.sh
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
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
  echo 'Nutzung: ./05_ptq_diagnose/starten.sh "<Datensatz>" "<02_Modellentwicklung-Ergebnisse>" ["<96x96-Durchlauf>"]' >&2
  exit 1
fi
source "$(dirname "$0")/../scripts/gemeinsam.sh"
DATASET="$(pfad "$1")"
ERG="$(pfad "$2" neu)"
if [ "$#" -eq 3 ]; then
  REFERENZ="$(pfad "$3")"
else
  REFERENZ="$(letzter_abgeschlossener "$ERG/02_hauptvergleich_96x96")"
fi
if [ -z "$REFERENZ" ] || [ ! -f "$REFERENZ/abgeschlossen.txt" ] || [ ! -f "$REFERENZ/pilot/frozen_experiment.yaml" ]; then
  echo "ABBRUCH: Kein abgeschlossener 96x96-Hauptlauf mit Pilotplan unter $ERG/02_hauptvergleich_96x96" >&2
  exit 2
fi
PLAN="$REFERENZ/pilot/frozen_experiment.yaml"
ZIEL="$ERG/05_ptq_diagnose/durchlauf_$ZEITSTEMPEL"
pruefe_neu "$ZIEL"
mkdir -p "$ZIEL"
cd "$ROOT"
echo "===== PTQ-Diagnose: Round / Cut ====="
echo "Hauptlauf: $REFERENZ"
echo "Ergebnisordner: $ZIEL"
python "$ROOT/05_ptq_diagnose/ptq_diagnose.py" \
  --dataset "$DATASET" --config "$PLAN" --reference-run "$REFERENZ" \
  --output "$ZIEL"
abschliessen "$ZIEL"
echo "FERTIG: $ZIEL/befund.md"