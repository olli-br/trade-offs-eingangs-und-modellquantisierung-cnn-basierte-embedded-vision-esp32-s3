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
#   03_Modellentwicklung/run_all.sh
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
  echo 'Nutzung: ./run_all.sh "<Datensatz>" "<Ergebnisse>"' >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")" && pwd)"
source "$ROOT/scripts/gemeinsam.sh"
export ZEITSTEMPEL
DATASET="$(pfad "$1")"
ERG="$(pfad "$2" neu)"
TEST="$ERG/01_perzentiltest/perzentiltest_$ZEITSTEMPEL"
LAUF96="$ERG/02_hauptvergleich_96x96/durchlauf_$ZEITSTEMPEL"

bash "$ROOT/01_perzentiltest/starten.sh" "$DATASET" "$ERG"
echo "Perzentil- und Quantisierungsvergleich abgeschlossen."

bash "$ROOT/02_hauptvergleich_96x96/starten.sh" "$DATASET" "$ERG"
if [ ! -f "$LAUF96/abgeschlossen.txt" ]; then
  echo "ABBRUCH: Hauptvergleich wurde nicht abgeschlossen: $LAUF96" >&2
  exit 3
fi

bash "$ROOT/03_zusatzvergleich_128x128/starten.sh" "$DATASET" "$ERG" "$LAUF96"
bash "$ROOT/04_zusatzvergleich_dithering/starten.sh" "$DATASET" "$ERG" "$LAUF96"
bash "$ROOT/05_ptq_diagnose/starten.sh" "$DATASET" "$ERG" "$LAUF96"

echo "FERTIG: alle fünf Teilversuche abgeschlossen"
echo "01 Perzentiltest:      $TEST/ergebnis.md"
echo "02 Hauptvergleich:     $LAUF96"
echo "03 Zusatz 128x128:     $ERG/03_zusatzvergleich_128x128/durchlauf_$ZEITSTEMPEL"
echo "04 Zusatz Dithering:  $ERG/04_zusatzvergleich_dithering/durchlauf_$ZEITSTEMPEL"
echo "05 PTQ-Diagnose:       $ERG/05_ptq_diagnose/durchlauf_$ZEITSTEMPEL/befund.md"