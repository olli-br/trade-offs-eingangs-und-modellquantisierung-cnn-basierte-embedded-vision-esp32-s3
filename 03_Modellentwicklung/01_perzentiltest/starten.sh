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
#   03_Modellentwicklung/01_perzentiltest/starten.sh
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
  echo 'Nutzung: ./01_perzentiltest/starten.sh "<Datensatz>" "<Ergebnisse>"' >&2
  exit 1
fi
source "$(dirname "$0")/../scripts/gemeinsam.sh"
DATASET="$(pfad "$1")"
ZIEL="$(pfad "$2" neu)/01_perzentiltest/perzentiltest_$ZEITSTEMPEL"
pruefe_neu "$ZIEL"
mkdir -p "$ZIEL"
cd "$ROOT"

echo "===== 01 Perzentiltest ====="
python "$ROOT/01_perzentiltest/percentile_quantization_check.py" --dataset "$DATASET" --output-dir "$ZIEL"
abschliessen "$ZIEL"
echo "FERTIG 01 Perzentiltest: $ZIEL/ergebnis.md"