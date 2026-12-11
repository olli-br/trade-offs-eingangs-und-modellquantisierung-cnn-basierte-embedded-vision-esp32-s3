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
#   03_Modellentwicklung/03_zusatzvergleich_128x128/starten.sh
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
  echo 'Nutzung: ./03_zusatzvergleich_128x128/starten.sh "<Datensatz>" "<Ergebnisse>" ["<96x96-Durchlauf>"]' >&2
  exit 1
fi
source "$(dirname "$0")/../scripts/gemeinsam.sh"
DATASET96="$(pfad "$1")"
ERG="$(pfad "$2" neu)"
TEIL="$ERG/03_zusatzvergleich_128x128"
ZIEL="$TEIL/durchlauf_$ZEITSTEMPEL"
DATASET128="$ZIEL/datensatz_128x128"
if [ "$#" -eq 3 ]; then
  LAUF96="$(pfad "$3")"
else
  LAUF96="$(letzter_abgeschlossener "$ERG/02_hauptvergleich_96x96")"
  if [ -z "$LAUF96" ]; then
    echo "ABBRUCH: Kein abgeschlossener Durchlauf in $ERG/02_hauptvergleich_96x96. Zuerst Teil 02 ausführen." >&2
    exit 3
  fi
fi
PLAN96="$LAUF96/pilot/frozen_experiment.yaml"
if [ ! -f "$PLAN96" ]; then
  echo "ABBRUCH: $PLAN96 fehlt (Pilotstudie des 96 x 96-Durchlaufs nicht fertig)." >&2
  exit 3
fi
pruefe_neu "$ZIEL"
mkdir -p "$ZIEL"
cd "$ROOT"

echo "===== 03 Zusatzvergleich 128 x 128 ====="
echo "Ergebnisordner: $ZIEL"
echo "Trainingsplan aus: $LAUF96"
python "$ROOT/scripts/system_check.py"
echo "----- Datensatz 128 x 128: 8bit, Round, Cut -----"
python "$ROOT/03_zusatzvergleich_128x128/erzeuge_datensatz.py" \
  --quelle "$DATASET96" --ziel "$DATASET128" --groesse 128
for VARIANTE in dataset_8bit_master dataset_4bit_round dataset_4bit_cut; do
  if [ ! -d "$DATASET128/$VARIANTE" ]; then
    echo "ABBRUCH: $DATASET128/$VARIANTE fehlt." >&2
    exit 3
  fi
done
python "$ROOT/03_zusatzvergleich_128x128/plan_uebernehmen.py" \
  --plan "$PLAN96" --ziel "$ZIEL/uebernommener_plan.yaml" --groesse 128
SEED96="$(python - "$LAUF96/seed_series/seed_summary/selected_seed.json" <<'PYSEED'
import json,sys
with open(sys.argv[1],encoding='utf-8') as f:
    d=json.load(f)
assert d.get('selection_uses_test') is False, 'MCU-Seed nicht ausschliesslich validierungsbasiert'
print(int(d['selected_seed']))
PYSEED
)"
echo "MCU-Referenzseed aus 96x96: $SEED96 (auch fuer 128x128)"
echo "----- Hauptserie -----"
hauptserie "$DATASET128" "$ZIEL/uebernommener_plan.yaml" "$ZIEL/seed_series" "$SEED96"
abschliessen "$ZIEL"
echo "FERTIG 03 Zusatzvergleich 128 x 128: $ZIEL"