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
#   03_Modellentwicklung/04_zusatzvergleich_dithering/starten.sh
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
  echo 'Nutzung: ./04_zusatzvergleich_dithering/starten.sh "<Datensatz>" "<Ergebnisse>" ["<96x96-Durchlauf>"]' >&2
  exit 1
fi
source "$(dirname "$0")/../scripts/gemeinsam.sh"
DATASET="$(pfad "$1")"
ERG="$(pfad "$2" neu)"
if [ "$#" -eq 3 ]; then
  LAUF96="$(pfad "$3")"
else
  LAUF96="$(letzter_abgeschlossener "$ERG/02_hauptvergleich_96x96")"
fi
if [ -z "$LAUF96" ] || [ ! -f "$LAUF96/abgeschlossen.txt" ] || [ ! -f "$LAUF96/pilot/frozen_experiment.yaml" ]; then
  echo 'ABBRUCH: Abgeschlossener 96x96-Hauptlauf mit Pilotplan fehlt.' >&2
  exit 3
fi
ZIEL="$ERG/04_zusatzvergleich_dithering/durchlauf_$ZEITSTEMPEL"
pruefe_neu "$ZIEL"
mkdir -p "$ZIEL/seed_series"
cd "$ROOT"
echo "===== 04 Dithering-Zusatzvergleich: NUR 4bit_dithered und 4bit_cut_dithered ====="
echo "Hauptlauf (nur Referenz): $LAUF96"
echo "Zusatzlauf: $ZIEL"
python "$ROOT/scripts/system_check.py"
python "$ROOT/04_zusatzvergleich_dithering/plan_uebernehmen.py" \
  --plan "$LAUF96/pilot/frozen_experiment.yaml" --ziel "$ZIEL/uebernommener_plan.yaml"
echo "----- 4-Bit-Cut-Dithering-Datensatz (PNG und BIN) -----"
python "$ROOT/scripts/export_4bit_bilder.py" --dataset "$DATASET" \
  --output "$ZIEL/datensatz_4bit_cut_dithered" --variant 4bit_cut_dithered --size 96
python "$ROOT/scripts/validate_dataset.py" --dataset "$DATASET" \
  --config "$ZIEL/uebernommener_plan.yaml" --output-dir "$ZIEL/seed_series"
python - "$ZIEL/uebernommener_plan.yaml" "$DATASET" <<'PY'
import sys
from src.dataset import load_experiment_index
from src.pilot_protocol import validate_frozen
from src.utils import load_config
cfg = load_config(sys.argv[1])
validate_frozen(cfg, load_experiment_index(sys.argv[2], cfg).frame)
print('Pilotplan und Datensatzidentitaeten verifiziert.')
PY
cp "$ZIEL/uebernommener_plan.yaml" "$ZIEL/seed_series/experiment.yaml"
SEEDS="$(python - "$ZIEL/uebernommener_plan.yaml" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding='utf-8') as f:
    cfg = yaml.safe_load(f)['experiment']
seeds = [int(cfg['seed']), *(int(s) for s in cfg['repeat_seeds'])]
if len(seeds) != 5 or len(set(seeds)) != 5:
    raise RuntimeError('Fuenf unterschiedliche Hauptseeds erwartet')
print(' '.join(map(str, seeds)))
PY
)"
for SEED in $SEEDS; do
  echo "----- Dithering-Zusatzseed $SEED -----"
  python "$ROOT/scripts/train_seed.py" --dataset "$DATASET" \
    --output-root "$ZIEL/seed_series" --config "$ZIEL/uebernommener_plan.yaml" \
    --seed "$SEED" --dataset-prechecked --only-variants 4bit_dithered 4bit_cut_dithered
done
python "$ROOT/04_zusatzvergleich_dithering/auswerten.py" \
  --hauptlauf "$LAUF96" --zusatzlauf "$ZIEL" --datensatz "$DATASET"
abschliessen "$ZIEL"
echo "FERTIG Dithering-Zusatzvergleich: $ZIEL"