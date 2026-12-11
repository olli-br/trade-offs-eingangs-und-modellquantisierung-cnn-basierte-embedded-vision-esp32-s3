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
#   03_Modellentwicklung/scripts/gemeinsam.sh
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



ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ ! -f "$ROOT/.venv/bin/activate" ]; then
  echo "Python-Umgebung fehlt: zuerst ./setup_mac.sh im Ordner $ROOT" >&2
  exit 2
fi
source "$ROOT/.venv/bin/activate"
export PYTHONHASHSEED=20262027
export TF_DETERMINISTIC_OPS=1

ZEITSTEMPEL="${ZEITSTEMPEL:-$(date +%Y-%m-%d_%H-%M-%S)}"

pfad() {
  if [ "${2:-}" = "neu" ]; then mkdir -p "$1"; fi
  (cd "$1" && pwd)
}

pruefe_neu() {
  if [ -e "$1" ]; then
    echo "ABBRUCH: $1 existiert bereits." >&2
    exit 3
  fi
}

abschliessen() {
  echo "Abgeschlossen: $(date '+%d.%m.%Y %H:%M:%S')" > "$1/abgeschlossen.txt"
}

letzter_abgeschlossener() {
  local d letzter=""
  for d in "$1"/durchlauf_*; do
    if [ -f "$d/abgeschlossen.txt" ]; then letzter="$d"; fi
  done
  echo "$letzter"
}

hauptserie() {
  local DATASET="$1" PLAN="$2" SERIES="$3" MCU_SEED="${4:-}"
  local SEEDS SEED
  mkdir "$SERIES"
  python "$ROOT/scripts/validate_dataset.py" --dataset "$DATASET" --config "$PLAN" --output-dir "$SERIES"
  python - "$PLAN" "$DATASET" "$ROOT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[3])))
from src.dataset import load_experiment_index
from src.pilot_protocol import validate_frozen
from src.utils import load_config
cfg = load_config(sys.argv[1])
validate_frozen(cfg, load_experiment_index(sys.argv[2], cfg).frame)
print('Pilotbeleg, Parameter und Bildidentitäten konsistent.')
PY
  cp "$PLAN" "$SERIES/experiment.yaml"
  SEEDS="$(python - "$PLAN" <<'PY'
import sys, yaml
with open(sys.argv[1], encoding='utf-8') as f:
    ex = yaml.safe_load(f)['experiment']
seeds = [int(ex['seed']), *(int(s) for s in ex.get('repeat_seeds', []))]
assert len(seeds) == 5 and len(set(seeds)) == 5, 'Fünf verschiedene Hauptseeds erwartet'
print(' '.join(map(str, seeds)))
PY
)"
  for SEED in $SEEDS; do
    echo "----- Haupt-Seed $SEED -----"
    python "$ROOT/scripts/train_seed.py" --dataset "$DATASET" --output-root "$SERIES" --seed "$SEED" \
      --config "$SERIES/experiment.yaml" --dataset-prechecked
  done
  if [ -n "$MCU_SEED" ]; then
    python "$ROOT/scripts/aggregate_seeds.py" --output-root "$SERIES" --mcu-seed "$MCU_SEED"
  else
    python "$ROOT/scripts/aggregate_seeds.py" --output-root "$SERIES"
  fi
  python "$ROOT/scripts/cross_input_robustness.py" --output-root "$SERIES" --dataset "$DATASET"
  python "$ROOT/scripts/generate_golden_vectors.py" --output-root "$SERIES" --dataset "$DATASET"
}