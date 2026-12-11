#!/usr/bin/env bash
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
#   05_Mikrocontroller_Stabilitaetstest/run_all.sh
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
cd "$(dirname "$0")"
. scripts/common.sh
[ "$#" -ge 5 ] && [ "$#" -le 6 ] || {
  echo 'Nutzung: ./run_all.sh <DATENSATZ> <MCU_WORK_ROOT> <ESP_PORT> <ARDUINO_PORT> <WORK_ROOT> [RUN_ID]' >&2
  exit 2
}
DATASET="$(require_dir "$1")"
MCU_ROOT="$(require_dir "$2")"
ESP_PORT="$3"
ARDUINO_PORT="$4"
check_ports "$ESP_PORT" "$ARDUINO_PORT"
WORK_ROOT="$(require_work_root "$5")"
RUN_ID="${6:-BA_CAMERA_STABILITY_$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
ensure_idf
if [ ! -x "$WORK_ROOT/host_venv/bin/python" ]; then
  ./setup_host.sh "$WORK_ROOT"
fi
./prepare_assets.sh "$DATASET" "$MCU_ROOT" "$WORK_ROOT"

"$WORK_ROOT/host_venv/bin/python" - config/stability.json <<'PYTHON'
import json, sys
c=json.load(open(sys.argv[1],encoding='utf-8'))['quant_benchmark']
if not c['enabled'] or c['variants']!=['8qat_sram','128_8qat']:
    raise SystemExit('Quantisierungs-Vorvergleich muss vor run_all aktiviert sein')
PYTHON
for QB_VARIANT in 8qat_sram 128_8qat; do
  echo "QUANT_BENCHMARK_START variant=$QB_VARIANT run_id=$RUN_ID"
  ./run_quant_benchmark.sh "$QB_VARIANT" "$ESP_PORT" "$ARDUINO_PORT" "$WORK_ROOT" "$RUN_ID"
done
VARIANT_LINES="$("$WORK_ROOT/host_venv/bin/python" - config/stability.json "$WORK_ROOT/assets/manifest.json" <<'PYTHON'
import json,sys
cfg=json.load(open(sys.argv[1],encoding='utf-8'))
assets=json.load(open(sys.argv[2],encoding='utf-8'))
selected=cfg['selected_variants']
if len(selected)!=9 or len(set(selected))!=9 or any(v not in assets['variants'] for v in selected):
    raise SystemExit('Neun unterschiedliche, vorbereitete Stabilitaetsvarianten erforderlich')
# Auch wenn selected_variants spaeter umsortiert wird, alle SRAM-Tests
# zuerst ausfuehren. Die PSRAM-Tests behalten untereinander ihre Reihenfolge.
# Nach Speicherort aus dem vorbereiteten M04-Modellmanifest sortieren.
for variant in sorted(selected, key=lambda v: assets['variants'][v]['arena_location'] != 'internal'):
    print(variant)
PYTHON
)"
while IFS= read -r VARIANT; do
  [ -z "$VARIANT" ] && continue
  echo "CAMERA_STABILITY_START variant=$VARIANT run_id=$RUN_ID"
  ./run_variant.sh "$VARIANT" "$ESP_PORT" "$ARDUINO_PORT" "$WORK_ROOT" "$RUN_ID"
done <<< "$VARIANT_LINES"
if [ "${MCU_KEEP_BUILD:-0}" != "1" ]; then
  rm -rf -- "$WORK_ROOT/build" "$WORK_ROOT/generated"
fi
echo "CAMERA_STABILITY_ALL_OK run_id=$RUN_ID models=9"