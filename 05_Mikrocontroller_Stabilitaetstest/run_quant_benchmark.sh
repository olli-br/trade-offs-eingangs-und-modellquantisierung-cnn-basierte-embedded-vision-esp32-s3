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
#   05_Mikrocontroller_Stabilitaetstest/run_quant_benchmark.sh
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
[ "$#" -eq 5 ] || { echo "Nutzung: $0 <8qat_sram|128_8qat> <ESP_PORT> <ARDUINO_PORT> <WORK_ROOT> <RUN_ID>" >&2; exit 2; }
VARIANT="$1"
case "$VARIANT" in 8qat_sram|128_8qat) :;; *) echo "Nur die zwei Referenzmodelle zulaessig" >&2; exit 2;; esac
check_ports "$2" "$3"
WORK_ROOT="$(require_work_root "$4")"
RUN_ID="$5"; validate_run_id "$RUN_ID"
[ ! -f "$WORK_ROOT/results/quant_benchmark_runs/$RUN_ID/$VARIANT.json" ] || {
  echo "Quantisierungs-Vorvergleich existiert schon fuer $VARIANT und $RUN_ID; neue Run-ID verwenden" >&2; exit 2;
}
./flash_variant.sh "$VARIANT" "$2" "$WORK_ROOT"
"$WORK_ROOT/host_venv/bin/python" tools/quant_benchmark.py --variant "$VARIANT" --esp-port "$2" --rig-port "$3" --work-root "$WORK_ROOT" --run-id "$RUN_ID"