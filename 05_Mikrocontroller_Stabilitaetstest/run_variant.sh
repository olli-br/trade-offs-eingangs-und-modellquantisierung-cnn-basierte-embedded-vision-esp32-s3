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
#   05_Mikrocontroller_Stabilitaetstest/run_variant.sh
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
[ "$#" -ge 4 ] && [ "$#" -le 5 ] || {
  echo 'Nutzung: ./run_variant.sh <VARIANTE> <ESP_PORT> <ARDUINO_PORT> <WORK_ROOT> [RUN_ID]' >&2
  exit 2
}
VARIANT="$1"
check_variant "$VARIANT"
ESP_PORT="$2"
ARDUINO_PORT="$3"
check_ports "$ESP_PORT" "$ARDUINO_PORT"
WORK_ROOT="$(require_work_root "$4")"
RUN_ID="${5:-BA_CAMERA_STABILITY_$(date -u +%Y%m%dT%H%M%SZ)}"
validate_run_id "$RUN_ID"
[ ! -f "$WORK_ROOT/results/camera_stability_runs/$RUN_ID/$VARIANT.json" ] || {
  echo "Ergebnis existiert bereits fuer $VARIANT und RUN_ID $RUN_ID" >&2
  exit 2
}
./flash_variant.sh "$VARIANT" "$ESP_PORT" "$WORK_ROOT"
set -- --variant "$VARIANT" --esp-port "$ESP_PORT" --rig-port "$ARDUINO_PORT" \
  --work-root "$WORK_ROOT" --run-id "$RUN_ID"
if [ -n "${CAMERA_STABILITY_SECONDS:-}" ]; then
  set -- "$@" --duration "$CAMERA_STABILITY_SECONDS"
fi
"$WORK_ROOT/host_venv/bin/python" tools/capture_camera_stability.py "$@"