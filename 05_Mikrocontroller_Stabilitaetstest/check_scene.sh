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
#   05_Mikrocontroller_Stabilitaetstest/check_scene.sh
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
cd "$(dirname "$0")"; . scripts/common.sh
[ "$#" -ge 3 ] && [ "$#" -le 4 ] || { echo "Nutzung: $0 <ESP_PORT> <ARDUINO_PORT> <WORK_ROOT> [VARIANTE]"; exit 2; }
ESP_PORT="$1"; RIG_PORT="$2"; check_ports "$ESP_PORT" "$RIG_PORT"
WORK_ROOT="$(require_work_root "$3")"; VARIANT="${4:-8qat}"; check_variant "$VARIANT"
RUN_ID="CHECK_$(date -u +%Y%m%dT%H%M%SZ)"
./flash_variant.sh "$VARIANT" "$ESP_PORT" "$WORK_ROOT"
"$WORK_ROOT/host_venv/bin/python" tools/capture_camera_stability.py --variant "$VARIANT" \
  --esp-port "$ESP_PORT" --rig-port "$RIG_PORT" --work-root "$WORK_ROOT" --run-id "$RUN_ID" --check-only
echo "SCENE_CHECK_IMAGE $WORK_ROOT/results/scene_checks/$RUN_ID/images/${VARIANT}_scene_reference_vs_live.png"