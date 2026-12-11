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
#   05_Mikrocontroller_Stabilitaetstest/flash_variant.sh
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
[ "$#" -eq 3 ] || { echo "Nutzung: $0 <VARIANTE> <ESP_PORT> <WORK_ROOT>"; exit 2; }
VARIANT="$1"; check_variant "$VARIANT"; PORT="$2"
WORK_ROOT="$(require_work_root "$3")"; ensure_idf
./build_variant.sh "$VARIANT" "$WORK_ROOT"
BUILD_DIR="$WORK_ROOT/build/$VARIANT"; FLASH_LOG="$BUILD_DIR/flash.log"
echo "FLASH_START variant=$VARIANT port=$PORT"
if ! (cd firmware && idf.py -B "$BUILD_DIR" -D SDKCONFIG="$BUILD_DIR/sdkconfig" -p "$PORT" flash >"$FLASH_LOG" 2>&1); then
  tail -n 60 "$FLASH_LOG" >&2
  echo "FLASH_FAILED variant=$VARIANT log=$FLASH_LOG" >&2
  exit 1
fi
echo "FLASH_OK variant=$VARIANT"