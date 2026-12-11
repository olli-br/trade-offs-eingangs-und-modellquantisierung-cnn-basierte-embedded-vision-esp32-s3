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
#   05_Mikrocontroller_Stabilitaetstest/prepare_assets.sh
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
[ "$#" -eq 3 ] || { echo "Nutzung: $0 <DATENSATZ> <MCU_ERGEBNIS_96x96> <WORK_ROOT>"; exit 2; }
DATASET="$(require_dir "$1")"; MCU_ROOT="$(require_dir "$2")"; WORK_ROOT="$(require_work_root "$3")"
PY="$WORK_ROOT/host_venv/bin/python"
[ -x "$PY" ] || { echo 'Hostumgebung fehlt: zuerst setup_host.sh oder run_all.sh ausfuehren' >&2; exit 2; }
"$PY" tools/prepare_assets.py --dataset "$DATASET" --mcu-root "$MCU_ROOT" --work-root "$WORK_ROOT"