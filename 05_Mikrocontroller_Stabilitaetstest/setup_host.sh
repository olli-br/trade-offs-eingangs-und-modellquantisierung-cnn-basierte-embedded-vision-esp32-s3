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
#   05_Mikrocontroller_Stabilitaetstest/setup_host.sh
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
[ "$#" -eq 1 ] || { echo "Nutzung: $0 <WORK_ROOT>"; exit 2; }
WORK_ROOT="$(require_work_root "$1")"
"${PYTHON_BIN:-python3.11}" -m venv "$WORK_ROOT/host_venv"
"$WORK_ROOT/host_venv/bin/python" -m pip install -r requirements-host.txt
"$WORK_ROOT/host_venv/bin/python" -m py_compile tools/*.py
printf 'HOST_SETUP_OK %s\n' "$WORK_ROOT"