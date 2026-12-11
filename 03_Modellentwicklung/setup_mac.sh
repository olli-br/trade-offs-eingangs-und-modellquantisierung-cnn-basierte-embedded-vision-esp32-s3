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
#   03_Modellentwicklung/setup_mac.sh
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
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo "Erforderlich: macOS/arm64" >&2; exit 1; }
[[ $# -le 1 && ( $# -eq 0 || "$1" == --check ) ]] || { echo "Nutzung: ./setup_mac.sh [--check]" >&2; exit 2; }
export PYTHONHASHSEED=20262027 TF_DETERMINISTIC_OPS=1 TF_USE_LEGACY_KERAS=1
if [[ ! -x .venv/bin/python ]]; then
  [[ "${1:-}" != --check ]] || { echo "Zuerst ./setup_mac.sh ausführen" >&2; exit 1; }
  PY="$(command -v python3.11 || true)"
  [[ -n "$PY" ]] || { echo "Python 3.11 fehlt (brew install python@3.11)" >&2; exit 1; }
  "$PY" -m venv .venv
fi
source .venv/bin/activate
if [[ "${1:-}" != --check ]]; then
  python -m pip install -r requirements.txt
fi
python -m pip check
python scripts/system_check.py
echo "SETUP OK"