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
#   Mikrocontroller-Inferenz
#
# Projektpfad:
#   04_Mikrocontroller_Inferenz/scripts/common.sh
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
project_root() { cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd; }
require_work_root() {
  [ -n "$1" ] || { echo "FEHLER: WORK_ROOT fehlt" >&2; return 2; }
  mkdir -p "$1"
  local root
  root="$(cd "$1" && pwd)"
  case "$root/" in "$(project_root)/"*) echo "WORK_ROOT muss ausserhalb des Projekts liegen" >&2; return 2;; esac
  printf '%s\n' "$root"
}
validate_run_id() {
  case "$1" in ""|*[!A-Za-z0-9_-]*) echo "Ungueltige RUN_ID" >&2; return 2;; esac
}
ensure_idf() {
  command -v idf.py >/dev/null || { echo "ESP-IDF muss aktiviert sein" >&2; return 1; }
  case "$(idf.py --version)" in *"ESP-IDF v5.4.4"*) :;; *) echo "ESP-IDF 5.4.4 erforderlich" >&2; return 1;; esac
}
check_variant() {
  case "$1" in
    8fp32|8ptq|8qat|4rfp32|4rptq|4rqat|4cfp32|4cptq|4cqat|4rdfp32|4rdptq|4rdqat|4cdfp32|4cdptq|4cdqat|*_on4r|*_on4c|*_on8|*_sram) :;;
    *) echo "Ungueltige Variante: $1" >&2; return 2;;
  esac
}