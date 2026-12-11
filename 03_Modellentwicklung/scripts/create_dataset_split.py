#!/usr/bin/env python3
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
#   03_Modellentwicklung/scripts/create_dataset_split.py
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



from __future__ import annotations
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dataset import (check_dataset_split, dataset_split_path, dataset_split_table,
                         load_experiment_index, verify_dataset)
from src.utils import load_config

parser = argparse.ArgumentParser(description="Erzeugt config/dataset_split.csv aus dem Aufnahmeplan.")
parser.add_argument("--dataset", required=True)
parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "experiment.yaml"))
parser.add_argument("--output", help="Zieldatei (Standard: split.assignment_file aus der Konfiguration)")
parser.add_argument("--overwrite", action="store_true", help="vorhandene Datei ersetzen")
args = parser.parse_args()

cfg = load_config(args.config)
target = Path(args.output).expanduser().resolve() if args.output else dataset_split_path(cfg)
if target is None:
    raise SystemExit("Kein Ziel: split.assignment_file fehlt in der Konfiguration und --output ist nicht gesetzt.")

index = load_experiment_index(args.dataset, cfg, check_assignment=False)
report = verify_dataset(index, cfg, verify_4bit=False)
errors = [e for e in report["errors"] if "Datensatz-Split" not in e]
if errors:
    raise SystemExit("ABBRUCH: Datensatz oder Aufteilung erfüllen das Protokoll nicht:\n- " + "\n- ".join(errors))

if target.exists():
    try:
        check_dataset_split(index.frame, index.scene_split, target)
        print(f"Unverändert: {target} stimmt bereits mit der Berechnung überein.")
        raise SystemExit(0)
    except ValueError as difference:
        if not args.overwrite:
            raise SystemExit(f"{difference}\nDatei bleibt unverändert. Zum Ersetzen --overwrite angeben.")

table = dataset_split_table(index.frame, index.scene_split)
target.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(target, index=False, encoding="utf-8", lineterminator="\n")
print(f"Geschrieben: {target} ({len(table)} Bilder)")
print(table.groupby(["split", "size"]).size().unstack(fill_value=0).to_string())