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
#   03_Modellentwicklung/scripts/validate_dataset.py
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
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import image_split_table, load_experiment_index, verify_dataset
from src.utils import dataframe_to_csv_atomic, json_dump, load_config

parser = argparse.ArgumentParser(description="Prueft Datensatz und szenengetrennte Aufteilung.")
parser.add_argument("--dataset", required=True)
parser.add_argument("--output-dir", help="Optionaler Ordner fuer Pruefbericht und Szenenaufteilung; der Datensatz bleibt unveraendert.")
parser.add_argument(
    "--config",
    default=str(Path(__file__).resolve().parents[1] / "config" / "experiment.yaml"),
)
args = parser.parse_args()
cfg = load_config(args.config)
try:
    index = load_experiment_index(args.dataset, cfg)
except ValueError as fehler:
    print(f"ABBRUCH: {fehler}", file=sys.stderr)
    sys.exit(2)
report = verify_dataset(index, cfg, verify_4bit=True)
if args.output_dir:
    out = Path(args.output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    json_dump(report, out / "dataset_validation.json")
    dataframe_to_csv_atomic(index.scene_split, out / "scene_split.csv", index=False)
    dataframe_to_csv_atomic(image_split_table(index.frame, index.scene_split), out / "image_split.csv", index=False)
print(json.dumps(report, ensure_ascii=False, indent=2))

if report["hard_failure"]:
    print("\nABBRUCH: Aufnahmeplan, Bildformate oder Aufteilung erfuellen das Protokoll nicht.", file=sys.stderr)
    print("Nichts trainieren, bevor die Abweichung geklaert ist.", file=sys.stderr)
    sys.exit(2)

observed = report["observed"]
print(f"\nVALIDIERUNG OK: 60 Gruppen/Zustand x 5 Bilder; szenengetrennte Aufteilung "
      f"{cfg['protocol']['expected_train_groups_per_state']}/{cfg['protocol']['expected_validation_groups_per_state']}/"
      f"{cfg['protocol']['expected_test_groups_per_state']} Gruppen je Zustand; Szenen je Split: {observed['scenes_per_split']}.")
if index.assignment_file:
    print(f"Festgelegter Datensatz-Split {Path(index.assignment_file).name}: stimmt überein "
          f"(SHA-256 {index.assignment_sha256[:12]}…).")
for warning in report["warnings"]:
    print(f"HINWEIS: {warning}")