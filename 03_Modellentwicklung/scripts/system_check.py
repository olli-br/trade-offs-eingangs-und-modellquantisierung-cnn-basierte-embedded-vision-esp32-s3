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
#   03_Modellentwicklung/scripts/system_check.py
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
import os
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import argparse
import json
import platform
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tensorflow as tf
import tensorflow_model_optimization as tfmot
from src.utils import assert_runtime_versions, load_config

def main():
    parser = argparse.ArgumentParser(
        description="Prüft die für den Hauptversuch eingefrorene Python-Umgebung."
    )
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "config" / "experiment.yaml"),
    )
    parser.add_argument(
        "--allow-mismatch",
        action="store_true",
        help="Nur für technische Smoke-Tests außerhalb der Referenzumgebung.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = assert_runtime_versions(cfg, allow_mismatch=args.allow_mismatch)
    report.update(
        {
            "python_full": sys.version,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "tensorflow_devices": [str(device) for device in tf.config.list_physical_devices()],
            "tfmot_quantize_model_callable": callable(tfmot.quantization.keras.quantize_model),
        }
    )
    try:
        import scipy.sparse.linalg
        import scipy.stats
        from sklearn.metrics import f1_score
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Native SciPy/scikit-learn-Erweiterungen konnten nicht geladen werden. "
            "Paketversionen allein reichen für die Laufzeitprüfung nicht aus. "
            "Die Python-Umgebung mit ./setup_mac.sh abgleichen. "
            f"Ursprünglicher Importfehler: {exc}"
        ) from exc
    report["scientific_native_imports_ok"] = True
    if not report["tfmot_quantize_model_callable"]:
        raise RuntimeError("TFMOT-QAT-API ist in dieser Umgebung nicht verfügbar")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["mismatches"]:
        print("SYSTEMCHECK NUR MIT DOKUMENTIERTEM SMOKE-TEST-OVERRIDE BESTANDEN")
    else:
        print("SYSTEMCHECK OK")

if __name__ == "__main__":
    main()