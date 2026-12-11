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
#   03_Modellentwicklung/src/utils.py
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
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import yaml

STATUS_FILENAMES = {"RUNNING.json", "COMPLETED.json", "FAILED.json"}
def load_config(path):

    with open(path, "r", encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    if isinstance(cfg, dict) and isinstance(cfg.get("input"), dict):
        from . import eingang
        eingang.setzen(cfg)
    return cfg

def configured_variants(cfg):
    required = [int(value) for value in cfg['input']['bit_depths']]
    if required != [8, 4]:
        raise ValueError('Hauptvergleich erwartet bit_depths=[8,4]')
    variants = [('8bit', 8), ('4bit_round', '4bit_round'), ('4bit_cut', '4bit_cut')]
    if cfg.get('dithering_experiment', {}).get('enabled', False):
        variants.append(('4bit_dithered', '4bit_dithered'))
        variants.append(('4bit_cut_dithered', '4bit_cut_dithered'))
    return tuple(variants)

def stable_int_seed(global_seed, key):
    digest = hashlib.sha256(f"{global_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFFFFFF

def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path

def create_seed_run_dir(output_root, seed):
    output_root = ensure_dir(output_root)
    run_dir = output_root / f"seed_{int(seed)}"
    run_dir.mkdir(parents=False, exist_ok=False)
    return run_dir

def _atomic_target(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(descriptor)
    return path, Path(temporary)

def atomic_write_bytes(data, path):
    path, temporary = _atomic_target(path)
    try:
        temporary.write_bytes(data)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

def atomic_write_text(content, path):
    atomic_write_bytes(str(content).encode("utf-8"), path)

def dataframe_to_csv_atomic(frame, path, **kwargs):
    path, temporary = _atomic_target(path)
    try:
        frame.to_csv(temporary, **kwargs)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

def savez_compressed_atomic(path, **arrays):
    path, temporary = _atomic_target(path)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()

def save_keras_model_atomic(model, path, weights_only=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{uuid.uuid4().hex}.{path.name}"
    try:
        if weights_only:
            model.save_weights(temporary)
        else:
            model.save(temporary)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            if temporary.is_dir():
                shutil.rmtree(temporary)
            else:
                temporary.unlink()

def json_dump(obj, path):
    atomic_write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, default=str) + "\n",
        path,
    )

def set_global_determinism(seed):
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()

def _package_version(distribution_name):
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"

def runtime_version_report(cfg):
    expected = cfg.get("environment", {})
    expected_system = str(expected.get("platform_system", ""))
    expected_machine = str(expected.get("machine", ""))
    expected_python = str(expected.get("python_major_minor", ""))
    expected_environment = {
        str(name): str(value)
        for name, value in expected.get("required_environment", {}).items()
    }
    expected_packages = expected.get("packages", {})
    observed_system = platform.system()
    observed_machine = platform.machine()
    observed_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    observed_environment = {
        name: os.environ.get(name) for name in expected_environment
    }
    observed_packages = {name: _package_version(name) for name in expected_packages}
    mismatches = []
    if expected_system and observed_system != expected_system:
        mismatches.append(
            f"Betriebssystem {observed_system} != erwartetes {expected_system}"
        )
    if expected_machine and observed_machine != expected_machine:
        mismatches.append(
            f"Architektur {observed_machine} != erwartete {expected_machine}"
        )
    if expected_python and observed_python != expected_python:
        mismatches.append(
            f"Python {observed_python} != erwartetes Python {expected_python}"
        )
    for name, expected_value in expected_environment.items():
        observed_value = observed_environment[name]
        if observed_value != expected_value:
            mismatches.append(
                f"Umgebungsvariable {name}={observed_value!r} != erwartet {expected_value!r}"
            )
    for name, expected_version in expected_packages.items():
        observed = observed_packages[name]
        if observed != str(expected_version):
            mismatches.append(f"{name} {observed} != erwartet {expected_version}")
    return {
        "expected_platform_system": expected_system,
        "observed_platform_system": observed_system,
        "expected_machine": expected_machine,
        "observed_machine": observed_machine,
        "expected_python_major_minor": expected_python,
        "observed_python_major_minor": observed_python,
        "expected_environment": expected_environment,
        "observed_environment": observed_environment,
        "expected_packages": {k: str(v) for k, v in expected_packages.items()},
        "observed_packages": observed_packages,
        "mismatches": mismatches,
        "environment_ok": not mismatches,
    }

def assert_runtime_versions(cfg, allow_mismatch=False):
    report = runtime_version_report(cfg)
    if report["mismatches"] and not allow_mismatch:
        raise RuntimeError(
            "Eingefrorene Laufzeitumgebung nicht erfüllt:\n- "
            + "\n- ".join(report["mismatches"])
        )
    return report

def write_run_status(run_dir, status, **details):
    run_dir = Path(run_dir)
    payload = {
        "status": status,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        **details,
    }
    target = run_dir / f"{status}.json"
    json_dump(payload, target)
    for name in STATUS_FILENAMES - {target.name}:
        other = run_dir / name
        if other.exists():
            other.unlink()
    return target