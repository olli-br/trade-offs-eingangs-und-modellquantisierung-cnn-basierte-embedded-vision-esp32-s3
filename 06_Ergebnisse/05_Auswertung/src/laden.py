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
#   Auswertung 
#
# Projektpfad:
#   06_Ergebnisse/05_Auswertung/src/laden.py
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
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd
from . import bildstatistik
from .basis import DITHER, EINGAENGE, QAT_VARIANTEN, VARIANTEN, fail, lies_csv, lies_json, pruefe

VORHERSAGE_SPALTEN = [
    "input_variant", "method", "image_id", "state", "split", "group_id", "part_id",
    "placement_id", "true_screw", "true_nut", "true_washer", "pred_screw", "pred_nut",
    "pred_washer", "p_screw", "p_nut", "p_washer", "exact_match",
]
DTYPES = {"image_id": str, "group_id": str, "part_id": str, "placement_id": str, "state": str}

@dataclass
class Lauf:
    """Ein abgeschlossener Durchlauf der Modellentwicklung (96 × 96, 128 × 128 oder Fehlerdiffusion)."""
    name: str
    ordner: Path
    seed_series: Path
    vorhersagen: pd.DataFrame   # Testvorhersagen aller Seeds inkl. Kreuzbetrieb
    validierung: pd.DataFrame   # Validierungsvorhersagen aller Seeds
    protokoll: pd.DataFrame     # protocol.csv aller Seeds
    seeds: list
    ergebnisse: pd.DataFrame | None = None   # results_by_seed.csv (nur Haupt- und 128er-Lauf)
    summary: Path | None = None

def _finde_durchlauf(modelle: Path, bereich: str, kennung: Path) -> Path:
    kandidaten = sorted(p for p in (modelle / bereich).glob("durchlauf_*")
                        if (p / kennung).is_file() and (p / "abgeschlossen.txt").is_file())
    if len(kandidaten) != 1:
        fail(f"Erwarte genau einen abgeschlossenen Durchlauf unter {modelle / bereich}, gefunden: {len(kandidaten)}. "
             "Bitte ältere oder abgebrochene Läufe aus dem Eingabeordner entfernen.")
    return kandidaten[0]

def _lade_seeds(ss: Path, bereich: str):
    seed_ordner = sorted(p for p in ss.glob("seed_*") if p.is_dir() and p.name != "seed_summary")
    seeds = [int(p.name.split("_")[1]) for p in seed_ordner]
    pruefe(len(seeds) == 5, f"{bereich}: fünf Seeds erwartet, gefunden {seeds}")
    test, val, prot = [], [], []
    for p, seed in zip(seed_ordner, seeds):
        pruefe((p / "COMPLETED.json").is_file(), f"Seed {seed} ({bereich}) nicht abgeschlossen")
        teile = [lies_csv(p / "predictions" / "test.csv", VORHERSAGE_SPALTEN, dtype=DTYPES)]
        kreuz = p / "predictions" / "test_cross_input.csv"
        if kreuz.is_file():
            teile.append(lies_csv(kreuz, VORHERSAGE_SPALTEN, dtype=DTYPES))
        d = pd.concat(teile, ignore_index=True)
        d["seed"] = seed
        test.append(d)
        v = lies_csv(p / "predictions" / "validation.csv", VORHERSAGE_SPALTEN, dtype=DTYPES)
        v["seed"] = seed
        val.append(v)
        pr = lies_csv(p / "protocol.csv")
        pr["seed"] = seed
        prot.append(pr)
    vorhersagen = pd.concat(test, ignore_index=True)
    pruefe(vorhersagen.split.eq("test").all(), f"{bereich}: Nicht-Testbilder in den Testvorhersagen")
    return seeds, vorhersagen, pd.concat(val, ignore_index=True), pd.concat(prot, ignore_index=True)

def _lade_lauf(modelle: Path, bereich: str, name: str) -> Lauf:
    ordner = _finde_durchlauf(modelle, bereich, Path("seed_series/seed_summary/results_by_seed.csv"))
    ss = ordner / "seed_series"
    summary = ss / "seed_summary"
    ergebnisse = lies_csv(summary / "results_by_seed.csv",
                          ["seed", "input_variant", "method", "split", "macro_f1",
                           "exact_match_accuracy_8_states", "f1_screw", "f1_nut", "f1_washer"])
    seeds, test, val, prot = _lade_seeds(ss, bereich)
    pruefe(sorted(ergebnisse.seed.unique().tolist()) == seeds, f"{bereich}: Seeds in results_by_seed passen nicht")
    pruefe(set(ergebnisse.input_variant) == set(EINGAENGE), f"{bereich}: Bildquellen {sorted(set(ergebnisse.input_variant))}")
    return Lauf(name, ordner, ss, test, val, prot, seeds, ergebnisse, summary)

def _lade_dithering(modelle: Path) -> tuple[Lauf, dict]:
    ordner = _finde_durchlauf(modelle, "04_zusatzvergleich_dithering", Path("auswertung/gepaarte_kontraste.csv"))
    seeds, test, val, prot = _lade_seeds(ordner / "seed_series", "Fehlerdiffusion")
    pruefe(set(test.input_variant) == set(DITHER), "Fehlerdiffusion: unerwartete Bildquellen")
    a = ordner / "auswertung"
    extra = {"kontraste": lies_csv(a / "gepaarte_kontraste.csv"), "mittel": lies_csv(a / "kennzahlen_mittelwerte.csv"),
             "meta": lies_json(a / "metadaten.json"), "proper": lies_csv(a / "probabilistische_kennzahlen.csv")}
    return Lauf("dithering", ordner, ordner / "seed_series", test, val, prot, seeds), extra

def _lade_mcu(wurzel: Path, name: str, erwartet: tuple) -> dict:
    basis = wurzel / "results" / "benchmark_runs" / "BA_MCU"
    out = {"ordner": basis, "run": lies_json(basis / "run.json")}
    out["haupt"] = lies_csv(basis / "summary.csv", ["variant", "status", "total_us_median", "invoke_us_median",
                                                    "input_us_median", "model_bytes", "arena_used_bytes"])
    pruefe(set(out["haupt"].variant) == set(erwartet), f"MCU {name}: Hauptmatrix unvollständig")
    pruefe(out["haupt"].status.eq("ok").all(), f"MCU {name}: nicht alle Varianten lauffähig")
    for k, datei in (("kreuz", "cross_input_summary.csv"), ("sram", "sram_summary.csv")):
        out[k] = lies_csv(basis / datei) if (basis / datei).is_file() else None
    roh, meta = {}, {}
    for p in sorted((basis / "variants").glob("*.csv")):
        roh[p.stem] = lies_csv(p, ["round", "image_index", "image_id", "total_us", "invoke_us", "input_us",
                                   "p_screw", "p_nut", "p_washer", "d_screw", "d_nut", "d_washer"])
        meta[p.stem] = lies_json(p.with_suffix(".json"))
    out["roh"], out["meta"] = roh, meta
    ref = wurzel / "assets" / "reference"
    out["referenz"] = {p.stem: lies_csv(p) for p in sorted(ref.glob("*.csv"))}
    out["manifest"] = lies_json(wurzel / "assets" / "manifest.json")
    out["assets"] = wurzel / "assets"
    for k in ("haupt", "kreuz", "sram"):
        if out[k] is not None:
            out[k] = _aus_rohdaten(out[k], roh, out["referenz"], name)
    stab = wurzel / "results" / "stability_runs" / "BA_STABILITY"
    out["dauertest"] = [lies_json(p) for p in sorted(stab.glob("*.json"))] if stab.is_dir() else []
    return out

def _aus_rohdaten(tab: pd.DataFrame, roh: dict, referenz: dict, name: str) -> pd.DataFrame:
    """Zeiten (Median, P95) und PC-Abgleich jeder Messkonfiguration aus den Einzelaufrufen neu berechnen.

    Die vom Messskript gemeldeten Werte bleiben mit dem Suffix _protokoll erhalten und werden im Prüfprotokoll mit den
    nachgerechneten Werten verglichen."""
    tab = tab.copy()
    for spalte in ("total_us", "invoke_us", "input_us"):
        for stat in ("median", "p95"):
            if f"{spalte}_{stat}" in tab:
                tab[f"{spalte}_{stat}_protokoll"] = tab[f"{spalte}_{stat}"]
    for spalte in ("pc_mcu_decision_mismatches", "pc_mcu_max_abs_diff", "n"):
        if spalte in tab:
            tab[f"{spalte}_protokoll"] = tab[spalte]
    werte = {c: [] for c in ("total_us_median", "total_us_p95", "invoke_us_median", "invoke_us_p95", "input_us_median",
                             "input_us_p95", "n", "pc_mcu_decision_mismatches", "pc_mcu_max_abs_diff")}
    for v in tab.variant:
        pruefe(v in roh, f"MCU {name}: Einzelaufrufe für {v} fehlen")
        r = roh[v]
        for spalte in ("total_us", "invoke_us", "input_us"):
            x = r[spalte].to_numpy(dtype=float)
            werte[f"{spalte}_median"].append(float(np.median(x)))
            werte[f"{spalte}_p95"].append(float(np.percentile(x, 95)))
        werte["n"].append(len(r))
        ref_name = v.replace("_sram", "")
        pruefe(ref_name in referenz, f"MCU {name}: Referenzausgaben für {v} fehlen")
        ref = referenz[ref_name].set_index("image_id")
        rr = r.set_index("image_id")
        pruefe(set(rr.index) <= set(ref.index), f"MCU {name}: {v} enthält Bilder ohne Referenz")
        fehl, maxd = 0, 0.0
        for c in ("screw", "nut", "washer"):
            fehl += int((rr[f"d_{c}"].to_numpy() != ref.loc[rr.index, f"d_{c}"].to_numpy()).sum())
            maxd = max(maxd, float(np.abs(rr[f"p_{c}"].to_numpy(dtype=float)
                                          - ref.loc[rr.index, f"p_{c}"].to_numpy(dtype=float)).max()))
        werte["pc_mcu_decision_mismatches"].append(fehl)
        werte["pc_mcu_max_abs_diff"].append(maxd)
    for c, w in werte.items():
        tab[c] = w
    return tab

KAMERA_ZYKLUS_SPALTEN = [
    "cycle", "uptime_us", "frame_ts_us", "capture_us", "preprocess_us", "fb_return_us", "input_us", "invoke_us",
    "total_us", "cycle_us", "sum96", "p_screw", "p_nut", "p_washer", "d_screw", "d_nut", "d_washer",
    "internal_free", "psram_free", "internal_min_free", "psram_min_free"]

def _lade_kameralauf(ordner: Path) -> dict:
    if not ordner.is_dir():
        fail(f"Kamera-Dauertest nicht gefunden: {ordner}")
    laeufe = {}
    for j in sorted(ordner.glob("*.json")):
        v = j.stem
        laeufe[v] = {
            "json": lies_json(j),
            "zyklen": lies_csv(ordner / f"{v}_cycles.csv", ["host_s"] + KAMERA_ZYKLUS_SPALTEN),
            "register": lies_csv(ordner / f"{v}_registers.csv", ["index", "cycle", "read_ok", "locked_ok", "heap_integrity"]),
            "ereignisse": lies_csv(ordner / f"{v}_events.csv", ["host_s", "type", "detail"]),
            "bilder": ordner / "images",
        }
    pruefe(len(laeufe) > 0, f"Kamera-Dauertest {ordner.name}: keine Variante gefunden")
    return laeufe

def _lade_kameratest(stab: Path, konfig: dict) -> dict:
    """Kamera-Dauertest (Hauptlauf und Wiederholungsläufe) und Rechenzeitmessung der Grauwertquantisierung."""
    runs = stab / "results" / "camera_stability_runs"
    out = {"manifest": lies_json(stab / "assets" / "manifest.json"), "manifest_ordner": stab / "assets",
           "haupt_id": konfig["kameratest_lauf"],
           "laeufe": {konfig["kameratest_lauf"]: _lade_kameralauf(runs / konfig["kameratest_lauf"])}}
    for w in konfig.get("kameratest_wiederholungen", []):
        out["laeufe"][w] = _lade_kameralauf(runs / w)
    qb = stab / "results" / "quant_benchmark_runs" / konfig["quantisierung_lauf"]
    if not qb.is_dir():
        fail(f"Rechenzeitmessung der Grauwertquantisierung nicht gefunden: {qb}")
    out["quant"] = {}
    for j in sorted(qb.glob("*.json")):
        v = j.stem
        out["quant"][v] = {"json": lies_json(j),
                           "proben": lies_csv(qb / f"{v}_quant_samples.csv",
                                              ["frame", "resolution", "location", "method", "per_operation_us", "diff_pixels"]),
                           "zusammenfassung": lies_csv(qb / f"{v}_quant_summary.csv")}
    pruefe(len(out["quant"]) > 0, "Rechenzeitmessung der Grauwertquantisierung: keine Messung gefunden")
    return out

def lade_alles(datensatz: Path, modelle: Path, mcu: Path, stabilitaet: Path, konfig: dict) -> dict:
    daten = {"aufnahmeplan": lies_csv(datensatz / "capture_plan.csv", ["image_number", "state_id", "group_id"]),
             "kamera": lies_json(datensatz / "configuration" / "dataset_config.json")}
    daten["lauf"] = {96: _lade_lauf(modelle, "02_hauptvergleich_96x96", "96"),
                     128: _lade_lauf(modelle, "03_zusatzvergleich_128x128", "128")}
    daten["dither_lauf"], daten["dither"] = _lade_dithering(modelle)
    l96 = daten["lauf"][96]
    daten["pilot"] = lies_json(l96.ordner / "pilot" / "pilot_selection.json")
    daten["pilot_kandidaten"] = {s: lies_csv(l96.ordner / "pilot" / f"{s}_candidates.csv") for s in ("head", "finetune", "final")}
    daten["split"] = lies_csv(l96.seed_series / "image_split.csv",
                              ["image_id", "split", "state", "size", "part_id", "placement_id",
                               "group_id", "scene_id", "verification", "camera_angle", "light_id"],
                              dtype={"image_id": str, "group_id": str, "scene_id": str})
    for groesse, lauf in daten["lauf"].items():
        s = lauf.summary
        daten.setdefault("summary", {})[groesse] = {
            "main_effects": lies_csv(s / "main_effects.csv"),
            "method_effects": lies_csv(s / "method_effects.csv"),
            "cross_input": lies_csv(s / "cross_input" / "cross_input_effects.csv"),
            "int8": lies_json(s / "int8_selection.json"),
            "seed": lies_json(s / "selected_seed.json"),
            "qat_checks": lies_csv(s / "qat_export_checks.csv"),
            "proper": lies_csv(s / "proper_scores_test.csv"),
            "flips": lies_csv(s / "decision_flips_test.csv"),
            "manifest": lies_json(s / "golden_vectors_manifest.json"),
        }
        seed = int(daten["summary"][groesse]["seed"]["selected_seed"])
        daten["summary"][groesse]["models_json"] = lies_json(lauf.seed_series / f"seed_{seed}" / "models" / "models.json")
        daten["summary"][groesse]["kalibrierung"] = lies_csv(lauf.seed_series / f"seed_{seed}" / "calibration_images.csv")
    perz = sorted((modelle / "01_perzentiltest").glob("perzentiltest_*/bildstatistik.csv"))
    pruefe(len(perz) == 1, "Perzentiltest: genau ein abgeschlossener Lauf erwartet")
    daten["perzentil"] = {"bilder": lies_csv(perz[0], ["rmse_abschneiden", "anteil_anderer_code_abschneiden", "anteil_0_oder_255"]),
                          "bereiche": lies_csv(perz[0].parent / "bereiche.csv"), "ordner": perz[0].parent,
                          "quelle": "Bildstatistik des Vorversuchs (8-Bit-Bilder nicht im Datensatzordner)"}
    pfade = bildstatistik.finde_bilder(datensatz)
    liste = daten["perzentil"]["bilder"]
    if pfade and all(f"{b}.png" in pfade for b in liste.image_id):
        bl = liste.rename(columns={"image_id": "bild_id", "state": "belegungszustand"})[["bild_id", "split", "belegungszustand"]]
        tab, ber = bildstatistik.berechnen(bl, pfade)
        tab = tab.rename(columns={"bild_id": "image_id", "belegungszustand": "state"})
        meta = liste[["image_id", "size", "light_id", "camera_angle", "placement_id", "group_id"]]
        daten["perzentil"]["vorversuch"] = {"bilder": liste, "bereiche": daten["perzentil"]["bereiche"]}
        daten["perzentil"].update({"bilder": tab.merge(meta, on="image_id"), "bereiche": ber,
                                   "quelle": f"aus den {len(tab)} 8-Bit-Bildern des Datensatzes berechnet"})
    diag = sorted((modelle / "05_ptq_diagnose").glob("durchlauf_*/vergleich_validierung.csv"))
    pruefe(len(diag) == 1, "PTQ-Diagnose: genau ein abgeschlossener Lauf erwartet")
    d = diag[0].parent
    daten["ptq_diagnose"] = {"vergleich": lies_csv(d / "vergleich_validierung.csv"),
                             "reproduktion": lies_csv(d / "reproduktion_hauptlauf.csv"),
                             "skalen": lies_csv(d / "tensor_skalenvergleich.csv"),
                             "aktivierungen": lies_csv(d / "aktivierungen_cut_minus_round.csv"),
                             "vorhersagen": lies_csv(d / "einzelvorhersagen_validierung.csv",
                                                     ["input_variant", "calibration", "image_id"] + VORHERSAGE_SPALTEN[8:]),
                             "konfig": lies_json(d / "laufkonfiguration.json"), "ordner": d}
    vier_r = tuple(v for v in VARIANTEN)
    daten["mcu"] = {96: _lade_mcu(mcu, "96 × 96", vier_r), 128: _lade_mcu(mcu / "128x128", "128 × 128", vier_r),
                    "dither": _lade_mcu(mcu / "dithering", "Fehlerdiffusion",
                                        tuple(f"{c}{v}" for c in ("4rd", "4cd") for v in ("fp32", "ptq", "qat")))}
    pruefe(len(daten["mcu"][96]["dauertest"]) > 0, "Keine Protokolle des Inferenz-Dauertests gefunden")
    daten["kameratest"] = _lade_kameratest(stabilitaet, konfig)
    pruefe(set(QAT_VARIANTEN) <= set(daten["kameratest"]["laeufe"][konfig["kameratest_lauf"]]),
           "Kamera-Dauertest: die drei QAT-Konfigurationen fehlen im Hauptlauf")
    return daten