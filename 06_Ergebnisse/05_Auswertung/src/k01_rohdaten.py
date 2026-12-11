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
#   06_Ergebnisse/05_Auswertung/src/k01_rohdaten.py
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
import numpy as np
import pandas as pd
from .basis import KLASSEN, O_ROH, schreibe_csv

ORDNER = O_ROH

BEZEICHNUNG = {
    "8bit": ("8 Bit", "regulär"), "4bit_round": ("4 Bit R", "regulär"), "4bit_cut": ("4 Bit A", "regulär"),
    "4bit_dithered": ("4 Bit R mit FS", "regulär"), "4bit_cut_dithered": ("4 Bit A mit FS", "regulär"),
    "8bit_model_on_4bit_round": ("4 Bit R", "Kreuzbetrieb: 8-Bit-Modell"),
    "8bit_model_on_4bit_cut": ("4 Bit A", "Kreuzbetrieb: 8-Bit-Modell"),
    "4bit_round_model_on_8bit": ("8 Bit", "Kreuzbetrieb: 4-Bit-R-Modell"),
    "4bit_cut_model_on_8bit": ("8 Bit", "Kreuzbetrieb: 4-Bit-A-Modell"),
}

def _metriken(g):
    out = {}
    f1 = []
    for c in KLASSEN:
        y, p = g[f"true_{c}"].to_numpy(), g[f"pred_{c}"].to_numpy()
        tp = int(((y == 1) & (p == 1)).sum())
        fp = int(((y == 0) & (p == 1)).sum())
        fn = int(((y == 1) & (p == 0)).sum())
        f = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        out[f"f1_{c}_prozent"] = 100 * f
        out[f"praezision_{c}_prozent"] = 100 * tp / (tp + fp) if (tp + fp) else np.nan
        out[f"recall_{c}_prozent"] = 100 * tp / (tp + fn) if (tp + fn) else np.nan
        f1.append(f)
    out["makro_f1_prozent"] = 100 * float(np.mean(f1))
    out["exact_match_prozent"] = 100 * float(g.exact_match.mean())
    return out

CODE_QUELLE = {"8": "8 Bit", "4r": "4 Bit R", "4c": "4 Bit A", "4rd": "4 Bit R mit FS", "4cd": "4 Bit A mit FS"}

def _quelle(variante: str) -> str:
    """Bildquelle einer Messung: '8qat_on4c' -> '4 Bit A', '4rdptq' -> '4 Bit R mit FS', '4cqat_sram' -> '4 Bit A'."""
    if "_on" in variante:
        return CODE_QUELLE[variante.split("_on")[1]]
    kern = variante.split("_")[0]
    for code in ("4rd", "4cd", "4r", "4c", "8"):
        if kern.startswith(code):
            return CODE_QUELLE[code]
    return ""

DATEI_BILDER = "01_Bildliste_und_Aufteilung.csv"
DATEI_VORHERSAGEN = "02_Vorhersagen_Testdaten_je_Bild_und_Seed.csv"
DATEI_GUETE = "03_Guete_je_Seed.csv"
DATEI_AUFRUFE = "04_ESP32S3_Einzelaufrufe.csv"
DATEI_MCU = "05_ESP32S3_Messungen_je_Konfiguration.csv"
DATEI_VALIDIERUNG = "07_Vorhersagen_Validierung_je_Bild_und_Seed.csv"
DATEI_PTQ = "08_PTQ_Diagnose_Vorhersagen_Validierung.csv"
DATEI_BILDSTATISTIK = "09_Bildstatistik_Kennlinien_und_Wertebereich.csv"
DATEI_QUANT = "10_ESP32S3_Rechenzeit_Grauwertquantisierung_je_Kamerabild.csv"
DATEI_DAUERTEST = "11_ESP32S3_Inferenz_Dauertests.csv"
TEILMENGE_DE = {"training": "Training", "validation": "Validierung", "test": "Test"}

def _bildliste(k):
    s = k.daten["split"].copy()
    b = pd.DataFrame({
        "bild_id": s.image_id,
        "teilmenge": s.split.map(lambda x: TEILMENGE_DE.get(str(x), str(x))),
        "belegungszustand": s.state,
        "schraube": s.state.str[1].astype(int), "mutter": s.state.str[2].astype(int),
        "unterlegscheibe": s.state.str[3].astype(int),
        "nenngroesse": s["size"].fillna("–"),
        "bauteilset": s.part_id, "platzierung": s.placement_id,
        "szene": s.scene_id, "aufnahmegruppe": s.group_id,
        "kamerawinkel_grad": s.camera_angle, "lichtprofil": s.light_id,
        "verifikationsbild": s.verification.astype(str).str.lower().eq("true"),
    }).sort_values("bild_id")
    schreibe_csv(b, k.ordner(ORDNER) / DATEI_BILDER)
    k.reg.add(ORDNER, DATEI_BILDER, "Rohdaten",
              "Z1: alle 2400 Bilder mit Belegungszustand, Nenngröße, Bauteilset, Platzierung, Szene, Aufnahmegruppe, "
              "Kamerawinkel, Lichtprofil, endgültiger szenengetrennter Teilmenge und Kennzeichnung der 24 Verifikationsbilder")
    k.bildliste = b

def _vorhersagen(k):
    teile = []
    for groesse, lauf in list(k.daten["lauf"].items()) + [(96, k.daten["dither_lauf"])]:
        v = lauf.vorhersagen
        bild = v.input_variant.map(lambda x: BEZEICHNUNG[x][0])
        betrieb = v.input_variant.map(lambda x: BEZEICHNUNG[x][1])
        teil = pd.DataFrame({
            "aufloesung": groesse, "seed": v.seed.astype(int), "eingabe_schluessel": v.input_variant,
            "bildquelle": bild, "betrieb": betrieb, "verfahren": v.method, "bild_id": v.image_id,
            "belegungszustand": v.state, "aufnahmegruppe": v.group_id,
        })
        for c in KLASSEN:
            teil[f"wahr_{c}"] = v[f"true_{c}"].astype(int)
            teil[f"entscheidung_{c}"] = v[f"pred_{c}"].astype(int)
            teil[f"wahrscheinlichkeit_{c}"] = v[f"p_{c}"].astype(float)
        teil["exact_match"] = v.exact_match.astype(int)
        teile.append(teil)
    vh = pd.concat(teile, ignore_index=True).sort_values(
        ["aufloesung", "eingabe_schluessel", "verfahren", "seed", "bild_id"])
    schreibe_csv(vh, k.ordner(ORDNER) / DATEI_VORHERSAGEN)
    k.vorhersagen = vh
    k.reg.add(ORDNER, DATEI_VORHERSAGEN, "Rohdaten",
              "Z2 bis Z5: Entscheidung und Sigmoid-Ausgang je Objektart für jedes Testbild, jeden der fünf Seeds, jede "
              "Bildquelle (8 Bit, 4 Bit R, 4 Bit A, Fehlerdiffusion, Kreuzbetrieb) und jedes Verfahren bei 96 × 96 und 128 × 128 Pixeln")

def _einzelaufrufe(k):
    teile = []
    for schl in (96, 128, "dither"):
        groesse = 128 if schl == 128 else 96
        ref_alle = k.daten["mcu"][schl]["referenz"]
        for name, roh in k.daten["mcu"][schl]["roh"].items():
            t = pd.DataFrame({
                "aufloesung": groesse, "messung": name, "runde": roh["round"].astype(int),
                "bild_index": roh.image_index.astype(int), "bild_id": roh.image_id,
                "eingabe_ms": roh.input_us.astype(float) / 1000.0, "inferenz_ms": roh.invoke_us.astype(float) / 1000.0,
                "gesamt_ms": roh.total_us.astype(float) / 1000.0})
            ref = ref_alle[name.replace("_sram", "")].set_index("image_id")
            for c, de in zip(KLASSEN, ("schraube", "mutter", "unterlegscheibe")):
                t[f"ausgabe_{de}"] = roh[f"p_{c}"].astype(float).to_numpy()
                t[f"entscheidung_{de}"] = roh[f"d_{c}"].astype(int).to_numpy()
                t[f"pc_ausgabe_{de}"] = ref.loc[roh.image_id, f"p_{c}"].astype(float).to_numpy()
                t[f"pc_entscheidung_{de}"] = ref.loc[roh.image_id, f"d_{c}"].astype(int).to_numpy()
            teile.append(t)
    a = pd.concat(teile, ignore_index=True)
    schreibe_csv(a, k.ordner(ORDNER) / DATEI_AUFRUFE)
    k.reg.add(ORDNER, DATEI_AUFRUFE, "Rohdaten",
              "Z6: jeder einzelne Aufruf auf dem ESP32-S3 (je Messung 50 Runden über die 24 Verifikationsbilder) mit "
              "Eingabebereitstellung, Inferenz und Gesamtzeit in Millisekunden sowie Sigmoid-Ausgang und Entscheidung je Objektart "
              "auf dem ESP32-S3 und in der PC-Referenz")

def run(k):
    d = k.daten
    _bildliste(k)
    _vorhersagen(k)
    zeilen = []
    for groesse, lauf in list(d["lauf"].items()) + [(96, d["dither_lauf"])]:
        for split, vorh in (("test", lauf.vorhersagen), ("validierung", lauf.validierung)):
            for (seed, var, met), g in vorh.groupby(["seed", "input_variant", "method"], sort=True):
                bild, betrieb = BEZEICHNUNG[var]
                zeilen.append({"aufloesung": groesse, "split": split, "seed": int(seed),
                               "eingabe_schluessel": var, "bildquelle": bild, "betrieb": betrieb,
                               "verfahren": met, "n_bilder": len(g), **_metriken(g)})
    guete = pd.DataFrame(zeilen)
    schreibe_csv(guete, k.ordner(ORDNER) / DATEI_GUETE)
    k.reg.add(ORDNER, DATEI_GUETE, "Rohdaten",
              "Z2 bis Z5: Makro-F1, Exact Match sowie F1, Präzision und Recall je Klasse für jeden Seed, jede Auflösung, "
              "Validierung und Test, alle Eingangsvarianten einschließlich Fehlerdiffusion und Kreuzbetrieb "
              "(aus den Einzelvorhersagen berechnet)")
    k.guete_je_seed = guete
    _einzelaufrufe(k)
    mcu = []
    for schl in (96, 128, "dither"):
        groesse = 128 if schl == 128 else 96
        m = d["mcu"][schl]
        alle = pd.concat([x for x in (m["haupt"], m["kreuz"], m["sram"]) if x is not None], ignore_index=True)
        for row in alle.itertuples(index=False):
            roh = m["roh"][row.variant]
            meta = m["meta"][row.variant]
            eintrag = {"aufloesung": groesse, "messung": row.variant,
                       "modell": row.variant.split("_")[0],
                       "bildquelle_bit": int(meta.get("source_bit_depth", row.variant[0])),
                       "bildquelle": _quelle(row.variant),
                       "arena_ort": "SRAM" if str(row.arena_location).lower().startswith("int") else "PSRAM",
                       "rolle": ("Fehlerdiffusion" if schl == "dither" else "Kreuzbetrieb" if "_on" in row.variant
                                 else "SRAM-Zusatz" if "_sram" in row.variant else "Hauptmessung"),
                       "n_aufrufe": len(roh), "seed": int(row.seed)}
            for spalte, name in (("input_us", "eingabe"), ("invoke_us", "inferenz"), ("total_us", "gesamt")):
                x = roh[spalte].to_numpy(dtype=float) / 1000.0
                eintrag.update({f"{name}_median_ms": float(np.median(x)), f"{name}_p05_ms": float(np.percentile(x, 5)),
                                f"{name}_p95_ms": float(np.percentile(x, 95)), f"{name}_min_ms": float(x.min()),
                                f"{name}_max_ms": float(x.max())})
            for spalte in ("model_bytes", "source_buffer_bytes", "input_tensor_bytes", "arena_used_bytes",
                           "arena_reserved_bytes", "internal_peak_used", "psram_peak_used",
                           "internal_free_after_buffers", "pc_mcu_decision_mismatches", "pc_mcu_max_abs_diff"):
                eintrag[spalte] = getattr(row, spalte)
            mcu.append(eintrag)
    mcu = pd.DataFrame(mcu)
    schreibe_csv(mcu, k.ordner(ORDNER) / DATEI_MCU)
    k.reg.add(ORDNER, DATEI_MCU, "Rohdaten",
              "Z5 bis Z7: alle Messungen auf dem ESP32-S3 (96 × 96 und 128 × 128, Haupt-, Kreuz-, SRAM- und Fehlerdiffusionsmessungen): "
              "Zeiten als Median, 5./95. Perzentil, Minimum und Maximum aus je 1200 Aufrufen; Speicherwerte in Byte")
    k.mcu_messungen = mcu
    zusatzrohdaten(k)

def zusatzrohdaten(k):
    """Weitere Rohdaten, aus denen die Auswertung Kennzahlen berechnet, im Langformat."""
    d, o = k.daten, k.ordner(ORDNER)
    teile = []
    for groesse, lauf in d["lauf"].items():
        v = lauf.validierung.copy()
        v.insert(0, "aufloesung", groesse)
        teile.append(v)
    val = pd.concat(teile, ignore_index=True)
    spalten = ["aufloesung", "seed", "input_variant", "method", "image_id", "state"] + \
              [f"{a}_{c}" for c in KLASSEN for a in ("true", "p", "pred")] + ["exact_match"]
    schreibe_csv(val[spalten].sort_values(spalten[:5]), o / DATEI_VALIDIERUNG)
    k.reg.add(ORDNER, DATEI_VALIDIERUNG, "Rohdaten",
              "Methodik: Sigmoid-Ausgang und Entscheidung je Objektart für jedes Validierungsbild, jeden Seed, jede Bildquelle "
              "und jedes Verfahren (96 × 96 und 128 × 128); Grundlage der INT8-Präferenz und des Mess-Seeds")
    pd_ = d["ptq_diagnose"]["vorhersagen"]
    schreibe_csv(pd_.sort_values(["input_variant", "calibration", "image_id"]), o / DATEI_PTQ)
    k.reg.add(ORDNER, DATEI_PTQ, "Rohdaten",
              f"PTQ-Diagnose: Einzelvorhersagen der neu erzeugten PTQ-Exporte (Seed {d['ptq_diagnose']['konfig']['seed']}, "
              "480 Validierungsbilder, drei Kalibrierbedingungen, 4 Bit R und 4 Bit A)")
    bs = d["perzentil"]["bilder"]
    schreibe_csv(bs, o / DATEI_BILDSTATISTIK)
    k.reg.add(ORDNER, DATEI_BILDSTATISTIK, "Rohdaten",
              "Vorversuch: je 8-Bit-Bild Perzentile, genutzte Stufen, RMSE und begrenzte Pixel für R, A und die "
              f"Perzentilbereiche ({d['perzentil']['quelle']})")
    q = []
    for name, x in d["kameratest"]["quant"].items():
        t = x["proben"].copy()
        t.insert(0, "messung", name)
        q.append(t)
    schreibe_csv(pd.concat(q, ignore_index=True), o / DATEI_QUANT)
    k.reg.add(ORDNER, DATEI_QUANT, "Rohdaten",
              "Rechenzeit der Grauwertquantisierung je Kamerabild, Zielspeicher und Vorschrift (je Bild Mittel aus den "
              "Wiederholungen der Firmware) und abweichende Pixel gegenüber der Rechenvorschrift")
    dt = []
    for schl in (96, 128):
        for j in d["mcu"][schl]["dauertest"]:
            dt.append({"aufloesung": 128 if schl == 128 else 96, "variante": j["variant"], "seed": j["seed"],
                       "dauer_s": j["duration_s"], "bildquelle_eingabe": j["input_source"], "bestanden": j["passed"],
                       "zyklen": j["cycles"], "gemessene_dauer_us": j["actual_elapsed_us"], "startvorgaenge": j["boot_events"],
                       "fehlerereignisse": len(j["error_events"]), "statuszeilen": j["heartbeat_count"]})
    schreibe_csv(pd.DataFrame(dt), o / DATEI_DAUERTEST)
    k.reg.add(ORDNER, DATEI_DAUERTEST, "Rohdaten",
              "Inferenz-Dauertests mit gespeicherten Verifikationsbildern: Zyklen, gemessene Dauer, Startvorgänge, "
              "Fehlerereignisse und Statuszeilen je Lauf (die Firmware prüft nur, ob jede Ausgabe endlich ist)")