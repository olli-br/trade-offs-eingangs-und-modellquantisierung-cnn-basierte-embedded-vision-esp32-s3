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
#   06_Ergebnisse/05_Auswertung/src/k06_ressourcen.py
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
from .basis import EINGANG_CODE, EINGANG_DE, O_WEITERE, VARIANTEN, VIER_BIT, schreibe_csv, zerlege

ORDNER = f"{O_WEITERE}/05_Ressourcen_ESP32S3"
KIB = 1024.0

def _konfig(var):
    e, v = zerlege(var)
    return v, EINGANG_DE[e]

def run(k):
    o = k.ordner(ORDNER)
    m = k.daten["mcu"][96]
    h = m["haupt"].set_index("variant").loc[list(VARIANTEN)].reset_index()
    roh = m["roh"]
    sp = pd.DataFrame({
        "verfahren": [_konfig(v)[0] for v in h.variant], "bildquelle": [_konfig(v)[1] for v in h.variant],
        "modelldatei_bytes": h.model_bytes, "bildquellpuffer_bytes": h.source_buffer_bytes,
        "eingabetensor_bytes": h.input_tensor_bytes, "arena_genutzt_bytes": h.arena_used_bytes,
        "arena_reserviert_bytes": h.arena_reserved_bytes, "heap_spitze_intern_bytes": h.internal_peak_used,
        "heap_spitze_psram_bytes": h.psram_peak_used})
    for c in ("modelldatei", "bildquellpuffer", "arena_genutzt", "arena_reserviert", "heap_spitze_psram", "heap_spitze_intern"):
        sp[f"{c}_kib"] = sp[f"{c}_bytes"] / KIB
    schreibe_csv(sp, o / "speicherbedarf.csv")
    k.reg.add(ORDNER, "speicherbedarf.csv", "Detail",
              "Modelldatei (Flash), Bildquellpuffer, Eingabetensor, von TFLM gemeldete Arena-Nutzung, reservierte Arena "
              f"(knapp bemessen plus {int(k.daten['mcu'][96]['run']['arena_safety_margin_bytes'])} Byte Reserve) sowie "
              "Heap-Spitzen im internen SRAM und im PSRAM")
    lz = []
    for v in VARIANTEN:
        r = roh[v]
        z = {"verfahren": _konfig(v)[0], "bildquelle": _konfig(v)[1], "aufrufe": len(r)}
        for spalte, name in (("input_us", "eingabe"), ("invoke_us", "inferenz"), ("total_us", "gesamt")):
            x = r[spalte].to_numpy(float) / 1000
            z.update({f"{name}_median_ms": np.median(x), f"{name}_p95_ms": np.percentile(x, 95),
                      f"{name}_min_ms": x.min(), f"{name}_max_ms": x.max()})
        z["inferenzen_pro_sekunde"] = 1000 / z["gesamt_median_ms"]
        lz.append(z)
    lz = pd.DataFrame(lz)
    schreibe_csv(lz, o / "laufzeit.csv")
    k.reg.add(ORDNER, "laufzeit.csv", "Detail",
              "Eingabebereitstellung (inkl. Entpacken), reine Inferenz und Gesamtverarbeitungszeit: Median, 95. Perzentil, "
              "Minimum und Maximum über 1200 Aufrufe; Inferenzrate aus dem Median")
    hv = h.set_index("variant")
    ab = []
    for met in ("FP32", "PTQ", "QAT"):
        for ziel, ref in (("4bit_round", "8bit"), ("4bit_cut", "8bit"), ("4bit_cut", "4bit_round")):
            a = hv.loc[EINGANG_CODE[ref] + met.lower()]
            b = hv.loc[EINGANG_CODE[ziel] + met.lower()]
            ab.append({"verfahren": met, "vergleich": f"{EINGANG_DE[ziel]} − {EINGANG_DE[ref]}",
                       "delta_bildquellpuffer_bytes": b.source_buffer_bytes - a.source_buffer_bytes,
                       "delta_eingabetensor_bytes": b.input_tensor_bytes - a.input_tensor_bytes,
                       "delta_arena_bytes": b.arena_used_bytes - a.arena_used_bytes,
                       "delta_modelldatei_bytes": b.model_bytes - a.model_bytes,
                       "delta_heap_spitze_psram_bytes": b.psram_peak_used - a.psram_peak_used,
                       "delta_heap_spitze_psram_prozent": 100 * (b.psram_peak_used / a.psram_peak_used - 1),
                       "delta_eingabe_ms": (b.input_us_median - a.input_us_median) / 1000,
                       "delta_inferenz_ms": (b.invoke_us_median - a.invoke_us_median) / 1000,
                       "delta_gesamt_ms": (b.total_us_median - a.total_us_median) / 1000,
                       "delta_gesamt_prozent": 100 * (b.total_us_median / a.total_us_median - 1)})
    ab = pd.DataFrame(ab)
    schreibe_csv(ab, o / "aenderung_bildquelle.csv")
    k.reg.add(ORDNER, "aenderung_bildquelle.csv", "Detail",
              "Absolute und relative Änderung von Speicher und Zeit durch die 4-Bit-Bildquellen je Verfahren "
              "(4 Bit R und 4 Bit A gegenüber 8 Bit, 4 Bit A gegenüber 4 Bit R)")
    mq = []
    for e, code in EINGANG_CODE.items():
        f = hv.loc[code + "fp32"]
        for met in ("PTQ", "QAT"):
            q = hv.loc[code + met.lower()]
            mq.append({"bildquelle": EINGANG_DE[e], "verfahren": met,
                       "beschleunigung_inferenz_faktor": f.invoke_us_median / q.invoke_us_median,
                       "beschleunigung_gesamt_faktor": f.total_us_median / q.total_us_median,
                       "modelldatei_anteil_prozent": 100 * q.model_bytes / f.model_bytes,
                       "modelldatei_faktor": f.model_bytes / q.model_bytes,
                       "arena_anteil_prozent": 100 * q.arena_used_bytes / f.arena_used_bytes,
                       "arena_faktor": f.arena_used_bytes / q.arena_used_bytes,
                       "heap_spitze_psram_anteil_prozent": 100 * q.psram_peak_used / f.psram_peak_used})
    mq = pd.DataFrame(mq)
    schreibe_csv(mq, o / "aenderung_int8_gegenueber_fp32.csv")
    k.reg.add(ORDNER, "aenderung_int8_gegenueber_fp32.csv", "Detail",
              "Faktoren der Modellquantisierung gegenüber FP32 je Bildquelle (Zeit, Modelldatei, Arena, PSRAM-Spitze)")
    kr = m["kreuz"].set_index("variant")
    bv = []
    for met in ("fp32", "ptq", "qat"):
        z = {"modellartefakt": f"8 Bit · {met.upper()}", "inferenz_8bit_build_ms": hv.loc["8" + met].invoke_us_median / 1000,
             "eingabe_8bit_build_ms": hv.loc["8" + met].input_us_median / 1000}
        for c, n in (("4r", "4bit_r"), ("4c", "4bit_a")):
            z[f"inferenz_gleiches_artefakt_{n}_build_ms"] = kr.loc[f"8{met}_on{c}"].invoke_us_median / 1000
            z[f"eingabe_gleiches_artefakt_{n}_build_ms"] = kr.loc[f"8{met}_on{c}"].input_us_median / 1000
        bv.append(z)
    bv = pd.DataFrame(bv)
    schreibe_csv(bv, o / "inferenzzeit_buildvergleich.csv")
    k.reg.add(ORDNER, "inferenzzeit_buildvergleich.csv", "Detail",
              "Dasselbe 8-Bit-Modellartefakt mit 8-Bit-, 4-Bit-R- und 4-Bit-A-Bildquelle (je eigener Build): "
              "Eingabebereitstellung und Inferenz")
    k.quantisierung_zeit = quantisierung_rechenzeit(k, o)
    pc = pd.DataFrame({"verfahren": [_konfig(v)[0] for v in h.variant], "bildquelle": [_konfig(v)[1] for v in h.variant],
                       "abweichende_entscheidungen": h.pc_mcu_decision_mismatches,
                       "max_abweichung_wahrscheinlichkeit": h.pc_mcu_max_abs_diff})
    schreibe_csv(pc, o / "pc_mcu_abgleich.csv")
    k.reg.add(ORDNER, "pc_mcu_abgleich.csv", "Detail",
              "Übereinstimmung der Ausgaben auf dem ESP32-S3 mit der PC-Referenz (24 Bilder × 50 Runden)")
    zs = modelldatei_zusammensetzung(k.daten["mcu"][96]["assets"] / "models")
    if zs is not None:
        schreibe_csv(zs, o / "modelldatei_zusammensetzung.csv")
        k.reg.add(ORDNER, "modelldatei_zusammensetzung.csv", "Detail",
                  "Zusammensetzung der gemessenen Modelldateien: Tensordaten (Gewichte, Bias), Quantisierungsparameter "
                  "(je Kanal Skalierung float32 und Nullpunkt int64), Tensornamen und übrige Graphbeschreibung")
    k.ressourcen = {"speicher": sp, "laufzeit": lz, "bit": ab, "modell": mq, "build": bv, "datei": zs}

VERFAHREN_Q = {"8bit_direct": ("8 Bit", "direkt"), "round_direct": ("4 Bit R", "direkt"),
               "cut_direct": ("4 Bit A", "direkt"), "round_packed": ("4 Bit R", "mit Packen und Entpacken"),
               "cut_packed": ("4 Bit A", "mit Packen und Entpacken")}

def quantisierung_rechenzeit(k, o):
    """Rechenzeit der Grauwertquantisierung aus den Einzelproben (je Bild Median der Wiederholungen schon gemittelt).

    Je Messung, Auflösung, Zielspeicher und Vorschrift: Median, Minimum und Maximum über die Kamerabilder sowie
    gepaarte Differenzen je Bild (A − R, 4 Bit − 8 Bit)."""
    zeilen, diffs = [], []
    for name, q in k.daten["kameratest"]["quant"].items():
        p = q["proben"]
        aufl = int(p.resolution.iloc[0])
        for (ort, met), t in p.groupby(["location", "method"]):
            x = t.per_operation_us.to_numpy(float)
            zeilen.append({"messung": name, "aufloesung": aufl, "zielspeicher": "SRAM" if ort == "sram" else "PSRAM",
                           "vorschrift": met, "bildquelle": VERFAHREN_Q[met][0], "ausfuehrung": VERFAHREN_Q[met][1],
                           "kamerabilder": t.frame.nunique(), "median_us": float(np.median(x)), "min_us": float(x.min()),
                           "max_us": float(x.max()), "abweichende_pixel": int(t.diff_pixels.sum())})
        piv = p.pivot_table(index=["location", "frame"], columns="method", values="per_operation_us")
        for ort, t in piv.groupby(level=0):
            for a, b in (("cut_direct", "round_direct"), ("round_direct", "8bit_direct"), ("cut_direct", "8bit_direct"),
                         ("cut_packed", "round_packed")):
                d = (t[a] - t[b]).to_numpy(float)
                diffs.append({"messung": name, "aufloesung": aufl, "zielspeicher": "SRAM" if ort == "sram" else "PSRAM",
                              "vergleich": f"{a} − {b}", "median_differenz_us": float(np.median(d)),
                              "min_differenz_us": float(d.min()), "max_differenz_us": float(d.max()),
                              "bilder_mit_gleichem_vorzeichen": int(max((d > 0).sum(), (d < 0).sum())), "bilder": len(d)})
    z, dd = pd.DataFrame(zeilen), pd.DataFrame(diffs)
    schreibe_csv(z, o / "rechenzeit_grauwertquantisierung.csv")
    k.reg.add(ORDNER, "rechenzeit_grauwertquantisierung.csv", "Detail",
              "Rechenzeit der Grauwertquantisierung auf dem ESP32-S3 an Live-Kamerabildern: 8 Bit direkt, 4 Bit R und "
              "4 Bit A direkt in den INT8-Eingabetensor sowie mit Packen und Entpacken; Median, Minimum und Maximum über die "
              "Kamerabilder, je Bild Mittel aus den Wiederholungen; abweichende Pixel gegenüber der Rechenvorschrift")
    schreibe_csv(dd, o / "rechenzeit_grauwertquantisierung_differenzen.csv")
    k.reg.add(ORDNER, "rechenzeit_grauwertquantisierung_differenzen.csv", "Detail",
              "Gepaarte Differenzen der Rechenzeit je Kamerabild (gleiches Bild für alle Vorschriften)")
    return {"zeiten": z, "differenzen": dd}

def modelldatei_zusammensetzung(ordner):
    """Liest die TFLite-Flatbuffer (Paket tflite) und teilt die Dateigröße auf."""
    try:
        import tflite
    except ImportError:
        return None
    zeilen = []
    for v in VARIANTEN:
        p = ordner / f"{v}.tflite"
        if not p.is_file():
            return None
        buf = p.read_bytes()
        mod = tflite.Model.GetRootAsModel(buf, 0)
        daten = quant = namen = 0
        for si in range(mod.SubgraphsLength()):
            g = mod.Subgraphs(si)
            for i in range(g.TensorsLength()):
                t = g.Tensors(i)
                namen += len(t.Name() or b"")
                q = t.Quantization()
                if q is not None:
                    quant += 4 * q.ScaleLength() + 8 * q.ZeroPointLength() + 4 * q.MinLength() + 4 * q.MaxLength()
                b = mod.Buffers(t.Buffer())
                daten += b.DataLength() if b is not None else 0
        zeilen.append({"verfahren": _konfig(v)[0], "bildquelle": _konfig(v)[1], "datei_bytes": len(buf),
                       "tensordaten_bytes": daten, "quantisierungsparameter_bytes": quant, "tensornamen_bytes": namen,
                       "uebrige_struktur_bytes": len(buf) - daten - quant - namen})
    return pd.DataFrame(zeilen)