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
#   06_Ergebnisse/05_Auswertung/src/k11_kameratest.py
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
import shutil
import numpy as np
import pandas as pd
from .basis import O_PRUEF, O_ROH, O_WEITERE, anzeige, fail, schreibe_csv

ORDNER = f"{O_WEITERE}/07_Zusatzversuche/07_Kamera_Dauertest"
ROH_DATEI = "06_Kamera_Dauertest_Zyklen.csv"
KLASSEN = ("screw", "nut", "washer")

SCHRITTE = [
    ("capture_us", "Warten auf das Kamerabild"),
    ("preprocess_us", "Zuschnitt und Lanczos-Verkleinerung"),
    ("fb_return_us", "Rückgabe des Kamerapuffers"),
    ("input_us", "Befüllen des Eingabetensors einschließlich Grauwertquantisierung"),
    ("invoke_us", "Inferenz (Invoke)"),
    ("total_us", "Eingabe, Inferenz und Entscheidung"),
    ("verarbeitung_us", "Verarbeitung eines Bildes"),
    ("cycle_us", "Zyklus vom Bildabruf bis zur Entscheidung"),
    ("periode_us", "Abstand zweier Zyklen"),
]

def teil(v: str):
    """'128_4cqat' -> (128, 'PSRAM', '4cqat'); '8qat_sram' -> (96, 'SRAM', '8qat')."""
    aufl = 128 if v.startswith("128_") else 96
    kern = v.replace("128_", "")
    ort = "SRAM" if kern.endswith("_sram") else "PSRAM"
    return aufl, ort, kern.replace("_sram", "")

def kamera_anzeige(v: str) -> str:
    aufl, ort, kern = teil(v)
    zusatz = "128 × 128" if aufl == 128 else ("Arena im SRAM" if ort == "SRAM" else "Arena im PSRAM")
    return f"{anzeige(kern)} ({zusatz})"

def _sha256(pfad):
    return hashlib.sha256(pfad.read_bytes()).hexdigest()

def _zyklen(roh: pd.DataFrame, aufl: int) -> pd.DataFrame:
    z = roh.copy()
    z["verarbeitung_us"] = z.cycle_us - z.capture_us
    z["periode_us"] = z.uptime_us.diff()
    z["mittlerer_grauwert"] = z.sum96 / float(aufl * aufl)
    z["zeit_s"] = (z.uptime_us - z.uptime_us.iloc[0]) / 1e6
    return z

def _statistik(werte: pd.Series) -> dict | None:
    w = werte.dropna().to_numpy(dtype=float)
    if len(w) == 0:
        return None
    return {"n": len(w), "median": float(np.median(w)), "p95": float(np.percentile(w, 95)),
            "minimum": float(w.min()), "maximum": float(w.max())}

def _momentaufnahmen(v, lauf):
    """Mittlerer Grauwert der alle 5 Minuten gespeicherten Bilder und lineare Anpassung des hellsten an das dunkelste."""
    from PIL import Image
    ordner = lauf["bilder"] / "snapshots"
    dateien = sorted(ordner.glob(f"{v}_snapimg_c*.png"), key=lambda p: int(p.stem.rsplit("_c", 1)[1]))
    if len(dateien) < 2:
        fail(f"Kamera-Dauertest {v}: weniger als zwei Momentaufnahmen in {ordner}")
    bilder = {int(p.stem.rsplit("_c", 1)[1]): np.asarray(Image.open(p), dtype=float) for p in dateien}
    tab = pd.DataFrame({"variante": v, "zyklus": list(bilder), "mittlerer_grauwert": [float(b.mean()) for b in bilder.values()]})
    dunkel = int(tab.loc[tab.mittlerer_grauwert.idxmin(), "zyklus"])
    hell = int(tab.loc[tab.mittlerer_grauwert.idxmax(), "zyklus"])
    steigung, versatz = np.polyfit(bilder[dunkel].ravel(), bilder[hell].ravel(), 1)
    return tab, {"momentaufnahmen": len(tab), "moment_differenz": float(tab.mittlerer_grauwert.max() - tab.mittlerer_grauwert.min()),
                 "moment_steigung": float(steigung), "moment_versatz": float(versatz)}

def _benchmark(k, v):
    """Messung mit gespeicherten Bildern zum selben Modell und Speicherort (für den Zeitvergleich)."""
    aufl, ort, kern = teil(v)
    m = k.daten["mcu"][aufl]
    tab = m["sram"] if ort == "SRAM" else m["haupt"]
    name = f"{kern}_sram" if ort == "SRAM" else kern
    return tab.set_index("variant").loc[name]

def _zusammenfassung(k, lauf_id, rolle, v, lauf, erwartet) -> dict:
    j = lauf["json"]
    aufl, ort, kern = teil(v)
    z = lauf["zyklen_aufbereitet"]
    done = j.get("done") or {}
    c = j.get("counts") or {}
    mem = j.get("memory_init") or {}
    reg = lauf["register"]
    per = z.periode_us.dropna()
    per_median = float(per.median())
    lange = int((per > 1.5 * per_median).sum())
    ev = lauf["ereignisse"]
    diag = ev[ev["type"] == "DIAGNOSTIC"]
    entscheid = z[[f"d_{c_}" for c_ in KLASSEN]].to_numpy()
    alle_richtig = int((entscheid == np.array(erwartet)).all(axis=1).sum())
    b = _benchmark(k, v)
    int_total = int(done.get("internal_total", mem.get("internal_total", 0)))
    ps_total = int(done.get("psram_total", mem.get("psram_total", 0)))
    int_min, ps_min = int(z.internal_min_free.min()), int(z.psram_min_free.min())
    dc = j["check"]["dataset_comparison"]
    zeile = {
        "lauf": lauf_id, "rolle": rolle, "variante": v, "modell": kern, "aufloesung": aufl, "arena_ort": ort,
        "konfiguration": kamera_anzeige(v), "beginn_utc": j["host"]["stability_started_utc"],
        "bestanden": bool(j.get("passed")), "probelauf": bool(j.get("trial_run")),
        "dauer_s": int(done.get("elapsed_us", 0)) / 1e6, "zyklen": len(z),
        "kamerafehler": int(c.get("camera_errors", -1)), "crc_fehler": int(c.get("crc_errors", -1)),
        "zyklusluecken": int(c.get("cycle_index_gaps", -1)), "neustart_oder_panic": int(c.get("reboot_or_panic_lines", -1)),
        "registerpruefungen": len(reg), "registerabweichungen": int((reg.locked_ok != 1).sum()),
        "heap_integritaet_fehler": int((reg.heap_integrity != 1).sum()) + int(done.get("heap_integrity_end", "1") != "1"),
        "treibermeldungen": len(diag),
        "pruefbild_start_bitgleich": bool(j["check"]["mcu_equals_pillow"]),
        "pruefbild_ende_bitgleich": bool((j.get("check_end") or {}).get("mcu_equals_pillow", False)),
        "kamerastatus_wie_datensatz": bool(j["camera"]["status_matches_dataset_config"]),
        "entscheidungen_wie_erwartet": alle_richtig, "anteil_wie_erwartet_prozent": 100.0 * alle_richtig / len(z),
        "periode_median_ms": per_median / 1000, "zyklen_mit_langem_abstand": lange,
        "grauwert_mittel": float(z.mittlerer_grauwert.mean()), "grauwert_sd": float(z.mittlerer_grauwert.std(ddof=1)),
        "grauwert_min": float(z.mittlerer_grauwert.min()), "grauwert_max": float(z.mittlerer_grauwert.max()),
        "grauwert_datensatzbild": float(dc.get("mean_gray_dataset", np.nan)),
        "abweichung_datensatzbild_mae_start": float(dc.get("mean_abs_difference", np.nan)),
        "intern_frei_min_bytes": int_min, "psram_frei_min_bytes": ps_min,
        "intern_spitze_bytes": int_total - int_min, "psram_spitze_bytes": ps_total - ps_min,
        "intern_frei_start_bytes": int(z.internal_free.iloc[0]), "intern_frei_ende_bytes": int(z.internal_free.iloc[-1]),
        "psram_frei_start_bytes": int(z.psram_free.iloc[0]), "psram_frei_ende_bytes": int(z.psram_free.iloc[-1]),
        "kamerapuffer_bytes": int(mem.get("camera_frame_bytes", 0)),
        "arena_reserviert_bytes": int((j.get("arena") or {}).get("reserved_bytes", 0)),
        "eingabe_kamera_median_ms": float(z.input_us.median()) / 1000,
        "invoke_kamera_median_ms": float(z.invoke_us.median()) / 1000,
        "invoke_benchmark_median_ms": float(b.invoke_us_median) / 1000,
        "total_kamera_median_ms": float(z.total_us.median()) / 1000,
        "total_benchmark_median_ms": float(b.total_us_median) / 1000,
    }
    for c_, de in zip(KLASSEN, ("schraube", "mutter", "scheibe")):
        zeile[f"fehlentscheidungen_{de}"] = int((z[f"d_{c_}"] != erwartet[KLASSEN.index(c_)]).sum())
        zeile[f"min_p_{de}"] = float(z[f"p_{c_}"].min())
        zeile[f"median_p_{de}"] = float(z[f"p_{c_}"].median())
        zeile[f"p05_p_{de}"] = float(np.percentile(z[f"p_{c_}"], 5))
    return zeile

def _hauptperiode(t, y) -> float:
    """Periode der stärksten Schwingung des mittleren Grauwerts (Maximum des Amplitudenspektrums ohne Gleichanteil)."""
    y = np.asarray(y, dtype=float) - float(np.mean(y))
    dt = float(np.median(np.diff(np.asarray(t, dtype=float))))
    if len(y) < 16 or dt <= 0:
        return float("nan")
    f = np.fft.rfftfreq(len(y), d=dt)
    a = np.abs(np.fft.rfft(y))
    i = int(np.argmax(a[1:])) + 1
    return float(1.0 / f[i])

def _bildausfaelle(lauf_id, v, roh) -> dict:
    """Ausgefallene Kamerabilder aus den Bildzeitstempeln: Bildraster, Lage der Ausfälle seit dem Einschalten, Abstände."""
    r = roh.sort_values("cycle")
    ft = r.frame_ts_us.to_numpy(dtype=np.int64)
    dt = np.diff(ft)
    grund = float(np.median(dt))
    schritte = np.rint(dt / grund).astype(int)
    raster = float((ft[-1] - ft[0]) / schritte.sum())
    aus_alle = np.where(schritte > 1)[0]
    aus = aus_alle[aus_alle > 0]              
    lage = ft[aus] / 1e6                      
    pos = np.cumsum(schritte)[aus]
    abst = np.diff(pos)
    werte, anz = np.unique(abst, return_counts=True)
    m = len(werte)
    periode = float(np.median(pos[m:] - pos[:-m])) if len(pos) > m else float("nan")
    return {"lauf": lauf_id, "variante": v, "zyklen": len(r), "bildraster_us": raster,
            "luecke_nach_erstem_zyklus": bool(len(aus_alle) and aus_alle[0] == 0),
            "ausgefallene_rasterplaetze": int((schritte[aus] - 1).sum()), "luecken": len(aus),
            # Lücke nach dem ersten Zyklus weder im Zähler noch im Nenner
            "anteil_ausgefallen_prozent": 100 * float((schritte[aus] - 1).sum())
            / float(schritte.sum() - (schritte[0] if len(aus_alle) and aus_alle[0] == 0 else 0)),
            "folgen": m, "erste_luecken_betriebszeit_s": ", ".join(f"{x:.2f}" for x in lage[:4]),
            "abstaende_rasterplaetze": ", ".join(f"{int(w)}×{int(a)}" for w, a in zip(werte, anz)),
            "periode_rasterplaetze": periode, "periode_s": periode * raster / 1e6}

def run(k):
    kt = k.daten["kameratest"]
    o = k.ordner(ORDNER)
    szene = kt["manifest"]["scene"]
    erwartet = [int(x) for x in szene["expected_decisions"]]
    zeilen, schritte, verlauf, roh_alle, momente, verteilung, ausfaelle = [], [], [], [], [], [], []
    for lauf_id, laeufe in kt["laeufe"].items():
        rolle = "Hauptlauf" if lauf_id == kt["haupt_id"] else "Wiederholung"
        for v in sorted(laeufe, key=lambda x: (teil(x)[0], teil(x)[1] == "PSRAM", ["8qat", "4rqat", "4cqat"].index(teil(x)[2]))):
            lauf = laeufe[v]
            z = _zyklen(lauf["zyklen"], teil(v)[0])
            lauf["zyklen_aufbereitet"] = z
            zeile = _zusammenfassung(k, lauf_id, rolle, v, lauf, erwartet)
            tab, moment = _momentaufnahmen(v, lauf)
            zeile.update(moment)
            zeilen.append(zeile)
            momente.append(tab.assign(lauf=lauf_id))
            verteilung.append({
                "lauf": lauf_id, "variante": v,
                "anteil_p_scheibe_unter_0_5": float((z.p_washer < 0.5).mean()),
                "anteil_p_scheibe_unter_0_9": float((z.p_washer < 0.9).mean()),
                "anteil_p_scheibe_unter_0_99": float((z.p_washer < 0.99).mean()),
                "korrelation_grauwert_p_scheibe": float(np.corrcoef(z.mittlerer_grauwert, z.p_washer)[0, 1])
                if z.p_washer.std() > 0 else float("nan"),
                "grauwert_periode_s": _hauptperiode(z.zeit_s, z.mittlerer_grauwert),
                "grauwert_spannweite": float(np.ptp(z.mittlerer_grauwert))})
            ausfaelle.append(_bildausfaelle(lauf_id, v, lauf["zyklen"]))
            r = lauf["zyklen"].copy()
            r.insert(0, "variante", v)
            r.insert(0, "lauf", lauf_id)
            roh_alle.append(r)
            if rolle != "Hauptlauf":
                continue
            for spalte, text in SCHRITTE:
                st = _statistik(z[spalte])
                if st is None:
                    continue
                schritte.append({"variante": v, "konfiguration": kamera_anzeige(v), "messgroesse": spalte, "bezeichnung": text,
                                 **{(f"{key}_ms" if key != "n" else key): (val / 1000 if key != "n" else val)
                                    for key, val in st.items()}})
            verlauf.append(pd.DataFrame({"variante": v, "zyklus": z.cycle, "zeit_s": z.zeit_s, "periode_ms": z.periode_us / 1000,
                                         "zyklus_ms": z.cycle_us / 1000, "mittlerer_grauwert": z.mittlerer_grauwert,
                                         "p_scheibe": z.p_washer, "entscheidung_scheibe": z.d_washer,
                                         "intern_frei_bytes": z.internal_free, "psram_frei_bytes": z.psram_free}))
    zus, sch = pd.DataFrame(zeilen), pd.DataFrame(schritte)
    ver = pd.concat(verlauf, ignore_index=True)
    vt = pd.DataFrame(verteilung)
    schreibe_csv(zus, o / "kameratest_zusammenfassung.csv")
    k.reg.add(ORDNER, "kameratest_zusammenfassung.csv", "Detail",
              "Kamera-Dauertest je Lauf und Konfiguration (Hauptlauf und Wiederholungen): Bestehen laut Testprotokoll, Zyklen, "
              "Fehlerzähler, Registerprüfungen, Prüfbilder, Entscheidungen und Ausgaben je Objektart gegenüber dem Zustand der "
              "Szene, mittlerer Grauwert, Heap (Minimum ab Start des Dauerbetriebs) und Zeiten gegenüber der Messung mit "
              "gespeicherten Bildern")
    schreibe_csv(sch, o / "kameratest_zeiten.csv")
    k.reg.add(ORDNER, "kameratest_zeiten.csv", "Detail",
              "Hauptlauf: Median, P95, Minimum und Maximum jedes Teilschritts über alle Zyklen (ms). Verarbeitung eines Bildes = "
              "Zyklus minus Warten auf das Kamerabild. Abstand zweier Zyklen enthält die serielle Ausgabe.")
    schreibe_csv(ver, o / "kameratest_zeitverlauf.csv")
    k.reg.add(ORDNER, "kameratest_zeitverlauf.csv", "Grafikdaten",
              "Hauptlauf je Zyklus: Zeit ab Start, Zyklusabstand, Zyklusdauer, mittlerer Grauwert, Ausgabe und Entscheidung "
              "für die Unterlegscheibe, freier Heap")
    schreibe_csv(vt, o / "kameratest_ausgabe_unterlegscheibe.csv")
    k.reg.add(ORDNER, "kameratest_ausgabe_unterlegscheibe.csv", "Detail",
              "Anteil der Zyklen mit Ausgabe für die Unterlegscheibe unter 0,5, 0,9 und 0,99 sowie Korrelation mit dem "
              "mittleren Grauwert je Lauf")
    af = pd.DataFrame(ausfaelle)
    schreibe_csv(af, o / "kameratest_bildausfaelle.csv")
    k.reg.add(ORDNER, "kameratest_bildausfaelle.csv", "Detail",
              "Ausgefallene Kamerabilder je Lauf und Konfiguration aus den Bildzeitstempeln: mittleres Bildraster der Kette, "
              "Zahl der übersprungenen Rasterplätze, Lage der ersten Lücken in Sekunden Betriebszeit seit dem Einschalten und "
              "Abstände zwischen den Lücken in Rasterplätzen (Wert × Häufigkeit)")
    k.kameratest_ausfaelle = af
    schreibe_csv(pd.concat(momente, ignore_index=True), o / "kameratest_momentaufnahmen.csv")
    k.reg.add(ORDNER, "kameratest_momentaufnahmen.csv", "Detail",
              "Mittlerer Grauwert der alle 5 Minuten gespeicherten Bilder je Lauf; in der Zusammenfassung zusätzlich Steigung "
              "und Versatz der Pixel des hellsten gegenüber dem dunkelsten Bild")
    reg = pd.concat([l_["register"].assign(lauf=lid, variante=v) for lid, ls in kt["laeufe"].items() for v, l_ in ls.items()],
                    ignore_index=True)
    schreibe_csv(reg, o / "kameratest_registerpruefungen.csv")
    k.reg.add(ORDNER, "kameratest_registerpruefungen.csv", "Detail",
              "Kameraregister und Heap-Integrität bei jeder Prüfung (alle 60 s), alle Läufe")
    szene_df = pd.DataFrame([{k_: (", ".join(map(str, w)) if isinstance(w, list) else w) for k_, w in szene.items()
                              if k_ != "pc_reference"}])
    schreibe_csv(szene_df, o / "kameratest_szene.csv")
    k.reg.add(ORDNER, "kameratest_szene.csv", "Detail",
              "Verwendete Szene (Verifikationsbild, Teile, Platzierung, Drehteller, Licht) aus dem Testmanifest")
    roh = pd.concat(roh_alle, ignore_index=True)
    schreibe_csv(roh, k.ordner(O_ROH) / ROH_DATEI)
    k.reg.add(O_ROH, ROH_DATEI, "Rohdaten",
              "Kamera-Dauertest: alle Zyklen aller Läufe unverändert aus dem Testprotokoll (Zeiten in µs, Ausgaben, "
              "Entscheidungen, Summe der Grauwerte, freier Heap)")
    bild_o = k.ordner(f"{ORDNER}/bilder_hauptlauf")
    for v, lauf in kt["laeufe"][kt["haupt_id"]].items():
        for p in sorted(lauf["bilder"].glob(f"{v}_*.png")):
            shutil.copy2(p, bild_o / p.name)
    k.reg.add(f"{ORDNER}/bilder_hauptlauf", "*.png", "Bild",
              "Prüfbilder des Hauptlaufs vor und nach dem Dauerbetrieb (Rohbild 1600 × 1200, Bild vom Board und mit Pillow, "
              "Modelleingabe, 4-Bit-Stufen) und Vergleich mit dem Datensatzbild")
    k.kameratest = zus
    k.kameratest_zeiten = sch
    k.kameratest_verlauf = ver
    k.kameratest_scheibe = vt
    k.kameratest_szene = szene
    _pruefungen(k, kt, zus)

def _pruefungen(k, kt, zus):
    neu = []

    def protokoll(pruefung, ok, detail, hinweis=False):
        neu.append({"bereich": "Kamera-Dauertest", "pruefung": pruefung,
                    "ergebnis": "bestanden" if ok else ("Hinweis" if hinweis else "FEHLER"), "detail": detail})

    mcu_seed = int(k.daten["mcu"][96]["manifest"]["seed"])
    protokoll("Seed des Kamera-Dauertests = Messseed der MCU-Messungen", int(kt["manifest"]["seed"]) == mcu_seed,
              f"{kt['manifest']['seed']} / {mcu_seed}")
    stab_modelle = k.daten["kameratest"]["manifest_ordner"] / "models"
    for v in sorted({v for ls in kt["laeufe"].values() for v in ls}):
        aufl, _, kern = teil(v)
        mcu_modell = k.daten["mcu"][aufl]["assets"] / "models" / f"{kern}.tflite"
        name = v.replace("_sram", "")
        stab = stab_modelle / f"{name}.tflite"
        protokoll(f"{v}: Modelldatei identisch mit der Datei der MCU-Messungen (SHA-256)",
                  stab.is_file() and mcu_modell.is_file() and _sha256(stab) == _sha256(mcu_modell), f"{stab.name}")
    frozen = k.daten["kamera"]["camera"]["frozen_status"]
    for lauf_id, laeufe in kt["laeufe"].items():
        for v, lauf in laeufe.items():
            j, z = lauf["json"], lauf["zyklen"]
            n = f"{lauf_id}/{v}"
            live = dict(x.split("=", 1) for x in (j["camera"]["status_line"] or "").split() if "=" in x)
            abweich = sorted(key for key in frozen if key != "firmware" and live.get(key) != frozen[key])
            protokoll(f"{n}: alle Werte der Kamera-Statuszeile wie in dataset_config.json (außer Firmwarename)",
                      not abweich, f"{len(frozen) - 1} Werte verglichen" + (f", abweichend: {abweich}" if abweich else ""))
            done = j.get("done") or {}
            protokoll(f"{n}: Testprotokoll bestanden, kein Probelauf, Dauer mindestens {j['duration_s_config']} s",
                      bool(j["passed"]) and not j["trial_run"] and int(done.get("elapsed_us", 0)) >= 1e6 * int(j["duration_s_config"]),
                      f"{int(done.get('elapsed_us', 0)) / 1e6:.1f} s, Gründe: {j['fail_reasons'] or 'keine'}")
            luecken = int((z.cycle.diff().dropna() != 1).sum()) + int(z.cycle.iloc[0] != 0)
            rueck = int((z.uptime_us.diff().dropna() <= 0).sum())
            protokoll(f"{n}: Zyklus-CSV vollständig und fortlaufend, Zeit nur steigend (kein Neustart)",
                      luecken == 0 and rueck == 0 and len(z) == int(done.get("cycles", -1)),
                      f"{len(z)} Zeilen, DONE meldet {done.get('cycles')}, {luecken} Lücken, {rueck} Zeitsprünge rückwärts")
            vier = "4bit" in str(j["check"].get("input_variant", ""))
            schluessel = ("mcu_equals_pillow", "sum96_matches_image", "input_equals_training_formula") + \
                (("q4_equals_training_formula",) if vier else ())
            protokoll(f"{n}: Prüfbilder vor und nach dem Dauerbetrieb bitgleich zu Pillow, Modelleingabe wie Trainingsformel",
                      all(bool((j.get(t) or {}).get(key)) for t in ("check", "check_end") for key in schluessel), "check und check_end")
            protokoll(f"{n}: kein separater 4-Bit-Schritt im Zyklus (Quantisierung im Befüllen des Eingabetensors)",
                      bool(z.q4_us.isna().all()) if "q4_us" in z else True, "Spalte q4_us")
            protokoll(f"{n}: Zeitfelder plausibel (total ≥ input + invoke, Zyklus ≥ Teilschritte)",
                      bool((z.total_us >= z.input_us + z.invoke_us).all()
                           and (z.cycle_us >= z.capture_us + z.preprocess_us + z.fb_return_us + z.total_us).all()), "alle Zyklen")
    pr = k.pruefungen
    start = int(pr.nr.max()) + 1 if len(pr) else 1
    for i, e in enumerate(neu):
        e["nr"] = start + i
    k.pruefungen = pd.concat([pr, pd.DataFrame(neu)], ignore_index=True)
    schreibe_csv(k.pruefungen, k.ordner(O_PRUEF) / "pruefungen.csv")
    if any(e["ergebnis"] == "FEHLER" for e in neu):
        fail("Prüfprotokoll Kamera-Dauertest enthält Fehler:\n" +
             "\n".join(f"{e['pruefung']}: {e['detail']}" for e in neu if e["ergebnis"] == "FEHLER"))
    if zus.empty:
        fail("Kamera-Dauertest: keine Läufe")