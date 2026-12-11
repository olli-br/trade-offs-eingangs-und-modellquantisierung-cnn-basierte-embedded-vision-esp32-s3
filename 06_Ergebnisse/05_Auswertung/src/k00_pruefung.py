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
#   06_Ergebnisse/05_Auswertung/src/k00_pruefung.py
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
import re
import numpy as np
import pandas as pd
from .basis import DITHER, EINGAENGE, EINGANG_DE, EINGANG_CODE, KLASSEN, O_PRUEF, VARIANTEN, ZUSTAENDE, fail, schreibe_csv, zahl, zerlege
from .statistik import einordnen

ORDNER = O_PRUEF

def _macro_f1(df):
    werte = []
    for c in KLASSEN:
        y, p = df[f"true_{c}"].to_numpy(), df[f"pred_{c}"].to_numpy()
        tp = ((y == 1) & (p == 1)).sum()
        fp = ((y == 0) & (p == 1)).sum()
        fn = ((y == 1) & (p == 0)).sum()
        werte.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(werte))

def run(k):
    d = k.daten
    zeilen = []

    def protokoll(bereich, pruefung, ok, detail, hinweis=False):
        zeilen.append({"nr": len(zeilen) + 1, "bereich": bereich, "pruefung": pruefung,
                       "ergebnis": "bestanden" if ok else ("Hinweis" if hinweis else "FEHLER"),
                       "detail": detail})

    for groesse, lauf in d["lauf"].items():
        r = lauf.ergebnisse
        maxdiff_f1 = maxdiff_em = 0.0
        n = 0
        for split, vorh in (("test", lauf.vorhersagen), ("validation", lauf.validierung)):
            for (seed, var, met), g in vorh.groupby(["seed", "input_variant", "method"]):
                ref = r[(r.seed == seed) & (r.input_variant == var) & (r.method == met) & (r.split == split)]
                if ref.empty:
                    continue   
                n += 1
                maxdiff_f1 = max(maxdiff_f1, abs(_macro_f1(g) - float(ref.macro_f1.iloc[0])))
                maxdiff_em = max(maxdiff_em, abs(g.exact_match.mean() - float(ref.exact_match_accuracy_8_states.iloc[0])))
        protokoll(f"Modellentwicklung {groesse}", "Makro-F1 und Exact Match je Seed aus den Einzelvorhersagen nachgerechnet",
                  maxdiff_f1 < 1e-9 and maxdiff_em < 1e-9,
                  f"{n} Kombinationen, max. Abweichung F1 {maxdiff_f1:.1e}, Exact Match {maxdiff_em:.1e}")

    for groesse, lauf in list(d["lauf"].items()) + [("Fehlerdiffusion", d["dither_lauf"])]:
        p = lauf.protokoll
        spalten = [c for c in p.columns if c.endswith(("_epochs_run", "_optimizer_steps")) or c == "training_samples_total"]
        einheitlich = bool((p[spalten].nunique() == 1).all())
        protokoll(f"Modellentwicklung {groesse}", "Gleiches Trainingsbudget (Epochen, Updates, Trainingsbeispiele) für alle Varianten und Seeds",
                  einheitlich, ", ".join(f"{c}={p[c].iloc[0]}" for c in spalten))
        erwartet = set(DITHER) if groesse == "Fehlerdiffusion" else set(EINGAENGE)
        protokoll(f"Modellentwicklung {groesse}", "Bildquellen im Trainingsprotokoll vollständig und ohne fremde Quellen",
                  set(p.input_variant.unique()) == erwartet, ", ".join(sorted(p.input_variant.unique())))
        protokoll(f"Modellentwicklung {groesse}", "PTQ und QAT mit identischer Operatorstruktur",
                  bool(p.ptq_qat_operator_counts_equal.all()), "ptq_qat_operator_counts_equal in allen protocol.csv")

    b96 = d["lauf"][96].protokoll
    bd = d["dither_lauf"].protokoll
    sp_b = [c for c in b96.columns if c.endswith(("_epochs_run", "_optimizer_steps")) or c == "training_samples_total"]
    protokoll("Modellentwicklung Fehlerdiffusion", "Trainingsbudget des Zusatzlaufs = Trainingsbudget des Hauptlaufs",
              bool((bd[sp_b].iloc[0] == b96[sp_b].iloc[0]).all()), ", ".join(f"{c}={bd[c].iloc[0]}" for c in sp_b))

    sp = d["split"]
    mit = sp[sp.state != ZUSTAENDE[0]]
    szenen_split = mit.groupby("scene_id").split.nunique()
    gruppen_split = sp.groupby("group_id").split.nunique()
    protokoll("Datensatz", "Szenentrennung: jede Szene und jede Aufnahmegruppe liegt in genau einem Teil",
              bool((szenen_split == 1).all() and (gruppen_split == 1).all()),
              f"{len(szenen_split)} Szenen mit Objekten, {sp.group_id.nunique()} Aufnahmegruppen")
    zaehl = sp.split.value_counts().to_dict()
    protokoll("Datensatz", "Bildzahlen 1440 / 480 / 480", zaehl == {"training": 1440, "validation": 480, "test": 480},
              str(zaehl))
    protokoll("Datensatz", "Aufnahmeplan enthält 2400 Bilder", len(d["aufnahmeplan"]) == 2400, f"{len(d['aufnahmeplan'])} Zeilen")
    t96 = set(d["lauf"][96].vorhersagen.image_id)
    t128 = set(d["lauf"][128].vorhersagen.image_id)
    protokoll("Datensatz", "96 × 96 und 128 × 128 verwenden dieselben 480 Testbilder", t96 == t128 and len(t96) == 480,
              f"{len(t96)} / {len(t128)} Bild-IDs")
    ver = sp[sp.verification.astype(str).str.lower().isin(["true", "1"])]
    protokoll("Datensatz", "24 Verifikationsbilder, alle aus der Validierung",
              len(ver) == 24 and ver.split.eq("validation").all(), f"{len(ver)} Bilder, Splits {sorted(ver.split.unique())}")

    for groesse in d["lauf"]:
        kal = d["summary"][groesse]["kalibrierung"]
        teile = sp.set_index("image_id").loc[kal.image_id.astype(str), "split"]
        protokoll(f"Modellentwicklung {groesse}", "PTQ-Kalibrierbilder stammen nur aus dem Training",
                  bool(teile.eq("training").all()) and len(kal) == 320, f"{len(kal)} Bilder")

    w = {"8bit": 0.5, "4bit_round": 0.25, "4bit_cut": 0.25}
    r = d["lauf"][96].ergebnisse
    v = r[(r.split == "validation") & r.input_variant.isin(list(w))].copy()
    v["g"] = v.input_variant.map(w) * v.macro_f1 / 3
    mittel = v.groupby("seed").g.sum()
    median = float(np.median(mittel))
    gewaehlt = int(sorted(mittel.index, key=lambda s_: (abs(mittel[s_] - median), s_))[0])
    protokoll("Modellentwicklung 96", "MCU-Seed = Median der gewichteten Validierungs-Makro-F1 (ohne Testdaten)",
              gewaehlt == int(d["summary"][96]["seed"]["selected_seed"]),
              f"nachgerechnet {gewaehlt}, Pipeline {d['summary'][96]['seed']['selected_seed']}")
    protokoll("Modellentwicklung 128", "128 × 128 übernimmt den MCU-Seed aus 96 × 96",
              int(d["summary"][128]["seed"]["selected_seed"]) == gewaehlt,
              f"128 × 128: {d['summary'][128]['seed']['selected_seed']}")
    for groesse in d["lauf"]:
        rr = d["lauf"][groesse].ergebnisse
        vv = rr[(rr.split == "validation") & rr.input_variant.isin(list(w)) & rr.method.isin(["PTQ", "QAT"])].copy()
        vv["g"] = vv.input_variant.map(w) * vv.macro_f1
        bevorzugt = vv.groupby("method").g.sum().idxmax()
        protokoll(f"Modellentwicklung {groesse}", "Bevorzugtes INT8-Verfahren aus Validierungs-Makro-F1 nachvollzogen",
                  bevorzugt == d["summary"][groesse]["int8"]["selected_int8_method"],
                  f"nachgerechnet {bevorzugt}, Pipeline {d['summary'][groesse]['int8']['selected_int8_method']}")
        je = vv.groupby(["input_variant", "method"]).macro_f1.mean().unstack()
        protokoll(f"Modellentwicklung {groesse}",
                  "QAT ist für jede Bildquelle einzeln das bevorzugte INT8-Verfahren (Modelle der Dauertests)",
                  bool((je.QAT > je.PTQ).all()),
                  ", ".join(f"{e}: QAT {100 * je.QAT[e]:.2f} %, PTQ {100 * je.PTQ[e]:.2f} %" for e in je.index))

    abgleich = []
    for groesse in (96, 128):
        s = d["summary"][groesse]
        tabellen = [("main_effects", s["main_effects"]), ("method_effects", s["method_effects"]),
                    ("cross_input", s["cross_input"])]
        for name, tab in tabellen:
            for row in tab.itertuples(index=False):
                terme = _terme(row.contrast, groesse)
                if terme is None:
                    continue
                e = k.boot.kontrast(terme, "f1")
                kl = einordnen(e["ci90"], e["ci95"], k.schwelle)
                abgleich.append({
                    "aufloesung": groesse, "quelle": name, "kontrast": row.contrast,
                    "delta_pipeline_pp": row.delta_pp, "delta_auswertung_pp": e["delta"],
                    "ci95_unten_pipeline": row.ci95_low_pp, "ci95_unten_auswertung": e["ci95"][0],
                    "ci95_oben_pipeline": row.ci95_high_pp, "ci95_oben_auswertung": e["ci95"][1],
                    "ci90_unten_pipeline": row.ci90_low_pp, "ci90_unten_auswertung": e["ci90"][0],
                    "ci90_oben_pipeline": row.ci90_high_pp, "ci90_oben_auswertung": e["ci90"][1],
                    "einordnung_pipeline": row.classification, "einordnung_auswertung": kl,
                })
    for row in d["dither"]["kontraste"].itertuples(index=False):
        terme = _terme(row.contrast, 96)
        e = k.boot.kontrast(terme, "f1")
        abgleich.append({"aufloesung": 96, "quelle": "dithering", "kontrast": row.contrast,
                         "delta_pipeline_pp": row.delta_macro_f1_pp, "delta_auswertung_pp": e["delta"],
                         "ci95_unten_pipeline": row.ci95_low_pp, "ci95_unten_auswertung": e["ci95"][0],
                         "ci95_oben_pipeline": row.ci95_high_pp, "ci95_oben_auswertung": e["ci95"][1],
                         "ci90_unten_pipeline": row.ci90_low_pp, "ci90_unten_auswertung": e["ci90"][0],
                         "ci90_oben_pipeline": row.ci90_high_pp, "ci90_oben_auswertung": e["ci90"][1],
                         "einordnung_pipeline": row.einordnung,
                         "einordnung_auswertung": einordnen(e["ci90"], e["ci95"], k.schwelle)})
    ab = pd.DataFrame(abgleich)
    grenzen = ["ci95_unten", "ci95_oben", "ci90_unten", "ci90_oben"]
    ab["max_abweichung_grenzen_pp"] = np.max(np.abs(np.stack(
        [ab[f"{g}_pipeline"] - ab[f"{g}_auswertung"] for g in grenzen])), axis=0)
    ab["delta_gleich"] = (ab.delta_pipeline_pp - ab.delta_auswertung_pp).abs() < 1e-9
    ab["einordnung_pipeline_einheitlich"] = ab.einordnung_pipeline.map(_norm)
    schreibe_csv(ab, k.ordner(ORDNER) / "bootstrap_abgleich.csv")
    k.reg.add(ORDNER, "bootstrap_abgleich.csv", "Prüfung",
              "Makro-F1-Kontraste der Modellentwicklung mit der unabhängigen Bootstrap-Implementierung der Auswertung nachgerechnet "
              "(Punktschätzer exakt, Intervallgrenzen bis auf Monte-Carlo-Streuung)")
    protokoll("Statistik", "Punktschätzer aller Makro-F1-Kontraste exakt reproduziert",
              bool(ab.delta_gleich.all()), f"{len(ab)} Kontraste (96, 128 und Fehlerdiffusion)")
    protokoll("Statistik", "Bootstrap-Intervallgrenzen reproduziert (Monte-Carlo-Toleranz 0,25 pp)",
              float(ab.max_abweichung_grenzen_pp.max()) < 0.25,
              f"max. Abweichung {zahl(ab.max_abweichung_grenzen_pp.max(), 3)} pp, Median {zahl(ab.max_abweichung_grenzen_pp.median(), 3)} pp")
    abweichend = ab[ab.einordnung_pipeline_einheitlich != ab.einordnung_auswertung]
    protokoll("Statistik", "Einordnungen (Relevanz/Äquivalenz) identisch", abweichend.empty,
              "alle gleich" if abweichend.empty else "; ".join(f"{a.aufloesung} {a.kontrast}" for a in abweichend.itertuples()),
              hinweis=True)

    from .k04_quantisierung import wechsel_und_scores
    fl, pr = wechsel_und_scores(d["lauf"][96].vorhersagen)
    sm = d["summary"][96]
    pf = sm["flips"].groupby(["input_variant", "reference", "compared"]).mean(numeric_only=True).reset_index()
    pf = pf[pf.input_variant.isin(list(EINGANG_DE))]
    pf["bildquelle"] = pf.input_variant.map(EINGANG_DE)
    m = fl.merge(pf, left_on=["bildquelle", "referenz", "verglichen"], right_on=["bildquelle", "reference", "compared"])
    dfl = float((m.geaenderte_labelentscheidungen_prozent - 100 * m.label_decision_flip_rate).abs().max())
    pp = sm["proper"][sm["proper"].input_variant.isin(list(EINGANG_DE))].copy()
    pp["bildquelle"] = pp.input_variant.map(EINGANG_DE)
    m2 = pr.merge(pp, left_on=["bildquelle", "verfahren"], right_on=["bildquelle", "method"])
    dbce = float((m2.test_bce_mittel - m2.bce_mean).abs().max())
    dbr = float((m2.brier_mittel - m2.brier_mean).abs().max())
    protokoll("Statistik", "Entscheidungswechsel und BCE/Brier aus den Einzelvorhersagen gleich der Modellentwicklung",
              len(m) == 9 and len(m2) == 9 and dfl < 1e-6 and dbce < 1e-6 and dbr < 1e-6,
              f"max. Abweichung {dfl:.2e} pp (Wechsel), {dbce:.2e} (BCE), {dbr:.2e} (Brier)")

    dither_quelle = {"4rd": "4bit_dithered", "4cd": "4bit_cut_dithered"}
    for schl, name, lauf in ((96, "96", d["lauf"][96]), (128, "128", d["lauf"][128]), ("dither", "Fehlerdiffusion", d["dither_lauf"])):
        m = d["mcu"][schl]
        alle = pd.concat([x for x in (m["haupt"], m["kreuz"], m["sram"]) if x is not None], ignore_index=True)
        maxd = 0.0
        for spalte in ("total_us", "invoke_us", "input_us"):
            maxd = max(maxd, float((alle[f"{spalte}_median"] - alle[f"{spalte}_median_protokoll"]).abs().max()))
        fehl_entsch = int(alle.pc_mcu_decision_mismatches.sum())
        gleich_protokoll = bool((alle.pc_mcu_decision_mismatches == alle.pc_mcu_decision_mismatches_protokoll).all()
                                and ((alle.pc_mcu_max_abs_diff - alle.pc_mcu_max_abs_diff_protokoll).abs() < 1e-6).all())
        protokoll(f"Mikrocontroller {name}", "Zeitmediane aus den Einzelaufrufen berechnet, gleich dem Messprotokoll",
                  maxd < 1e-6, f"{len(alle)} Messkonfigurationen, max. Abweichung {maxd:.1f} µs")
        protokoll(f"Mikrocontroller {name}", "Alle Entscheidungen auf dem ESP32-S3 gleich der PC-Referenz (aus Einzelaufrufen)",
                  fehl_entsch == 0, f"{fehl_entsch} abweichende Einzelentscheidungen")
        protokoll(f"Mikrocontroller {name}", "PC-Abgleich aus den Einzelaufrufen gleich dem Messprotokoll",
                  gleich_protokoll, "abweichende Entscheidungen und größte Ausgabedifferenz je Messung")
        seed = int(m["manifest"]["seed"])
        val = lauf.validierung
        val = val[val.seed == seed]
        maxp, fehl = 0.0, 0
        for var in m["haupt"].variant:
            ref = m["referenz"][var].set_index("image_id")
            if schl == "dither":
                quelle, met = dither_quelle[var[:3]], var[3:].upper()
            else:
                quelle, met = zerlege(var)
            pc = val[(val.input_variant == quelle) & (val.method == met)].set_index("image_id").loc[ref.index]
            maxp = max(maxp, float(np.abs(pc[[f"p_{c}" for c in KLASSEN]].to_numpy()
                                          - ref[[f"p_{c}" for c in KLASSEN]].to_numpy()).max()))
            fehl += int((pc[[f"pred_{c}" for c in KLASSEN]].to_numpy() != ref[[f"d_{c}" for c in KLASSEN]].to_numpy()).sum())
        protokoll(f"Mikrocontroller {name}", "Referenzausgaben (Golden Vectors) = PC-Validierungsvorhersagen des MCU-Seeds",
                  fehl == 0 and maxp < 1e-4, f"Seed {seed}, max. |Δp| = {maxp:.1e}, {fehl} abweichende Entscheidungen")
        if schl != "dither":
            gewaehlt = int(d["summary"][schl]["seed"]["selected_seed"])
            protokoll(f"Mikrocontroller {name}", "Seed der Messartefakte = gewählter Messseed der Modellentwicklung",
                      seed == gewaehlt, f"Manifest {seed}, Auswahl {gewaehlt}")
            mj = d["summary"][schl]["models_json"]["models"]
            bytes_ok = all(int(mj[f"{zerlege(v)[0]}_{zerlege(v)[1]}"]["bytes"]) ==
                           int(m["haupt"].set_index("variant").loc[v, "model_bytes"]) for v in VARIANTEN)
            protokoll(f"Mikrocontroller {name}", "Gemessene Modelldateien = exportierte Artefakte des MCU-Seeds (Dateigröße)",
                      bytes_ok, "Abgleich mit models/models.json")
            fehlend, abweichend = [], []
            for v in VARIANTEN:
                a = m["assets"] / "models" / f"{v}.tflite"
                b = lauf.seed_series / f"seed_{gewaehlt}" / mj[f"{zerlege(v)[0]}_{zerlege(v)[1]}"]["file"]
                if not (a.is_file() and b.is_file()):
                    fehlend.append(v)
                elif hashlib.sha256(a.read_bytes()).digest() != hashlib.sha256(b.read_bytes()).digest():
                    abweichend.append(v)
            protokoll(f"Mikrocontroller {name}", "Gemessene Modelldateien = exportierte Artefakte des MCU-Seeds (SHA-256)",
                      not fehlend and not abweichend,
                      f"{len(VARIANTEN) - len(fehlend) - len(abweichend)} von {len(VARIANTEN)} gleich"
                      + (f", fehlend: {', '.join(fehlend)}" if fehlend else "")
                      + (f", abweichend: {', '.join(abweichend)}" if abweichend else ""))

    modelle = k.daten["mcu"][96]["assets"] / "models"
    if modelle.is_dir():
        def zeichen(p):
            return sum(len(x) for x in re.findall(rb"[ -~]{6,}", p.read_bytes()))
        ptq, qat = modelle / "8ptq.tflite", modelle / "8qat.tflite"
        if ptq.is_file() and qat.is_file():
            diff_datei = qat.stat().st_size - ptq.stat().st_size
            diff_text = zeichen(qat) - zeichen(ptq)
            from .k06_ressourcen import modelldatei_zusammensetzung
            zs = modelldatei_zusammensetzung(modelle)
            if zs is not None:
                p_, q_ = zs.iloc[1], zs.iloc[2]
                protokoll("Mikrocontroller 96", "Größenunterschied QAT- gegenüber PTQ-Datei: gleiche Tensordaten, Unterschied in den Tensornamen",
                          p_.tensordaten_bytes == q_.tensordaten_bytes and abs((q_.tensornamen_bytes - p_.tensornamen_bytes) - diff_datei) < 200,
                          f"Datei +{diff_datei} B, Tensordaten ±0 B, Tensornamen +{q_.tensornamen_bytes - p_.tensornamen_bytes} B "
                          "(aus dem TFLite-Flatbuffer gelesen)", hinweis=True)
            else:
                protokoll("Mikrocontroller 96", "Größenunterschied QAT- gegenüber PTQ-Datei entsteht durch längere Tensornamen (Heuristik)",
                          abs(diff_datei - diff_text) < 0.05 * max(diff_datei, 1),
                          f"Datei +{diff_datei} B, Textanteil +{diff_text} B (gleiche Operatoren)", hinweis=True)

    for g_, s in [(96, x) for x in d["mcu"][96]["dauertest"]] + [(128, x) for x in d["mcu"][128]["dauertest"]]:
        erwartet = int(s["cycles"]) // 25
        protokoll("Dauertest", f"{s['variant']} ({g_} × {g_}): bestanden, keine Fehlerereignisse, ein Bootvorgang",
                  bool(s["passed"]) and not s["error_events"] and int(s["boot_events"]) == 1,
                  f"{s['cycles']} Zyklen, {s['actual_elapsed_us'] / 1e6:.1f} s")
        if int(s["heartbeat_count"]) != erwartet:
            protokoll("Dauertest", f"{s['variant']}: Heartbeat-Zeilen vollständig aufgezeichnet", False,
                      f"{s['heartbeat_count']} statt {erwartet} Statuszeilen; {s['cycles']} Zyklen, "
                      f"{int(s['boot_events'])} Startvorgang/Startvorgänge, {len(s['error_events'])} Fehlerereignisse",
                      hinweis=True)

    pz = d["perzentil"]
    if "vorversuch" in pz:
        alt, neu = pz["vorversuch"]["bilder"].set_index("image_id"), pz["bilder"].set_index("image_id")
        spalten = [c for c in neu.columns if c.startswith(("stufen_", "clip_", "rmse_", "anteil_", "bild_p"))]
        mx = float(max((neu[c] - alt.loc[neu.index, c]).abs().max() for c in spalten))
        protokoll("Perzentilanalyse", "Bildstatistik aus den 8-Bit-Bildern gleich der Statistik des Vorversuchs",
                  mx < 1e-4, f"{len(neu)} Bilder, {len(spalten)} Kennzahlen, max. Abweichung {mx:.1e}")
    else:
        protokoll("Perzentilanalyse", "Bildstatistik aus den 8-Bit-Bildern neu berechnet",
                  False, "8-Bit-Bilder nicht im Datensatzordner, Bildstatistik des Vorversuchs verwendet "
                  "(Rechenvorschrift der Auswertung mit tests/test_bildstatistik.py gegen den Vorversuch geprüft)", hinweis=True)
    b = d["perzentil"]["bereiche"]
    protokoll("Perzentilanalyse", "Globale Perzentilgrenzen aus den 1440 Trainingsbildern bestimmt",
              bool((b[b.gruppe == "alle"].n_trainingsbilder == 1440).all()), "bereiche.csv")

    x = np.arange(256)
    q = (15 * x + 127) // 255
    protokoll("4-Bit-Quantisierung (Rechenregel)", "(15x+127)//255 = (x+8)//17 = round(x/17) und 17q = (q<<4)|q für alle 256 Grauwerte",
              bool(np.array_equal(q, (x + 8) // 17) and np.array_equal(q, np.floor(x / 17 + 0.5).astype(int))
                   and np.array_equal(17 * q, (q << 4) | q)), "mathematische Identität der Rechenvorschrift, keine Prüfung von Messdaten")
    protokoll("4-Bit-Quantisierung (Rechenregel)", "Abschneiden: (x & 0xF0) | 8 = 16·(x>>4) + 8, Fehler der Rückabbildung zwischen −7 und +8",
              bool(np.array_equal((x & 0xF0) | 8, 16 * (x >> 4) + 8) and (16 * (x >> 4) + 8 - x).min() == -7
                   and (16 * (x >> 4) + 8 - x).max() == 8),
              "mathematische Identität für alle 256 Grauwerte, keine Prüfung von Messdaten")
    protokoll("4-Bit-Quantisierung (Rechenregel)", "Rundung: Fehler der Rückabbildung 17q − x zwischen −8 und +8",
              bool((17 * q - x).min() == -8 and (17 * q - x).max() == 8),
              "mathematische Eigenschaft für alle 256 Grauwerte, keine Prüfung von Messdaten")
    bs = d["perzentil"]["bilder"]
    protokoll("Perzentilanalyse", "Abschneiden (0–255): nichts begrenzt, höchstens 16 Stufen, RMSE ≤ 8 Grauwerte",
              bool((bs.clip_unten_abschneiden == 0).all() and (bs.clip_oben_abschneiden == 0).all()
                   and (bs.stufen_abschneiden <= 16).all() and (bs.rmse_abschneiden <= 8).all()
                   and (bs.rmse_abschneiden == bs.rmse_eingang_abschneiden).all()),
              "bildstatistik.csv, Spalten *_abschneiden")
    df = pd.DataFrame(zeilen)
    schreibe_csv(df, k.ordner(ORDNER) / "pruefungen.csv")
    k.reg.add(ORDNER, "pruefungen.csv", "Prüfung", "Alle automatischen Konsistenzprüfungen mit Ergebnis")
    k.pruefungen = df
    if (df.ergebnis == "FEHLER").any():
        fail("Prüfprotokoll enthält Fehler:\n" + df[df.ergebnis == "FEHLER"].to_string(index=False))

def _norm(text):
    return {"relevanter Unterschied": "relevanter Unterschied",
            "Unterschied nachweisbar, aber kleiner als die Relevanzschwelle": "nachweisbar, kleiner als Relevanzschwelle",
            "Unterschied nachweisbar, Relevanz nicht ausgeschlossen": "nachweisbar, Relevanz offen",
            "praktisch aequivalent": "praktisch äquivalent",
            "nicht entscheidbar": "nicht entscheidbar"}.get(text, text)

def _terme(name, g):
    """Übersetzt Kontrastnamen der Modellentwicklung in Bootstrap-Terme."""
    k = lambda v, m: f"{g}|{v}|{m}"  # noqa: E731
    m = re.fullmatch(r"8bit_minus_(4bit_round|4bit_cut)/(\w+)", name)
    if m:
        return [(1, k("8bit", m[2])), (-1, k(m[1], m[2]))]
    m = re.fullmatch(r"(4bit_round|4bit_cut)_minus_8bit/(\w+)", name)
    if m:
        return [(1, k(m[1], m[2])), (-1, k("8bit", m[2]))]
    m = re.fullmatch(r"cut_minus_round/(\w+)", name)
    if m:
        return [(1, k("4bit_cut", m[1])), (-1, k("4bit_round", m[1]))]
    m = re.fullmatch(r"(8bit|4bit_round|4bit_cut)/(PTQ|QAT)_minus_(FP32|PTQ)", name)
    if m:
        return [(1, k(m[1], m[2])), (-1, k(m[1], m[3]))]
    m = re.fullmatch(r"interaction_(4bit_round|4bit_cut)_x_(ptq|qat)_minus_(fp32|ptq)", name)
    if m:
        e, a, b = m[1], m[2].upper(), m[3].upper()
        return [(1, k(e, a)), (-1, k(e, b)), (-1, k("8bit", a)), (1, k("8bit", b))]
    m = re.fullmatch(r"robustness_loss/(4bit_round|4bit_cut)(_to_8bit)?/(\w+)", name)
    if m:
        if m[2]:
            return [(1, k(f"{m[1]}_model_on_8bit", m[3])), (-1, k(m[1], m[3]))]
        return [(1, k(f"8bit_model_on_{m[1]}", m[3])), (-1, k("8bit", m[3]))]
    m = re.fullmatch(r"retraining_gain/(4bit_round|4bit_cut)(_to_8bit)?/(\w+)", name)
    if m:
        if m[2]:
            return [(1, k("8bit", m[3])), (-1, k(f"{m[1]}_model_on_8bit", m[3]))]
        return [(1, k(m[1], m[3])), (-1, k(f"8bit_model_on_{m[1]}", m[3]))]
    m = re.fullmatch(r"round_dithering_minus_round/(\w+)", name)
    if m:
        return [(1, k("4bit_dithered", m[1])), (-1, k("4bit_round", m[1]))]
    m = re.fullmatch(r"cut_dithering_minus_cut/(\w+)", name)
    if m:
        return [(1, k("4bit_cut_dithered", m[1])), (-1, k("4bit_cut", m[1]))]
    m = re.fullmatch(r"cut_dithering_minus_round_dithering/(\w+)", name)
    if m:
        return [(1, k("4bit_cut_dithered", m[1])), (-1, k("4bit_dithered", m[1]))]
    m = re.fullmatch(r"dithering_interaktion_cut_minus_round/(\w+)", name)
    if m:
        return [(1, k("4bit_cut_dithered", m[1])), (-1, k("4bit_cut", m[1])), (-1, k("4bit_dithered", m[1])),
                (1, k("4bit_round", m[1]))]
    return None