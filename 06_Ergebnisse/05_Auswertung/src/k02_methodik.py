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
#   06_Ergebnisse/05_Auswertung/src/k02_methodik.py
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
from .k01_rohdaten import _metriken
from .basis import chiprevision, pruefe, O_WEITERE, ZUSTAENDE, schreibe_csv

ORDNER = f"{O_WEITERE}/01_Methodik_und_Versuchsplan"
SPLIT_DE = {"training": "Training", "validation": "Validierung", "test": "Test"}

def run(k):
    d = k.daten
    o = k.ordner(ORDNER)
    sp = d["split"].copy()
    zeilen = []
    for s in ("training", "validation", "test"):
        t = sp[sp.split == s]
        tm = t[t.state != ZUSTAENDE[0]]
        szenen = tm.scene_id.nunique()
        leer_gruppen = t[t.state == ZUSTAENDE[0]].group_id.nunique()
        zeilen.append({"teil": SPLIT_DE[s], "bilder": len(t), "anteil_prozent": 100 * len(t) / len(sp),
                       "aufnahmegruppen": t.group_id.nunique(), "szenen_mit_objekten": szenen,
                       "gruppen_ohne_objekte": leer_gruppen,
                       "unabhaengige_einheiten": szenen + leer_gruppen,
                       "verifikationsbilder": int(t.verification.astype(str).str.lower().isin(["true", "1"]).sum())})
    split = pd.DataFrame(zeilen)
    schreibe_csv(split, o / "datensatz_split.csv")
    k.reg.add(ORDNER, "datensatz_split.csv", "Tabelle",
              "Finaler szenengetrennter Split 60/20/20: Bilder, Aufnahmegruppen, Szenen und unabhängige Einheiten",
              empfehlung="Tabelle in 3.2 oder 4.1")
    # Zustand × Größe
    zg = (sp.assign(groesse=sp["size"].fillna("ohne Objekte"))
          .groupby(["split", "state", "groesse"]).agg(bilder=("image_id", "size"), szenen=("scene_id", "nunique"))
          .reset_index())
    zg["split"] = zg.split.map(SPLIT_DE)
    schreibe_csv(zg, o / "datensatz_zustand_groesse.csv")
    k.reg.add(ORDNER, "datensatz_zustand_groesse.csv", "Tabelle",
              "Bilder und Szenen je Teil, Belegungszustand und Nenngröße (Nachweis der Schichtung 3/1/1)")
    p = d["pilot"]
    pr = d["lauf"][96].protokoll
    for spalte in ("head_optimizer_steps", "head_epochs_run", "finetune_optimizer_steps", "final_fp32_optimizer_steps",
                   "final_qat_optimizer_steps"):
        pruefe(pr[spalte].nunique() == 1, f"{spalte} ist nicht für alle Modelle gleich")
    upd_wert = pr.head_optimizer_steps.iloc[0] / pr.head_epochs_run.iloc[0]
    pruefe(float(upd_wert).is_integer(), f"Updates je Epoche nicht ganzzahlig: {upd_wert}")
    upd = int(upd_wert)
    batchgroesse = int(p["fixed_configuration"]["training"]["batch_size"])
    updates_gesamt = int(pr.head_optimizer_steps.iloc[0] + pr.finetune_optimizer_steps.iloc[0]
                         + pr.final_fp32_optimizer_steps.iloc[0])
    pruefe(int(pr.final_qat_optimizer_steps.iloc[0]) == int(pr.final_fp32_optimizer_steps.iloc[0]),
           "FP32- und QAT-Abschlussphase mit unterschiedlicher Zahl an Updates")

    def _lernraten(schl):
        return ", ".join(f"{x:g}" for x in sorted({c["learning_rate"] for c in p[schl]["all_candidate_scores"]}))

    plan = pd.DataFrame([
        {"phase": "Kopftraining (Backbone eingefroren)", "epochen": p["head_selection"]["epochs"],
         "lernrate": p["head_selection"]["learning_rate"], "optimizer_updates": p["head_selection"]["epochs"] * upd,
         "kandidaten_epochen": ", ".join(str(x) for x in p["effective_epoch_candidates"]["head"]),
         "kandidaten_lernrate": _lernraten("head_selection"),
         "mittlere_validierungs_bce": p["head_selection"]["mean_validation_binary_crossentropy"]},
        {"phase": "Fine-Tuning ab block_13_expand", "epochen": p["finetune_selection"]["epochs"],
         "lernrate": p["finetune_selection"]["learning_rate"], "optimizer_updates": p["finetune_selection"]["epochs"] * upd,
         "kandidaten_epochen": ", ".join(str(x) for x in p["effective_epoch_candidates"]["finetune"]),
         "kandidaten_lernrate": _lernraten("finetune_selection"),
         "mittlere_validierungs_bce": p["finetune_selection"]["mean_validation_binary_crossentropy"]},
        {"phase": "Abschlussphase FP32 bzw. QAT", "epochen": p["final_selection"]["epochs"],
         "lernrate": p["finetune_selection"]["learning_rate"], "optimizer_updates": p["final_selection"]["epochs"] * upd,
         "kandidaten_epochen": ", ".join(str(x) for x in p["effective_epoch_candidates"]["final"]),
         "kandidaten_lernrate": "wie Fine-Tuning",
         "mittlere_validierungs_bce": p["final_selection"]["mean_validation_binary_crossentropy"]},
    ])
    plan["batchgroesse"] = batchgroesse
    plan["updates_je_epoche"] = upd
    plan["updates_gesamt"] = updates_gesamt
    schreibe_csv(plan, o / "trainingsplan.csv")
    k.reg.add(ORDNER, "trainingsplan.csv", "Tabelle",
              "In der Pilotstudie (nur Training und Validierung) gewählter und eingefrorener Trainingsplan: Epochen, "
              "Lernrate, Optimizer-Updates und Kandidaten je Phase",
              empfehlung="Tabelle in 3.3")
    kand = []
    for stufe, schl in (("Kopftraining", "head_selection"), ("Fine-Tuning", "finetune_selection"), ("Abschlussphase", "final_selection")):
        for c in p[schl]["all_candidate_scores"]:
            kand.append({"stufe": stufe, "lernrate": c.get("learning_rate", np.nan), "epochen": c["epoch"],
                         "mittlere_validierungs_bce": c["mean_val_loss"]})
    schreibe_csv(pd.DataFrame(kand), o / "pilotstudie_kandidaten.csv")
    k.reg.add(ORDNER, "pilotstudie_kandidaten.csv", "Tabelle",
              "Alle Kandidaten der Pilotstudie mit mittlerer Validierungs-BCE (Anhang)")
    kal = d["summary"][96]["kalibrierung"]
    kz = kal.groupby("state").agg(bilder=("image_id", "size"), aufnahmegruppen=("group_id", "nunique")).reset_index()
    schreibe_csv(kz, o / "ptq_kalibrierung.csv")
    k.reg.add(ORDNER, "ptq_kalibrierung.csv", "Tabelle",
              "320 PTQ-Kalibrierbilder (nur Training, nicht augmentiert) je Zustand; dieselben Bilder initialisieren "
              "die QAT-Aktivierungsbereiche")
    gew = {"8bit": 0.5, "4bit_round": 0.25, "4bit_cut": 0.25}
    rows, je_seed, abw = [], {}, 0.0
    for groesse in (96, 128):
        val = k.daten["lauf"][groesse].validierung
        val = val[val.input_variant.isin(list(gew))]
        vs = []
        for (seed, e, m), g in val.groupby(["seed", "input_variant", "method"]):
            p_ = np.clip(g[["p_screw", "p_nut", "p_washer"]].to_numpy(float), 1e-7, 1 - 1e-7)
            y_ = g[["true_screw", "true_nut", "true_washer"]].to_numpy(float)
            vs.append({"seed": seed, "bildquelle": e, "verfahren": m, "f1": _metriken(g)["makro_f1_prozent"] / 100,
                       "bce": float(-(y_ * np.log(p_) + (1 - y_) * np.log(1 - p_)).mean())})
        vs = pd.DataFrame(vs)
        je_seed[groesse] = vs
        q = vs[vs.verfahren.isin(["PTQ", "QAT"])].assign(w=lambda x: x.bildquelle.map(gew))
        n_seeds = q.seed.nunique()
        pooled = q.assign(wf=q.f1 * q.w, wb=q.bce * q.w).groupby("verfahren")[["wf", "wb"]].sum() / n_seeds
        if abs(pooled.wf["QAT"] - pooled.wf["PTQ"]) > 1e-12:
            wahl = pooled.wf.idxmax()
        elif abs(pooled.wb["QAT"] - pooled.wb["PTQ"]) > 1e-12:
            wahl = pooled.wb.idxmin()
        else:
            wahl = "PTQ"
        j = d["summary"][groesse]["int8"]
        pruefe(wahl == j["selected_int8_method"],
               f"INT8-Präferenz {groesse}: Auswertung {wahl}, Modellentwicklung {j['selected_int8_method']}")
        for e in j["pooled_validation"]:
            abw = max(abw, abs(pooled.wf[e["method"]] - e["validation_macro_f1"]))
        for m in ("PTQ", "QAT"):
            rows.append({"aufloesung": groesse, "verfahren": m, "validierungs_makro_f1_prozent": 100 * pooled.wf[m],
                         "validierungs_bce": pooled.wb[m], "bevorzugt": m == wahl})
    pruefe(abw < 1e-9, f"INT8-Präferenz: gepoolter Validierungs-F1 weicht um {abw} von der Modellentwicklung ab")
    int8 = pd.DataFrame(rows)
    schreibe_csv(int8, o / "int8_verfahrenswahl.csv")
    k.reg.add(ORDNER, "int8_verfahrenswahl.csv", "Tabelle",
              "Validierungsbasierte Präferenz zwischen PTQ und QAT aus den Validierungsvorhersagen (gewichtetes Mittel über "
              "8 Bit (0,5), 4 Bit R und 4 Bit A (je 0,25) und fünf Seeds, ohne Testdaten). Beide Verfahren bleiben "
              "vollständig in der Auswertung.", empfehlung="Satz oder kleine Tabelle in 4.3")
    k.int8_bevorzugt = int8[(int8.aufloesung == 96) & int8.bevorzugt].verfahren.iloc[0]
    rows = []
    for g in (96, 128):
        t = je_seed[g][je_seed[g].verfahren.isin(["PTQ", "QAT"])]
        mittel = t.groupby(["bildquelle", "verfahren"])[["f1", "bce"]].mean().reset_index()
        best = mittel.loc[mittel.groupby("bildquelle").f1.idxmax()].set_index("bildquelle").verfahren
        info = d["summary"][g]["int8"]["per_variant_preference_info_only"]
        pruefe(best.to_dict() == info, f"INT8-Präferenz je Bildquelle {g}: {best.to_dict()} gegen {info}")
        for r in mittel.itertuples(index=False):
            rows.append({"aufloesung": g, "bildquelle": r.bildquelle, "verfahren": r.verfahren,
                         "validierungs_makro_f1_prozent": 100 * r.f1, "validierungs_bce": r.bce,
                         "bevorzugt": best[r.bildquelle] == r.verfahren})
    pv = pd.DataFrame(rows)
    schreibe_csv(pv, o / "int8_verfahrenswahl_je_bildquelle.csv")
    k.reg.add(ORDNER, "int8_verfahrenswahl_je_bildquelle.csv", "Tabelle",
              "Validierungs-Makro-F1 und -BCE von PTQ und QAT je Bildquelle (Mittel über fünf Seeds, aus den "
              "Validierungsvorhersagen) und das daraus bevorzugte Verfahren; legt die Modelle der Dauertests fest")
    k.int8_je_quelle = pv
    v96 = je_seed[96].assign(w=lambda x: x.bildquelle.map(gew))
    n_met = v96.verfahren.nunique()
    sc = (v96.assign(x=v96.f1 * v96.w / n_met).groupby("seed").x.sum().rename("score").reset_index())
    sc["abstand"] = (sc.score - sc.score.median()).abs()
    median_seed = int(sc.sort_values(["abstand", "seed"]).iloc[0].seed)
    s = d["summary"][96]["seed"]
    pruefe(median_seed == int(s["selected_seed"]),
           f"Mess-Seed: Auswertung {median_seed}, Modellentwicklung {s['selected_seed']}")
    ms = pd.DataFrame([{"seed": int(r.seed), "mittlerer_validierungs_makro_f1_prozent": 100 * r.score,
                        "abstand_zum_median_pp": 100 * r.abstand, "gewaehlt": int(r.seed) == median_seed}
                       for r in sc.itertuples(index=False)])
    schreibe_csv(ms, o / "mcu_seed_auswahl.csv")
    k.reg.add(ORDNER, "mcu_seed_auswahl.csv", "Tabelle",
              "Auswahl des repräsentativen Seeds für die Messungen auf dem ESP32-S3 aus den Validierungsvorhersagen: Median "
              "der mittleren Validierungs-Makro-F1 der neun Hauptkonfigurationen (8 Bit mit Gewicht 0,5, 4 Bit R und 4 Bit A "
              "mit je 0,25, ohne Testdaten); 128 × 128 übernimmt diesen Seed")
    k.mcu_seed = median_seed
    q = []
    for groesse in (96, 128):
        t = d["summary"][groesse]["qat_checks"].copy()
        t.insert(0, "aufloesung", groesse)
        q.append(t)
    q = pd.concat(q, ignore_index=True)
    qz = (q.groupby(["aufloesung", "input_variant"])
          .agg(korrigierte_biaskanaele_je_modell=("bias_channels_repaired", "max"),
               max_abweichung_labelgenauigkeit_pp=("accuracy_difference_pp", lambda x: float(np.abs(x).max())),
               max_anteil_abweichender_entscheidungen_prozent=("decision_disagreement_rate", lambda x: 100 * float(x.max())))
          .reset_index())
    schreibe_csv(qz, o / "qat_exportpruefung.csv")
    k.reg.add(ORDNER, "qat_exportpruefung.csv", "Tabelle",
              "Abgleich Keras-QAT-Modell gegen INT8-Datei auf allen 480 Validierungsbildern und Zahl der beim Export "
              "korrigierten int32-Biaswerte (Abbruchgrenzen: 1,0 pp bzw. 3 % abweichende Entscheidungen)")
    run = d["mcu"][96]["run"]
    meta = d["mcu"][96]["meta"]["8qat"]
    bed = pd.DataFrame([
        ("Chip", f"ESP32-S3 (Chiprevision {chiprevision(meta['device']['chip_revision'])}), {meta['device']['cores']} Kerne"),
        ("CPU-Takt", f"{meta['device']['cpu_mhz']} MHz"),
        ("Flash / PSRAM", f"{int(meta['device']['flash_bytes']) // 2**20} MiB / {int(meta['device']['psram_bytes']) // 2**20} MiB"),
        ("Bilder je Runde", f"{run['verification_images']} feste Verifikationsbilder (Teilmenge der Validierung)"),
        ("Aufwärmrunden / Messrunden", f"{run['warmup_rounds']} / {run['measurement_rounds']}"),
        ("Aufrufe je Konfiguration", f"{run['verification_images'] * run['measurement_rounds']}"),
        ("Tensor-Arena (Hauptvergleich)", f"{str(run['primary_arena_location']).upper()}, knapp nach TFLM-Bedarf plus feste Reserve"),
        ("Reserve der Arena", f"{run['arena_safety_margin_bytes']} Byte"),
        ("Bildquellpuffer", f"{str(run['measurement_buffer_location']).upper()} (in allen Konfigurationen)"),
        ("Eingabezeit", run["timing_definition"]["input_us"]),
        ("Inferenzzeit", run["timing_definition"]["invoke_us"]),
        ("Gesamtzeit", run["timing_definition"]["total_us"]),
        ("Kennzahl", "Median über alle Aufrufe; zusätzlich 5./95. Perzentil, Minimum, Maximum"),
        ("Speicherspitzen", run["memory_peak_scope"]),
        ("PC-Abgleich", f"Golden Vectors, FP32-Toleranz {run['fp32_equivalence_atol']}, INT8-Ausgaben direkt verglichen "
                        "(Ergebnis in pc_mcu_abgleich.csv)"),
    ], columns=["merkmal", "wert"])
    schreibe_csv(bed, o / "mcu_messbedingungen.csv")
    k.reg.add(ORDNER, "mcu_messbedingungen.csv", "Tabelle", "Messbedingungen auf dem ESP32-S3 (aus run.json und Gerätemeldung)",
              empfehlung="Tabelle in 3.4")
    k.methodik = {"split": split, "zustand_groesse": zg, "plan": plan, "int8": int8, "seed": ms,
                  "messbedingungen": bed, "kalibrierung": kz, "qat_export": qz}