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
#   06_Ergebnisse/05_Auswertung/src/k04_quantisierung.py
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
from .basis import EINGANG_DE, O_WEITERE, VERFAHREN, schreibe_csv
from .statistik import EINORDNUNG_DE, einordnen

ORDNER = f"{O_WEITERE}/03_Quantisierungseffekte"
KURZ = {"4bit_round": "R", "4bit_cut": "A"}

def definitionen(g=96):
    """(Ziel, Gruppe, Zeile, Pipeline-Datei oder None, Pipeline-Name, Vorzeichen, Bootstrap-Terme, Verfahren)."""
    k = lambda v, m: f"{g}|{v}|{m}"  # noqa: E731
    out = []
    for met in VERFAHREN:
        for e in ("4bit_round", "4bit_cut"):
            out.append(("Z2", "Eingang: 4 Bit − 8 Bit", f"{met}: {EINGANG_DE[e]} − 8 Bit", "main_effects",
                        f"8bit_minus_{e}/{met}", -1, [(1, k(e, met)), (-1, k("8bit", met))], met))
        out.append(("Z2", "Kennlinie: A − R", f"{met}: 4 Bit A − 4 Bit R", "main_effects", f"cut_minus_round/{met}", 1,
                    [(1, k("4bit_cut", met)), (-1, k("4bit_round", met))], met))
    for met in ("PTQ", "QAT"):
        for e in ("8bit", "4bit_round", "4bit_cut"):
            out.append(("Z3", "Modell: INT8 − FP32", f"{EINGANG_DE[e]}: {met} − FP32", "main_effects",
                        f"{e}/{met}_minus_FP32", 1, [(1, k(e, met)), (-1, k(e, "FP32"))], met))
    for met in ("PTQ", "QAT"):
        for e in ("4bit_round", "4bit_cut"):
            out.append(("Z4", "Wechselwirkung mit der Bittiefe", f"{met} − FP32, {EINGANG_DE[e]}", "main_effects",
                        f"interaction_{e}_x_{met.lower()}_minus_fp32", 1,
                        [(1, k(e, met)), (-1, k(e, "FP32")), (-1, k("8bit", met)), (1, k("8bit", "FP32"))], met))
        out.append(("Z4", "Wechselwirkung mit der Kennlinie", f"{met} − FP32, A − R", None, "", 1,
                    [(1, k("4bit_cut", met)), (-1, k("4bit_cut", "FP32")), (-1, k("4bit_round", met)),
                     (1, k("4bit_round", "FP32"))], met))
    for e in ("8bit", "4bit_round", "4bit_cut"):
        out.append(("QAT/PTQ", "Verfahren: QAT − PTQ", f"{EINGANG_DE[e]}: QAT − PTQ", "method_effects", f"{e}/QAT_minus_PTQ", 1,
                    [(1, k(e, "QAT")), (-1, k(e, "PTQ"))], "QAT"))
    return out

P = ["p_screw", "p_nut", "p_washer"]
D = ["pred_screw", "pred_nut", "pred_washer"]
Y = ["true_screw", "true_nut", "true_washer"]

def wechsel_und_scores(v: pd.DataFrame):
    """Entscheidungswechsel und BCE/Brier je Seed aus den regulären Testvorhersagen, danach Mittel über die Seeds."""
    v = v[v.input_variant.isin(list(EINGANG_DE))]
    wechsel, scores = [], []
    for (seed, var), g in v.groupby(["seed", "input_variant"]):
        t = {m: x.set_index("image_id").sort_index() for m, x in g.groupby("method")}
        for m, x in t.items():
            p = np.clip(x[P].to_numpy(float), 1e-7, 1 - 1e-7)
            y = x[Y].to_numpy(float)
            scores.append({"seed": seed, "bildquelle": EINGANG_DE[var], "verfahren": m,
                           "bce": float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()),
                           "brier": float(((p - y) ** 2).mean())})
        for ref, cmp in (("FP32", "PTQ"), ("FP32", "QAT"), ("PTQ", "QAT")):
            a, b = t[ref], t[cmp]
            if not a.index.equals(b.index):
                raise ValueError(f"Ungepaarte Testbilder: {var} {ref}/{cmp}")
            da, db, y = a[D].to_numpy(), b[D].to_numpy(), a[Y].to_numpy()
            ra, rb = da == y, db == y
            wechsel.append({"seed": seed, "bildquelle": EINGANG_DE[var], "referenz": ref, "verglichen": cmp,
                            "geaenderte_labelentscheidungen_prozent": 100 * float((da != db).mean()),
                            "geaenderte_zustandsvorhersagen_prozent": 100 * float((da != db).any(axis=1).mean()),
                            "richtig_zu_falsch_labelentscheidungen": int((ra & ~rb).sum()),
                            "falsch_zu_richtig_labelentscheidungen": int((~ra & rb).sum()),
                            "mittlere_wahrscheinlichkeitsaenderung":
                                float(np.abs(a[P].to_numpy(float) - b[P].to_numpy(float)).mean())})
    fl = (pd.DataFrame(wechsel).groupby(["bildquelle", "referenz", "verglichen"], sort=True)
          .mean(numeric_only=True).drop(columns="seed").reset_index())
    sc = pd.DataFrame(scores)
    pr = (sc.groupby(["bildquelle", "verfahren"], sort=True)
          .agg(test_bce_mittel=("bce", "mean"), test_bce_sd=("bce", "std"),
               brier_mittel=("brier", "mean"), brier_sd=("brier", "std")).reset_index())
    return fl, pr

def kontrasttabellen(k, groesse=96):
    s = k.daten["summary"][groesse]
    f1, em = [], []
    for ziel, gruppe, zeile, quelle, name, vz, terme, met in definitionen(groesse):
        b = k.boot.kontrast(terme, "f1")
        (lo90, hi90), (lo95, hi95) = b["ci90"], b["ci95"]
        einord = einordnen(b["ci90"], b["ci95"], k.schwelle)
        ref = {}
        if quelle is not None:
            r = s[quelle].set_index("contrast").loc[name]
            lo, hi = sorted((vz * r.ci95_low_pp, vz * r.ci95_high_pp))
            ref = {"delta_modellentwicklung_pp": vz * r.delta_pp, "ki95_unten_modellentwicklung_pp": lo,
                   "ki95_oben_modellentwicklung_pp": hi,
                   "einordnung_modellentwicklung": EINORDNUNG_DE[r.classification]}
        f1.append({"ziel": ziel, "gruppe": gruppe, "kontrast": zeile, "delta_pp": b["delta"],
                   "ki90_unten_pp": lo90, "ki90_oben_pp": hi90, "ki95_unten_pp": lo95, "ki95_oben_pp": hi95,
                   "sd_seeds_pp": b["sd_seeds"], "min_seed_pp": b["min_seed"], "max_seed_pp": b["max_seed"],
                   "seeds_positiv": b["seeds_positiv"], "seeds_negativ": b["seeds_negativ"],
                   "einordnung": einord, "relevanzschwelle_pp": k.schwelle, "quelle_intervalle": "Auswertung",
                   "pipeline_kontrast": name, "vorzeichen_gegenueber_pipeline": vz, **ref, "z_verfahren": met})
        e = k.boot.kontrast(terme, "em")
        em.append({"ziel": ziel, "gruppe": gruppe, "kontrast": zeile, "delta_pp": e["delta"], "sd_seeds_pp": e["sd_seeds"],
                   "min_seed_pp": e["min_seed"], "max_seed_pp": e["max_seed"], "seeds_positiv": e["seeds_positiv"],
                   "seeds_negativ": e["seeds_negativ"],
                   "ergaenzend_ki95_unten_pp": e["ci95"][0], "ergaenzend_ki95_oben_pp": e["ci95"][1]})
    return pd.DataFrame(f1), pd.DataFrame(em)

def run(k):
    o = k.ordner(ORDNER)
    f1, em = kontrasttabellen(k, 96)
    oeffentlich = [c for c in f1.columns if not c.startswith("z_")]
    schreibe_csv(f1[oeffentlich], o / "kontraste_makro_f1.csv")
    k.reg.add(ORDNER, "kontraste_makro_f1.csv", "Detail",
              "Gepaarte Makro-F1-Kontraste (Z2–Z4, QAT − PTQ) aus den Einzelvorhersagen mit 90-/95-%-Intervallen aus dem "
              "gekreuzten Bootstrap der Auswertung, Seed-Streuung, Vorzeichen über Seeds und Einordnung gegen die "
              "Relevanzschwelle; zum Vergleich die Werte der Modellentwicklung")
    schreibe_csv(em, o / "kontraste_exact_match.csv")
    k.reg.add(ORDNER, "kontraste_exact_match.csv", "Detail",
              "Dieselben Kontraste für die Exact-Match-Rate, deskriptiv über fünf Seeds (Mittel, SD, Spanne, Vorzeichen); "
              "Intervalle aus dem gekreuzten Bootstrap nur ergänzend")
    k.kontraste96 = f1
    schwellen = [0.5, k.schwelle, 2.0]
    emp = []
    for r in f1.itertuples(index=False):
        z = {"ziel": r.ziel, "gruppe": r.gruppe, "kontrast": r.kontrast, "delta_pp": r.delta_pp,
             "ki90_unten_pp": r.ki90_unten_pp, "ki90_oben_pp": r.ki90_oben_pp}
        for d_ in schwellen:
            z[f"einordnung_{d_:g}pp".replace(".", "_")] = einordnen((r.ki90_unten_pp, r.ki90_oben_pp),
                                                                     (r.ki95_unten_pp, r.ki95_oben_pp), d_)
        z["kleinste_schwelle_fuer_aequivalenz_pp"] = max(abs(r.ki90_unten_pp), abs(r.ki90_oben_pp))
        verschieden = r.ki95_unten_pp > 0 or r.ki95_oben_pp < 0
        z["groesste_schwelle_fuer_relevanz_pp"] = (max(r.ki90_unten_pp, -r.ki90_oben_pp, 0.0) if verschieden else 0.0)
        emp.append(z)
    emp = pd.DataFrame(emp)
    schreibe_csv(emp, o / "einordnung_je_relevanzschwelle.csv")
    k.reg.add(ORDNER, "einordnung_je_relevanzschwelle.csv", "Tabelle",
              "Einordnung der Makro-F1-Kontraste bei Relevanzschwellen von 0,5, 1 und 2 pp sowie kleinste Schwelle, ab der "
              "ein Kontrast als praktisch äquivalent gälte (größerer Betrag der 90-%-Grenzen), und größte Schwelle, bis zu "
              "der er als relevant gälte")
    k.einordnung_schwellen = emp
    fl, pr = wechsel_und_scores(k.daten["lauf"][96].vorhersagen)
    schreibe_csv(fl, o / "entscheidungswechsel.csv")
    k.reg.add(ORDNER, "entscheidungswechsel.csv", "Detail",
              "Entscheidungswechsel zwischen FP32, PTQ und QAT auf denselben Testbildern, aus den Einzelvorhersagen je Seed "
              "berechnet und über fünf Seeds gemittelt (Dutta et al. 2024)")
    schreibe_csv(pr, o / "bce_und_brier_test.csv")
    k.reg.add(ORDNER, "bce_und_brier_test.csv", "Detail",
              "Binäre Kreuzentropie und Brier-Score auf dem Test aus den Einzelvorhersagen (Mittel und SD über Seeds)")
    k.kontraste96_em = em
    k.entscheidungswechsel = fl
    k.proper = pr