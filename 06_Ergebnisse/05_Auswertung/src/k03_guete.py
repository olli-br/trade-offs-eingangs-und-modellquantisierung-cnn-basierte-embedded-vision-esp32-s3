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
#   06_Ergebnisse/05_Auswertung/src/k03_guete.py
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
from .basis import EINGAENGE, KLASSEN, KLASSEN_DE, O_WEITERE, VERFAHREN, schreibe_csv
from .statistik import t_intervall

ORDNER = f"{O_WEITERE}/02_Klassifikationsguete"

def guete_tabelle(k, groesse, schluessel=EINGAENGE):
    """Mittel, SD, Spanne und Intervalle über fünf Seeds je Eingangsvariante und Verfahren."""
    g = k.guete_je_seed
    g = g[(g.aufloesung == groesse) & (g.split == "test")]
    zeilen = []
    for schl in schluessel:
        for met in VERFAHREN:
            sub = g[(g.eingabe_schluessel == schl) & (g.verfahren == met)].sort_values("seed")
            z = {"aufloesung": groesse, "eingabe_schluessel": schl, "bildquelle": sub.bildquelle.iloc[0],
                 "verfahren": met, "n_seeds": len(sub)}
            for metrik, spalte, kurz in (("makro_f1", "makro_f1_prozent", "f1"), ("exact_match", "exact_match_prozent", "em")):
                x = sub[spalte].to_numpy()
                b = k.boot.kontrast([(1, f"{groesse}|{schl}|{met}")], kurz)
                lo, hi = t_intervall(x)
                z.update({f"{metrik}_mittel_prozent": x.mean(), f"{metrik}_sd_pp": x.std(ddof=1),
                          f"{metrik}_min_prozent": x.min(), f"{metrik}_max_prozent": x.max(),
                          f"{metrik}_ki95_szenen_seeds_unten": b["ci95"][0], f"{metrik}_ki95_szenen_seeds_oben": b["ci95"][1],
                          f"{metrik}_ki95_nur_seeds_unten": lo, f"{metrik}_ki95_nur_seeds_oben": hi})
            zeilen.append(z)
    return pd.DataFrame(zeilen)

def run(k):
    o = k.ordner(ORDNER)
    tab = guete_tabelle(k, 96)
    schreibe_csv(tab, o / "guete_hauptkonfigurationen.csv")
    k.reg.add(ORDNER, "guete_hauptkonfigurationen.csv", "Detail",
              "Test-Makro-F1 und Exact-Match-Rate der neun Hauptkonfigurationen (96 × 96): Mittelwert, SD, Minimum und "
              "Maximum über fünf Seeds; 95-%-Intervall über Testszenen und Seeds (gekreuzter Bootstrap) sowie nur über Seeds (t)")
    k.guete96 = tab
    k.guete128 = guete_tabelle(k, 128)
    schreibe_csv(k.guete128, o / "guete_128x128.csv")
    k.reg.add(ORDNER, "guete_128x128.csv", "Detail", "Wie guete_hauptkonfigurationen.csv für 128 × 128 Pixel")
    k.guete_dither = guete_tabelle(k, 96, ("4bit_dithered", "4bit_cut_dithered"))
    schreibe_csv(k.guete_dither, o / "guete_fehlerdiffusion.csv")
    k.reg.add(ORDNER, "guete_fehlerdiffusion.csv", "Detail", "Wie guete_hauptkonfigurationen.csv für die Bildquellen mit Fehlerdiffusion")
    g = k.guete_je_seed
    je_seed = g[(g.aufloesung == 96) & (g.split == "test") & (g.betrieb == "regulär") & g.eingabe_schluessel.isin(EINGAENGE)]
    zeilen = []
    for bit in EINGAENGE:
        for met in VERFAHREN:
            sub = je_seed[(je_seed.eingabe_schluessel == bit) & (je_seed.verfahren == met)]
            for c in KLASSEN:
                zeilen.append({"bildquelle": sub.bildquelle.iloc[0], "eingabe_schluessel": bit, "verfahren": met, "klasse": KLASSEN_DE[c],
                               "f1_mittel_prozent": sub[f"f1_{c}_prozent"].mean(), "f1_sd_pp": sub[f"f1_{c}_prozent"].std(ddof=1),
                               "praezision_mittel_prozent": sub[f"praezision_{c}_prozent"].mean(),
                               "recall_mittel_prozent": sub[f"recall_{c}_prozent"].mean()})
    kl = pd.DataFrame(zeilen)
    schreibe_csv(kl, o / "klassen_f1.csv")
    k.reg.add(ORDNER, "klassen_f1.csv", "Detail",
              "F1-Wert, Präzision und Recall je Objektart (Mittel über fünf Seeds) für die Fehleranalyse")
    k.klassen_f1 = kl
    nach_groesse_und_zustand(k)
    je_testszene(k)
    ohne_objekte(k)

GROESSEN = ["–", "M2", "M3", "M4", "M5"]

def _je_gruppe(v, gruppen):
    """Exact-Match-Rate je Seed und Gruppe, danach Mittel, SD, Minimum und Maximum über die Seeds."""
    je_seed = (v.groupby(gruppen + ["seed"])
               .agg(em=("exact_match", "mean"), bilder=("bild_id", "nunique"), szenen=("szene", "nunique"))
               .reset_index())
    je_seed["em"] *= 100
    return (je_seed.groupby(gruppen)
            .agg(bilder=("bilder", "first"), szenen=("szenen", "first"), exact_match_mittel_prozent=("em", "mean"),
                 exact_match_sd_pp=("em", "std"), exact_match_min_prozent=("em", "min"),
                 exact_match_max_prozent=("em", "max"), n_seeds=("seed", "nunique"))
            .reset_index())

def nach_groesse_und_zustand(k):
    """Deskriptive Fehleranalyse: Exact-Match-Rate je Nenngröße und je Belegungszustand und Nenngröße (Test)."""
    o = k.ordner(ORDNER)
    v = k.vorhersagen
    v = v[(v.betrieb == "regulär")].merge(k.bildliste[["bild_id", "nenngroesse", "szene"]], on="bild_id", how="left")
    if v.nenngroesse.isna().any():
        raise ValueError("Nenngröße fehlt für einzelne Testbilder")
    g = _je_gruppe(v, ["aufloesung", "eingabe_schluessel", "bildquelle", "verfahren", "nenngroesse"])
    g["nenngroesse"] = pd.Categorical(g.nenngroesse, GROESSEN, ordered=True)
    g = g.sort_values(["aufloesung", "eingabe_schluessel", "verfahren", "nenngroesse"])
    schreibe_csv(g, o / "exact_match_je_nenngroesse.csv")
    k.reg.add(ORDNER, "exact_match_je_nenngroesse.csv", "Detail",
              "Exact-Match-Rate je Nenngröße (Test, 96 × 96 und 128 × 128, mit und ohne Fehlerdiffusion): Mittel, SD, "
              "Minimum und Maximum über fünf Seeds; Zahl der Bilder und Szenen je Nenngröße")
    z = _je_gruppe(v[(v.aufloesung == 96) & v.eingabe_schluessel.isin(EINGAENGE)],
                   ["eingabe_schluessel", "bildquelle", "verfahren", "belegungszustand", "nenngroesse"])
    z["nenngroesse"] = pd.Categorical(z.nenngroesse, GROESSEN, ordered=True)
    z = z.sort_values(["belegungszustand", "nenngroesse", "eingabe_schluessel", "verfahren"])
    schreibe_csv(z, o / "exact_match_je_zustand_und_nenngroesse.csv")
    k.reg.add(ORDNER, "exact_match_je_zustand_und_nenngroesse.csv", "Detail",
              "Exact-Match-Rate je Belegungszustand und Nenngröße (Test, 96 × 96, neun Hauptkonfigurationen); "
              "jede Kombination mit Objekten umfasst genau eine Testszene mit 15 Bildern")
    k.guete_groesse = {"groesse": g, "zustand_groesse": z}

TEILE_DE = {"schraube": "Schraube", "mutter": "Mutter", "unterlegscheibe": "Scheibe"}

def _fehlerart(wahr: str, vorh: str) -> str:
    """Beschreibt eine falsche Zustandsvorhersage, z. B. S101 -> S111 als 'Mutter zusätzlich'."""
    teile = list(TEILE_DE.values())
    fehlt = [teile[i] for i in range(3) if wahr[1 + i] == "1" and vorh[1 + i] == "0"]
    extra = [teile[i] for i in range(3) if wahr[1 + i] == "0" and vorh[1 + i] == "1"]
    text = []
    if fehlt:
        text.append(" und ".join(fehlt) + " übersehen")
    if extra:
        text.append(" und ".join(extra) + " zusätzlich")
    return ", ".join(text)

def je_testszene(k):
    """Fehler je Testszene (unabhängige Einheit des Bootstraps) und nach Lichtprofil und Kamerawinkel (deskriptiv)."""
    o = k.ordner(ORDNER)
    v = k.vorhersagen
    v = v[(v.betrieb == "regulär") & (v.aufloesung == 96) & v.eingabe_schluessel.isin(EINGAENGE)]
    v = v.merge(k.bildliste[["bild_id", "nenngroesse", "szene", "platzierung", "kamerawinkel_grad", "lichtprofil"]],
                on="bild_id", how="left")
    v = v.assign(fehler=100 * (1 - v.exact_match),
                 einheit=np.where(v.belegungszustand == "S000", v.aufnahmegruppe, v.szene),
                 gruppe=np.where(v.verfahren == "PTQ", "PTQ", "FP32/QAT"))
    zeilen = []
    for (einheit, zust), x in v.groupby(["einheit", "belegungszustand"], sort=False):
        z = {"testeinheit": einheit, "belegungszustand": zust, "nenngroesse": x.nenngroesse.iloc[0],
             "platzierung": x.platzierung.iloc[0], "bilder": x.bild_id.nunique()}
        for (schl, verf), y in x.groupby(["eingabe_schluessel", "verfahren"]):
            z[f"fehler_{schl}_{verf}_prozent"] = y.fehler.mean()
        fq = x[x.gruppe == "FP32/QAT"]
        z["fehler_fp32_qat_prozent"] = fq.fehler.mean()
        z["fehler_ptq_prozent"] = x[x.gruppe == "PTQ"].fehler.mean()
        falsch = fq[fq.exact_match == 0]
        if len(falsch):
            vz = ("S" + falsch.entscheidung_screw.astype(int).astype(str) + falsch.entscheidung_nut.astype(int).astype(str)
                  + falsch.entscheidung_washer.astype(int).astype(str))
            haeufig = vz.value_counts()
            z["haeufigste_fehlvorhersage"] = haeufig.index[0]
            z["haeufigste_fehlart"] = _fehlerart(zust, haeufig.index[0])
            z["anteil_haeufigste_fehlart_prozent"] = 100 * haeufig.iloc[0] / len(falsch)
            je_licht = fq.groupby("lichtprofil").fehler.mean()
            je_winkel = fq.groupby("kamerawinkel_grad").fehler.mean()
            z["lichtprofil_mit_meisten_fehlern"] = je_licht.idxmax()
            z["fehler_bei_diesem_licht_prozent"] = je_licht.max()
            z["kamerawinkel_mit_meisten_fehlern_grad"] = je_winkel.idxmax()
        zeilen.append(z)
    t = pd.DataFrame(zeilen).sort_values("fehler_fp32_qat_prozent", ascending=False, kind="stable").reset_index(drop=True)
    schreibe_csv(t, o / "fehler_je_testszene.csv")
    k.reg.add(ORDNER, "fehler_je_testszene.csv", "Detail",
              "Fehlerrate (1 − Exact Match) je Testeinheit (Szene bzw. Aufnahmegruppe ohne Objekte) für alle neun "
              "Hauptkonfigurationen, Mittel über fünf Seeds; häufigste falsche Zustandsvorhersage unter FP32 und QAT, "
              "Lichtprofil und Kamerawinkel mit den meisten Fehlern")
    bed = []
    for merkmal, spalte in (("Lichtprofil", "lichtprofil"), ("Kamerawinkel", "kamerawinkel_grad")):
        for wert, x in v.groupby(spalte):
            bed.append({"merkmal": merkmal, "wert": wert, "bilder": x.bild_id.nunique(),
                        "fehler_fp32_qat_alle_prozent": x[x.gruppe == "FP32/QAT"].fehler.mean(),
                        "fehler_fp32_qat_m2_prozent": x[(x.gruppe == "FP32/QAT") & (x.nenngroesse == "M2")].fehler.mean(),
                        "fehler_fp32_qat_m3_bis_m5_prozent":
                            x[(x.gruppe == "FP32/QAT") & x.nenngroesse.isin(["M3", "M4", "M5"])].fehler.mean(),
                        "fehler_ptq_alle_prozent": x[x.gruppe == "PTQ"].fehler.mean()})
    b = pd.DataFrame(bed)
    schreibe_csv(b, o / "fehler_nach_licht_und_kamerawinkel.csv")
    k.reg.add(ORDNER, "fehler_nach_licht_und_kamerawinkel.csv", "Detail",
              "Fehlerrate je Lichtprofil und Kamerawinkel (Test, 96 × 96), getrennt für FP32/QAT und PTQ sowie für M2 und "
              "M3 bis M5; beschreibend, da jede Szene jedes Lichtprofil nur dreimal enthält")
    k.fehler_szenen = {"szenen": t, "bedingungen": b}

def ohne_objekte(k):
    """Ausgaben auf den Testbildern ohne Objekte (S000): Logit-Median je Objektart und Zahl falsch positiver Entscheidungen.

    Beschreibend über alle fünf Seeds (60 Bilder je Seed). Logit = ln(p / (1 − p)) mit p auf [1e-7, 1 − 1e-7] begrenzt,
    sodass gesättigte Ausgaben bei etwa ±16,1 liegen."""
    o = k.ordner(ORDNER)
    v = k.vorhersagen
    v = v[(v.betrieb == "regulär") & (v.aufloesung == 96) & (v.belegungszustand == "S000")]
    zeilen = []
    for (schl, quelle, verf), x in v.groupby(["eingabe_schluessel", "bildquelle", "verfahren"], sort=False):
        z = {"eingabe_schluessel": schl, "bildquelle": quelle, "verfahren": verf, "entscheidungen_je_objektart": len(x)}
        for kl in KLASSEN:
            p = x[f"wahrscheinlichkeit_{kl}"].clip(1e-7, 1 - 1e-7)
            z[f"logit_median_{kl}"] = float(np.median(np.log(p / (1 - p))))
            z[f"falsch_positiv_{kl}"] = int((x[f"entscheidung_{kl}"] == 1).sum())
        zeilen.append(z)
    t = pd.DataFrame(zeilen)
    schreibe_csv(t, o / "ausgaben_ohne_objekte.csv")
    k.reg.add(ORDNER, "ausgaben_ohne_objekte.csv", "Detail",
              "Testbilder ohne Objekte (96 × 96, alle Seeds, auch mit Fehlerdiffusion): Median der Ausgabe als Logit und Zahl "
              "falsch positiver Entscheidungen je Objektart und Konfiguration")
    k.ohne_objekte = t