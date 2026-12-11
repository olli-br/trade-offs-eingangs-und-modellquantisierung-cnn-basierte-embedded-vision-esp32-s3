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
#   06_Ergebnisse/05_Auswertung/src/k05_kreuzbetrieb.py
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
import pandas as pd
from .tabellen import zahlwort
from .basis import EINGANG_DE, O_WEITERE, VERFAHREN, anzeige, schreibe_csv
from .statistik import EINORDNUNG_DE, einordnen

ORDNER = f"{O_WEITERE}/04_Kreuzbetrieb"

def run(k):
    o = k.ordner(ORDNER)
    s = k.daten["summary"][96]["cross_input"].set_index("contrast")
    g = lambda v, m: f"96|{v}|{m}"  # noqa: E731
    richtungen = []
    for e in ("4bit_round", "4bit_cut"):
        richtungen.append((f"8 → {EINGANG_DE[e][2:]}", f"8-Bit-Modelle, {EINGANG_DE[e]}-Bilder", e, "8bit",
                           f"8bit_model_on_{e}", e))
    for e in ("4bit_round", "4bit_cut"):
        richtungen.append((f"{EINGANG_DE[e][2:]} → 8 Bit", f"{EINGANG_DE[e]}-Modelle, 8-Bit-Bilder", f"{e}_to_8bit", e,
                           f"{e}_model_on_8bit", "8bit"))
    f1, em, absolut = [], [], []
    for wechsel, gruppe, kennung, regulaer, kreuz, ziel in richtungen:
        for met in VERFAHREN:
            r = s.loc[f"robustness_loss/{kennung}/{met}"]
            rg = s.loc[f"retraining_gain/{kennung}/{met}"]
            b = k.boot.kontrast([(1, g(kreuz, met)), (-1, g(regulaer, met))], "f1")
            bg = k.boot.kontrast([(1, g(ziel, met)), (-1, g(kreuz, met))], "f1")
            f1.append({"wechsel": wechsel, "gruppe": gruppe, "verfahren": met, "richtung": "8→4" if regulaer == "8bit" else "4→8",
                       "delta_pp": b["delta"], "ki90_unten_pp": b["ci90"][0], "ki90_oben_pp": b["ci90"][1],
                       "ki95_unten_pp": b["ci95"][0], "ki95_oben_pp": b["ci95"][1],
                       "sd_seeds_pp": b["sd_seeds"], "seeds_negativ": b["seeds_negativ"],
                       "einordnung": einordnen(b["ci90"], b["ci95"], k.schwelle),
                       "eigenes_training_gewinn_pp": bg["delta"], "eigenes_training_ki95_unten_pp": bg["ci95"][0],
                       "eigenes_training_ki95_oben_pp": bg["ci95"][1],
                       "eigenes_training_einordnung": einordnen(bg["ci90"], bg["ci95"], k.schwelle),
                       "delta_modellentwicklung_pp": r.delta_pp, "einordnung_modellentwicklung": EINORDNUNG_DE[r.classification],
                       "eigenes_training_gewinn_modellentwicklung_pp": rg.delta_pp,
                       "eigenes_training_einordnung_modellentwicklung": EINORDNUNG_DE[rg.classification]})
            e = k.boot.kontrast([(1, g(kreuz, met)), (-1, g(regulaer, met))], "em")
            em.append({"wechsel": wechsel, "gruppe": gruppe, "verfahren": met, "delta_pp": e["delta"], "sd_seeds_pp": e["sd_seeds"],
                       "min_seed_pp": e["min_seed"], "max_seed_pp": e["max_seed"], "seeds_negativ": e["seeds_negativ"],
                       "ergaenzend_ki95_unten_pp": e["ci95"][0], "ergaenzend_ki95_oben_pp": e["ci95"][1]})
            for betrieb, schl in (("regulär (Trainingsbittiefe)", regulaer), ("Kreuzbetrieb", kreuz),
                                  ("eigenes Training auf Zielbittiefe", ziel)):
                a = k.boot.kontrast([(1, g(schl, met))], "f1")
                ae = k.boot.kontrast([(1, g(schl, met))], "em")
                absolut.append({"wechsel": wechsel, "verfahren": met, "betrieb": betrieb, "eingabe_schluessel": schl,
                                "makro_f1_mittel_prozent": a["delta"], "makro_f1_sd_pp": a["sd_seeds"],
                                "makro_f1_min_prozent": a["min_seed"], "makro_f1_max_prozent": a["max_seed"],
                                "exact_match_mittel_prozent": ae["delta"], "exact_match_sd_pp": ae["sd_seeds"]})
    f1, em, absolut = pd.DataFrame(f1), pd.DataFrame(em), pd.DataFrame(absolut)
    schreibe_csv(f1, o / "kreuzbetrieb_makro_f1.csv")
    k.reg.add(ORDNER, "kreuzbetrieb_makro_f1.csv", "Detail",
              "Änderung des Makro-F1-Werts im Kreuzbetrieb gegenüber dem regulären Betrieb desselben Modells und Gewinn durch "
              "eigenes Training auf der Zielbildquelle, aus den Einzelvorhersagen mit dem gekreuzten Bootstrap der Auswertung "
              "(90-/95-%-Intervalle, Einordnung), zum Vergleich die Werte der Modellentwicklung")
    schreibe_csv(em, o / "kreuzbetrieb_exact_match.csv")
    k.reg.add(ORDNER, "kreuzbetrieb_exact_match.csv", "Detail",
              "Änderung der Exact-Match-Rate im Kreuzbetrieb, deskriptiv über fünf Seeds")
    schreibe_csv(absolut, o / "kreuzbetrieb_absolutwerte.csv")
    k.reg.add(ORDNER, "kreuzbetrieb_absolutwerte.csv", "Detail",
              "Absolute Testgüte: regulärer Betrieb, Kreuzbetrieb und Modell mit eigenem Training auf der Zielbittiefe")
    kr = k.daten["mcu"][96]["kreuz"]
    quelle = {"4r": "4 Bit R", "4c": "4 Bit A", "8": "8 Bit"}
    mc = pd.DataFrame({"messung": kr.variant, "modell": kr.variant.str.split("_on").str[0].map(anzeige),
                       "bildquelle": kr.variant.str.split("_on").str[1].map(quelle), "status": kr.status, "aufrufe": kr.n,
                       "abweichende_entscheidungen": kr.pc_mcu_decision_mismatches,
                       "max_abweichung_wahrscheinlichkeit": kr.pc_mcu_max_abs_diff,
                       "gesamtzeit_median_ms": kr.total_us_median / 1000})
    schreibe_csv(mc, o / "kreuzbetrieb_esp32s3_pruefung.csv")
    k.reg.add(ORDNER, "kreuzbetrieb_esp32s3_pruefung.csv", "Detail",
              f"Technische Prüfung aller {zahlwort(len(mc))} Kreuzbetriebsfälle mit den unveränderten Modellartefakten auf dem ESP32-S3 "
              f"({k.daten['mcu'][96]['run']['verification_images']} Verifikationsbilder × "
              f"{k.daten['mcu'][96]['run']['measurement_rounds']} Runden gegen die PC-Referenz)")
    k.kreuzbetrieb = {"f1": f1, "em": em, "absolut": absolut, "mcu": mc}