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
#   06_Ergebnisse/05_Auswertung/src/k08_zusatzversuche.py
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
from .basis import (DITHER_DE, EINGAENGE, EINGANG_DE, O_WEITERE, QAT_VARIANTEN, VARIANTEN, VERFAHREN,
                    anzeige, fail, schreibe_csv)
from .k03_guete import guete_tabelle
from .k04_quantisierung import kontrasttabellen
from .statistik import EINORDNUNG_DE, einordnen

BASIS = f"{O_WEITERE}/07_Zusatzversuche"
KIB = 1024.0

def run(k):
    aufloesung(k)
    fehlerdiffusion(k)
    sram(k)
    dauertest(k)
    perzentil(k)
    ptq_diagnose(k)

def _pixelverhaeltnis(k) -> float:
    a, b = k.daten["mcu"][96]["run"]["resolution"], k.daten["mcu"][128]["run"]["resolution"]
    return (int(b[0]) * int(b[1])) / (int(a[0]) * int(a[1]))

def aufloesung(k):
    ordner = f"{BASIS}/01_Aufloesung_128x128"
    o = k.ordner(ordner)
    g128 = guete_tabelle(k, 128)

    zeilen = []
    for bit in EINGAENGE:
        for met in VERFAHREN:
            terme = [(1, f"128|{bit}|{met}"), (-1, f"96|{bit}|{met}")]
            f = k.boot.kontrast(terme, "f1")
            e = k.boot.kontrast(terme, "em")
            zeilen.append({"vergleich": "128 × 128 − 96 × 96", "gruppe": f"128 − 96 Pixel, {EINGANG_DE[bit]}",
                           "konfiguration": f"{met}", "bildquelle": EINGANG_DE[bit], "verfahren": met,
                           "delta_pp": f["delta"], "ki90_unten_pp": f["ci90"][0], "ki90_oben_pp": f["ci90"][1],
                           "ki95_unten_pp": f["ci95"][0], "ki95_oben_pp": f["ci95"][1], "sd_seeds_pp": f["sd_seeds"],
                           "seeds_positiv": f["seeds_positiv"], "einordnung": einordnen(f["ci90"], f["ci95"], k.schwelle),
                           "exact_match_delta_pp": e["delta"], "exact_match_sd_pp": e["sd_seeds"]})
    for bit in ("4bit_round", "4bit_cut"):
      for met in VERFAHREN:
        terme = [(1, f"128|{bit}|{met}"), (-1, f"96|8bit|{met}")]
        f = k.boot.kontrast(terme, "f1")
        e = k.boot.kontrast(terme, "em")
        zeilen.append({"vergleich": f"128 × 128, {EINGANG_DE[bit]} − 96 × 96, 8 Bit",
                       "gruppe": f"128 Pixel/{EINGANG_DE[bit]} − 96 Pixel/8 Bit",
                       "konfiguration": met, "bildquelle": f"128/{EINGANG_DE[bit]} gegen 96/8 Bit", "verfahren": met,
                       "delta_pp": f["delta"], "ki90_unten_pp": f["ci90"][0], "ki90_oben_pp": f["ci90"][1],
                       "ki95_unten_pp": f["ci95"][0], "ki95_oben_pp": f["ci95"][1], "sd_seeds_pp": f["sd_seeds"],
                       "seeds_positiv": f["seeds_positiv"], "einordnung": einordnen(f["ci90"], f["ci95"], k.schwelle),
                       "exact_match_delta_pp": e["delta"], "exact_match_sd_pp": e["sd_seeds"]})
    vg = pd.DataFrame(zeilen)
    schreibe_csv(vg, o / "vergleich_128_zu_96.csv")
    k.reg.add(ordner, "vergleich_128_zu_96.csv", "Detail",
              "Gepaarte Makro-F1-Differenzen 128 × 128 minus 96 × 96 (gleiche Seeds und Testbilder, gekreuzter Bootstrap) "
              "und Vergleich bei fast gleich großem Quellpuffer (128 × 128 mit 4 Bit R oder A = 8192 B gegen 96 × 96 mit 8 Bit = 9216 B)")

    # Quantisierungseffekte bei 128 × 128 neben 96 × 96
    q96, _ = kontrasttabellen(k, 96)
    q128, _ = kontrasttabellen(k, 128)
    qv = pd.DataFrame({"ziel": q96.ziel, "gruppe": q96.gruppe, "kontrast": q96.kontrast,
                       "delta_96_pp": q96.delta_pp, "einordnung_96": q96.einordnung,
                       "delta_128_pp": q128.delta_pp, "ki95_unten_128_pp": q128.ki95_unten_pp,
                       "ki95_oben_128_pp": q128.ki95_oben_pp, "ki90_unten_128_pp": q128.ki90_unten_pp,
                       "ki90_oben_128_pp": q128.ki90_oben_pp, "einordnung_128": q128.einordnung})
    schreibe_csv(qv, o / "quantisierungseffekte_96_und_128.csv")
    k.reg.add(ordner, "quantisierungseffekte_96_und_128.csv", "Detail",
              "Z2–Z4-Kontraste bei 96 × 96 und 128 × 128 nebeneinander")
    m96 = k.daten["mcu"][96]["haupt"].set_index("variant")
    m128 = k.daten["mcu"][128]["haupt"].set_index("variant")
    sram_frei = int(k.daten["mcu"][96]["sram"].internal_free_after_buffers.iloc[0]) if k.daten["mcu"][96]["sram"] is not None else np.nan
    rs = []
    for v in VARIANTEN:
        a, b = m96.loc[v], m128.loc[v]
        rs.append({"konfiguration": anzeige(v), "gesamtzeit_96_ms": a.total_us_median / 1000,
                   "gesamtzeit_128_ms": b.total_us_median / 1000, "zeitfaktor": b.total_us_median / a.total_us_median,
                   "arena_96_kib": a.arena_used_bytes / KIB, "arena_128_kib": b.arena_used_bytes / KIB,
                   "arenafaktor": b.arena_used_bytes / a.arena_used_bytes,
                   "arena_reserviert_128_bytes": b.arena_reserved_bytes,
                   "quellpuffer_96_bytes": a.source_buffer_bytes, "quellpuffer_128_bytes": b.source_buffer_bytes,
                   "modelldatei_96_bytes": a.model_bytes, "modelldatei_128_bytes": b.model_bytes,
                   "interner_sram_frei_96_sram_messung_bytes": sram_frei})
    rs = pd.DataFrame(rs)
    schreibe_csv(rs, o / "ressourcen_128_zu_96.csv")
    k.reg.add(ordner, "ressourcen_128_zu_96.csv", "Detail",
              "Gesamtzeit, Arena, Quellpuffer und Modelldatei bei 128 × 128 gegenüber 96 × 96 (MCU-Seed, PSRAM); "
              "Pixelverhältnis "
              + f"{_pixelverhaeltnis(k):.2f}".replace(".", ",")
              + ". Zum Vergleich der in der 96 × 96-SRAM-Messung vor dem Anlegen der Arena freie interne Speicher.")

    k.aufloesung = {"guete128": g128, "vergleich": vg, "ressourcen": rs, "effekte": qv}

def fehlerdiffusion(k):
    """Fehlerdiffusion vor beiden 4-Bit-Kennlinien: Kontraste aus dem Zusatzlauf, Absolutwerte, MCU-Prüfung."""
    ordner = f"{BASIS}/02_Fehlerdiffusion"
    o = k.ordner(ordner)
    de = k.daten["dither"]["kontraste"].set_index("contrast")
    defs = []
    for met in VERFAHREN:
        defs += [(f"round_dithering_minus_round/{met}", "4 Bit R: mit − ohne Fehlerdiffusion", met,
                  [(1, f"96|4bit_dithered|{met}"), (-1, f"96|4bit_round|{met}")]),
                 (f"cut_dithering_minus_cut/{met}", "4 Bit A: mit − ohne Fehlerdiffusion", met,
                  [(1, f"96|4bit_cut_dithered|{met}"), (-1, f"96|4bit_cut|{met}")]),
                 (f"cut_dithering_minus_round_dithering/{met}", "mit Fehlerdiffusion: A − R", met,
                  [(1, f"96|4bit_cut_dithered|{met}"), (-1, f"96|4bit_dithered|{met}")])]
    zeilen = []
    for name, gruppe, met, terme in defs:
        r = de.loc[name]
        f = k.boot.kontrast(terme, "f1")
        e = k.boot.kontrast(terme, "em")
        zeilen.append({"gruppe": gruppe, "verfahren": met, "delta_pp": f["delta"],
                       "ki90_unten_pp": f["ci90"][0], "ki90_oben_pp": f["ci90"][1], "ki95_unten_pp": f["ci95"][0],
                       "ki95_oben_pp": f["ci95"][1], "einordnung": einordnen(f["ci90"], f["ci95"], k.schwelle),
                       "delta_modellentwicklung_pp": r.delta_macro_f1_pp,
                       "einordnung_modellentwicklung": EINORDNUNG_DE[r.einordnung], "seeds_positiv": f["seeds_positiv"],
                       "exact_match_delta_pp": e["delta"], "exact_match_sd_pp": e["sd_seeds"], "pipeline_kontrast": name})
    fd = pd.DataFrame(zeilen)
    reihe = {g: i for i, g in enumerate(dict.fromkeys(fd.gruppe))}
    fd = fd.sort_values(["gruppe", "verfahren"], key=lambda c: c.map(reihe) if c.name == "gruppe" else c.map(
        {m: i for i, m in enumerate(VERFAHREN)})).reset_index(drop=True)
    schreibe_csv(fd, o / "kontraste_fehlerdiffusion.csv")
    k.reg.add(ordner, "kontraste_fehlerdiffusion.csv", "Detail",
              "Floyd-Steinberg-Fehlerdiffusion vor der 4-Bit-Quantisierung (Rundung und Abschneiden) gegenüber derselben "
              "Kennlinie ohne Fehlerdiffusion und beide Kennlinien mit Fehlerdiffusion gegeneinander (gleiches Verfahren; "
              "Makro-F1 mit Intervallen aus dem gekreuzten Bootstrap der Auswertung, zum Vergleich die Werte der Modellentwicklung, "
              "Exact Match deskriptiv)")
    ab = pd.concat([k.guete96, k.guete_dither], ignore_index=True)
    ab["bildquelle"] = ab.eingabe_schluessel.map({**EINGANG_DE, **DITHER_DE})
    schreibe_csv(ab, o / "guete_mit_fehlerdiffusion.csv")
    k.reg.add(ordner, "guete_mit_fehlerdiffusion.csv", "Detail",
              "Absolute Testgüte (fünf Seeds) für 8 Bit, 4 Bit R/A ohne und mit Fehlerdiffusion")
    m = k.daten["mcu"]["dither"]["haupt"]
    mc = pd.DataFrame({"messung": m.variant, "status": m.status, "aufrufe": m.n,
                       "abweichende_entscheidungen": m.pc_mcu_decision_mismatches,
                       "max_abweichung_wahrscheinlichkeit": m.pc_mcu_max_abs_diff,
                       "eingabe_median_ms": m.input_us_median / 1000, "gesamtzeit_median_ms": m.total_us_median / 1000,
                       "bildquellpuffer_bytes": m.source_buffer_bytes})
    schreibe_csv(mc, o / "fehlerdiffusion_esp32s3.csv")
    k.reg.add(ordner, "fehlerdiffusion_esp32s3.csv", "Detail",
              "Modelle mit Fehlerdiffusion auf dem ESP32-S3 (Messseed): PC-Abgleich, Eingabebereitstellung und Gesamtzeit")
    k.fehlerdiffusion = {"kontraste": fd, "guete": ab, "mcu": mc}

def sram(k):
    ordner = f"{BASIS}/03_Arena_SRAM_PSRAM"
    o = k.ordner(ordner)
    m = k.daten["mcu"][96]
    if m["sram"] is None:
        return
    h = m["haupt"].set_index("variant")
    zeilen = []
    for r in m["sram"].itertuples(index=False):
        basis = r.variant.replace("_sram", "")
        p = h.loc[basis]
        zeilen.append({"konfiguration": anzeige(basis), "status": r.status,
                       "gesamtzeit_psram_ms": p.total_us_median / 1000, "gesamtzeit_sram_ms": r.total_us_median / 1000,
                       "inferenz_psram_ms": p.invoke_us_median / 1000, "inferenz_sram_ms": r.invoke_us_median / 1000,
                       "verkuerzung_gesamt_prozent": 100 * (1 - r.total_us_median / p.total_us_median),
                       "verkuerzung_gesamt_ms": (p.total_us_median - r.total_us_median) / 1000,
                       "arena_genutzt_sram_bytes": r.arena_used_bytes, "arena_reserviert_sram_bytes": r.arena_reserved_bytes,
                       "heap_spitze_intern_sram_bytes": r.internal_peak_used,
                       "intern_frei_vor_arena_bytes": r.internal_free_after_buffers,
                       # gemessen: kleinster freier interner Heap nach Aufbau von Modell, Interpreter und Arena
                       "intern_rest_nach_arena_bytes": int(m["meta"][r.variant]["memory"]["internal_min_free"]),
                       "abweichende_entscheidungen": r.pc_mcu_decision_mismatches})
    df = pd.DataFrame(zeilen)
    schreibe_csv(df, o / "arena_sram_psram.csv")
    k.reg.add(ordner, "arena_sram_psram.csv", "Detail",
              "Dieselben sechs INT8-Artefakte mit Tensor-Arena im internen SRAM statt im PSRAM: Zeiten, Verkürzung, "
              "Arena und kleinster gemessener freier interner Speicher nach Aufbau von Modell, Interpreter und Arena "
              "(Bildquellpuffer weiterhin im PSRAM)")
    k.sram = df

def dauertest(k):
    """30-Minuten-Inferenz-Dauertests mit gespeicherten Verifikationsbildern (QAT je Bildquelle, PSRAM, SRAM, 128 × 128)."""
    ordner = f"{BASIS}/04_Dauertest"
    o = k.ordner(ordner)
    zeilen = []
    for groesse, liste in ((96, k.daten["mcu"][96]["dauertest"]), (128, k.daten["mcu"][128]["dauertest"])):
        for s in liste:
            v = s["variant"]
            zeilen.append({"aufloesung": groesse, "variante": v, "konfiguration": anzeige(v),
                           "arena_ort": "SRAM" if v.endswith("_sram") else "PSRAM",
                           "bestanden": bool(s["passed"]), "dauer_s": s["actual_elapsed_us"] / 1e6, "zyklen": s["cycles"],
                           "fehlerereignisse": len(s["error_events"]), "bootvorgaenge": s["boot_events"],
                           "statuszeilen": s["heartbeat_count"],
                           "mittlere_zyklusdauer_ms": s["actual_elapsed_us"] / 1000 / s["cycles"]})
    df = pd.DataFrame(zeilen)
    reihe = {v: i for i, v in enumerate(VARIANTEN)}
    df["_o"] = df.aufloesung * 1000 + df.arena_ort.eq("SRAM").astype(int) * 100 + df.variante.str.split("_").str[0].map(reihe)
    df = df.sort_values("_o").drop(columns="_o").reset_index(drop=True)
    schreibe_csv(df, o / "dauertest.csv")
    k.reg.add(ordner, "dauertest.csv", "Detail",
              "30-Minuten-Inferenz-Dauertests mit den 24 gespeicherten Verifikationsbildern: je Bildquelle die anhand der "
              f"Validierungsdaten bevorzugte INT8-Konfiguration ({k.daten['summary'][96]['int8']['selected_int8_method']}), "
              "Arena im PSRAM und im SRAM sowie bei 128 × 128. "
              "Fehler = fehlgeschlagener Aufruf oder nicht endliche Ausgabe.")
    k.dauertest = df

def perzentil(k):
    ordner = f"{BASIS}/05_Perzentilanalyse"
    o = k.ordner(ordner)
    b = k.daten["perzentil"]["bilder"]
    tv = b[b.split.isin(["training", "validation"])]
    bereiche = k.daten["perzentil"]["bereiche"]
    namen = {"aktuell": "fest 0–255, Rundung (R)", "abschneiden": "fest 0–255, Abschneiden (A)",
             "global_p1": "global P1–P99", "global_p05": "global P0,5–P99,5", "bild_p1": "je Bild P1–P99"}
    grenzen = {"aktuell": (0, 255), "abschneiden": (0, 255)}
    stufenweite = {"abschneiden": 16.0}         # q = x >> 4: 16 Grauwerte je Stufe statt 255/15
    for kurz, schl in (("global_p1", "p1_p99"), ("global_p05", "p05_p995")):
        r = bereiche[(bereiche.gruppe == "alle") & (bereiche.methode == schl)].iloc[0]
        grenzen[kurz] = (int(r.lo), int(r.hi))
    zeilen = []
    for m, name in namen.items():
        mit = tv[tv.anzahl_teile > 0]
        zeilen.append({"intervall": name,
                       "grenzen": f"{grenzen[m][0]}–{grenzen[m][1]}" if m in grenzen else "bildabhängig",
                       "stufenweite_grauwerte": stufenweite.get(m, (grenzen[m][1] - grenzen[m][0]) / 15) if m in grenzen else np.nan,
                       "genutzte_stufen_mittel": tv[f"stufen_{m}"].mean(), "genutzte_stufen_median": tv[f"stufen_{m}"].median(),
                       "rmse_rueckabbildung_grauwerte": tv[f"rmse_{m}"].mean(),
                       "rmse_netzeingabe_grauwerte": tv[f"rmse_eingang_{m}"].mean(),
                       "abgeschnitten_dunkel_prozent": 100 * tv[f"clip_unten_{m}"].mean(),
                       "abgeschnitten_hell_prozent": 100 * tv[f"clip_oben_{m}"].mean(),
                       "abgeschnitten_szenen_mit_bauteilen_prozent": 100 * (mit[f"clip_unten_{m}"] + mit[f"clip_oben_{m}"]).mean(),
                       "abgeschnitten_hell_max_bild_prozent": 100 * tv[f"clip_oben_{m}"].max(),
                       "anderer_code_als_rundung_prozent": 100 * tv.anteil_anderer_code_abschneiden.mean()
                       if m == "abschneiden" else (0.0 if m == "aktuell" else np.nan),
                       "pixel_bei_0_oder_255_prozent": 100 * tv.anteil_0_oder_255.mean() if m == "aktuell" else np.nan,
                       "n_bilder": len(tv)})
    df = pd.DataFrame(zeilen)
    schreibe_csv(df, o / "perzentil_vergleich.csv")
    k.reg.add(ordner, "perzentil_vergleich.csv", "Detail",
              "Fester Bereich 0–255 (Rundung R mit Rückabbildung 17q und Abschneiden A mit Rückabbildung 16q + 8) gegenüber "
              "Perzentilbereichen (Grenzen aus den Trainingsbildern; Kennzahlen über Trainings- und Validierungsbilder): "
              "Stufenweite, genutzte Stufen, RMSE, begrenzte Pixel, Pixel mit anderem Code als bei R und Pixel bei 0 oder 255")
    teile = (tv.groupby("anzahl_teile").apply(lambda x: pd.Series({
        "n_bilder": len(x), "p1_p99_abgeschnitten_prozent": 100 * (x.clip_unten_global_p1 + x.clip_oben_global_p1).mean(),
        "p05_p995_abgeschnitten_prozent": 100 * (x.clip_unten_global_p05 + x.clip_oben_global_p05).mean()}),
        include_groups=False).reset_index())
    schreibe_csv(teile, o / "perzentil_abgeschnitten_nach_bauteilzahl.csv")
    k.reg.add(ordner, "perzentil_abgeschnitten_nach_bauteilzahl.csv", "Detail",
              "Abgeschnittene Pixel nach Zahl der Bauteile im Bild (Trainings- und Validierungsbilder, globale Perzentilgrenzen)")
    stufen = (tv.groupby("anzahl_teile").apply(lambda x: pd.Series({
        "n_bilder": len(x), "genutzte_stufen_r_mittel": x.stufen_aktuell.mean(),
        "genutzte_stufen_a_mittel": x.stufen_abschneiden.mean(),
        "genutzte_stufen_r_min": x.stufen_aktuell.min(), "genutzte_stufen_r_max": x.stufen_aktuell.max(),
        "anderer_code_als_rundung_prozent": 100 * x.anteil_anderer_code_abschneiden.mean()}),
        include_groups=False).reset_index())
    schreibe_csv(stufen, o / "genutzte_stufen_nach_bauteilzahl.csv")
    k.reg.add(ordner, "genutzte_stufen_nach_bauteilzahl.csv", "Detail",
              "Genutzte 4-Bit-Stufen je Bild bei Rundung (R) und Abschneiden (A) im festen Wertebereich nach Zahl der "
              "Bauteile im Bild (0 = ohne Objekte), Trainings- und Validierungsbilder")
    k.perzentil = {"vergleich": df, "teile": teile, "stufen": stufen}

def ptq_diagnose(k):
    """Diagnose der PTQ-Verluste bei 4 Bit (ein Seed, nur Validierung): Reproduktion, Kalibrierumfang, Randpixel."""
    ordner = f"{BASIS}/06_PTQ_Diagnose"
    o = k.ordner(ordner)
    d = k.daten["ptq_diagnose"]
    v = d["vergleich"].copy().set_index(["variant", "calibration"])
    seed = int(d["konfig"]["seed"])
    val = k.daten["lauf"][96].validierung
    val = val[val.seed == seed]
    teile = []
    for e in ("4bit_round", "4bit_cut"):
        for met, kennung in (("FP32", "hauptlauf_fp32"), ("PTQ", "hauptlauf_ptq")):
            teile.append((e, kennung, val[(val.input_variant == e) & (val.method == met)]))
        for kennung, x in d["vorhersagen"][d["vorhersagen"].input_variant == e].groupby("calibration", sort=False):
            teile.append((e, kennung, x))
    namen = {"hauptlauf_fp32": "FP32 (Hauptlauf)", "hauptlauf_ptq": "PTQ (Hauptlauf)",
             "320_mit_randpixeln": "PTQ, 320 Kalibrierbilder mit Randpixeln (wie Hauptlauf)",
             "320_ohne_randpixel": "PTQ, 320 Kalibrierbilder ohne Randpixel",
             "640_mit_randpixeln": "PTQ, 640 Kalibrierbilder mit Randpixeln"}
    zeilen = []
    for e, kennung, x in teile:
        if len(x) != 480:
            fail(f"PTQ-Diagnose: {e}/{kennung} enthält {len(x)} statt 480 Validierungsbilder")
        f1s, z = [], {}
        for c, de in (("screw", "schraube"), ("nut", "mutter"), ("washer", "unterlegscheibe")):
            y, pr_ = x[f"true_{c}"].to_numpy(), x[f"pred_{c}"].to_numpy()
            tp, fp, fn = int(((y == 1) & (pr_ == 1)).sum()), int(((y == 0) & (pr_ == 1)).sum()), int(((y == 1) & (pr_ == 0)).sum())
            f1s.append(2 * tp / (2 * tp + fp + fn))
            z[f"f1_{de}_prozent"], z[f"fp_{de}"], z[f"fn_{de}"] = 100 * f1s[-1], fp, fn
        p_ = np.clip(x[["p_screw", "p_nut", "p_washer"]].to_numpy(float), 1e-7, 1 - 1e-7)
        y_ = x[["true_screw", "true_nut", "true_washer"]].to_numpy(float)
        ein = v.loc[(e, kennung)] if (e, kennung) in v.index else None
        zeilen.append({"bildquelle": EINGANG_DE[e], "export": namen[kennung], "kennung": kennung, "bilder": len(x),
                       "makro_f1_prozent": 100 * float(np.mean(f1s)), "exact_match_prozent": 100 * float(x.exact_match.mean()),
                       "f1_unterlegscheibe_prozent": z["f1_unterlegscheibe_prozent"], "fp_unterlegscheibe": z["fp_unterlegscheibe"],
                       "fn_unterlegscheibe": z["fn_unterlegscheibe"], "fp_mutter": z["fp_mutter"], "fn_mutter": z["fn_mutter"],
                       "fp_schraube": z["fp_schraube"],
                       "bce": float(-(y_ * np.log(p_) + (1 - y_) * np.log(1 - p_)).mean()),
                       "eingang_skala": None if ein is None else ein.input_scale,
                       "eingang_nullpunkt": None if ein is None else ein.input_zero_point,
                       "makro_f1_modellentwicklung_prozent": None if ein is None else ein.macro_f1_pct})
    t = pd.DataFrame(zeilen)
    abw = []
    for e in ("4bit_round", "4bit_cut"):
        a = val[(val.input_variant == e) & (val.method == "PTQ")].set_index("image_id").sort_index()
        b = d["vorhersagen"][(d["vorhersagen"].input_variant == e)
                             & (d["vorhersagen"].calibration == "320_mit_randpixeln")].set_index("image_id").sort_index()
        abw.append(float(np.abs(a[["p_screw", "p_nut", "p_washer"]].to_numpy(float)
                                - b.loc[a.index, ["p_screw", "p_nut", "p_washer"]].to_numpy(float)).max()))
    k.ptq_reproduktion_ptq_max = max(abw)
    schreibe_csv(t, o / "ptq_diagnose_validierung.csv")
    k.reg.add(ordner, "ptq_diagnose_validierung.csv", "Detail",
              f"PTQ-Diagnose (Seed {d['konfig']['seed']}, 480 Validierungsbilder, keine Testdaten): FP32 und PTQ des "
              "Hauptlaufs sowie PTQ-Exporte mit 320 oder 640 Kalibrierbildern, mit und ohne künstliche Randpixel, aus den "
              "Einzelvorhersagen berechnet: Makro-F1, Exact Match, Fehlentscheidungen je Objektart, BCE")
    r = d["reproduktion"]
    schreibe_csv(r, o / "ptq_diagnose_reproduktion.csv")
    k.reg.add(ordner, "ptq_diagnose_reproduktion.csv", "Detail",
              "Abweichung der neu erzeugten Modelle von den Modellen des Hauptlaufs (Wahrscheinlichkeiten, Entscheidungen)")
    sk = d["skalen"]
    sk = (sk[sk.comparison_status == "matched"].groupby(["variant", "calibration"])
          .apply(lambda x: pd.Series({"tensoren": len(x), "tensoren_ueber_10_prozent": int((x.relative_scale_change_pct.abs() > 10).sum()),
                                      "max_aenderung_prozent": float(x.relative_scale_change_pct.abs().max())}),
                 include_groups=False).reset_index())
    schreibe_csv(sk, o / "ptq_diagnose_skalen.csv")
    k.reg.add(ordner, "ptq_diagnose_skalen.csv", "Detail",
              "Änderung der Tensorskalen gegenüber der Standard-Kalibrierung (Anzahl Tensoren mit mehr als 10 % Änderung); aus "
              "den Modelldateien in der Modellentwicklung ausgelesen und unverändert übernommen")
    ak = d["aktivierungen"].rename(columns={"operator_name": "operator", "operator_position": "position",
                                            "tensor_shape": "ausgabeform", "relative_rmse_round": "relativer_rmse_r",
                                            "relative_rmse_cut": "relativer_rmse_a",
                                            "cut_minus_round_relative_rmse": "differenz_a_minus_r"})
    schreibe_csv(ak, o / "ptq_diagnose_aktivierungen.csv")
    k.reg.add(ordner, "ptq_diagnose_aktivierungen.csv", "Detail",
              "Schichtweiser Vergleich FP32 gegen PTQ (Standard-Kalibrierung) auf denselben Validierungsbildern: relativer RMSE "
              "der Operatorausgaben für das R- und das A-Modell und ihre Differenz (strukturell zugeordnete Operatoren); die "
              "Zwischenaktivierungen selbst sind nicht gespeichert, die Werte sind aus der Modellentwicklung übernommen")
    k.ptq_diagnose = {"vergleich": t, "reproduktion": r, "skalen": sk, "aktivierungen": ak}