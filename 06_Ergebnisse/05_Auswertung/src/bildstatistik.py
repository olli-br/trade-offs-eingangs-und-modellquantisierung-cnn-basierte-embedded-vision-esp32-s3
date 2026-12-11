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
#   06_Ergebnisse/05_Auswertung/src/bildstatistik.py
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
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

STUFEN = 16

def perzentil(hist, anteil) -> int:
    cdf = np.cumsum(hist, dtype=np.float64) / float(hist.sum())
    return int(np.searchsorted(cdf, anteil - 1e-12, side="left"))

def bereich(hist, unten, oben):
    lo, hi = perzentil(hist, unten), perzentil(hist, oben)
    return lo, max(hi, lo + 1)

def quantisieren(x_u8, lo, hi):
    """Gleichmäßige Rundung auf 16 Stufen im Bereich lo..hi, außerhalb Begrenzung auf die Randstufe."""
    x = np.asarray(x_u8, dtype=np.int32)
    lo = np.asarray(lo, dtype=np.int32)
    hi = np.asarray(hi, dtype=np.int32)
    if lo.ndim == 1:
        lo, hi = lo[:, None, None], hi[:, None, None]
    span = hi - lo
    q = (30 * (x - lo) + span) // (2 * span)
    return np.clip(q, 0, STUFEN - 1).astype(np.uint8)

def finde_bilder(wurzel: Path) -> dict:
    """Dateiname -> Pfad aller 8-Bit-Masterbilder unterhalb von dataset_8bit_master."""
    ordner = Path(wurzel) / "dataset_8bit_master"
    if not ordner.is_dir():
        return {}
    return {p.name: p for p in ordner.rglob("*.png")}

def berechnen(bildliste: pd.DataFrame, pfade: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """bildliste: bild_id, split (training/validation/test), belegungszustand. Gibt (bildstatistik, bereiche) zurück."""
    tab = bildliste.sort_values("bild_id").reset_index(drop=True).copy()
    bilder = np.stack([np.asarray(Image.open(pfade[f"{b}.png"]).convert("L"), dtype=np.uint8) for b in tab.bild_id])
    hists = np.stack([np.bincount(b.ravel(), minlength=256) for b in bilder])
    for spalte, anteil in (("bild_p1", 0.01), ("bild_p99", 0.99)):
        tab[spalte] = [perzentil(h, anteil) for h in hists]
    train = hists[(tab.split == "training").to_numpy()].sum(axis=0)
    grenzen = {"aktuell": (0, 255), "global_p1": bereich(train, 0.01, 0.99), "global_p05": bereich(train, 0.005, 0.995)}
    x = bilder.astype(np.float32)
    n = len(bilder)
    for name in ("aktuell", "global_p1", "global_p05", "bild_p1"):
        if name == "bild_p1":
            lo = tab.bild_p1.to_numpy(dtype=np.int32)
            hi = np.maximum(tab.bild_p99.to_numpy(dtype=np.int32), lo + 1)
        else:
            lo = np.full(n, grenzen[name][0], dtype=np.int32)
            hi = np.full(n, grenzen[name][1], dtype=np.int32)
        q = quantisieren(bilder, lo, hi)
        zaehler = np.stack([np.bincount(b.ravel(), minlength=STUFEN) for b in q])
        rek = lo[:, None, None] + q.astype(np.float32) * ((hi - lo) / 15.0)[:, None, None]
        tab[f"stufen_{name}"] = (zaehler > 0).sum(axis=1)
        tab[f"clip_unten_{name}"] = (bilder < lo[:, None, None]).mean(axis=(1, 2))
        tab[f"clip_oben_{name}"] = (bilder > hi[:, None, None]).mean(axis=(1, 2))
        tab[f"rmse_{name}"] = np.sqrt(((rek - x) ** 2).mean(axis=(1, 2)))
        tab[f"rmse_eingang_{name}"] = np.sqrt(((17 * q.astype(np.float32) - x) ** 2).mean(axis=(1, 2)))
    qa = (bilder >> 4).astype(np.uint8)
    za = np.stack([np.bincount(b.ravel(), minlength=STUFEN) for b in qa])
    rek_a = 16 * qa.astype(np.float32) + 8
    tab["stufen_abschneiden"] = (za > 0).sum(axis=1)
    tab["clip_unten_abschneiden"] = 0.0
    tab["clip_oben_abschneiden"] = 0.0
    tab["rmse_abschneiden"] = np.sqrt(((rek_a - x) ** 2).mean(axis=(1, 2)))
    tab["rmse_eingang_abschneiden"] = tab["rmse_abschneiden"]
    tab["anteil_anderer_code_abschneiden"] = (qa != quantisieren(bilder, 0, 255)).mean(axis=(1, 2))
    tab["anteil_0_oder_255"] = ((bilder == 0) | (bilder == 255)).mean(axis=(1, 2))
    tab["anzahl_teile"] = [str(s)[1:].count("1") for s in tab.belegungszustand]
    n_train = int((tab.split == "training").sum())
    bereiche = pd.DataFrame([{"gruppe": "alle", "methode": "p1_p99", "lo": grenzen["global_p1"][0], "hi": grenzen["global_p1"][1],
                              "n_trainingsbilder": n_train},
                             {"gruppe": "alle", "methode": "p05_p995", "lo": grenzen["global_p05"][0],
                              "hi": grenzen["global_p05"][1], "n_trainingsbilder": n_train}])
    return tab, bereiche