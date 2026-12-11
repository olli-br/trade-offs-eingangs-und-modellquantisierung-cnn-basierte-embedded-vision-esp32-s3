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
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/01_perzentiltest/percentile_quantization_check.py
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
import argparse
import re
import sys
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import eingang
from src.dataset import (EMPTY_STATE, STATE_ORDER, image_split_table,
                         load_experiment_index, load_u8, quantize_4bit_u8)
from src.utils import load_config

LEVELS = 16
METHODEN = {
    "aktuell": "fest 0–255 (aktuell)",
    "global_p1": "global P1–P99",
    "global_p05": "global P0,5–P99,5",
    "bild_p1": "pro Bild P1–P99",
}

VERGLEICH = {
    "abschneiden": "fest 0–255, obere vier Bit",
}
ALLE_VERFAHREN = {**METHODEN, **VERGLEICH}

BREITE_ZOLL = 16 / 2.54
WEISS = "#ffffff"
TEXT = "#1a1a19"
TEXT2 = "#55544f"
RASTER = "#e6e5e0"
STUFENBAND = "#f1f0ec"
FLAECHE = "#b4b3ad"
FLAECHE_RAND = "#6e6d68"
DUNKEL = "#2f2e2b"

FARBE = {
    "aktuell": "#77766f",
    "global_p1": "#2a78d6",
    "global_p05": "#eb6834",
    "bild_p1": "#1baf7a",
}
CLIP_HELL = "#e34948"
CLIP_DUNKEL = "#6250d6"
KACHELN = [
    ("master", "8-Bit-\nMaster"),
    ("b8_global_p1", "8 Bit\nP1–P99"),
    ("b4_aktuell", "4 Bit\nfest 0–255"),
    ("b4_global_p1", "4 Bit\nP1–P99"),
    ("b4_global_p05", "4 Bit\nP0,5–P99,5"),
    ("b4_bild_p1", "4 Bit pro Bild\nP1–P99"),
    ("abgeschnitten", "abgeschnitten\nbei P1–P99"),
]

def perzentil(hist, anteil):
    cdf = np.cumsum(hist, dtype=np.float64) / float(hist.sum())
    return int(np.searchsorted(cdf, anteil - 1e-12, side="left"))

def bereich(hist, unten, oben):
    lo, hi = perzentil(hist, unten), perzentil(hist, oben)
    return lo, max(hi, lo + 1)

def min_max(hist):
    belegt = np.flatnonzero(hist)
    return int(belegt[0]), int(belegt[-1])

def gewinn_bit(lo, hi):
    return float(np.log2(255.0 / float(hi - lo)))

def quantisieren(x_u8, lo, hi):
    x = np.asarray(x_u8, dtype=np.int32)
    lo = np.asarray(lo, dtype=np.int32)
    hi = np.asarray(hi, dtype=np.int32)
    if lo.ndim == 1:
        lo, hi = lo[:, None, None], hi[:, None, None]
    span = hi - lo
    q = (30 * (x - lo) + span) // (2 * span)
    return np.clip(q, 0, LEVELS - 1).astype(np.uint8)

def rundung_pruefen():
    x = np.arange(256, dtype=np.int64)
    q = (15 * x + 127) // 255
    if not np.array_equal(q, np.floor(15 * x / 255 + 0.5).astype(np.int64)):
        raise RuntimeError("Interne Prüfung: (15x + 127) // 255 entspricht nicht der Rundung von 15x / 255")
    if not np.array_equal(q, (x + 8) // 17):
        raise RuntimeError("Interne Prüfung: (15x + 127) // 255 entspricht nicht (x + 8) // 17")
    if not np.array_equal(17 * q, (q << 4) | q):
        raise RuntimeError("Interne Prüfung: 17 · q entspricht nicht der Bitwiederholung (q << 4) | q")

def obere_vier_bit(x_u8):
    return (np.asarray(x_u8, dtype=np.uint8) >> 4).astype(np.uint8)

def strecken_8bit(x_u8, lo, hi):
    x = np.asarray(x_u8, dtype=np.int32)
    span = int(hi) - int(lo)
    q = (2 * 255 * (x - int(lo)) + span) // (2 * span)
    return np.clip(q, 0, 255).astype(np.uint8)

def fmt(wert, stellen=1):
    return f"{wert:.{stellen}f}".replace(".", ",")

def variante_bewerten(tab, name, lo, hi):
    if len(tab) == 0:
        raise ValueError("Keine Trainings-/Validierungsbilder für den Bereichsvergleich")
    rmse_rekonstruktion = float(tab[f"rmse_{name}"].mean())
    rmse_aktuell = float(tab.rmse_aktuell.mean())
    rmse_modelleingang = float(tab[f"rmse_eingang_{name}"].mean())
    leer = (tab.state == EMPTY_STATE).to_numpy()
    abgeschnitten = 100 * (tab[f"clip_oben_{name}"] + tab[f"clip_unten_{name}"]).to_numpy()
    return {
        "name": name, "text": METHODEN[name], "lo": lo, "hi": hi,
        "gewinn": gewinn_bit(lo, hi),
        "rmse": rmse_rekonstruktion,
        "rmse_aktuell": rmse_aktuell,
        "rmse_aenderung": rmse_rekonstruktion / rmse_aktuell - 1,
        "rmse_modelleingang": rmse_modelleingang,
        "ab_leer": float(abgeschnitten[leer].mean()) if leer.any() else float("nan"),
        "ab_bauteile": float(abgeschnitten[~leer].mean()) if (~leer).any() else float("nan"),
    }

def licht_beschriftungen(plan_path, light_ids):
    labels = {lid: lid for lid in light_ids}
    try:
        plan = pd.read_csv(plan_path, sep=None, engine="python", dtype=str, keep_default_na=False)
    except (OSError, ValueError):
        return labels
    if not {"light_id", "light_active_leds", "light_pwm_percent"} <= set(plan.columns):
        return labels
    for lid, grp in plan.groupby("light_id"):
        nummern = re.findall(r"\d+", str(grp.light_active_leds.iloc[0]))
        leds = f"{len(nummern)} LEDs" if len(nummern) == 4 else "LED " + "+".join(nummern)
        labels[str(lid)] = f"{lid} · {leds} · {grp.light_pwm_percent.iloc[0]} %"
    return labels

def auswerten(bilder, tab, bereiche):
    n = len(bilder)
    x = bilder.astype(np.float32)
    codes_gesamt = {}
    for name in METHODEN:
        if name == "bild_p1":
            lo = tab["bild_p1"].to_numpy(dtype=np.int32)
            hi = np.maximum(tab["bild_p99"].to_numpy(dtype=np.int32), lo + 1)
        else:
            lo = np.full(n, bereiche[name][0], dtype=np.int32)
            hi = np.full(n, bereiche[name][1], dtype=np.int32)
        q = quantisieren(bilder, lo, hi)
        zaehler = np.stack([np.bincount(b.ravel(), minlength=LEVELS) for b in q])
        rekonstruiert = lo[:, None, None] + q.astype(np.float32) * ((hi - lo) / 15.0)[:, None, None]
        tab[f"lo_{name}"] = lo
        tab[f"hi_{name}"] = hi
        tab[f"stufen_{name}"] = (zaehler > 0).sum(axis=1)
        tab[f"clip_unten_{name}"] = (bilder < lo[:, None, None]).mean(axis=(1, 2))
        tab[f"clip_oben_{name}"] = (bilder > hi[:, None, None]).mean(axis=(1, 2))
        tab[f"rmse_{name}"] = np.sqrt(((rekonstruiert - x) ** 2).mean(axis=(1, 2)))
        eingang_u8 = 17 * q.astype(np.float32)
        tab[f"rmse_eingang_{name}"] = np.sqrt(((eingang_u8 - x) ** 2).mean(axis=(1, 2)))
        codes_gesamt[name] = zaehler.sum(axis=0)
    vergleich_auswerten(bilder, tab)
    return codes_gesamt

def vergleich_auswerten(bilder, tab):
    n = len(bilder)
    x = bilder.astype(np.float32)
    q = obere_vier_bit(bilder)
    zaehler = np.stack([np.bincount(b.ravel(), minlength=LEVELS) for b in q])
    rekonstruiert = 16 * q.astype(np.float32) + 8
    rmse = np.sqrt(((rekonstruiert - x) ** 2).mean(axis=(1, 2)))
    tab["lo_abschneiden"] = np.zeros(n, dtype=np.int32)
    tab["hi_abschneiden"] = np.full(n, 255, dtype=np.int32)
    tab["stufen_abschneiden"] = (zaehler > 0).sum(axis=1)
    tab["clip_unten_abschneiden"] = 0.0
    tab["clip_oben_abschneiden"] = 0.0
    tab["rmse_abschneiden"] = rmse
    tab["rmse_eingang_abschneiden"] = rmse
    tab["anteil_anderer_code_abschneiden"] = (q != quantisieren(bilder, 0, 255)).mean(axis=(1, 2))
    tab["anteil_0_oder_255"] = ((bilder == 0) | (bilder == 255)).mean(axis=(1, 2))

def zusammenfassung(tab):
    zeilen = []
    gruppierungen = [("gesamt", None), ("licht", "light_id"), ("zustand", "state"),
                     ("groesse", "size"), ("split", "split")]
    for typ, spalte in gruppierungen:
        gruppen = [("alle", tab)] if spalte is None else list(tab.groupby(spalte, sort=True))
        for schluessel, g in gruppen:
            for name, text in ALLE_VERFAHREN.items():
                zeilen.append({
                    "gruppierung": typ, "gruppe": schluessel, "methode": name, "methode_text": text,
                    "n_bilder": len(g),
                    "stufen_mittel": g[f"stufen_{name}"].mean(),
                    "stufen_median": g[f"stufen_{name}"].median(),
                    "anteil_bilder_hoechstens_10_stufen": (g[f"stufen_{name}"] <= 10).mean(),
                    "rmse_mittel": g[f"rmse_{name}"].mean(),
                    "rmse_eingang_mittel": g[f"rmse_eingang_{name}"].mean(),
                    "clip_unten_mittel_prozent": 100 * g[f"clip_unten_{name}"].mean(),
                    "clip_oben_mittel_prozent": 100 * g[f"clip_oben_{name}"].mean(),
                    "clip_oben_max_prozent": 100 * g[f"clip_oben_{name}"].max(),
                    "clip_unten_max_prozent": 100 * g[f"clip_unten_{name}"].max(),
                })
    return pd.DataFrame(zeilen)

def bereichstabelle(hists, tab):
    zeilen = []
    train = (tab.split == "training").to_numpy()
    gruppen = [("alle", train)] + [
        (lid, train & (tab.light_id == lid).to_numpy()) for lid in sorted(tab.light_id.unique())
    ]
    for gruppe, maske in gruppen:
        hist = hists[maske].sum(axis=0)
        for methode, (lo, hi) in (("minmax", min_max(hist)),
                                  ("p05_p995", bereich(hist, 0.005, 0.995)),
                                  ("p1_p99", bereich(hist, 0.01, 0.99))):
            zeilen.append({"gruppe": gruppe, "methode": methode, "n_trainingsbilder": int(maske.sum()),
                           "lo": lo, "hi": hi, "spanne": hi - lo,
                           "gewinn_bit": gewinn_bit(lo, max(hi, lo + 1))})
    return pd.DataFrame(zeilen)

def _winkel_label(wert):
    try:
        return f"{fmt(float(wert), 0)}°"
    except (TypeError, ValueError):
        return str(wert)

def _winkel_sortiert(werte):
    try:
        return sorted(werte, key=float)
    except ValueError:
        return sorted(werte)

def beispiele_zustaende(tab):
    groessen = ["M2", "M3", "M4", "M5"]
    lichter = sorted(tab.light_id.unique())
    winkel = _winkel_sortiert(tab.camera_angle.astype(str).unique())
    auswahl, j = [], 0
    for i, state in enumerate(STATE_ORDER):
        kandidaten = tab[tab.state == state]
        if kandidaten.empty:
            continue
        platzierungen = sorted(kandidaten.placement_id.astype(str).unique())
        wunsch = [("light_id", lichter[i % len(lichter)]), ("camera_angle", winkel[i % len(winkel)]),
                  ("placement_id", platzierungen[i % len(platzierungen)])]
        if state != EMPTY_STATE:
            wunsch.insert(0, ("size", groessen[j % len(groessen)]))
            j += 1
        for spalte, wert in wunsch:
            passend = kandidaten[kandidaten[spalte].astype(str) == str(wert)]
            if not passend.empty:
                kandidaten = passend
        zeile = kandidaten.sort_values("image_id").iloc[0]
        auswahl.append((zeile["image_id"], ""))
    return auswahl

def beispiele_extreme(tab, zusatz):
    gewaehlt = {}
    def add(image_id, grund):
        gewaehlt.setdefault(image_id, []).append(grund)
    objekte = tab[tab.state != EMPTY_STATE]
    for groesse in ("M2", "M5"):
        teil = objekte[objekte["size"] == groesse]
        if not teil.empty:
            add(teil.loc[teil.clip_oben_global_p1.idxmax(), "image_id"], f"{groesse} mit max. hell abgeschn.")
            add(teil.loc[teil.clip_unten_global_p1.idxmax(), "image_id"], f"{groesse} mit max. dunkel abgeschn.")
    leer = tab[tab.state == EMPTY_STATE]
    if not leer.empty:
        spanne = leer.bild_p99 - leer.bild_p1
        add(leer.loc[spanne.idxmin(), "image_id"], "leer, geringster Kontrast")
    for image_id in zusatz:
        if image_id in set(tab.image_id):
            add(image_id, "angefordert")
        else:
            print(f"HINWEIS: Bild-ID {image_id} nicht gefunden, wird übersprungen.")
    return [(image_id, ", ".join(gruende)) for image_id, gruende in gewaehlt.items()]

def _prozent(hist):
    summe = float(hist.sum())
    return 100.0 * hist / summe if summe else np.zeros_like(hist, dtype=float)

def daten_abb01(hists, tab):
    train = (tab.split == "training").to_numpy()
    leer = (tab.state == EMPTY_STATE).to_numpy()
    werte = np.arange(256)
    return pd.DataFrame({
        "grauwert": werte,
        "stufe_fest_0_255": quantisieren(werte.astype(np.uint8), 0, 255),
        "alle_trainingsbilder_prozent": _prozent(hists[train].sum(axis=0)),
        "leere_szenen_prozent": _prozent(hists[train & leer].sum(axis=0)),
        "szenen_mit_bauteilen_prozent": _prozent(hists[train & ~leer].sum(axis=0)),
    })

def daten_bereiche_abb(bereiche, mm):
    return pd.DataFrame([
        {"bereich": "global_p1", "text": "P1–P99", "lo": bereiche["global_p1"][0], "hi": bereiche["global_p1"][1]},
        {"bereich": "global_p05", "text": "P0,5–P99,5", "lo": bereiche["global_p05"][0],
         "hi": bereiche["global_p05"][1]},
        {"bereich": "minmax", "text": "Minimum–Maximum", "lo": mm[0], "hi": mm[1]},
    ])

def daten_abb02(hists, tab, licht_labels, bereiche_tab):
    train = (tab.split == "training").to_numpy()
    daten = {"grauwert": np.arange(256)}
    lichter = []
    for lid in sorted(tab.light_id.unique()):
        maske = train & (tab.light_id == lid).to_numpy()
        daten[lid] = _prozent(hists[maske].sum(axis=0))
        b = bereiche_tab[(bereiche_tab.gruppe == lid) & (bereiche_tab.methode == "p1_p99")].iloc[0]
        lichter.append({"light_id": lid, "beschriftung": licht_labels.get(lid, lid),
                        "p1_dieses_lichts": int(b.lo), "p99_dieses_lichts": int(b.hi)})
    return pd.DataFrame(daten), pd.DataFrame(lichter)

def daten_abb03(codes_gesamt, tab):
    d = pd.DataFrame({"code": np.arange(LEVELS)})
    for name in METHODEN:
        d[name] = _prozent(codes_gesamt[name])
    mittel = pd.DataFrame([{"methode": name, "text": text,
                            "stufen_je_bild_mittel": float(tab[f"stufen_{name}"].mean())}
                           for name, text in METHODEN.items()])
    return d, mittel

def daten_abb04(tab, licht_labels):
    zeilen = []
    gruppen = [(lid, tab[tab.light_id == lid], licht_labels.get(lid, lid)) for lid in sorted(tab.light_id.unique())]
    gruppen.append(("alle", tab, "alle"))
    for gruppe, g, text in gruppen:
        zeile = {"gruppe": gruppe, "beschriftung": text, "n_bilder": len(g)}
        for name in METHODEN:
            zeile[name] = float(g[f"stufen_{name}"].mean())
        zeilen.append(zeile)
    return pd.DataFrame(zeilen)

def daten_abb05(tab):
    zeilen = []
    for spalte, gruppierung, werte in (("anzahl_teile", "anzahl_bauteile", [0, 1, 2, 3]),
                                       ("size", "groesse", ["leer", "M2", "M3", "M4", "M5"]),
                                       ("state", "zustand", STATE_ORDER)):
        for w in werte:
            maske = tab[spalte] == w
            if not maske.any():
                continue
            if gruppierung == "anzahl_bauteile":
                text = "0 (leer)" if w == 0 else str(w)
            else:
                text = str(w)
            zeile = {"gruppierung": gruppierung, "gruppe": str(w), "beschriftung": text,
                     "n_bilder": int(maske.sum())}
            for name in ("global_p1", "global_p05"):
                ab = tab.loc[maske, f"clip_oben_{name}"] + tab.loc[maske, f"clip_unten_{name}"]
                zeile[f"{name}_abgeschnitten_prozent"] = 100 * float(ab.mean())
                zeile[f"{name}_hell_prozent"] = 100 * float(tab.loc[maske, f"clip_oben_{name}"].mean())
                zeile[f"{name}_dunkel_prozent"] = 100 * float(tab.loc[maske, f"clip_unten_{name}"].mean())
            zeilen.append(zeile)
    return pd.DataFrame(zeilen)

def daten_beispiele(bilder, tab, beispiele, bereiche, kachel_ordner):
    kachel_ordner.mkdir(parents=True, exist_ok=True)
    position = {image_id: i for i, image_id in enumerate(tab.image_id)}
    lo1, hi1 = bereiche["global_p1"]
    zeilen = []
    for nr, (image_id, grund) in enumerate(beispiele, start=1):
        i = position[image_id]
        z = tab.iloc[i]
        master = bilder[i]
        kacheln = {"master": master, "b8_global_p1": strecken_8bit(master, lo1, hi1)}
        for name in METHODEN:
            kacheln[f"b4_{name}"] = (17 * quantisieren(master, int(z[f"lo_{name}"]), int(z[f"hi_{name}"]))
                                     ).astype(np.uint8)
        grau = (0.25 + 0.6 * (master.astype(np.float32) / 255.0))
        rgb = np.dstack([grau, grau, grau])
        rgb[master > hi1] = np.array([int(CLIP_HELL[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0
        rgb[master < lo1] = np.array([int(CLIP_DUNKEL[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0
        kacheln["abgeschnitten"] = (255 * rgb).round().astype(np.uint8)
        zeile = {"nr": nr, "image_id": image_id, "zustand": z["state"], "groesse": z["size"],
                 "licht": z["light_id"], "kamerawinkel": z["camera_angle"], "platzierung": z.get("placement_id", ""),
                 "split": z["split"], "grund": grund,
                 "hell_abgeschnitten_prozent_p1_p99": 100 * float(z["clip_oben_global_p1"]),
                 "dunkel_abgeschnitten_prozent_p1_p99": 100 * float(z["clip_unten_global_p1"])}
        for schluessel, array in kacheln.items():
            datei = f"{image_id}__{schluessel}.png"
            Image.fromarray(array).save(kachel_ordner / datei)
            zeile[f"datei_{schluessel}"] = datei
        zeilen.append(zeile)
    return pd.DataFrame(zeilen)

def plot_stil(plt):
    from matplotlib import font_manager
    vorhanden = {f.name for f in font_manager.fontManager.ttflist}
    schrift = next((s for s in ("Arial", "Helvetica", "Helvetica Neue", "Liberation Sans", "DejaVu Sans")
                    if s in vorhanden), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [schrift, "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "figure.facecolor": WEISS, "axes.facecolor": WEISS, "savefig.facecolor": WEISS,
        "axes.edgecolor": TEXT2, "axes.linewidth": 0.6, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": RASTER, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })

def _komma(ax, achse="y"):
    from matplotlib.ticker import Formatter
    class KommaFormatter(Formatter):
        stellen = 0
        def set_locs(self, locs):
            super().set_locs(locs)
            stellen = 0
            for wert in locs:
                for s in range(4):
                    if abs(round(wert, s) - wert) < 1e-9:
                        stellen = max(stellen, s)
                        break
            self.stellen = stellen
        def __call__(self, wert, pos=None):
            return f"{wert:.{self.stellen}f}".replace(".", ",").replace("-", "−")
    (ax.yaxis if achse == "y" else ax.xaxis).set_major_formatter(KommaFormatter())

def _panel(ax, buchstabe):
    ax.text(-0.075, 1.04, f"({buchstabe})", transform=ax.transAxes, fontsize=8.5, fontweight="bold",
            va="bottom", ha="left", color=TEXT)

def _speichern(fig, ordner, name):
    ordner.mkdir(parents=True, exist_ok=True)
    fig.savefig(ordner / f"{name}.pdf")
    fig.savefig(ordner / f"{name}.png", dpi=300)

def _grauwert_achse(ax):
    ax.set_xlim(-0.5, 255.5)
    ax.set_xticks([0, 32, 64, 96, 128, 160, 192, 224, 255])

def _bereichslinien(ax, bereiche_df, mit_label=True):
    for name, stil in (("global_p1", "-"), ("global_p05", (0, (4, 2)))):
        b = bereiche_df[bereiche_df.bereich == name].iloc[0]
        label = f"{b.text}: {int(b.lo)}–{int(b.hi)}" if mit_label else None
        ax.axvline(int(b.lo), color=FARBE[name], lw=1.1, ls=stil, zorder=4, label=label)
        ax.axvline(int(b.hi), color=FARBE[name], lw=1.1, ls=stil, zorder=4)


def abb01(plt, d, bereiche_df, ordner):
    from matplotlib.patches import Patch
    fig, (a, b) = plt.subplots(2, 1, figsize=(BREITE_ZOLL, 4.7), sharex=True,
                               gridspec_kw={"height_ratios": [1.15, 1]}, constrained_layout=True)
    for k in range(0, LEVELS, 2):
        for ax in (a, b):
            ax.axvspan(max(17 * k - 8.5, -0.5), min(17 * k + 8.5, 255.5), color=STUFENBAND, lw=0, zorder=0)
    x = d.grauwert.to_numpy()
    y = d.alle_trainingsbilder_prozent.to_numpy()
    a.fill_between(x, y, step="mid", color=FLAECHE, lw=0, zorder=2)
    a.step(x, y, where="mid", color=FLAECHE_RAND, lw=0.6, zorder=3)
    _bereichslinien(a, bereiche_df)
    a.set_ylabel("Anteil der Pixel in %")
    a.set_ylim(0, None)
    _komma(a)
    handles, labels = a.get_legend_handles_labels()
    handles.append(Patch(facecolor=STUFENBAND, edgecolor=RASTER, lw=0.5))
    labels.append("16 Stufen fest 0–255 (je 17 Grauwerte)")
    a.legend(handles, labels, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, handlelength=2.2,
             columnspacing=1.4, borderaxespad=0.2)
    _panel(a, "a")
    leer = d.leere_szenen_prozent.to_numpy().astype(float)
    bauteile = d.szenen_mit_bauteilen_prozent.to_numpy().astype(float)
    untergrenze = 1e-4
    b.fill_between(x, np.where(leer > 0, leer, untergrenze), untergrenze, step="mid", color=FLAECHE, lw=0,
                   zorder=2, label="leere Szenen")
    b.step(x, np.where(bauteile > 0, bauteile, np.nan), where="mid", color=DUNKEL, lw=0.9, zorder=3,
           label="Szenen mit Bauteilen")
    _bereichslinien(b, bereiche_df, mit_label=False)
    b.set_yscale("log")
    b.set_ylim(untergrenze, max(float(np.nanmax(bauteile)), float(np.nanmax(leer))) * 2)
    b.set_ylabel("Anteil der Pixel in %\n(logarithmisch)")
    b.set_xlabel("Grauwert (8 Bit)")
    b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=1.4, borderaxespad=0.2)
    b.grid(True, which="major", axis="y")
    _grauwert_achse(b)
    _panel(b, "b")
    _speichern(fig, ordner, "abb01_grauwertverteilung")
    plt.close(fig)

def abb02(plt, d, lichter, bereiche_df, ordner):
    from matplotlib.ticker import MaxNLocator
    n = len(lichter)
    fig, achsen = plt.subplots(n, 1, figsize=(BREITE_ZOLL, 0.95 * n + 0.55), sharex=True, sharey=True,
                               constrained_layout=True)
    achsen = np.atleast_1d(achsen)
    x = d.grauwert.to_numpy()
    ymax = max(float(d[l].max()) for l in lichter.light_id)
    for ax, zeile in zip(achsen, lichter.itertuples(index=False)):
        y = d[zeile.light_id].to_numpy()
        ax.fill_between(x, y, step="mid", color=FLAECHE, lw=0, zorder=2)
        ax.step(x, y, where="mid", color=FLAECHE_RAND, lw=0.6, zorder=3)
        _bereichslinien(ax, bereiche_df, mit_label=(ax is achsen[0]))
        ax.text(0.01, 0.9, zeile.beschriftung, transform=ax.transAxes, va="top", ha="left", fontsize=7.5,
                color=TEXT, zorder=6, bbox={"facecolor": WEISS, "edgecolor": "none", "pad": 1.5})
        ax.set_ylim(0, ymax * 1.12)
        ax.yaxis.set_major_locator(MaxNLocator(2))
        _komma(ax)
    achsen[0].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=1.4, borderaxespad=0.2)
    achsen[-1].set_xlabel("Grauwert (8 Bit)")
    _grauwert_achse(achsen[-1])
    fig.supylabel("Anteil der Pixel in %", fontsize=8.5)
    _speichern(fig, ordner, "abb02_grauwerte_je_lichtzustand")
    plt.close(fig)

def abb03(plt, d, mittel, ordner):
    fig, achsen = plt.subplots(1, len(METHODEN), figsize=(BREITE_ZOLL, 2.25), sharey=True, constrained_layout=True)
    for ax, (name, text) in zip(achsen, METHODEN.items()):
        ax.bar(d.code, d[name], width=0.78, color=FARBE[name], lw=0)
        m = float(mittel.loc[mittel.methode == name, "stufen_je_bild_mittel"].iloc[0])
        ax.set_title(f"{text}\nØ {fmt(m)} Stufen je Bild", loc="left", fontsize=7.5)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_xlim(-0.7, 15.7)
        _komma(ax)
    achsen[0].set_ylabel("Anteil der Pixel in %")
    fig.supxlabel("4-Bit-Code", fontsize=8.5)
    _speichern(fig, ordner, "abb03_belegung_der_stufen")
    plt.close(fig)

def abb04(plt, d, ordner):
    fig, ax = plt.subplots(figsize=(BREITE_ZOLL, 2.7), constrained_layout=True)
    n = len(d)
    breite = 0.19
    for i, (name, text) in enumerate(METHODEN.items()):
        pos = np.arange(n) + (i - 1.5) * (breite + 0.015)
        ax.bar(pos, d[name], width=breite, color=FARBE[name], lw=0, label=text)
    ax.axhline(16, color=TEXT2, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(n - 0.45, 16.2, "Maximum 16", ha="right", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(["\n".join(str(t).split(" · ", 1)) for t in d.beschriftung])
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("genutzte Stufen je Bild\n(Mittelwert)")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.2)
    _speichern(fig, ordner, "abb04_genutzte_stufen_je_lichtzustand")
    plt.close(fig)

def abb05(plt, d, ordner):
    fig, achsen = plt.subplots(1, 2, figsize=(BREITE_ZOLL, 2.6), sharey=True,
                               gridspec_kw={"width_ratios": [4, 5]}, constrained_layout=True)
    breite = 0.36
    for ax, (gruppierung, xlabel, buchstabe) in zip(
            achsen, (("anzahl_bauteile", "Anzahl Bauteile im Bild", "a"), ("groesse", "Bauteilgröße", "b"))):
        teil = d[d.gruppierung == gruppierung]
        for i, name in enumerate(("global_p1", "global_p05")):
            pos = np.arange(len(teil)) + (i - 0.5) * (breite + 0.03)
            ax.bar(pos, teil[f"{name}_abgeschnitten_prozent"], width=breite, color=FARBE[name], lw=0,
                   label=METHODEN[name])
        ax.set_xticks(np.arange(len(teil)))
        ax.set_xticklabels(teil.beschriftung)
        ax.set_xlabel(xlabel)
        _komma(ax)
        _panel(ax, buchstabe)
    achsen[0].set_ylabel("abgeschnittene Pixel\nje Bild in % (Mittelwert)")
    achsen[1].legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, columnspacing=1.4, borderaxespad=0.2)
    _speichern(fig, ordner, "abb05_abgeschnittene_pixel")
    plt.close(fig)

def abb_beispiele(plt, d, kachel_ordner, ordner, name):
    n_zeilen, n_spalten = len(d), len(KACHELN)
    mit_grund = any(isinstance(g, str) and g for g in d.grund)
    label_b = 1.45 if mit_grund else 1.15
    luecke, kopf, fuss, zeilen_luecke = 0.045, 0.36, 0.3, 0.06
    kachel = (BREITE_ZOLL - label_b - luecke * (n_spalten - 1) - 0.04) / n_spalten
    hoehe = kopf + n_zeilen * kachel + (n_zeilen - 1) * zeilen_luecke + fuss
    fig = plt.figure(figsize=(BREITE_ZOLL, hoehe))
    bilder = []
    for c, (_schluessel, titel) in enumerate(KACHELN):
        links = label_b + c * (kachel + luecke)
        fig.text((links + kachel / 2) / BREITE_ZOLL, 1 - 0.04 / hoehe, titel, ha="center", va="top", fontsize=7,
                 color=TEXT, linespacing=1.15)
    for r, zeile in enumerate(d.itertuples(index=False)):
        unten = hoehe - kopf - (r + 1) * kachel - r * zeilen_luecke
        for c, (schluessel, _titel) in enumerate(KACHELN):
            links = label_b + c * (kachel + luecke)
            ax = fig.add_axes([links / BREITE_ZOLL, unten / hoehe, kachel / BREITE_ZOLL, kachel / hoehe])
            with Image.open(kachel_ordner / getattr(zeile, f"datei_{schluessel}")) as bild:
                array = np.asarray(bild)
            if array.ndim == 2:
                im = ax.imshow(array, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            else:
                im = ax.imshow(array, interpolation="nearest")
            bilder.append(im)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_linewidth(0.3)
                spine.set_color(RASTER)
        groesse = "" if str(zeile.groesse) in ("leer", "") else f" · {zeile.groesse}"
        text = [f"{zeile.zustand}{groesse}", f"{zeile.licht} · {_winkel_label(zeile.kamerawinkel)}"]
        if isinstance(zeile.grund, str) and zeile.grund:
            text.insert(0, zeile.grund)
        text.append(f"hell {fmt(zeile.hell_abgeschnitten_prozent_p1_p99)} % · "
                    f"dunkel {fmt(zeile.dunkel_abgeschnitten_prozent_p1_p99)} %")
        fig.text((label_b - 0.06) / BREITE_ZOLL, (unten + kachel / 2) / hoehe, "\n".join(text), ha="right",
                 va="center", fontsize=6.3, color=TEXT, linespacing=1.25)
    fig.text(0.04 / BREITE_ZOLL, 0.08 / hoehe,
             "Letzte Spalte: rot = über P99 abgeschnitten (hell), violett = unter P1 abgeschnitten (dunkel). "
             "Prozentwerte links: abgeschnittene Pixel bei P1–P99.", fontsize=6.3, color=TEXT2, va="bottom")
    ordner.mkdir(parents=True, exist_ok=True)
    for im in bilder:
        im.set_interpolation("none")
    fig.savefig(ordner / f"{name}.pdf")
    for im in bilder:
        im.set_interpolation("nearest")
    fig.savefig(ordner / f"{name}.png", dpi=300)
    plt.close(fig)

def bericht(pfad, args, tab, bereiche, bereiche_tab, zus, mm, licht_labels):
    vorstudie = tab[tab.split.isin(("training", "validation"))]
    bewertungen = [variante_bewerten(vorstudie, name, *bereiche[name])
                   for name in ("global_p1", "global_p05")]
    median_jetzt = float(vorstudie.stufen_aktuell.median())
    gesamt_zus = zus[zus.gruppierung == "gesamt"].set_index("methode")
    licht_zus = zus[zus.gruppierung == "licht"]
    z = []
    z.append("# Voruntersuchung: Wertebereich der 4-Bit-Eingangsquantisierung\n")
    z.append(f"- Datensatz: `{Path(args.dataset).expanduser().resolve()}`")
    z.append(f"- Erstellt: {datetime.now().strftime('%d.%m.%Y %H:%M')}")
    z.append(f"- Bilder: {len(tab)} insgesamt; davon {int((tab.split == 'training').sum())} Training, "
             f"{int((tab.split == 'validation').sum())} Validierung, "
             f"{int((tab.split == 'test').sum())} Test")
    z.append("- Globale Perzentilgrenzen ausschließlich aus Trainingspixeln bestimmt; "
             "methodische Gegenüberstellung auf Trainings- und Validierungsbildern.")
    z.append("- Der Test trainiert kein Modell und verändert weder Datensatz noch Trainingsplan.\n")
    z.append("## Einordnung\n")
    z.append("Der feste Bereich 0–255 erhält den vollständigen Grauwertumfang. Globale Perzentilbereiche "
             "können innerhalb ihrer Grenzen feinere Stufen ermöglichen, begrenzen dafür Werte außerhalb "
             "des Intervalls. Ein niedriger Rekonstruktionsfehler oder ein kleiner Clippinganteil beweist "
             "keine höhere Klassifikationsgüte. Aus der Bildstatistik wird **kein automatisches Urteil** "
             "über das zu verwendende Quantisierungsverfahren abgeleitet.\n")
    z.append("## Vergleich der globalen Bereiche (Training und Validierung)\n")
    z.append("| Kennzahl | Fest 0–255 | " + " | ".join(f"{b['text']} ({b['lo']}–{b['hi']})" for b in bewertungen) + " |")
    z.append("|---|---:|" + "---:|" * len(bewertungen))
    z.append("| Theoretischer Stufenweitengewinn gegenüber 0–255 | 0,00 Bit | "
             + " | ".join(f"{fmt(b['gewinn'], 2)} Bit" for b in bewertungen) + " |")
    z.append("| RMSE mit Rückabbildung in den ursprünglichen Wertebereich | "
             + f"{fmt(float(vorstudie.rmse_aktuell.mean()), 2)} | "
             + " | ".join(fmt(b['rmse'], 2) for b in bewertungen) + " |")
    z.append("| Änderung des Rückabbildungs-RMSE gegenüber 0–255 | — | "
             + " | ".join(f"{fmt(100 * b['rmse_aenderung'], 1)} %" for b in bewertungen) + " |")
    z.append("| RMSE der tatsächlich gebildeten Netz-Eingabegrauwerte (17 · q) | "
             + f"{fmt(float(vorstudie.rmse_eingang_aktuell.mean()), 2)} | "
             + " | ".join(fmt(b['rmse_modelleingang'], 2) for b in bewertungen) + " |")
    z.append("| Pixel außerhalb des Intervalls, Szenen mit Bauteilen | 0,00 % | "
             + " | ".join(f"{fmt(b['ab_bauteile'], 2)} %" for b in bewertungen) + " |")
    z.append("| Pixel außerhalb des Intervalls, leere Szenen | 0,00 % | "
             + " | ".join(f"{fmt(b['ab_leer'], 2)} %" for b in bewertungen) + " |")
    z.append("")
    z.append("Der Rückabbildungs-RMSE verwendet den jeweiligen Originalbereich "
             "[lo, hi]. Die tatsächlichen Netz-Eingabegrauwerte werden hingegen als 17 · q "
             "rekonstruiert. Bei den Perzentilvarianten kommt dadurch eine Kontraststreckung hinzu; "
             "beide Kennzahlen beantworten daher unterschiedliche Fragen. Beide RMSE-Werte "
             "gewichten alle Pixel einschließlich Hintergrund gleich. ")
    z.append("Die weiteren Tabellen und Abbildungen dokumentieren die Bildverteilung "
             "einschließlich des Testsplit deskriptiv; daraus wird weder die Methode "
             "ausgewählt noch eine Klassifikationsgüte abgeleitet.\n")
    v_rmse = float(vorstudie.rmse_aktuell.mean())
    a_rmse = float(vorstudie.rmse_abschneiden.mean())
    z.append("## Vergleich der Rundungsvorschrift im festen Bereich 0–255 (Training und Validierung)\n")
    z.append("Neben der Pipeline-Quantisierung q = (15 · x + 127) // 255 mit Modelleingang 17 · q wird die "
             "Vorschrift „obere vier Bit“ eingeordnet: q = x >> 4, Rückabbildung auf die Intervallmitte 16 · q + 8. "
             "Beide nutzen denselben festen Bereich und schneiden nichts ab. Sie unterscheiden sich in der Lage der "
             "Rundungsgrenzen und der Rückabbildungswerte. Die Vergleichsvorschrift wird nicht trainiert.\n")
    z.append("| Kennzahl | Pipeline-Quantisierung (17 · q) | obere vier Bit (16 · q + 8) |")
    z.append("|---|---:|---:|")
    z.append("| Stufenweite | 17 Grauwerte | 16 Grauwerte |")
    z.append(f"| Genutzte Stufen je Bild (Mittel) | {fmt(float(vorstudie.stufen_aktuell.mean()))} | "
             f"{fmt(float(vorstudie.stufen_abschneiden.mean()))} |")
    z.append(f"| RMSE nach Rückabbildung (Grauwerte) | {fmt(v_rmse, 2)} | {fmt(a_rmse, 2)} |")
    z.append(f"| Änderung des RMSE gegenüber der Pipeline-Quantisierung | — | {fmt(100 * (a_rmse / v_rmse - 1), 1)} % |")
    z.append(f"| Pixel mit anderem Code als die Pipeline-Quantisierung | — | "
             f"{fmt(100 * float(vorstudie.anteil_anderer_code_abschneiden.mean()), 1)} % |")
    z.append(f"| Pixel des 8-Bit-Masters genau bei 0 oder 255 | {fmt(100 * float(vorstudie.anteil_0_oder_255.mean()), 2)} % | "
             f"{fmt(100 * float(vorstudie.anteil_0_oder_255.mean()), 2)} % |")
    z.append("| Pixel außerhalb des Intervalls | 0,00 % | 0,00 % |")
    z.append("")
    z.append("Für die Vergleichsvorschrift sind der RMSE der Rückabbildung und der RMSE der Netz-Eingabegrauwerte "
             "gleich, da 16 · q + 8 unmittelbar als Eingangsgrauwert dient. Ein niedrigerer Rundungsfehler belegt "
             "keine höhere Klassifikationsgüte. Gegenprobe für alle 256 Grauwerte: (15 · x + 127) // 255 = "
             "(x + 8) // 17 = Rundung von 15 · x / 255, und 17 · q entspricht der Bitwiederholung (q << 4) | q.\n")
    sigma4 = 17 / np.sqrt(12)
    sigma4_doppelt = np.sqrt((17 ** 2 + 1) / 12)
    z.append("## Bezug zur vorgeschlagenen Vorgehensweise\n")
    z.append("- **Perzentile statt Minimum/Maximum:** verglichen werden P1–P99 und P0,5–P99,5, bestimmt aus dem "
             f"Histogramm aller Trainingspixel. Minimum/Maximum ergäbe {mm[0]}–{mm[1]}.")
    z.append("- **Quelle mit der höchsten Bittiefe:** Die Kamera liefert den Y-Kanal mit 8 Bit (OV2640, YUV422, "
             "siehe 02_Datenerfassung), auch der 1200×1200-Ausschnitt hat 8 Bit. Quelle ist deshalb der "
             "8-Bit-Master. Dass 4 Bit aus dem 8-Bit-Master statt aus einer feineren Quelle entsteht, fügt "
             "höchstens 0,5 Grauwerte Rundung hinzu. Das erwartete Quantisierungsrauschen steigt dadurch nur von "
             f"17/√12 = {fmt(sigma4, 2)} auf √((17² + 1)/12) = {fmt(sigma4_doppelt, 2)} Grauwerte. Gemessen "
             f"(RMSE der aktuellen 4-Bit-Quantisierung): {fmt(float(tab.rmse_aktuell.mean()), 2)} Grauwerte.")
    z.append("- **Quantisierung auf 8 und 4 Bit:** Die Beispielbilder zeigen beide mit dem Bereich P1–P99. Für 8 und "
             "4 Bit liegen bei gleichem Bereich dieselben Pixel außerhalb der Grenzwerte. "
             "Bei 8 Bit kommt aus einer 8-Bit-Quelle keine zusätzliche Auflösung hinzu.\n")
    z.append("## Ausgangslage mit festem Bereich 0–255\n")
    z.append(f"- Genutzte Stufen je Bild (mindestens ein Pixel): Median {fmt(median_jetzt, 0)} von 16, "
             f"Mittel {fmt(tab.stufen_aktuell.mean())}")
    z.append(f"- Bilder mit mindestens einem Pixel bei 255: {fmt(100 * (tab.bild_max == 255).mean(), 0)} %, "
             f"bei 0: {fmt(100 * (tab.bild_min == 0).mean(), 0)} %")
    z.append(f"- Minimum/Maximum über alle Trainingspixel: {mm[0]}–{mm[1]}. Diese nicht robuste Bereichswahl "
             "verwendet die Pipeline nicht, sie arbeitet mit dem festen Wertebereich 0–255.\n")
    z.append("## Abgeschnittene Pixel nach Zustand, Anzahl und Größe der Bauteile\n")
    z.append("Mittlerer Anteil abgeschnittener Pixel je Bild (hell + dunkel). Licht und Kamerawinkel sind in "
             "allen Zuständen gleich verteilt. Steigt der Anteil mit Zahl und Größe der Bauteile, ist das ein Hinweis darauf, "
             "dass Bauteile, Reflexe oder ihre Schatten betroffen sind. Die Lage lässt sich anhand der Beispielbilder beurteilen.\n")
    z.append("| Gruppe | Bilder | " + " | ".join(b["text"] for b in bewertungen) + " |")
    z.append("|---|---|" + "---|" * len(bewertungen))
    for spalte, werte, art in (("state", STATE_ORDER, "zustand"),
                               ("anzahl_teile", [0, 1, 2, 3], "anzahl"),
                               ("size", ["leer", "M2", "M3", "M4", "M5"], "groesse")):
        for w in werte:
            maske = tab[spalte] == w
            if not maske.any():
                continue
            if art == "zustand":
                label = f"Zustand {w}"
            elif art == "anzahl":
                label = f"{w} {'Bauteil' if w == 1 else 'Bauteile'}"
            else:
                label = f"Größe {w}"
            werte_text = []
            for b in bewertungen:
                ab = tab.loc[maske, f"clip_oben_{b['name']}"] + tab.loc[maske, f"clip_unten_{b['name']}"]
                werte_text.append(f"{fmt(100 * float(ab.mean()), 2)} %")
            z.append(f"| {label} | {int(maske.sum())} | " + " | ".join(werte_text) + " |")
    z.append("")
    z.append("## Je Lichtzustand\n")
    z.append("Abgeschnitten = Anteil der Pixel außerhalb des Bereichs global P1–P99, je Bild. Angegeben sind "
             "Mittel / Maximum über die Bilder des Lichtzustands.\n")
    z.append("| Lichtzustand | Bereich P1–P99 nur dieses Lichts (Training) | Stufen aktuell | "
             "Stufen global P1–P99 | Stufen pro Bild | hell abgeschnitten | dunkel abgeschnitten |")
    z.append("|---|---|---|---|---|---|---|")
    for lid in sorted(tab.light_id.unique()):
        b = bereiche_tab[(bereiche_tab.gruppe == lid) & (bereiche_tab.methode == "p1_p99")].iloc[0]
        lz = licht_zus[licht_zus.gruppe == lid].set_index("methode")
        z.append(f"| {licht_labels.get(lid, lid)} | {b.lo}–{b.hi} ({b.spanne}) | "
                 f"{fmt(lz.loc['aktuell', 'stufen_mittel'])} | {fmt(lz.loc['global_p1', 'stufen_mittel'])} | "
                 f"{fmt(lz.loc['bild_p1', 'stufen_mittel'])} | "
                 f"{fmt(lz.loc['global_p1', 'clip_oben_mittel_prozent'], 2)} % / "
                 f"{fmt(lz.loc['global_p1', 'clip_oben_max_prozent'], 1)} % | "
                 f"{fmt(lz.loc['global_p1', 'clip_unten_mittel_prozent'], 2)} % / "
                 f"{fmt(lz.loc['global_p1', 'clip_unten_max_prozent'], 1)} % |")
    z.append("")
    z.append("## Alle Verfahren (alle Bilder)\n")
    z.append("| Verfahren | Stufen je Bild (Mittel / Median) | RMSE (Grauwerte) | abgeschnitten dunkel / hell (Mittel) "
             "| hell abgeschnitten (Max. eines Bildes) |")
    z.append("|---|---|---|---|---|")
    for name, text in ALLE_VERFAHREN.items():
        r = gesamt_zus.loc[name]
        z.append(f"| {text} | {fmt(r.stufen_mittel)} / {fmt(r.stufen_median, 0)} | {fmt(r.rmse_mittel, 2)} | "
                 f"{fmt(r.clip_unten_mittel_prozent, 2)} % / {fmt(r.clip_oben_mittel_prozent, 2)} % | "
                 f"{fmt(r.clip_oben_max_prozent, 1)} % |")
    z.append("")
    objekte = tab[tab.state != EMPTY_STATE]
    for spalte, wort, anzahl in (("clip_oben_global_p1", "hell", 10), ("clip_unten_global_p1", "dunkel", 5)):
        z.append(f"## Bilder mit Bauteilen und den meisten {wort} abgeschnittenen Pixeln (global P1–P99)\n")
        if wort == "hell":
            z.append("Für die Sichtprüfung: Liegen die abgeschnittenen Pixel auf den Bauteilen (Glanzpunkte), "
                     "geht dort Struktur verloren. Liegen sie nur im Hintergrund, ist das unkritisch.\n")
        z.append(f"| Bild-ID | Zustand | Größe | Licht | Split | {wort} abgeschnitten |")
        z.append("|---|---|---|---|---|---|")
        for r in objekte.sort_values(spalte, ascending=False).head(anzahl).itertuples(index=False):
            z.append(f"| {r.image_id} | {r.state} | {r.size} | {r.light_id} | {r.split} | "
                     f"{fmt(100 * getattr(r, spalte), 2)} % |")
        z.append("")
    z.append("Einzelne Bilder lassen sich mit `--bilder <Bild-ID>,<Bild-ID>` zusätzlich in Abbildung 7 aufnehmen.\n")
    z.append("## Abbildungen (`abbildungen/`, je als PDF und PNG)\n")
    z.append("Alle Abbildungen sind 16 cm breit und für `\\includegraphics[width=\\textwidth]{…}` gedacht. Die Daten "
             "jeder Abbildung liegen unter gleichem Namen als CSV in `abbildungsdaten/`, die Beispielbilder als "
             f"einzelne Kacheln ({eingang.form_hw()[0]} × {eingang.form_hw()[1]} Pixel, unverändert) in `abbildungsdaten/kacheln/`.\n")
    z.append("| Datei | Inhalt | Daten |")
    z.append("|---|---|---|")
    z.append("| `abb01_grauwertverteilung` | (a) Grauwerte aller Trainingsbilder mit den 16 festen Stufen und den "
             "Perzentil-Bereichen, (b) leere Szenen gegen Szenen mit Bauteilen, logarithmisch | "
             "`abb01_grauwertverteilung.csv`, `abb01_bereiche.csv` |")
    z.append("| `abb02_grauwerte_je_lichtzustand` | Grauwerte je Lichtzustand mit den globalen Bereichen | "
             "`abb02_grauwerte_je_lichtzustand.csv`, `abb02_lichtzustaende.csv` |")
    z.append("| `abb03_belegung_der_stufen` | Belegung der 16 Stufen je Verfahren | "
             "`abb03_belegung_der_stufen.csv`, `abb03_stufen_je_bild.csv` |")
    z.append("| `abb04_genutzte_stufen_je_lichtzustand` | genutzte Stufen je Bild nach Lichtzustand | "
             "`abb04_genutzte_stufen_je_lichtzustand.csv` |")
    z.append("| `abb05_abgeschnittene_pixel` | abgeschnittene Pixel nach (a) Anzahl und (b) Größe der Bauteile | "
             "`abb05_abgeschnittene_pixel.csv` (enthält zusätzlich die Werte je Zustand) |")
    z.append("| `abb06_beispiele_alle_zustaende` | je Zustand ein Bild, Größe, Licht, Winkel und Platzierung "
             "wechseln | `abb06_beispiele_alle_zustaende.csv`, `kacheln/` |")
    z.append("| `abb07_beispiele_extremfaelle` | Bilder mit den meisten abgeschnittenen Pixeln (M2, M5) und die "
             "kontrastärmste leere Szene | `abb07_beispiele_extremfaelle.csv`, `kacheln/` |")
    z.append("")
    z.append("Weitere Tabellen: `bildstatistik.csv` (je Bild Perzentile, genutzte Stufen, abgeschnittene Anteile "
             "`clip_*`, RMSE je Verfahren, für die Vergleichsvorschrift zusätzlich `anteil_anderer_code_abschneiden`, "
             "dazu `anteil_0_oder_255`), `zusammenfassung.csv` (Mittelwerte nach Licht, Zustand, Größe, Split), "
             "`bereiche.csv` (Min/Max-, P0,5–P99,5- und P1–P99-Bereiche der Trainingsbilder, gesamt und je Licht).\n")
    z.append("## Definitionen und Interpretationsgrenzen\n")
    z.append("- Quantisierung bei Bereich [lo, hi]: q = clip(floor(15 · (x − lo) / (hi − lo) + 0,5), 0, 15), "
             "Modelleingang 17 · q. Für 0–255 bitgleich mit der bisherigen Quantisierung (geprüft).")
    z.append("- Perzentil aus dem Histogramm: kleinster Grauwert g, bei dem der Anteil der Pixel ≤ g mindestens p "
             "erreicht (entspricht numpy.percentile mit method=\"inverted_cdf\").")
    z.append("- Vergleichsvorschrift „obere vier Bit“: q = x >> 4, Rückabbildung 16 · q + 8 (Intervallmitte), "
             "fester Bereich 0–255.")
    z.append("- Gewinn in Bit = log2(255 / (hi − lo)): um so viel feiner werden die Stufen gegenüber 0–255.")
    z.append("- RMSE: Rekonstruktion lo + q · (hi − lo) / 15 im ursprünglichen Grauwertmaßstab gegen den 8-Bit-Master. "
             "Er enthält Rundungs- und Abschneidefehler und wiegt alle Pixel gleich, auch den Hintergrund.")
    z.append("- Der Vergleich zwischen leeren Szenen und Szenen mit Bauteilen gibt Hinweise auf die räumliche "
             "Verteilung von Clipping, ersetzt aber keine pixelgenaue Segmentierung der Objekte.")
    z.append("- Der Test enthält keine Eignungsschwelle und keine automatische Verfahrenswahl.")
    pfad.write_text("\n".join(z) + "\n", encoding="utf-8")
    return bewertungen

def main():
    parser = argparse.ArgumentParser(
        description="Deskriptive Gegenüberstellung: 4-Bit-Quantisierung im Bereich 0–255 und Perzentilbereiche.")
    parser.add_argument("--dataset", required=True, help="Datensatzordner (wie bei validate_dataset.py)")
    parser.add_argument("--output-dir", required=True, help="Ausgabeordner (leer oder noch nicht vorhanden)")
    parser.add_argument("--config", default=str(ROOT / "config" / "experiment.yaml"))
    parser.add_argument("--bilder", default="", help="zusätzliche Beispielbilder, Bild-IDs mit Komma getrennt")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plot_stil(plt)
    cfg = load_config(args.config)
    try:
        index = load_experiment_index(args.dataset, cfg)
    except (ValueError, FileNotFoundError) as fehler:
        print(f"ABBRUCH: {fehler}", file=sys.stderr)
        sys.exit(2)
    out = Path(args.output_dir).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        print(f"ABBRUCH: Ausgabeordner {out} existiert bereits und ist nicht leer. "
              "Anderen Ordner angeben.", file=sys.stderr)
        sys.exit(2)
    out.mkdir(parents=True, exist_ok=True)

    tab = image_split_table(index.frame, index.scene_split)
    tab = tab.merge(index.frame[["image_id", "path8"]], on="image_id", validate="one_to_one")
    tab = tab.sort_values("image_id").reset_index(drop=True)
    tab.loc[tab.state == EMPTY_STATE, "size"] = "leer"
    tab["light_id"] = tab.light_id.astype(str)
    tab["anzahl_teile"] = [str(s)[1:].count("1") for s in tab.state]
    rundung_pruefen()
    print(f"Lese {len(tab)} 8-Bit-Master ...")
    bilder = np.stack([load_u8(p) for p in tab.path8])
    if bilder.ndim != 3 or bilder.shape[1:] != eingang.form_hw():
        raise RuntimeError(f"Unerwartete Bildform {bilder.shape}")
    if not np.array_equal(17 * quantisieren(bilder, 0, 255).astype(np.uint16),
                          quantize_4bit_u8(bilder).astype(np.uint16)):
        raise RuntimeError("Interne Prüfung: Bereich 0-255 reproduziert quantize_4bit_u8 nicht")
    hists = np.stack([np.bincount(b.ravel(), minlength=256) for b in bilder])
    for spalte, anteil in (("bild_p05", 0.005), ("bild_p1", 0.01), ("bild_p99", 0.99), ("bild_p995", 0.995)):
        tab[spalte] = [perzentil(h, anteil) for h in hists]
    tab["bild_min"] = bilder.min(axis=(1, 2))
    tab["bild_max"] = bilder.max(axis=(1, 2))
    tab["bild_spanne_p1_p99"] = tab.bild_p99 - tab.bild_p1
    train_hist = hists[(tab.split == "training").to_numpy()].sum(axis=0)
    bereiche = {
        "aktuell": (0, 255),
        "global_p1": bereich(train_hist, 0.01, 0.99),
        "global_p05": bereich(train_hist, 0.005, 0.995),
    }
    mm = min_max(train_hist)
    print("Werte Verfahren aus ...")
    codes_gesamt = auswerten(bilder, tab, bereiche)
    zus = zusammenfassung(tab)
    bereiche_tab = bereichstabelle(hists, tab)
    licht_labels = licht_beschriftungen(index.plan_path, sorted(tab.light_id.unique()))
    spalten = (["image_id", "split", "state", "anzahl_teile", "size", "light_id", "camera_angle", "placement_id",
                "group_id", "bild_min", "bild_p05", "bild_p1", "bild_p99", "bild_p995", "bild_max",
                "bild_spanne_p1_p99"]
               + [f"{groesse}_{name}" for name in ALLE_VERFAHREN
                  for groesse in ("lo", "hi", "stufen", "clip_unten", "clip_oben", "rmse", "rmse_eingang")]
               + ["anteil_anderer_code_abschneiden", "anteil_0_oder_255"])
    tab[spalten].to_csv(out / "bildstatistik.csv", index=False, float_format="%.6g")
    zus.to_csv(out / "zusammenfassung.csv", index=False, float_format="%.6g")
    bereiche_tab.to_csv(out / "bereiche.csv", index=False, float_format="%.6g")
    print("Schreibe Abbildungsdaten und Abbildungen ...")
    daten = out / "abbildungsdaten"
    daten.mkdir()
    abbildungen = out / "abbildungen"
    zusatz = [b.strip() for b in args.bilder.split(",") if b.strip()]
    kacheln = daten / "kacheln"
    d01 = daten_abb01(hists, tab)
    bereiche_df = daten_bereiche_abb(bereiche, mm)
    d02, lichter = daten_abb02(hists, tab, licht_labels, bereiche_tab)
    d03, mittel = daten_abb03(codes_gesamt, tab)
    d04 = daten_abb04(tab, licht_labels)
    d05 = daten_abb05(tab)
    d06 = daten_beispiele(bilder, tab, beispiele_zustaende(tab), bereiche, kacheln)
    d07 = daten_beispiele(bilder, tab, beispiele_extreme(tab, zusatz), bereiche, kacheln)
    for frame, name in ((d01, "abb01_grauwertverteilung"), (bereiche_df, "abb01_bereiche"),
                        (d02, "abb02_grauwerte_je_lichtzustand"), (lichter, "abb02_lichtzustaende"),
                        (d03, "abb03_belegung_der_stufen"), (mittel, "abb03_stufen_je_bild"),
                        (d04, "abb04_genutzte_stufen_je_lichtzustand"), (d05, "abb05_abgeschnittene_pixel"),
                        (d06, "abb06_beispiele_alle_zustaende"), (d07, "abb07_beispiele_extremfaelle")):
        frame.to_csv(daten / f"{name}.csv", index=False, float_format="%.6g")
    abb01(plt, d01, bereiche_df, abbildungen)
    abb02(plt, d02, lichter, bereiche_df, abbildungen)
    abb03(plt, d03, mittel, abbildungen)
    abb04(plt, d04, abbildungen)
    abb05(plt, d05, abbildungen)
    abb_beispiele(plt, d06, kacheln, abbildungen, "abb06_beispiele_alle_zustaende")
    abb_beispiele(plt, d07, kacheln, abbildungen, "abb07_beispiele_extremfaelle")
    bewertungen = bericht(out / "ergebnis.md", args, tab, bereiche, bereiche_tab,
                          zus, mm, licht_labels)
    print("\n" + "=" * 72)
    print("Perzentil-Vergleich auf Trainings- und Validierungsbildern (keine Methodenwahl):")
    for b in bewertungen:
        print(f"{b['text']} ({b['lo']}–{b['hi']}): theoretisch feinere Stufen um "
              f"{fmt(b['gewinn'], 2)} Bit; RMSE-Rückabbildung {fmt(b['rmse'], 2)}, "
              f"RMSE-Netzeingabe {fmt(b['rmse_modelleingang'], 2)}; "
              f"außerhalb des Bereichs mit Bauteilen {fmt(b['ab_bauteile'], 2)} %, "
              f"leer {fmt(b['ab_leer'], 2)} %")
    vorstudie = tab[tab.split.isin(("training", "validation"))]
    print(f"Obere vier Bit (16 · q + 8) statt Pipeline-Quantisierung (17 · q): RMSE "
          f"{fmt(float(vorstudie.rmse_abschneiden.mean()), 2)} statt {fmt(float(vorstudie.rmse_aktuell.mean()), 2)}; "
          f"anderer Code bei {fmt(100 * float(vorstudie.anteil_anderer_code_abschneiden.mean()), 1)} % der Pixel")
    print("Die Hauptversuche verwenden unabhängig davon den fest definierten Bereich 0–255.")
    print("=" * 72)
    print(f"Ergebnisse: {out}")

if __name__ == "__main__":
    main()