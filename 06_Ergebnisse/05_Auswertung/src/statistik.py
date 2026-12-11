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
#   06_Ergebnisse/05_Auswertung/src/statistik.py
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
from .basis import KLASSEN, ZUSTAENDE, fail, pruefe

EINORDNUNG_DE = {
    "relevanter Unterschied": "relevanter Unterschied",
    "Unterschied nachweisbar, aber kleiner als die Relevanzschwelle": "nachweisbar, kleiner als Relevanzschwelle",
    "Unterschied nachweisbar, Relevanz nicht ausgeschlossen": "nachweisbar, Relevanz offen",
    "praktisch aequivalent": "praktisch äquivalent",
    "nicht entscheidbar": "nicht entscheidbar",
}

def einordnen(ci90, ci95, schwelle):
    """Lakens (2017), Lakens et al. (2018); Minimum-Effekt-Test nach Murphy & Myors (1999).

    Identisch zur Regel der Modellentwicklung (src/metrics.py, classify_effect).
    """
    verschieden = ci95[0] > 0 or ci95[1] < 0
    aequivalent = -schwelle < ci90[0] and ci90[1] < schwelle
    relevant = verschieden and (ci90[0] > schwelle or ci90[1] < -schwelle)
    if relevant:
        return "relevanter Unterschied"
    if verschieden and aequivalent:
        return "nachweisbar, kleiner als Relevanzschwelle"
    if aequivalent:
        return "praktisch äquivalent"
    if verschieden:
        return "nachweisbar, Relevanz offen"
    return "nicht entscheidbar"

def _cluster(df: pd.DataFrame) -> pd.Series:
    szene = "S:" + df["part_id"].astype(str) + "|" + df["placement_id"].astype(str)
    gruppe = "G:" + df["group_id"].astype(str)
    return szene.where(df["state"] != ZUSTAENDE[0], gruppe)

class GekreuzterBootstrap:
    """Bootstrap-Verteilungen von Makro-F1 und Exact Match für viele Konfigurationen.

    tabellen: {Schlüssel: DataFrame mit Testvorhersagen aller Seeds (Spalte seed)}.
    """
    def __init__(self, tabellen: dict, ziehungen: int, startwert: int, block: int = 500):
        self.schluessel = list(tabellen)
        self.index = {k: i for i, k in enumerate(self.schluessel)}
        erste = next(iter(tabellen.values()))
        self.seeds = sorted(erste.seed.unique().tolist())
        ref = erste[erste.seed == self.seeds[0]].copy()
        ref["cluster"] = _cluster(ref)
        ref = ref.sort_values("image_id").reset_index(drop=True)
        self.einheiten = sorted(set(zip(ref.state, ref.cluster)), key=lambda x: (ZUSTAENDE.index(x[0]), x[1]))
        einheit_idx = {e: i for i, e in enumerate(self.einheiten)}
        ref_einheit = np.array([einheit_idx[(s, c)] for s, c in zip(ref.state, ref.cluster)])
        ref_ids = ref.image_id.to_numpy()
        ref_wahr = ref[[f"true_{k}" for k in KLASSEN]].to_numpy()
        S, K, U = len(self.seeds), len(self.schluessel), len(self.einheiten)
        self.zaehler = np.zeros((S, K, U, 3, 3))   # tp, fp, fn je Klasse
        self.em = np.zeros((S, K, U, 2))           # richtig, Anzahl
        for k, tab in tabellen.items():
            pruefe(sorted(tab.seed.unique().tolist()) == self.seeds, f"Bootstrap {k}: Seeds abweichend")
            for si, seed in enumerate(self.seeds):
                t = tab[tab.seed == seed].sort_values("image_id")
                pruefe(len(t) == len(ref) and np.array_equal(t.image_id.to_numpy(), ref_ids),
                       f"Bootstrap {k}, Seed {seed}: Testbilder weichen ab")
                wahr = t[[f"true_{c}" for c in KLASSEN]].to_numpy()
                pruefe(np.array_equal(wahr, ref_wahr), f"Bootstrap {k}: Labels weichen ab")
                vorh = t[[f"pred_{c}" for c in KLASSEN]].to_numpy()
                ki = self.index[k]
                for ci in range(3):
                    np.add.at(self.zaehler[si, ki, :, ci, 0], ref_einheit, (wahr[:, ci] == 1) & (vorh[:, ci] == 1))
                    np.add.at(self.zaehler[si, ki, :, ci, 1], ref_einheit, (wahr[:, ci] == 0) & (vorh[:, ci] == 1))
                    np.add.at(self.zaehler[si, ki, :, ci, 2], ref_einheit, (wahr[:, ci] == 1) & (vorh[:, ci] == 0))
                np.add.at(self.em[si, ki, :, 0], ref_einheit, t.exact_match.to_numpy())
                np.add.at(self.em[si, ki, :, 1], ref_einheit, 1)
        self.n_einheiten = U
        self.einheiten_je_zustand = {z: sum(1 for e in self.einheiten if e[0] == z) for z in ZUSTAENDE}
        pruefe(min(self.einheiten_je_zustand.values()) >= 2, "Bootstrap: zu wenige Testeinheiten je Zustand")
        self.f1_seed, self.em_seed = self._metriken(np.ones((1, U)), None)
        self.f1_seed, self.em_seed = self.f1_seed[0], self.em_seed[0]   # S x K
        rng = np.random.default_rng(int(startwert))
        schichten = [np.array([i for i, e in enumerate(self.einheiten) if e[0] == z]) for z in ZUSTAENDE]
        self.f1_boot = np.empty((ziehungen, K))
        self.em_boot = np.empty((ziehungen, K))
        for start in range(0, ziehungen, block):
            b = min(block, ziehungen - start)
            gw = np.zeros((b, U))
            for sch in schichten:
                n = len(sch)
                gezogen = rng.choice(sch, size=(b, n - 1), replace=True)
                for r in range(b):
                    gw[r] += np.bincount(gezogen[r], minlength=U) * (n / (n - 1))
            sw = np.zeros((b, S))
            gezogen_s = rng.integers(S, size=(b, S - 1))
            for r in range(b):
                sw[r] = np.bincount(gezogen_s[r], minlength=S) / (S - 1)
            f1, em = self._metriken(gw, None)              # b x S x K
            self.f1_boot[start:start + b] = np.einsum("bs,bsk->bk", sw, f1)
            self.em_boot[start:start + b] = np.einsum("bs,bsk->bk", sw, em)
        self.ziehungen = ziehungen
        self.startwert = startwert

    def _metriken(self, gewichte, _):
        summe = np.einsum("bu,skuct->bskct", gewichte, self.zaehler, optimize=True)
        tp, fp, fn = summe[..., 0], summe[..., 1], summe[..., 2]
        nenner = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, nenner, out=np.zeros_like(nenner), where=nenner > 0).mean(axis=-1)
        e = np.einsum("bu,skuc->bskc", gewichte, self.em, optimize=True)
        em = e[..., 0] / e[..., 1]
        return f1 * 100, em * 100

    def _gewichte(self, terme):
        w = np.zeros(len(self.schluessel))
        for koeff, schluessel in terme:
            if schluessel not in self.index:
                fail(f"Bootstrap: unbekannte Konfiguration {schluessel}")
            w[self.index[schluessel]] += float(koeff)
        return w

    def kontrast(self, terme, metrik="f1") -> dict:
        """terme: [(Koeffizient, Schlüssel), ...]; Ergebnis in Prozentpunkten."""
        w = self._gewichte(terme)
        je_seed = (self.f1_seed if metrik == "f1" else self.em_seed) @ w
        boot = (self.f1_boot if metrik == "f1" else self.em_boot) @ w
        return {
            "delta": float(je_seed.mean()),
            "sd_seeds": float(je_seed.std(ddof=1)),
            "min_seed": float(je_seed.min()),
            "max_seed": float(je_seed.max()),
            "seeds_positiv": int((je_seed > 0).sum()),
            "seeds_negativ": int((je_seed < 0).sum()),
            "ci90": tuple(float(x) for x in np.quantile(boot, [0.05, 0.95])),
            "ci95": tuple(float(x) for x in np.quantile(boot, [0.025, 0.975])),
            "je_seed": je_seed,
        }

def t_intervall(werte, niveau=0.95):
    from scipy.stats import t
    x = np.asarray(werte, dtype=float)
    n = len(x)
    h = t.ppf(0.5 + niveau / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean() - h), float(x.mean() + h)