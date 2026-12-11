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
#   06_Ergebnisse/05_Auswertung/tests/test_bildstatistik.py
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



import sys
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

modellentwicklung = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(modellentwicklung / "01_perzentiltest"))
sys.path.insert(0, str(modellentwicklung))
import percentile_quantization_check as vorversuch  # noqa: E402
sys.modules.pop("src", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import bildstatistik  # noqa: E402
rng = np.random.default_rng(1)
ordner = Path(tempfile.mkdtemp()) / "dataset_8bit_master" / "x"
ordner.mkdir(parents=True)
ids, bilder = [f"bild{i:03d}" for i in range(60)], []
for i in ids:
    b = np.clip(rng.normal(rng.uniform(40, 200), rng.uniform(5, 40), (96, 96)), 0, 255).astype(np.uint8)
    b[0, :3] = (0, 255, 128)
    bilder.append(b)
    Image.fromarray(b).save(ordner / f"{i}.png")
split = ["training"] * 40 + ["validation"] * 10 + ["test"] * 10
liste = pd.DataFrame({"bild_id": ids, "split": split,
                      "belegungszustand": ["S" + "".join(rng.choice(list("01"), 3)) for _ in ids]})
neu, bereiche = bildstatistik.berechnen(liste, bildstatistik.finde_bilder(ordner.parents[1]))
x = np.stack(bilder)
hists = [np.bincount(b.ravel(), minlength=256) for b in x]
ref = pd.DataFrame({"bild_p1": [vorversuch.perzentil(h, .01) for h in hists],
                    "bild_p99": [vorversuch.perzentil(h, .99) for h in hists]})
train = sum(h for h, s in zip(hists, split) if s == "training")
grenzen = {"aktuell": (0, 255), "global_p1": vorversuch.bereich(train, .01, .99),
           "global_p05": vorversuch.bereich(train, .005, .995), "bild_p1": None}
vorversuch.auswerten(x, ref, grenzen)
spalten = [c for c in ref.columns if not c.startswith(("lo_", "hi_"))]
abw = max(float(np.abs(ref[c].to_numpy(float) - neu[c].to_numpy(float)).max()) for c in spalten)
assert abw < 1e-6, f"Abweichung {abw}"
assert tuple(bereiche.loc[0, ["lo", "hi"]]) == grenzen["global_p1"]
print(f"bestanden: {len(spalten)} Kennzahlen für {len(ids)} Bilder identisch, Grenzen {grenzen['global_p1']}")