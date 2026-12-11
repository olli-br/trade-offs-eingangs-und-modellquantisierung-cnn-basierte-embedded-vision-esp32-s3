<div align="center">

# 03 · Modellentwicklung

**Training, INT8-Quantisierung und statistischer Vergleich der neun Konfigurationen am PC**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18.1-FF6F00?logo=tensorflow&logoColor=white)
![Modell](https://img.shields.io/badge/Modell-MobileNetV2_α_0,35-555)
![Eingang](https://img.shields.io/badge/Eingang-96×96_·_8_Bit_·_4_Bit_R_·_4_Bit_A-555)
![Seeds](https://img.shields.io/badge/Hauptseeds-5-555)

[Überblick](#1-überblick) · [Eingangsquantisierung](#2-eingangsquantisierung) · [MobileNetV2](#3-modell-mobilenetv2-mit-graustufen-eingang) · [Aufteilung](#4-datensatz-und-aufteilung) · [Training](#5-training-und-modellquantisierung) · [Statistik](#6-statistische-auswertung) · [Code](#9-aufbau-des-codes) · [Start](#10-einrichtung-und-start)

</div>

---

Ein MobileNetV2 erkennt in einem Graubild, ob **Schraube**, **Mutter** und **Unterlegscheibe** vorhanden sind. Dieses Teilprojekt trainiert das Netz für drei Bildquellen, erzeugt daraus je ein FP32-Modell und zwei INT8-Modelle (PTQ und QAT), vergleicht die neun Konfigurationen gepaart über fünf Trainingsseeds und stellt die Modelle mit Referenzausgaben für den ESP32-S3 bereit.

| Eingang | Ergebnis | Weiter in |
|---|---|---|
| Datensatz aus [`02_Datenerfassung`](../02_Datenerfassung/README.md) | TFLite-Modelle, Vorhersagen je Bild und Seed, gepaarte Kontraste, Referenzausgaben und Modellpaket für den Mikrocontroller | [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md), [`06_Ergebnisse`](../06_Ergebnisse/README.md) |

> **Hinweis zu den Ergebnissen**  
> Diese README beschreibt Methodik, Code und Bedienung. Der Durchlauf der Arbeit liegt in [`06_Ergebnisse/02_Modellentwicklung`](../06_Ergebnisse/02_Modellentwicklung/), ausgewertet in [`06_Ergebnisse/06_Finale_Ergebnisse`](../06_Ergebnisse/06_Finale_Ergebnisse/README.md).

## Inhalt

1. [Überblick](#1-überblick)
2. [Eingangsquantisierung](#2-eingangsquantisierung)
3. [Modell: MobileNetV2 mit Graustufen-Eingang](#3-modell-mobilenetv2-mit-graustufen-eingang)
4. [Datensatz und Aufteilung](#4-datensatz-und-aufteilung)
5. [Training und Modellquantisierung](#5-training-und-modellquantisierung)
6. [Statistische Auswertung](#6-statistische-auswertung)
7. [Messseed und Modellpaket für den Mikrocontroller](#7-messseed-und-modellpaket-für-den-mikrocontroller)
8. [Zusatzversuche](#8-zusatzversuche)
9. [Aufbau des Codes](#9-aufbau-des-codes)
10. [Einrichtung und Start](#10-einrichtung-und-start)
11. [Ausgabe eines Durchlaufs](#11-ausgabe-eines-durchlaufs)
12. [Grenzen](#12-grenzen)

---

## 1. Überblick

Zwei Faktoren werden vollständig gekreuzt. Daraus entstehen **neun Hauptkonfigurationen**:

| Bildquelle ↓ · Modell → | FP32 | INT8 · PTQ | INT8 · QAT |
|---|:-:|:-:|:-:|
| **8 Bit** | `8bit/FP32` | `8bit/PTQ` | `8bit/QAT` |
| **4 Bit R** (Rundung) | `4bit_round/FP32` | `4bit_round/PTQ` | `4bit_round/QAT` |
| **4 Bit A** (Abschneiden) | `4bit_cut/FP32` | `4bit_cut/PTQ` | `4bit_cut/QAT` |

Für jede Bildquelle wird ein eigenes Modell trainiert. Die 4-Bit-Modelle sehen also schon im Training nur die 16 Grauwerte ihrer Kennlinie. Der Code ist in fünf Teile gegliedert, die einzeln oder gemeinsam über `run_all.sh` laufen:

```mermaid
flowchart LR
    D[("Datensatz")] --> T1["01 · Perzentiltest<br/>Bildstatistik der Kennlinien"]
    D --> T2["02 · Hauptvergleich 96 × 96<br/>Pilotstudie, 5 Seeds,<br/>FP32 / PTQ / QAT, Statistik"]
    T2 -->|"eingefrorener Plan"| T3["03 · Zusatz 128 × 128"]
    T2 -->|"eingefrorener Plan"| T4["04 · Zusatz Fehlerdiffusion"]
    T2 -->|"Referenzlauf"| T5["05 · PTQ-Diagnose"]
    T2 -->|"Modelle,<br/>Referenzausgaben"| M["04_Mikrocontroller_Inferenz"]
```

| Teil | Ordner | Aufgabe |
|:-:|---|---|
| 01 | [`01_perzentiltest/`](01_perzentiltest/) | Vorversuch: beide 4-Bit-Kennlinien und mögliche Perzentilbereiche anhand der Bildstatistik |
| 02 | [`02_hauptvergleich_96x96/`](02_hauptvergleich_96x96/) | Pilotstudie, fünf Hauptseeds mit FP32, PTQ und QAT, gepaarte Statistik, Kreuzbetrieb, Modellpaket |
| 03 | [`03_zusatzvergleich_128x128/`](03_zusatzvergleich_128x128/) | dieselben neun Konfigurationen bei 128 × 128 Pixeln |
| 04 | [`04_zusatzvergleich_dithering/`](04_zusatzvergleich_dithering/) | Rundung und Abschneiden jeweils mit Floyd–Steinberg-Fehlerdiffusion |
| 05 | [`05_ptq_diagnose/`](05_ptq_diagnose/) | Eingrenzung des PTQ-Verlusts bei 4 Bit über geänderte Kalibrierung |

**Grundsätze**

- **Gepaart:** Alle Bildquellen stammen aus denselben Aufnahmen. Je Seed sind Startgewichte, Augmentierung, Bildreihenfolge und Zahl der Optimierungsschritte für alle Varianten gleich.
- **Keine Auswahl auf Testdaten:** Trainingsplan, bevorzugtes INT8-Verfahren und Messseed werden nur aus Trainings- und Validierungsdaten bestimmt.
- **Prüfbar:** Alle Sollwerte stehen in [`config/experiment.yaml`](config/experiment.yaml), die Aufteilung in [`config/dataset_split.csv`](config/dataset_split.csv). Jeder Lauf prüft beides vor dem Training und legt einen neuen Ergebnisordner an.

## 2. Eingangsquantisierung

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/eingangsquantisierung_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/eingangsquantisierung_light.png">
  <img src="docs/images/readme/eingangsquantisierung_light.png" width="100%" alt="Kennlinien der 4-Bit-Quantisierung durch Rundung und Abschneiden sowie dasselbe Validierungsbild in 8 Bit, 4 Bit R und 4 Bit A">
</picture>
</p>

Der Grauwertbereich ist fest 0 bis 255. Aus dem 8-Bit-Grauwert `x` entstehen zwei 4-Bit-Varianten mit je 16 Stufen:

| Variante | Code `q` (0–15) | Rekonstruierter Grauwert | Stufen |
|---|---|---|---|
| **4 Bit R** (Rundung) | `q = (15x + 127) // 255` | `17q` | 0, 17, 34, …, 255 |
| **4 Bit A** (Abschneiden) | `q = x >> 4` | `16q + 8` (Intervallmitte) | 8, 24, 40, …, 248 |

- **Rundung** verteilt die Stufen gleichmäßig und trifft Schwarz und Weiß exakt. `(15x + 127) // 255` entspricht für alle 8-Bit-Werte genau der kaufmännischen Rundung von `x / 17`.
- **Abschneiden** behält nur die oberen vier Bit. Auf dem Mikrocontroller ist das eine einzige Bitoperation, `(x & 0xF0) | 8`, erreicht aber 0 und 255 nicht.
- **Fehler:** Beide weichen höchstens um 8 Grauwerte ab (Effektivwert über alle 256 Werte: R 4,9, A 4,6). Sie unterscheiden sich in der Lage der Stufengrenzen.
- **Speicherung:** Zwei Codes je Byte, das erste Pixel in den oberen vier Bit. Ein 96 × 96-Bild belegt **4.608 statt 9.216 Byte**. Vor dem Training wird für jedes Bild geprüft, dass Packen und Entpacken wieder genau dieses Bild ergeben.
- **Im Netz** wird immer der rekonstruierte Grauwert `g` verwendet: FP32 erhält `(g − 128) / 128`, INT8 direkt `g − 128`. „4 Bit“ bezeichnet also die gespeicherte Bildquelle, nicht die Rechengenauigkeit des Netzes.

## 3. Modell: MobileNetV2 mit Graustufen-Eingang

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/mobilenetv2_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/mobilenetv2_light.png">
  <img src="docs/images/readme/mobilenetv2_light.png" width="100%" alt="Aufbau des verwendeten MobileNetV2 mit α 0,35 bei 96 × 96 Pixeln: Ausgabeformen je Stufe, eingefrorener Teil, Fine-Tuning ab block_13_expand und neuer Multi-Label-Kopf">
</picture>
</p>

MobileNetV2 ist ein für mobile und eingebettete Geräte entworfenes Faltungsnetz. Statt gewöhnlicher Faltungen nutzt es **tiefenweise separierbare Faltungen**: Eine 3 × 3-Faltung je Kanal erfasst die räumliche Struktur, eine 1 × 1-Faltung mischt danach die Kanäle. Das spart gegenüber einer vollen 3 × 3-Faltung etwa den Faktor 8 bis 9 an Rechenoperationen. Jeder Block ist ein **Inverted Residual mit linearem Engpass**: Er erweitert die Kanäle um den Faktor 6, filtert räumlich und projiziert ohne Aktivierungsfunktion auf wenige Kanäle zurück. Haben Ein- und Ausgang dieselbe Form, wird der Eingang addiert.

| Festlegung | Wert | Begründung |
|---|---|---|
| Breitenfaktor α | 0,35 | kleinste Keras-Breite mit ImageNet-Gewichten, hält Modelldatei und Tensor-Arena klein |
| Eingang | 96 × 96 × 1 (Zusatz: 128 × 128 × 1) | Graubild aus dem Y-Kanal der Kamera |
| Vortraining | ImageNet, Gewichte der ersten Faltung über R, G und B summiert | ein Graubild ergibt dieselbe Ausgabe wie ein RGB-Bild mit drei gleichen Kanälen (geprüft auf 10⁻⁴) |
| Kopf | Global Average Pooling → Dropout 0,2 → Dense(3) mit Sigmoid | **Multi-Label**: je Bauteilart eine Wahrscheinlichkeit, Schwelle 0,5, zusammen einer von 8 Belegungszuständen |
| Training | binäre Kreuzentropie, Adam, Batchgröße 32 | passend zu drei unabhängigen Sigmoid-Ausgängen |
| Parameter | 413.763 (davon Backbone 409.920) | |

**Kenngrößen.** Hauptkenngröße ist der **Makro-F1-Wert**: F1 = 2 · Präzision · Recall / (Präzision + Recall) je Bauteilart, gemittelt über die drei Arten. Ergänzend: **Exact Match** (alle drei Entscheidungen eines Bildes richtig), F1 je Bauteilart, binäre Kreuzentropie und Brier-Score.

## 4. Datensatz und Aufteilung

**2.400 Bilder** in acht Belegungszuständen `S000` bis `S111` (Ziffern für Schraube, Mutter, Unterlegscheibe). Eine **Szene** ist ein Bauteilset in einer Platzierung. Sie wird unter drei Kamerawinkeln mit je fünf Drehtellerstellungen aufgenommen, also 15 Bilder.

<details>
<summary><b>Aufbau der Bildkennung</b>, z. B. <code>B0001_W0_T0_P0_D0_L0</code></summary>

| Kürzel | Bedeutung | Stufen |
|---|---|---|
| `W` | Kamerawinkel | 0°, 10°, 20° |
| `T` | Bauteilset, je Zustand mit Objekten 4 Sets (M2 bis M5) | eindeutig je Zustand |
| `P` | Platzierung der Teile | P0 bis P4 |
| `D` | Drehtellerstellung | 0°, 72°, …, 288° |
| `L` | Lichtprofil | L0 bis L4 |

</details>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/datensatz_split_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/datensatz_split_light.png">
  <img src="docs/images/readme/datensatz_split_light.png" width="100%" alt="Zuordnung aller Szenen zu Training, Validierung und Test je Belegungszustand, Bauteilgröße und Platzierung">
</picture>
</p>

### 4.1 Szenengetrennte, geschichtete Aufteilung (60/20/20)

- **Szenengetrennt:** Alle 15 Bilder einer Szene liegen in derselben Teilmenge. Validierung und Test enthalten damit nur Anordnungen, die im Training unter keinem Kamerawinkel vorkommen. Gemessen wird so die Erkennung neuer Anordnungen, nicht das Wiedererkennen bekannter Szenen.
- **Geschichtet:** Für jede der 28 Kombinationen aus Zustand mit Objekten und Größe gibt es fünf Szenen. **Drei gehen ins Training, eine in die Validierung, eine in den Test.** Jede Kombination ist damit in allen drei Teilmengen vertreten.
- **Ausgeglichen:** Welche Platzierung in Validierung und Test geht, wird so gewählt, dass alle Platzierungen möglichst gleich oft vorkommen. Die 60 Gruppen ohne Objekte werden im selben Verhältnis geteilt, je Kamerawinkel vier in Validierung und vier in Test.
- **Deterministisch:** Die Zuordnung folgt allein aus dem Aufnahmeplan und einem festen Seed (`split.assignment_seed` = 20262100). Modellergebnisse gehen nicht ein.

| | Training | Validierung | Test |
|---|:-:|:-:|:-:|
| Bilder | 1.440 | 480 | 480 |
| Szenen mit Objekten + leere Gruppen | 84 + 36 | 28 + 12 | 28 + 12 |
| je Zustand mit Objekten | 12 Szenen (3 je Größe) | 4 Szenen (1 je Größe) | 4 Szenen (1 je Größe) |

Aus der Validierung werden zusätzlich **24 Verifikationsbilder** für die Messungen auf dem Mikrocontroller gewählt: je Zustand drei Bilder aus drei verschiedenen Szenen, eines je Kamerawinkel, jeweils an der Drehtellerstellung D2.

<details>
<summary><b>Warum 60/20/20?</b></summary>

Bei 4 Größen × 5 Platzierungen je Zustand ist 3/1/1 die einzige Aufteilung, in der jede Kombination aus Zustand und Größe in allen drei Teilmengen vorkommt. Gegenüber 70/15/15 steigt die Zahl unabhängiger Testeinheiten von 30 auf 40. Da die Bilder einer Szene stark korrelieren, bestimmt vor allem diese Zahl die Genauigkeit der Schätzung. Die Intervalle werden etwa um den Faktor √(30/40) ≈ 0,87 schmaler. Der Preis sind 84 statt 98 Trainingsszenen, der alle Varianten gleich trifft.

</details>

### 4.2 Finaler Datensatz-Split (`config/dataset_split.csv`)

Die Datei ordnet alle 2.400 Bilder fest Training, Validierung und Test zu und gilt für alle Modelle, Bildquellen und Seeds. Sie **ersetzt die vorläufige Zuordnung des Aufnahmeplans**: Dort lagen bei 92 der 140 Szenen mit Objekten die Gruppen einer Szene in verschiedenen Teilmengen. Die Ablageordner `training/`, `validation/` und `test/` der Datenerfassung bleiben unverändert und bestimmen nur, wo ein Bild liegt.

Bei jedem Lauf berechnet die Pipeline die Aufteilung neu und vergleicht sie Bild für Bild mit der Datei. Bei der kleinsten Abweichung bricht sie vor dem ersten Training ab.

<details>
<summary><b>Spalten der Datei</b></summary>

| Spalte | Bedeutung |
|---|---|
| `image_id`, `filename` | Bild aus dem Aufnahmeplan |
| `split` | **maßgebliche Zuordnung**: `training`, `validation` oder `test` |
| `state`, `size`, `part_id`, `placement_id` | Zustand, Größe M2 bis M5 (leer bei `S000`), Bauteilset, Platzierung |
| `camera_angle`, `turntable_id`, `light_id` | Aufnahmebedingungen |
| `group_id`, `scene_id` | Aufnahmegruppe und Szene |
| `verification` | `1` für die 24 Verifikationsbilder |
| `storage_split` | Ablageordner seit der Aufnahme |

Neu erzeugen lässt sie sich mit `scripts/create_dataset_split.py`. Ohne Training prüfen lässt sie sich mit:

```bash
python scripts/validate_dataset.py --dataset "/Pfad/zum/Datensatz"
```

</details>

## 5. Training und Modellquantisierung

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/trainingsplan_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/trainingsplan_light.png">
  <img src="docs/images/readme/trainingsplan_light.png" width="100%" alt="Trainingsplan je Seed: Kopftraining, Fine-Tuning und Abschlussphase in einem FP32- und einem QAT-Zweig, daraus fp32, int8_ptq und int8_qat">
</picture>
</p>

Je Seed und Bildquelle läuft das Training in drei Phasen. Nach Kopftraining und Fine-Tuning teilt es sich in zwei Zweige, die vom selben Zwischenstand aus gleich lang weitertrainiert werden:

| Modell | Entstehung | Datei |
|---|---|---|
| **FP32** | Abschlussphase ohne Quantisierung | `fp32.tflite` |
| **PTQ** | dieselben Gewichte wie FP32, danach INT8-Konvertierung mit 320 Kalibrierbildern | `int8_ptq.tflite` |
| **QAT** | Abschlussphase mit simulierter 8-Bit-Quantisierung | `int8_qat.tflite` |

Damit misst **PTQ − FP32** allein den Effekt der nachträglichen Quantisierung und **QAT − PTQ** den Effekt des quantisierungsbewussten Trainings bei gleich vielen Optimierungsschritten.

**Wie die beiden INT8-Verfahren arbeiten.** Beide nutzen das affine Schema von TensorFlow Lite, `x ≈ s · (q − z)` mit Skala `s`, Nullpunkt `z` und `q` von −128 bis 127. Gewichte werden kanalweise quantisiert, Biaswerte als int32. Bei **PTQ** bestimmen Kalibrierbilder nach dem Training die Wertebereiche der Aktivierungen. Bei **QAT** wird die Rundung schon im Vorwärtsdurchlauf simuliert, der Gradient läuft unverändert hindurch (Straight-Through-Schätzer). Das Netz kann sich so an die Quantisierung anpassen.

### 5.1 Pilotstudie

Epochenzahlen und Lernraten werden vorab in einer Pilotstudie festgelegt, nur mit Trainings- und Validierungsdaten und zwei eigenen Pilotseeds. Bewertet wird die Validierungs-BCE, gemittelt über die Bildquellen mit den Gewichten 8 Bit 50 %, R 25 % und A 25 %. So zählen 8 Bit und 4 Bit gleich viel, und es entsteht ein gemeinsamer Plan für alle Bildquellen.

| Phase | geprüfte Lernraten | geprüfte Epochen | eingefroren |
|---|---|---|---|
| Kopftraining (Backbone eingefroren) | 1e-3, 3e-3, 1e-2 | 10, 20, 40, 60 | 20 Epochen · 3e-3 |
| Fine-Tuning ab `block_13_expand` | 3e-6, 1e-5, 3e-5, 1e-4 | 8, 16, 24, 32 | 16 Epochen · 1e-5 |
| Abschlussphase FP32 und QAT | wie Fine-Tuning | 6, 12, 18, 24 (+ 36, 48) | 24 Epochen · 1e-5 |

Liegt der beste Kandidat am oberen Rand, wird das Raster nach fester Regel einmal auf das 1,5- und 2-Fache erweitert. Das traf auf die Abschlussphase zu. Der Plan wird in `pilot/frozen_experiment.yaml` eingefroren.

### 5.2 Hauptserie

Fünf vorab festgelegte Seeds (`20262027` bis `20262031`) werden vollständig trainiert. Jedes Trainingsbild wird je Epoche einmal unverändert und einmal augmentiert verwendet: **2.880 Beispiele, 90 Schritte je Epoche, 5.400 Schritte je Modell.** Die Augmentierung (Drehung bis 8°, Verschiebung bis 6 %, Skalierung 0,94 bis 1,06, Spiegelung) wirkt auf das 8-Bit-Bild, bevor es auf 4 Bit quantisiert wird. Alle Bildquellen erhalten so dieselben Veränderungen. Ausgewertet werden immer die Gewichte der letzten Epoche. Die Pipeline prüft Epochen, Optimierungsschritte und Bildreihenfolge über alle Varianten und bricht bei Abweichung vom eingefrorenen Plan ab.

### 5.3 PTQ: Eingangscodierung und Kalibrierung

- **Einheitlicher Eingang:** Alle INT8-Modelle haben `scale = 1/128`, `zero_point = 0`, also `int8 = g − 128`. Die Vorverarbeitung auf dem Mikrocontroller ist damit für alle Modelle gleich. Damit der Konverter den vollen Bereich erkennt, enthält das erste Kalibrierbild künstlich zwei Pixel mit 0 und 255.
- **Kalibrierbilder:** 320 Bilder nur aus dem Training, je Zustand 40, zuerst je eines aus jeder der 36 Trainingsgruppen, bei Zuständen mit Objekten genau 10 je Größe. Derselbe Satz gilt für alle Seeds und Bildquellen.
- **Auswertung am PC** mit den TFLite-Referenzkernen (`BUILTIN_REF`), also derselben Rechenvorschrift wie die Referenzausgaben für den Mikrocontroller.

### 5.4 QAT: Startbereiche

Das TensorFlow Model Optimization Toolkit beginnt jeden Aktivierungsbereich bei −6 bis 6 und führt ihn mit dem Glättungsfaktor 0,999 nach, also erst über rund 1.000 Schritte. Das wäre ein großer Teil der 2.160 Schritte der QAT-Phase. Vor dem ersten QAT-Schritt werden die Bereiche deshalb auf Minimum und Maximum der **320 Kalibrierbilder** gesetzt. PTQ und QAT beginnen so von denselben Gewichten und denselben Wertebereichen. Ihr Unterschied geht auf das Training mit simulierter Quantisierung zurück.

### 5.5 Prüfungen beim Export

| Prüfung | Grenze |
|---|---|
| FP32: Keras-Modell gegen TFLite-Datei | höchstens 10⁻⁴ Abweichung |
| QAT: Keras-Modell mit simulierter Quantisierung gegen INT8-Datei, 480 Validierungsbilder | höchstens 1 pp Genauigkeit und 3 % abweichende Entscheidungen |
| INT8-Eingang | `scale = 1/128`, `zero_point = 0`, nur die 16 zulässigen Codes je 4-Bit-Kennlinie |
| 32-Bit-Biaswerte | kein Überlauf beim Export |

<details>
<summary><b>Korrektur übergelaufener Biaswerte beim QAT-Export</b></summary>

Der Bias eines Kanals wird als int32 mit der Skala `s_Eingang · s_Gewicht` gespeichert. Hat ein Kanal nach dem Falten der Batch-Normalisierung nur Gewichte 0, ist seine Gewichtsskala praktisch 0 und der int32-Wert läuft über. Der PTQ-Konverter hebt dann die Gewichtsskala an. Beim QAT-Export wird der Bias stattdessen auf ±(2³¹ − 1) gekappt. `src/tflite_bias.py` korrigiert das nach dem Vorbild des PTQ-Konverters:

1. Operatoren mit gekapptem Bias suchen.
2. Den echten Bias aus Faltung und Batch-Normalisierung des Keras-Modells berechnen und an allen nicht gekappten Kanälen gegen die Datei prüfen. Bei Abweichung bricht der Export ab.
3. Für jeden gekappten Kanal die Gewichtsskala auf `max(s_Gewicht, |b| / (s_Eingang · 2³⁰))` anheben, Gewichte und Bias neu setzen.

Betroffen waren nur die QAT-Modelle bei 128 × 128 mit je vier Kanälen. Modelle ohne gekappten Bias bleiben bitgleich. Protokolliert in `models/models.json` (`qat_bias_repair`) und `protocol.csv`.

</details>

## 6. Statistische Auswertung

Alle Vergleiche sind **gepaart**: Zwei Konfigurationen werden auf denselben Testbildern mit demselben Seed gegenübergestellt. Ein Kontrast ist immer *Ziel minus Referenz* in Prozentpunkten Makro-F1, etwa `4 Bit R − 8 Bit` oder `QAT − PTQ`.

```mermaid
flowchart LR
    P["Vorhersagen je Bild<br/>5 Seeds × 9 Konfigurationen"] --> K["gepaarte Kontraste"]
    K --> B["gekreuzter Bootstrap<br/>Seeds × Testszenen<br/>10.000 Ziehungen"]
    B --> I["90- und 95-%-Intervalle"]
    I --> E["Einordnung gegen<br/>Relevanzschwelle 1 pp"]
```

| Vergleich | Kontrast |
|---|---|
| Bildquelle | R − 8 Bit, A − 8 Bit, A − R, je Modellvariante |
| Modellquantisierung | PTQ − FP32, QAT − FP32, QAT − PTQ, je Bildquelle |
| Wechselwirkung | Differenz der Differenzen, z. B. (PTQ<sub>A</sub> − PTQ<sub>8</sub>) − (FP32<sub>A</sub> − FP32<sub>8</sub>) |
| Kreuzbetrieb | unveränderte 8-Bit-Modelle mit R- und A-Bildern und umgekehrt, ohne Nachtraining, neue Kalibrierung oder andere Schwelle |

**Unsicherheit.** Zwei Zufallsquellen werden gemeinsam erfasst: die Trainingsseeds und die Auswahl der Testszenen. Testeinheit ist die Szene mit ihren 15 Bildern, im leeren Zustand die Aufnahmegruppe, zusammen 40 Einheiten. Beide werden unabhängig neu gezogen (gekreuzter Bootstrap), geschichtet nach Zustand und für alle Konfigurationen gemeinsam. Weil je Zustand nur vier bis zwölf Einheiten vorliegen, wird **reskaliert** gezogen: aus n Einheiten nur n − 1 mit dem Gewicht n / (n − 1), bei den Seeds 4 aus 5. Ein gewöhnlicher Bootstrap würde die Varianz um den Faktor (n − 1) / n unterschätzen.

**Einordnung** mit der vorab festgelegten Relevanzschwelle δ = 1 Prozentpunkt:

| 95-%-Intervall | 90-%-Intervall | Einordnung |
|---|---|---|
| schließt 0 aus | vollständig jenseits von ±δ | relevanter Unterschied |
| schließt 0 aus | vollständig innerhalb ±δ | nachweisbar, kleiner als die Schwelle |
| schließt 0 aus | überdeckt +δ oder −δ | nachweisbar, Relevanz offen |
| enthält 0 | vollständig innerhalb ±δ | praktisch äquivalent |
| enthält 0 | überdeckt +δ oder −δ | nicht entscheidbar |

Ergänzend: Exact Match beschreibend, Präzision, Recall und F1 je Bauteilart, binäre Kreuzentropie und Brier-Score sowie der Anteil der Entscheidungen, die sich zwischen zwei Modellen ändern.

**Bevorzugtes INT8-Verfahren.** Für die Dauertests wird ein INT8-Verfahren gewählt: höherer gewichteter Validierungs-Makro-F1 über alle Seeds, bei Gleichstand niedrigere Validierungs-BCE, danach PTQ als das einfachere Verfahren. Beide Verfahren bleiben in allen Vergleichen (`seed_summary/int8_selection.json`).

## 7. Messseed und Modellpaket für den Mikrocontroller

- **Messseed:** Für jeden Seed wird der gewichtete Validierungs-Makro-F1 der neun Konfigurationen gebildet. Gewählt wird der Seed mit dem Median der fünf Werte, bei Gleichstand der kleinere (`seed_summary/selected_seed.json`). Die Zusatzversuche verwenden denselben Seed.
- **Referenzausgaben (Golden Vectors):** `generate_golden_vectors.py` berechnet für alle neun Modelle die Ausgaben auf den 24 Verifikationsbildern, bei 96 × 96 auch für den Kreuzbetrieb. Bei 4 Bit enthalten die `.npz`-Dateien den rekonstruierten Grauwert und die gepackten Codes.
- **Modellpaket:** Die TFLite-Dateien des Messseeds liegen in `seed_summary/mcu_models/`. Das Manifest `golden_vectors_manifest.json` nennt je Modell Bildquelle, Verfahren, Auflösung und die Rückabbildung (`four_bit_reconstruction`: `17q` für R, `16q + 8` für A), die die Firmware verwenden muss.

## 8. Zusatzversuche

| Teil | Versuch | Vorgehen |
|:-:|---|---|
| 01 | **Perzentiltest** | Beschreibt beide Kennlinien und mögliche engere Wertebereiche (P1–P99, P0,5–P99,5 global, P1–P99 je Bild) an 1.920 Trainings- und Validierungsbildern: genutzte Stufen, RMSE, Anteil abgeschnittener Pixel, Anteil anderer Codes zwischen R und A. Kein Modell wird damit trainiert. |
| 03 | **128 × 128 Pixel** | Erzeugt aus den 1200 × 1200-Ausschnitten einen neuen Datensatz (und prüft dabei die 96 × 96-Bilder bitgenau) und trainiert alle neun Konfigurationen mit dem eingefrorenen Plan ohne eigene Pilotstudie. |
| 04 | **Fehlerdiffusion** | Trainiert R und A jeweils mit Floyd–Steinberg-Fehlerdiffusion (Gewichte 7/16, 3/16, 5/16, 1/16) mit FP32, PTQ und QAT und vergleicht gegen die unveränderten Modelle des Hauptlaufs. |
| 05 | **PTQ-Diagnose** | Trainiert für den ersten Hauptseed die R- und A-FP32-Modelle neu und konvertiert sie mit drei Kalibrierungen: wie im Hauptlauf, ohne die beiden künstlichen Randpixel und mit 640 statt 320 Bildern. Dazu ein Vergleich der Ausgaben aller Operatoren von FP32- und PTQ-Modell. Nur Validierungsdaten. |

## 9. Aufbau des Codes

```text
03_Modellentwicklung/
├── run_all.sh                     startet die Teile 01 bis 05 nacheinander
├── setup_mac.sh                   richtet die Python-Umgebung ein
├── config/
│   ├── experiment.yaml            alle Sollwerte und Einstellungen
│   └── dataset_split.csv          finale Aufteilung der 2.400 Bilder
├── src/                           gemeinsame Bibliothek
│   ├── dataset.py                 Datensatz, Aufteilung, 4-Bit-Kennlinien, Fehlerdiffusion, Kalibrierauswahl
│   ├── augmentation.py            deterministische geometrische Augmentierung
│   ├── preprocess.py              Bildquellen und Normierung
│   ├── modeling.py                MobileNetV2 mit Graustufen-Eingang, Einfrieren und Freigeben
│   ├── training.py                Kopftraining und Fine-Tuning, Bildreihenfolge, Schrittzählung
│   ├── qat.py                     FP32- und QAT-Zweig, Startbereiche der Quantisierer
│   ├── tflite_tools.py            Export, Referenzinferenz, Referenzausgaben, Exportprüfungen
│   ├── tflite_bias.py             Korrektur übergelaufener int32-Biaswerte
│   ├── metrics.py                 Kenngrößen, gekreuzter Bootstrap, Einordnung
│   ├── pilot_protocol.py          Pilotauswahl und Absicherung des Plans
│   ├── eingang.py, utils.py       Eingangsgröße, Konfiguration, Seeds, Determinismus
├── scripts/                       einzelne Schritte der Hauptserie
│   ├── system_check.py            Betriebssystem und Paketversionen
│   ├── validate_dataset.py        Datensatz und Aufteilung prüfen
│   ├── run_pilot.py               Pilotstudie, Plan einfrieren
│   ├── train_seed.py              ein Seed: FP32, PTQ und QAT je Bildquelle
│   ├── aggregate_seeds.py         INT8-Präferenz, Hauptmatrix, Kontraste, Bootstrap
│   ├── cross_input_robustness.py  Kreuzbetrieb in beide Richtungen
│   ├── generate_golden_vectors.py Messseed, Referenzausgaben, Modellpaket
│   ├── export_4bit_bilder.py      4-Bit-Bilder durch Abschneiden als PNG und gepackt
│   └── create_dataset_split.py    erzeugt config/dataset_split.csv
└── 01_ … 05_                      Startskripte und eigener Code der fünf Teile
```

Ablauf von `02_hauptvergleich_96x96/starten.sh`:

```text
system_check → validate_dataset → run_pilot → train_seed (5 Seeds) → aggregate_seeds
             → cross_input_robustness → generate_golden_vectors
```

Teil 03 und 04 ersetzen die Pilotstudie durch `plan_uebernehmen.py`, das den eingefrorenen Plan des Hauptlaufs übernimmt.

## 10. Einrichtung und Start

Voraussetzungen: macOS auf Apple Silicon, Python 3.11 und die in `requirements.txt` festgelegten Pakete. Einmalig:

```bash
chmod +x setup_mac.sh run_all.sh */starten.sh
./setup_mac.sh
```

**Gesamtlauf** (Teile 01 bis 05):

```bash
./run_all.sh "<Datensatz>" "<Ergebnisse>"
```

**Einzelne Teile:**

```bash
./01_perzentiltest/starten.sh            "<Datensatz>" "<Ergebnisse>"
./02_hauptvergleich_96x96/starten.sh     "<Datensatz>" "<Ergebnisse>"
./03_zusatzvergleich_128x128/starten.sh  "<Datensatz>" "<Ergebnisse>"
./04_zusatzvergleich_dithering/starten.sh "<Datensatz>" "<Ergebnisse>"
./05_ptq_diagnose/starten.sh             "<Datensatz>" "<Ergebnisse>"
```

- `<Datensatz>` ist der Ordner aus der Datenerfassung, für die Arbeit [`06_Ergebnisse/01_Datensatz`](../06_Ergebnisse/01_Datensatz/). `<Ergebnisse>` liegt außerhalb des Projektcodes.
- Teil 03 bis 05 verwenden den neuesten abgeschlossenen Hauptlauf unter `<Ergebnisse>/02_hauptvergleich_96x96/`. Ein bestimmter Lauf kann als drittes Argument übergeben werden. `run_all.sh` übergibt den gerade erzeugten Hauptlauf.
- Jeder Start legt einen neuen Ordner mit Zeitstempel an. Die Datei `abgeschlossen.txt` kennzeichnet einen vollständigen Lauf.

## 11. Ausgabe eines Durchlaufs

```text
<Ergebnisse>/
├── 01_perzentiltest/perzentiltest_<Zeit>/      ergebnis.md, bildstatistik.csv, bereiche.csv, abbildungen/
├── 02_hauptvergleich_96x96/durchlauf_<Zeit>/
│   ├── pilot/                                  Kandidaten, pilot_selection.json, frozen_experiment.yaml
│   ├── datensatz_4bit_cut/                     4-Bit-Bilder durch Abschneiden
│   └── seed_series/
│       ├── seed_<Seed>/                        Modelle, Vorhersagen, Protokolle eines Seeds
│       └── seed_summary/                       Hauptmatrix, Kontraste, Seed-Wahl, Referenzausgaben, MCU-Modelle
├── 03_zusatzvergleich_128x128/durchlauf_<Zeit>/  datensatz_128x128/, uebernommener_plan.yaml, seed_series/
├── 04_zusatzvergleich_dithering/durchlauf_<Zeit>/ datensatz_4bit_cut_dithered/, seed_series/, auswertung/
└── 05_ptq_diagnose/durchlauf_<Zeit>/           befund.md, PTQ-Modelle, Kalibrier- und Aktivierungsvergleich
```

<details>
<summary><b>Ein Seed und die Zusammenfassung im Detail</b></summary>

```text
seed_series/
├── experiment.yaml, dataset_validation.json, image_split.csv, scene_split.csv
├── seed_<Seed>/
│   ├── models/{8bit,4bit_round,4bit_cut}/{fp32,int8_ptq,int8_qat}.tflite
│   ├── models/models.json
│   ├── predictions/{validation,test,test_cross_input}.csv
│   ├── metrics.csv, protocol.csv, training_history.csv
│   └── calibration_images.csv, training_protocol_check.json
└── seed_summary/
    ├── main_matrix.csv, main_effects.csv, method_effects.csv
    ├── results_by_seed.csv, contrasts_by_seed.csv, statistics.csv
    ├── proper_scores_test.csv, decision_flips_test.csv
    ├── selected_seed.json, int8_selection.json, qat_export_checks.csv
    ├── cross_input/cross_input_effects.csv
    ├── golden_vectors/, golden_vectors_manifest.json
    └── mcu_models/
```

</details>

## 12. Grenzen

- **Wenige Einheiten:** Fünf Seeds und 40 Testeinheiten begrenzen die Auflösung kleiner Unterschiede. Der gekreuzte Bootstrap ist dabei eine Näherung. Zusätzlich werden die Werte je Seed berichtet.
- **Eine Szene je Kombination:** Jede Kombination aus Zustand und Größe ist im Test durch genau eine Szene vertreten. Ergebnisse je Kombination sind daher nur beschreibend.
- **Feste Umgebung:** Alle Aufnahmen stammen aus einer Apparatur mit denselben Bauteilen. Testszenen sind neue Anordnungen bekannter Teile, keine neuen Bauteile.
- **Begrenzte Pilotstudie:** Der Plan stammt aus einem begrenzten Raster mit zwei Pilotseeds und wird für 128 × 128 ohne eigene Pilotstudie übernommen. Ein Vorteil der höheren Auflösung wird dadurch eher unterschätzt.
- **Gleiche Schritte, nicht gleicher Aufwand:** QAT und FP32 erhalten gleich viele Optimierungsschritte, nicht denselben Rechenaufwand.
- **PC und Zielgerät:** Referenzkerne am PC und ESP-NN-Kerne auf dem ESP32-S3 können in Rundungen abweichen. Der Abgleich erfolgt über die Referenzausgaben in [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md).

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
