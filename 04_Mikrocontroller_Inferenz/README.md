<div align="center">

# 04 · Mikrocontroller-Inferenz

**Laufzeit, Speicherbedarf und PC-Abgleich der fertigen Modelle auf dem ESP32-S3**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

![ESP-IDF](https://img.shields.io/badge/ESP--IDF-5.4.4-E7352C?logo=espressif&logoColor=white)
![TFLM](https://img.shields.io/badge/TensorFlow_Lite_Micro-ESP--NN-FF6F00?logo=tensorflow&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Bedingungen](https://img.shields.io/badge/Messbedingungen-42-555)

[Überblick](#1-überblick) · [Messbedingungen](#2-messbedingungen) · [Messmethodik](#3-messmethodik) · [Dauertests](#4-inferenz-dauertests) · [Start](#5-einrichtung-und-start) · [Code](#7-aufbau-des-codes)

</div>

---

Dieses Teilprojekt führt die in [`03_Modellentwicklung`](../03_Modellentwicklung/README.md) trainierten Modelle unverändert auf einem ESP32-S3 aus. Es wird weder trainiert noch neu konvertiert. Gemessen werden Eingabebereitstellung, Inferenzzeit, Gesamtverarbeitungszeit und Speicherbedarf, und jede Ausgabe wird mit der Referenz vom PC verglichen.

| Eingang | Ergebnis | Weiter in |
|---|---|---|
| TFLite-Modelle, Referenzausgaben und Manifeste des Messseeds aus [`03_Modellentwicklung`](../03_Modellentwicklung/README.md#7-messseed-und-modellpaket-für-den-mikrocontroller) | 1.200 Einzelmessungen je Bedingung für 42 Bedingungen, PC-Abgleich, 30-Minuten-Dauertests | [`05_Mikrocontroller_Stabilitaetstest`](../05_Mikrocontroller_Stabilitaetstest/README.md), [`06_Ergebnisse`](../06_Ergebnisse/README.md) |

> **Hinweis zu den Ergebnissen**  
> Diese README beschreibt Messmethodik, Firmware und Bedienung. Die Messdaten der Arbeit liegen in [`06_Ergebnisse/03_Mikrocontroller_Inferenz`](../06_Ergebnisse/03_Mikrocontroller_Inferenz/), ausgewertet in [`06_Ergebnisse/06_Finale_Ergebnisse`](../06_Ergebnisse/06_Finale_Ergebnisse/README.md).

## Inhalt

1. [Überblick](#1-überblick)
2. [Messbedingungen](#2-messbedingungen)
3. [Messmethodik](#3-messmethodik)
4. [Inferenz-Dauertests](#4-inferenz-dauertests)
5. [Einrichtung und Start](#5-einrichtung-und-start)
6. [Ergebnisordner](#6-ergebnisordner)
7. [Aufbau des Codes](#7-aufbau-des-codes)
8. [Grenzen](#8-grenzen)

---

## 1. Überblick

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/messablauf_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/messablauf_light.png">
  <img src="docs/images/readme/messablauf_light.png" width="100%" alt="Ein gemessener Aufruf auf dem ESP32-S3: Bild bereitstellen, Eingang füllen (input_us), Invoke (invoke_us), Ausgabe und PC-Abgleich. Messschema mit 5 Aufwärm- und 50 Messrunden. Aufteilung von Modell, Bildern und Tensor-Arena auf Flash, PSRAM und SRAM">
</picture>
</p>

Für jede Bedingung entsteht eine eigene Firmware, die ein TFLite-Modell und die 24 Verifikationsbilder als konstante Daten enthält. Je Aufruf läuft dieselbe Kette: Bild bereitstellen, Eingabetensor füllen, `Interpreter.Invoke()`, Ausgabe auswerten. Die Messwerte gehen mit CRC-32-Prüfsumme über USB an den Rechner, der Rohdaten, Kennzahlen und den Abgleich mit der PC-Referenz speichert.

| Merkmal | Festlegung |
|---|---|
| Mikrocontroller | ESP32-S3 (Chiprevision v0.2), 2 Kerne, 240 MHz, 8 MB Flash, 8 MB PSRAM (Octal, 80 MHz) |
| Laufzeitumgebung | ESP-IDF 5.4.4, esp-tflite-micro mit ESP-NN-Kernen, nur die sechs Operatoren des Netzes |
| Messbilder | 24 Verifikationsbilder aus der Validierung (3 je Belegungszustand) |
| Messablauf | Neustart, 5 Aufwärmrunden, 50 Messrunden, **1.200 Aufrufe je Bedingung** |
| Tensor-Arena | PSRAM in der Hauptmessung, internes SRAM in einer Zusatzmessung |
| Kennzahl | Median über alle Aufrufe, ergänzend 95. Perzentil |
| PC-Abgleich | identische Entscheidungen, Abweichung bei FP32 höchstens 10⁻⁴, bei INT8 höchstens eine Quantisierungsstufe |

## 2. Messbedingungen

Alle Modelle stammen aus dem **Messseed** der Modellentwicklung (im Durchlauf der Arbeit `20262029`). Die Skripte lesen ihn aus den Manifesten. Auf dem Mikrocontroller wird kein Seed neu gewählt.

| Gruppe | Bedingungen | Modelle | Was sich ändert |
|---|:-:|---|---|
| Hauptmessung 96 × 96 | 9 | 3 Bildquellen × FP32, PTQ, QAT | – |
| Kreuzbetrieb 96 × 96 | 12 | vorhandene Modelle | Eingangsbild einer anderen Bildquelle |
| SRAM 96 × 96 | 6 | vorhandene INT8-Modelle | Tensor-Arena im internen SRAM |
| 128 × 128 | 9 | eigene Modelle | Auflösung |
| Fehlerdiffusion 96 × 96 | 6 | eigene Modelle | R und A mit Floyd–Steinberg |
| **Summe** | **42** | **24 Modelldateien** | |

<details>
<summary><b>Kürzel aller Bedingungen</b></summary>

| Gruppe | Kürzel |
|---|---|
| Hauptmessung (auch 128 × 128) | `8fp32`, `8ptq`, `8qat`, `4rfp32`, `4rptq`, `4rqat`, `4cfp32`, `4cptq`, `4cqat` |
| Kreuzbetrieb | `8fp32_on4r`, `8ptq_on4r`, `8qat_on4r`, `8fp32_on4c`, `8ptq_on4c`, `8qat_on4c`, `4rfp32_on8`, `4rptq_on8`, `4rqat_on8`, `4cfp32_on8`, `4cptq_on8`, `4cqat_on8` |
| SRAM | `8ptq_sram`, `8qat_sram`, `4rptq_sram`, `4rqat_sram`, `4cptq_sram`, `4cqat_sram` |
| Fehlerdiffusion | `4rdfp32`, `4rdptq`, `4rdqat`, `4cdfp32`, `4cdptq`, `4cdqat` |

`8` = 8 Bit, `4r` = 4 Bit R (Rundung), `4c` = 4 Bit A (Abschneiden), `d` = mit Fehlerdiffusion. Die Kürzel bei 128 × 128 gelten in deren eigenem Arbeitsordner.

</details>

- **Kreuzbetrieb:** Die Modellgewichte bleiben gleich, nur Eingangsbild und Referenzausgabe wechseln. Das ist eine technische Prüfung auf dem Zielsystem. Die statistische Bewertung erfolgt am PC.
- **SRAM:** Reicht der zusammenhängende interne Speicher nicht aus, wird `not_feasible` vermerkt. Ein stiller Rückfall auf den PSRAM ist ausgeschlossen.

## 3. Messmethodik

**Eingabe.** Die Bilder liegen im Flash und werden vor jedem Aufruf in den Bildquellpuffer im PSRAM kopiert. Dieses Kopieren steht für die Bildaufnahme und wird nicht gemessen. Danach entpackt die Firmware bei 4 Bit die Codes (zwei je Byte, erstes Pixel in den oberen vier Bit) und bildet sie auf den Grauwert der jeweiligen **Bildquelle** ab:

| Bildquelle | Grauwert `g` | Eingabetensor |
|---|---|---|
| 8 Bit | unverändert | FP32: `(g − 128) / 128` |
| 4 Bit R (auch mit Fehlerdiffusion) | `17q` | INT8: `g − 128` |
| 4 Bit A (auch mit Fehlerdiffusion) | `(q << 4) \| 8`, also `16q + 8` | (`scale = 1/128`, `zero_point = 0`) |

Welche Abbildung gilt, wird beim Übersetzen aus dem Modellmanifest festgelegt. Die Fehlerdiffusion ist schon in den gespeicherten Bildern enthalten.

**Zeiten** mit `esp_timer_get_time()` in Mikrosekunden:

| Feld | umfasst |
|---|---|
| `input_us` | Eingabebereitstellung: Bildquellpuffer → Eingabetensor, bei 4 Bit mit Entpacken |
| `invoke_us` | nur `Interpreter.Invoke()` |
| `total_us` | Eingabe, Inferenz, Umrechnung der Ausgaben und Schwellenvergleich |

Die Messwerte einer Runde werden erst nach deren Ende über USB ausgegeben, sodass keine serielle Ausgabe in ein Zeitfenster fällt. Kameraaufnahme, Verkleinerung und Quantisierung eines Kamerabildes gehören hier nicht dazu. Diese Schritte misst [`05_Mikrocontroller_Stabilitaetstest`](../05_Mikrocontroller_Stabilitaetstest/README.md).

**Speicher.** Die Tensor-Arena wird in zwei Schritten angelegt: Ein Probelauf mit 4 MiB im PSRAM ermittelt den Bedarf, danach wird eine Arena mit `arena_used_bytes` + 4.096 Byte Reserve (auf 16 Byte ausgerichtet) dauerhaft reserviert. Erfasst werden:

| Größe | Bedeutung |
|---|---|
| `model_bytes` | Modelldatei, als konstante Daten im Flash |
| Bildquellpuffer | 96 × 96: 9.216 Byte (8 Bit) bzw. 4.608 Byte (4 Bit), bei 128 × 128: 16.384 bzw. 8.192 Byte |
| `arena_used_bytes`, `arena_reserved_bytes` | von TFLM genutzte und reservierte Arena |
| Heap-Spitzen | geringster freier Heap in SRAM und PSRAM während Aufbau, Aufwärmen und erster Messrunde, einschließlich Systemanteilen |

**PC-Abgleich.** Jede der 1.200 Ausgaben wird mit den Referenzausgaben verglichen, die am PC mit denselben Modelldateien und Bildern berechnet wurden. Eine Bedingung zählt nur, wenn alle Entscheidungen übereinstimmen und die Abweichungen innerhalb der Grenzen liegen.

## 4. Inferenz-Dauertests

Die Dauertests prüfen, ob eine Konfiguration über längere Zeit fehlerfrei läuft. Sie verwenden das in der Modellentwicklung **anhand der Validierung bevorzugte INT8-Verfahren** (im Durchlauf der Arbeit QAT), und zwar für jede der drei Bildquellen unter drei Bedingungen:

| Bedingung | Konfigurationen |
|---|---|
| 96 × 96, Arena im PSRAM | `8qat`, `4rqat`, `4cqat` |
| 96 × 96, Arena im SRAM | `8qat_sram`, `4rqat_sram`, `4cqat_sram` |
| 128 × 128, Arena im PSRAM | `8qat`, `4rqat`, `4cqat` |

Jede Konfiguration führt **1.800 s** lang ununterbrochen Inferenzen über die 24 Verifikationsbilder aus. Gezählt werden Zyklen, fehlgeschlagene Aufrufe, nicht endliche Ausgaben und Neustarts. Die Tests laufen nacheinander auf demselben Controller und sind nicht Teil von `run_all.sh`.

> **Abgrenzung**  
> Diese Dauertests verwenden gespeicherte Bilder. Den vollständigen Pfad mit laufender Kamera, Verkleinerung und Quantisierung auf dem Controller prüft [`05_Mikrocontroller_Stabilitaetstest`](../05_Mikrocontroller_Stabilitaetstest/README.md).

## 5. Einrichtung und Start

**Voraussetzungen:** ESP32-S3 mit 8 MB Flash und 8 MB PSRAM, ESP-IDF 5.4.4, Python 3.11 und ein abgeschlossener Durchlauf der Modellentwicklung. Der Bilddatensatz wird nicht benötigt, weil die Verifikationsbilder in den Referenzausgaben enthalten sind.

**ESP-IDF in jeder neuen Terminal-Sitzung aktivieren:**

```bash
. "$HOME/.espressif/tools/activate_idf_v5.4.4.sh"
cd "/Pfad/zum/04_Mikrocontroller_Inferenz"
export IDF_TARGET=esp32s3
idf.py --version          # erwartet: ESP-IDF v5.4.4
ls /dev/cu.usb*           # USB-Port des ESP32-S3
```

**Gesamtlauf** (Hauptmessung, Kreuzbetrieb, SRAM, 128 × 128, Fehlerdiffusion und Zusammenfassung):

```bash
./run_all.sh "<Ergebnisse der Modellentwicklung>" "/dev/cu.usbmodemXXXX" "<WORK_ROOT>" BA_MCU
```

- Der erste Parameter ist der Ergebnisordner der Modellentwicklung oder ein bestimmter 96 × 96-Hauptdurchlauf. Die zugehörigen Durchläufe für 128 × 128 und Fehlerdiffusion werden über die Durchlaufkennung gefunden.
- `<WORK_ROOT>` liegt außerhalb des Projektcodes. `setup_host.sh` richtet dort die Python-Umgebung ein.
- Die Run-ID (`BA_MCU`) ist optional. Ein vorhandener Lauf mit derselben Kennung wird nicht überschrieben.

**Teile einzeln:**

```bash
./run_primary.sh   "<96x96-Hauptdurchlauf>" "/dev/cu.usbmodemXXXX" "<WORK_ROOT>" BA_MCU_96
./run_128x128.sh   "<128x128-Durchlauf>"    "/dev/cu.usbmodemXXXX" "<WORK_ROOT>/128x128" BA_MCU_128
./run_dithering.sh "<96x96-Hauptdurchlauf>" "<Dithering-Durchlauf>" "/dev/cu.usbmodemXXXX" "<WORK_ROOT>/dithering" BA_MCU_DITHER
```

Nach `prepare_assets.sh` misst `run_variant.sh <Kürzel> <Port> <WORK_ROOT>` eine einzelne Bedingung.

**Dauertests** (je 1.800 s, getrennt vom Gesamtlauf):

```bash
./run_stability.sh 4cqat      "/dev/cu.usbmodemXXXX" "<WORK_ROOT>"         BA_STABILITY
./run_stability.sh 4cqat_sram "/dev/cu.usbmodemXXXX" "<WORK_ROOT>"         BA_STABILITY
./run_stability.sh 4cqat      "/dev/cu.usbmodemXXXX" "<WORK_ROOT>/128x128" BA_STABILITY
```

`run_all_stability.sh <Port> <WORK_ROOT> <Run-ID>` startet alle vorbereiteten Modelle eines Arbeitsordners nacheinander, mit `--psram-only` als viertem Parameter nur die PSRAM-Modelle.

## 6. Ergebnisordner

```text
<WORK_ROOT>/
├── assets/                              Modelle und Referenzausgaben (96 × 96)
├── results/
│   ├── benchmark_runs/<Run-ID>/
│   │   ├── variants/                    je Bedingung: alle Einzelmessungen (CSV) und Metadaten (JSON)
│   │   ├── summary.csv                  9 Hauptkonfigurationen
│   │   ├── cross_input_summary.csv      12 Kreuzbetriebsbedingungen
│   │   ├── sram_summary.csv             6 SRAM-Bedingungen
│   │   ├── combined_summary.csv         alle 42 Bedingungen
│   │   └── combined_run.json, run.json
│   └── stability_runs/<Run-ID>/         Protokolle der Dauertests
├── 128x128/                             assets/, results/ (9 Bedingungen, Dauertests)
└── dithering/                           assets/, results/ (6 Bedingungen)
```

Die Einzelmessungen enthalten je Aufruf Bild, Zustand, die drei Zeiten, Ausgaben und Entscheidungen. Die JSON-Dateien enthalten Speicherwerte, Perzentile, Modellmetadaten und das Ergebnis des PC-Abgleichs. `build/` und `generated/` sind Zwischenstände und werden nach einem erfolgreichen Lauf entfernt (`MCU_KEEP_BUILD=1` behält sie).

## 7. Aufbau des Codes

```text
04_Mikrocontroller_Inferenz/
├── run_all.sh                         Gesamtlauf
├── run_primary.sh, run_128x128.sh, run_dithering.sh   Teile einzeln
├── run_stability.sh, run_all_stability.sh            Inferenz-Dauertests
├── prepare_assets.sh, build_variant.sh, run_variant.sh, run_all_benchmarks.sh   Einzelschritte
├── setup_host.sh                      Python-Umgebung des Rechners
├── config/benchmark.json              Runden, Bilder, Schwelle, Varianten, Arena-Reserve
├── firmware/                          ESP-IDF-Projekt
│   ├── main/main.cpp                  Modellaufbau, Eingabe, Messschleife, Protokoll
│   └── managed_components/            esp-tflite-micro, esp-nn
├── tools/                             Rechnerseite in Python
│   ├── resolve_model_runs.py          findet zusammengehörige Durchläufe und den Messseed
│   ├── prepare_assets.py              übernimmt Modelle und Referenzausgaben, prüft die Rückabbildung
│   ├── generate_firmware_assets.py    schreibt Modell und Bilder als C-Arrays
│   ├── capture_benchmark.py           empfängt Messzeilen, prüft CRC und Rundenfolge
│   ├── capture_stability.py           Protokoll der Dauertests
│   ├── evaluate_all.py, evaluate_combined.py   Zusammenfassungen
│   └── tflite_quant.py                Ausgangsskala für den INT8-Abgleich
└── scripts/common.sh                  gemeinsame Prüfungen
```

**Ablauf je Bedingung:** `prepare_assets` → `generate_firmware_assets` → `build_variant` (bauen und flashen) → `capture_benchmark` (empfangen, prüfen, speichern).

| Funktion in `main.cpp` | Aufgabe |
|---|---|
| `setup_model()` | Modell laden, Arena per Probelauf bemessen und reservieren, Speicherstände erfassen |
| `fill_input_from_source()` | 4-Bit-Codes entpacken, Grauwert rekonstruieren, FP32 oder INT8 in den Eingabetensor schreiben |
| `one_inference()` | misst `input_us`, `invoke_us` und `total_us` |
| `run_benchmark()` | Aufwärm- und Messrunden über die 24 Bilder |
| `emit_crc_line()` | jede Protokollzeile mit CRC-32 |

## 8. Grenzen

- **Ein Seed:** Laufzeit und Speicher werden an den Modellen eines Seeds gemessen. Architektur, Tensorformen und Operatoren sind bei allen Seeds gleich, daher auch Modellgröße und Arena-Bedarf.
- **Kein vollständiges Benchmarkprotokoll:** Die Trennung von Inferenz und Vor- und Nachverarbeitung folgt dem Vorgehen von MLPerf Tiny, ohne dessen mehrfache unabhängige Läufe.
- **PC und Zielgerät:** Am PC rechnen die TFLite-Referenzkerne, auf dem ESP32-S3 die ESP-NN-Kerne. Deshalb wird die Übereinstimmung für jede Bedingung einzeln geprüft.
- **Heap-Spitzen** enthalten Systemanteile wie Treiber und Puffer und sind nicht mit dem Speicherbedarf des Netzes gleichzusetzen.

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
