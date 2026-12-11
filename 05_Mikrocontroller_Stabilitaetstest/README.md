<div align="center">

# 05 · Mikrocontroller-Stabilitätstest

**30-Minuten-Dauertest der vollständigen Kamera-Pipeline auf dem ESP32-S3**

Teil der Bachelorarbeit *„Systematische Analyse der Trade-offs zwischen Eingangs- und Modellquantisierung<br>in einer CNN-basierten Embedded-Vision-Pipeline auf einem ESP32-S3-Mikrocontroller“*

![ESP-IDF](https://img.shields.io/badge/ESP--IDF-5.4.4-E7352C?logo=espressif&logoColor=white)
![Kamera](https://img.shields.io/badge/Kamera-OV2640_·_1600×1200_Y8-555)
![Dauer](https://img.shields.io/badge/Dauertest-9_×_30_min-555)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)

[Überblick](#1-überblick) · [Live-Zyklus](#2-kamera-dauertest) · [Rechenzeit](#3-rechenzeit-der-grauwertquantisierung) · [Start](#4-einrichtung-und-start) · [Code](#6-aufbau-des-codes)

</div>

---

Hier läuft die **vollständige Kette auf dem Controller**: Die Kamera nimmt in der Aufnahmeapparatur laufend neue Bilder auf, der ESP32-S3 schneidet sie zu, verkleinert sie mit Lanczos, quantisiert sie passend zum Modell und klassifiziert sie. Die Modelle werden unverändert aus [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md) übernommen. Es wird weder trainiert noch konvertiert.

| Eingang | Ergebnis | Weiter in |
|---|---|---|
| Modelle und Manifeste aus [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md), Kamerakonfiguration und Verifikationsbilder aus [`02_Datenerfassung`](../02_Datenerfassung/README.md), Aufnahmeapparatur | Rechenzeit der Grauwertquantisierung, neun 30-Minuten-Dauertests mit Zykluszeiten, Registern, Ereignissen und Prüfbildern | [`06_Ergebnisse`](../06_Ergebnisse/README.md) |

> **Hinweis zu den Ergebnissen**  
> Diese README beschreibt Versuchsaufbau, Firmware und Bedienung. Die Messdaten der Arbeit liegen in [`06_Ergebnisse/04_Mikrocontroller_Stabilitaetstest`](../06_Ergebnisse/04_Mikrocontroller_Stabilitaetstest/), ausgewertet in [`06_Ergebnisse/06_Finale_Ergebnisse`](../06_Ergebnisse/06_Finale_Ergebnisse/README.md#484-dauertests).

## Inhalt

1. [Überblick](#1-überblick)
2. [Kamera-Dauertest](#2-kamera-dauertest)
3. [Rechenzeit der Grauwertquantisierung](#3-rechenzeit-der-grauwertquantisierung)
4. [Einrichtung und Start](#4-einrichtung-und-start)
5. [Ergebnisordner](#5-ergebnisordner)
6. [Aufbau des Codes](#6-aufbau-des-codes)
7. [Grenzen](#7-grenzen)
8. [Drittanbieter-Code](#8-drittanbieter-code)

---

## 1. Überblick

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/readme/live_zyklus_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/images/readme/live_zyklus_light.png">
  <img src="docs/images/readme/live_zyklus_light.png" width="100%" alt="Ein Live-Zyklus: Kamerabild 1600×1200, mittiger Zuschnitt, Lanczos auf 96×96, Eingangsquantisierung, Inferenz und Entscheidung mit den zugehörigen Zeitfeldern">
</picture>
</p>

Das Teilprojekt umfasst zwei Versuche:

| Versuch | Frage | Umfang |
|---|---|---|
| **Kamera-Dauertest** | Läuft die vollständige Kette 30 Minuten ohne Fehler, und wie verteilt sich die Zeit eines Zyklus? | 9 Konfigurationen × 1.800 s, dazu zwei Wiederholungsläufe |
| **Rechenzeit der Grauwertquantisierung** | Wie lange braucht die Umrechnung eines Kamerabildes in 8 Bit, 4 Bit R und 4 Bit A? | je Auflösung 12 Kamerabilder × 5 Rechenwege × 48 Wiederholungen |

Der Unterschied zu [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md): Dort kommen gespeicherte Bilder aus dem Flash und die 4-Bit-Codes sind schon berechnet. Hier berechnet der Controller Verkleinerung und Quantisierung selbst, Bild für Bild.

## 2. Kamera-Dauertest

**Konfigurationen.** Wie in den Inferenz-Dauertests das bevorzugte INT8-Verfahren QAT für jede Bildquelle unter drei Bedingungen:

| 96 × 96, Arena im SRAM | 96 × 96, Arena im PSRAM | 128 × 128, Arena im PSRAM |
|---|---|---|
| `8qat_sram`, `4rqat_sram`, `4cqat_sram` | `8qat`, `4rqat`, `4cqat` | `128_8qat`, `128_4rqat`, `128_4cqat` |

**Szene.** Die Kamera erhält dieselbe eingefrorene Konfiguration wie bei der Datenerfassung. Vor dem Start wird jeder Wert der Statuszeile geprüft. Als Szene dient das Verifikationsbild `B2143` (Schraube, Mutter und Unterlegscheibe M3, Kamerawinkel 0°, Lichtprofil L0). Die Teile werden von Hand nachgelegt, Drehteller und LEDs stellt der Arduino der Apparatur ein. Die Szene stimmt daher nur in der groben Anordnung mit der Aufnahme überein.

**Ein Zyklus:**

1. **Bild abholen:** OV2640, Y-Kanal 1600 × 1200, per DMA in einen Kamerapuffer im PSRAM.
2. **Vorverarbeitung:** mittiger Zuschnitt auf 1200 × 1200 und Lanczos-Verkleinerung auf 96 × 96 bzw. 128 × 128, in Festkommaarithmetik mit denselben Gewichten und Rundungsschritten wie Pillow. Danach wird der Kamerapuffer sofort zurückgegeben.
3. **Eingabe:** Die Grauwerte werden direkt in den Eingabetensor geschrieben, mit der Abbildung der Bildquelle. Ein gepackter Zwischenpuffer entfällt. Die Quantisierung liegt damit vollständig im Zeitfenster der Eingabe.
4. **Inferenz und Entscheidung** wie in der Laufzeitmessung, danach eine Zykluszeile mit CRC-32 über USB.

| Bildquelle | Abbildung je Pixel | INT8-Tensor |
|---|---|---|
| 8 Bit | `g = x` | `g − 128` |
| 4 Bit R | `g = 17 · ((15x + 127) // 255)` | `g − 128` |
| 4 Bit A | `g = (x & 0xF0) \| 8` | `g − 128` |

Die Abbildung wird beim Übersetzen festgelegt. Ein Selbsttest prüft vor dem Start alle 256 Grauwerte gegen die Vorschrift der Modellentwicklung.

**Zeiten je Zyklus** in Mikrosekunden:

| Feld | umfasst |
|---|---|
| `capture_us` | Warten auf das Kamerabild |
| `preprocess_us` | Zuschnitt und Lanczos-Verkleinerung |
| `input_us` | Eingabetensor füllen, bei 4 Bit einschließlich Quantisierung |
| `invoke_us` | nur `Interpreter.Invoke()` |
| `total_us` | Eingabe, Inferenz und Entscheidung |
| `cycle_us` | vom Bildabruf bis zur Entscheidung, ohne die serielle Ausgabe |

**Prüfungen während des Laufs:**

- **Bildvergleich:** Vor und nach dem Dauerbetrieb werden Rohbild und verkleinertes Bild an den Rechner übertragen und mit Pillow verglichen. Nur wenn beide bitgleich sind, beginnt der Lauf.
- **Alle 60 s:** Kameraregister und Integrität des Heaps.
- **Zu Beginn, alle 300 s und am Ende:** Schnappschuss des verkleinerten Bildes.
- **Je Zyklus:** Ausgaben, Entscheidungen, mittlerer Grauwert, freier Heap in SRAM und PSRAM.

**Bestanden** ist ein Lauf bei 1.800 s ohne Neustart, Kamerafehler, Prüfsummenfehler, Lücke in der Zyklusfolge, Registeränderung oder Heapfehler und mit bitgleichen Prüfbildern. Die Entscheidungen werden nur gezählt und mit dem Zustand der Szene verglichen. Auf den Hauptlauf folgen zwei Wiederholungsläufe mit unveränderter Firmware, Szene und Kamera: der erste mit allen neun, der zweite mit fünf der neun Konfigurationen.

## 3. Rechenzeit der Grauwertquantisierung

Rundung und Abschneiden unterscheiden sich vor allem im Rechenaufwand. Vor den Dauertests werden deshalb je Auflösung **12 frische Kamerabilder** wie im Dauertest verkleinert und in fünf Rechenwegen in den INT8-Eingang umgerechnet:

| Rechenweg | Berechnung | Rolle |
|---|---|---|
| `8bit_direct` | `x − 128` | Bezug |
| `round_direct` | Rundung direkt in den Tensor | Hauptvergleich |
| `cut_direct` | Abschneiden direkt in den Tensor | Hauptvergleich |
| `round_packed` | Rundung, packen, entpacken | ergänzend |
| `cut_packed` | Abschneiden, packen, entpacken | ergänzend |

- Je Bild und Rechenweg: 4 Aufwärmdurchläufe, dann 48 Wiederholungen. Die Reihenfolge der Rechenwege rotiert über die Bilder.
- Gemessen wird die ganze Umrechnung einschließlich Schreiben in den Zielpuffer, je einmal mit Ziel im SRAM und im PSRAM.
- Kennzahl: Median der mittleren Zeit je Bild über die zwölf Bilder. Alle Wege müssen für jedes Bild dieselben Eingabewerte liefern wie die Vorschrift der Modellentwicklung.
- Die Messung gehört nicht zu den Zyklen des Dauertests. Dort rechnet jedes Modell nur seine eigene Abbildung.

## 4. Einrichtung und Start

**Voraussetzungen:** Aufnahmeapparatur aus [`02_Datenerfassung`](../02_Datenerfassung/README.md) mit ESP32-S3-EYE und Arduino, ESP-IDF 5.4.4, Python 3.11, ein abgeschlossener Arbeitsordner von [`04_Mikrocontroller_Inferenz`](../04_Mikrocontroller_Inferenz/README.md) mit den Manifesten für 96 × 96 und 128 × 128.

```bash
. "$HOME/.espressif/tools/activate_idf_v5.4.4.sh"
cd "/Pfad/zum/05_Mikrocontroller_Stabilitaetstest"
./run_all.sh \
  "<Datensatz>" \
  "<WORK_ROOT aus 04>" \
  "/dev/cu.usbmodemESP" \
  "/dev/cu.usbmodemARDUINO" \
  "<WORK_ROOT Stabilität>" \
  BA_CAMERA_STABILITY
```

`run_all.sh` misst zuerst die Rechenzeit der Quantisierung für beide Auflösungen und startet dann die neun Dauertests nacheinander (SRAM, PSRAM, 128 × 128). Bei einem Fehler bricht der Ablauf ab. Bereits geschriebene Ergebnisse bleiben erhalten. Jeder vollständige Lauf braucht eine neue Run-ID.

| Einzelstart | Zweck |
|---|---|
| `run_quant_benchmark.sh` | nur die Rechenzeit der Quantisierung |
| `run_variant.sh` | ein einzelner Dauertest |
| `check_scene.sh` | prüft vor einem Lauf, ob die Szene zum Referenzbild passt |

Prüfungen ohne Hardware (Rechenvorschriften, Gleichheit von direkter und gepackter Umrechnung, Auswertung des Protokolls):

```bash
python tests/test_direct_quantization.py
python tests/test_quant_benchmark.py
```

## 5. Ergebnisordner

```text
<WORK_ROOT Stabilität>/
├── assets/manifest.json
└── results/
    ├── quant_benchmark_runs/<Run-ID>/
    │   ├── <Referenz>_cut_round_comparison.csv     Kennzahlen je Rechenweg
    │   ├── <Referenz>_cut_round_differences.csv    gepaarte Differenzen
    │   ├── <Referenz>_quant_samples.csv            alle Einzelmessungen
    │   └── <Referenz>.json, *_serial.log.gz, Prüfbilder
    └── camera_stability_runs/<Run-ID>/
        ├── <Variante>.json                          Zusammenfassung und Prüfstatus
        ├── <Variante>_cycles.csv                    jede Zykluszeile
        ├── <Variante>_registers.csv                 Registerprüfungen
        ├── <Variante>_events.csv                    Ereignisse
        ├── <Variante>_serial.log.gz                 vollständiges Protokoll
        └── images/                                  Prüfbilder und Schnappschüsse
```

`build/` und `generated/` werden nach einem erfolgreichen Lauf entfernt (`MCU_KEEP_BUILD=1` behält sie).

## 6. Aufbau des Codes

| Datei | Aufgabe |
|---|---|
| `firmware/main/main.cpp` | Modellaufbau, Live-Zyklus mit Zeitmessung, Rechenzeitmessung, Prüfungen, CRC-Protokoll |
| `firmware/main/kamera.c` | OV2640 starten, Register auf die Werte der Datenerfassung setzen und prüfen |
| `firmware/main/vorverarbeitung.cpp` | Zuschnitt und Lanczos-Verkleinerung mit vorberechneten Festkomma-Gewichten |
| `firmware/main/live_input_quantization.h` | Abbildung 8 Bit, R oder A direkt in den Eingabetensor |
| `tools/capture_camera_stability.py` | steuert einen Dauertest: Szene einstellen, Zeilen empfangen und prüfen, Ergebnisse schreiben |
| `tools/quant_benchmark.py` | wertet die Rechenzeitmessung aus |
| `tools/lanczos.py` | Lanczos-Referenz am Rechner für den Bildvergleich |
| `tools/prepare_assets.py`, `tools/generate_firmware_assets.py` | übernehmen die Modelle aus 04 und erzeugen die Firmwaredaten |
| `tools/serial_devices.py` | Zugriff auf ESP32-S3 und Arduino |
| `config/stability.json` | Varianten, Dauer, Prüfintervalle |

<details>
<summary><b>USB-Protokoll und Fehlerdiagnose</b></summary>

Die Protokollzeilen werden blockierend über USB geschrieben. Eine Zykluszeile gilt erst als ausgegeben, wenn ihre Bytes angenommen wurden. Am Rechner werden CRC-Fehler, Lücken in den Zyklusnummern und Abweichungen vom Zykluszähler des Controllers geprüft.

Schlägt eine Ausgabe fehl, beendet die Firmware die Serie und merkt sich Fehlercode und Ausgabestufe (`START`, `CYC`, `REG`, `SNAPSHOT`, `FINAL_SNAPSHOT`, `DONE`). Bei einer Zeitüberschreitung fragt der Rechner einmal `STATUS` ab. Eine erreichbare Firmware meldet dann `RUN_STATUS,state=USB_ABORT,…`. Antwortet sie nicht, bleibt der Fehler `no_cycle_within_idle_timeout` mit `NO_RESPONSE` stehen.

</details>

## 7. Grenzen

- **Eine Szene:** Der Dauertest prüft die technische Stabilität mit einer festen Szene. Er ersetzt weder die Auswertung über 480 Testbilder am PC noch den Abgleich mit den Referenzausgaben in 04.
- **Durchsatz nicht optimiert:** Der Kameratreiber arbeitet mit einem Bildpuffer. Ein Bild, das bei der Rückgabe schon läuft, geht verloren. Solche Bildausfälle zählen nicht als Fehler und werden über die Zeitstempel gesondert ausgewertet.
- **Speicherorte:** Die Rechenzeit der Quantisierung hängt vom Zielspeicher ab. Absolute Zeiten zwischen den Auflösungen sind daher nicht allein ein Auflösungseffekt.

## 8. Drittanbieter-Code

Die Lanczos-Implementierung in [`tools/lanczos.py`](tools/lanczos.py) und in der Firmware wurde auf Grundlage von Pillow 11.3.0 angepasst (MIT-CMU). Die Lizenzhinweise liegen unter [`LICENSES/LICENSE-Pillow-11.3.0.txt`](../LICENSES/LICENSE-Pillow-11.3.0.txt).

---

## Mehr zum Projekt

Einen Überblick über die gesamte Arbeit gibt das [Haupt-README](../README.md). Eine grafisch aufbereitete Fassung und weitere Projekte gibt es auf [**olli-br.de**](http://olli-br.de).

<p align="center"><sub>© 2026 Oliver Braun · <a href="https://github.com/olli-br">github.com/olli-br</a> · <a href="http://olli-br.de">olli-br.de</a></sub></p>
