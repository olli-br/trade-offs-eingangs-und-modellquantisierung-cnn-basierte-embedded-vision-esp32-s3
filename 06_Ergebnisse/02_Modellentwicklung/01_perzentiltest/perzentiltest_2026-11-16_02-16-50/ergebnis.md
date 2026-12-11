# Voruntersuchung: Wertebereich der 4-Bit-Eingangsquantisierung

- Datensatz: `/Users/oliverbraun/Bachelorarbeit/06_Ergebnisse/01_Datensatz`
- Erstellt: 16.11.2026 02:16
- Bilder: 2400 insgesamt; davon 1440 Training, 480 Validierung, 480 Test
- Globale Perzentilgrenzen ausschließlich aus Trainingspixeln bestimmt; methodische Gegenüberstellung auf Trainings- und Validierungsbildern.
- Der Test trainiert kein Modell und verändert weder Datensatz noch Trainingsplan.

## Einordnung

Der feste Bereich 0–255 erhält den vollständigen Grauwertumfang. Globale Perzentilbereiche können innerhalb ihrer Grenzen feinere Stufen ermöglichen, begrenzen dafür Werte außerhalb des Intervalls. Ein niedriger Rekonstruktionsfehler oder ein kleiner Clippinganteil beweist keine höhere Klassifikationsgüte. Aus der Bildstatistik wird **kein automatisches Urteil** über das zu verwendende Quantisierungsverfahren abgeleitet.

## Vergleich der globalen Bereiche (Training und Validierung)

| Kennzahl | Fest 0–255 | global P1–P99 (33–183) | global P0,5–P99,5 (22–220) |
|---|---:|---:|---:|
| Theoretischer Stufenweitengewinn gegenüber 0–255 | 0,00 Bit | 0,77 Bit | 0,36 Bit |
| RMSE mit Rückabbildung in den ursprünglichen Wertebereich | 4,89 | 5,06 | 4,22 |
| Änderung des Rückabbildungs-RMSE gegenüber 0–255 | — | 3,6 % | -13,7 % |
| RMSE der tatsächlich gebildeten Netz-Eingabegrauwerte (17 · q) | 4,89 | 20,42 | 10,83 |
| Pixel außerhalb des Intervalls, Szenen mit Bauteilen | 0,00 % | 2,21 % | 1,12 % |
| Pixel außerhalb des Intervalls, leere Szenen | 0,00 % | 0,03 % | 0,00 % |

Der Rückabbildungs-RMSE verwendet den jeweiligen Originalbereich [lo, hi]. Die tatsächlichen Netz-Eingabegrauwerte werden hingegen als 17 · q rekonstruiert. Bei den Perzentilvarianten kommt dadurch eine Kontraststreckung hinzu; beide Kennzahlen beantworten daher unterschiedliche Fragen. Beide RMSE-Werte gewichten alle Pixel einschließlich Hintergrund gleich. 
Die weiteren Tabellen und Abbildungen dokumentieren die Bildverteilung einschließlich des Testsplit deskriptiv; daraus wird weder die Methode ausgewählt noch eine Klassifikationsgüte abgeleitet.

## Vergleich der Rundungsvorschrift im festen Bereich 0–255 (Training und Validierung)

Neben der Pipeline-Quantisierung q = (15 · x + 127) // 255 mit Modelleingang 17 · q wird die Vorschrift „obere vier Bit“ eingeordnet: q = x >> 4, Rückabbildung auf die Intervallmitte 16 · q + 8. Beide nutzen denselben festen Bereich und schneiden nichts ab. Sie unterscheiden sich in der Lage der Rundungsgrenzen und der Rückabbildungswerte. Die Vergleichsvorschrift wird nicht trainiert.

| Kennzahl | Pipeline-Quantisierung (17 · q) | obere vier Bit (16 · q + 8) |
|---|---:|---:|
| Stufenweite | 17 Grauwerte | 16 Grauwerte |
| Genutzte Stufen je Bild (Mittel) | 13,2 | 13,6 |
| RMSE nach Rückabbildung (Grauwerte) | 4,89 | 4,65 |
| Änderung des RMSE gegenüber der Pipeline-Quantisierung | — | -5,0 % |
| Pixel mit anderem Code als die Pipeline-Quantisierung | — | 17,6 % |
| Pixel des 8-Bit-Masters genau bei 0 oder 255 | 0,09 % | 0,09 % |
| Pixel außerhalb des Intervalls | 0,00 % | 0,00 % |

Für die Vergleichsvorschrift sind der RMSE der Rückabbildung und der RMSE der Netz-Eingabegrauwerte gleich, da 16 · q + 8 unmittelbar als Eingangsgrauwert dient. Ein niedrigerer Rundungsfehler belegt keine höhere Klassifikationsgüte. Gegenprobe für alle 256 Grauwerte: (15 · x + 127) // 255 = (x + 8) // 17 = Rundung von 15 · x / 255, und 17 · q entspricht der Bitwiederholung (q << 4) | q.

## Bezug zur vorgeschlagenen Vorgehensweise

- **Perzentile statt Minimum/Maximum:** verglichen werden P1–P99 und P0,5–P99,5, bestimmt aus dem Histogramm aller Trainingspixel. Minimum/Maximum ergäbe 0–255.
- **Quelle mit der höchsten Bittiefe:** Die Kamera liefert den Y-Kanal mit 8 Bit (OV2640, YUV422, siehe 02_Datenerfassung), auch der 1200×1200-Ausschnitt hat 8 Bit. Quelle ist deshalb der 8-Bit-Master. Dass 4 Bit aus dem 8-Bit-Master statt aus einer feineren Quelle entsteht, fügt höchstens 0,5 Grauwerte Rundung hinzu. Das erwartete Quantisierungsrauschen steigt dadurch nur von 17/√12 = 4,91 auf √((17² + 1)/12) = 4,92 Grauwerte. Gemessen (RMSE der aktuellen 4-Bit-Quantisierung): 4,89 Grauwerte.
- **Quantisierung auf 8 und 4 Bit:** Die Beispielbilder zeigen beide mit dem Bereich P1–P99. Für 8 und 4 Bit liegen bei gleichem Bereich dieselben Pixel außerhalb der Grenzwerte. Bei 8 Bit kommt aus einer 8-Bit-Quelle keine zusätzliche Auflösung hinzu.

## Ausgangslage mit festem Bereich 0–255

- Genutzte Stufen je Bild (mindestens ein Pixel): Median 15 von 16, Mittel 13,2
- Bilder mit mindestens einem Pixel bei 255: 61 %, bei 0: 16 %
- Minimum/Maximum über alle Trainingspixel: 0–255. Diese nicht robuste Bereichswahl verwendet die Pipeline nicht, sie arbeitet mit dem festen Wertebereich 0–255.

## Abgeschnittene Pixel nach Zustand, Anzahl und Größe der Bauteile

Mittlerer Anteil abgeschnittener Pixel je Bild (hell + dunkel). Licht und Kamerawinkel sind in allen Zuständen gleich verteilt. Steigt der Anteil mit Zahl und Größe der Bauteile, ist das ein Hinweis darauf, dass Bauteile, Reflexe oder ihre Schatten betroffen sind. Die Lage lässt sich anhand der Beispielbilder beurteilen.

| Gruppe | Bilder | global P1–P99 | global P0,5–P99,5 |
|---|---|---|---|
| Zustand S000 | 300 | 0,02 % | 0,00 % |
| Zustand S100 | 300 | 1,89 % | 1,09 % |
| Zustand S010 | 300 | 0,87 % | 0,45 % |
| Zustand S001 | 300 | 0,87 % | 0,43 % |
| Zustand S110 | 300 | 2,93 % | 1,58 % |
| Zustand S101 | 300 | 3,05 % | 1,48 % |
| Zustand S011 | 300 | 1,83 % | 0,85 % |
| Zustand S111 | 300 | 4,05 % | 1,95 % |
| 0 Bauteile | 300 | 0,02 % | 0,00 % |
| 1 Bauteil | 900 | 1,21 % | 0,66 % |
| 2 Bauteile | 900 | 2,60 % | 1,30 % |
| 3 Bauteile | 300 | 4,05 % | 1,95 % |
| Größe leer | 300 | 0,02 % | 0,00 % |
| Größe M2 | 525 | 0,88 % | 0,39 % |
| Größe M3 | 525 | 1,77 % | 0,84 % |
| Größe M4 | 525 | 2,53 % | 1,27 % |
| Größe M5 | 525 | 3,66 % | 1,98 % |

## Je Lichtzustand

Abgeschnitten = Anteil der Pixel außerhalb des Bereichs global P1–P99, je Bild. Angegeben sind Mittel / Maximum über die Bilder des Lichtzustands.

| Lichtzustand | Bereich P1–P99 nur dieses Lichts (Training) | Stufen aktuell | Stufen global P1–P99 | Stufen pro Bild | hell abgeschnitten | dunkel abgeschnitten |
|---|---|---|---|---|---|---|
| L0 · 4 LEDs · 25 % | 29–148 (119) | 13,1 | 14,7 | 16,0 | 0,38 % / 2,3 % | 1,61 % / 11,8 % |
| L1 · 4 LEDs · 50 % | 54–193 (139) | 13,1 | 14,6 | 16,0 | 1,21 % / 5,0 % | 0,12 % / 1,2 % |
| L2 · LED 1 · 100 % | 7–118 (111) | 14,0 | 14,9 | 16,0 | 0,35 % / 2,5 % | 2,65 % / 10,2 % |
| L3 · LED 1+3 · 75 % | 41–167 (126) | 13,8 | 14,8 | 16,0 | 0,77 % / 3,6 % | 0,36 % / 3,2 % |
| L4 · 4 LEDs · 100 % | 90–234 (144) | 12,2 | 13,4 | 16,0 | 2,22 % / 7,7 % | 0,02 % / 0,2 % |

## Alle Verfahren (alle Bilder)

| Verfahren | Stufen je Bild (Mittel / Median) | RMSE (Grauwerte) | abgeschnitten dunkel / hell (Mittel) | hell abgeschnitten (Max. eines Bildes) |
|---|---|---|---|---|
| fest 0–255 (aktuell) | 13,2 / 15 | 4,89 | 0,00 % / 0,00 % | 0,0 % |
| global P1–P99 | 14,5 / 16 | 5,07 | 0,95 % / 0,99 % | 7,7 % |
| global P0,5–P99,5 | 14,1 / 16 | 4,22 | 0,48 % / 0,50 % | 5,9 % |
| pro Bild P1–P99 | 16,0 / 16 | 4,27 | 0,87 % / 0,96 % | 1,0 % |
| fest 0–255, obere vier Bit | 13,6 / 15 | 4,65 | 0,00 % / 0,00 % | 0,0 % |

## Bilder mit Bauteilen und den meisten hell abgeschnittenen Pixeln (global P1–P99)

Für die Sichtprüfung: Liegen die abgeschnittenen Pixel auf den Bauteilen (Glanzpunkte), geht dort Struktur verloren. Liegen sie nur im Hintergrund, ist das unkritisch.

| Bild-ID | Zustand | Größe | Licht | Split | hell abgeschnitten |
|---|---|---|---|---|---|
| B2280_W1_T28_P0_D4_L4 | S111 | M5 | L4 | training | 7,75 % |
| B2380_W2_T28_P0_D4_L4 | S111 | M5 | L4 | training | 7,39 % |
| B2288_W1_T28_P2_D2_L4 | S111 | M5 | L4 | training | 7,18 % |
| B2192_W0_T28_P3_D1_L4 | S111 | M5 | L4 | training | 7,02 % |
| B2284_W1_T28_P1_D3_L4 | S111 | M5 | L4 | validation | 6,81 % |
| B2196_W0_T28_P4_D0_L4 | S111 | M5 | L4 | test | 6,80 % |
| B2180_W0_T28_P0_D4_L4 | S111 | M5 | L4 | training | 6,73 % |
| B2188_W0_T28_P2_D2_L4 | S111 | M5 | L4 | training | 6,72 % |
| B2388_W2_T28_P2_D2_L4 | S111 | M5 | L4 | training | 6,68 % |
| B2392_W2_T28_P3_D1_L4 | S111 | M5 | L4 | training | 6,63 % |

## Bilder mit Bauteilen und den meisten dunkel abgeschnittenen Pixeln (global P1–P99)

| Bild-ID | Zustand | Größe | Licht | Split | dunkel abgeschnitten |
|---|---|---|---|---|---|
| B2276_W1_T28_P0_D0_L0 | S111 | M5 | L0 | training | 11,79 % |
| B2199_W0_T28_P4_D3_L2 | S111 | M5 | L2 | test | 10,24 % |
| B2178_W0_T28_P0_D2_L2 | S111 | M5 | L2 | training | 10,11 % |
| B1299_W0_T16_P4_D3_L2 | S110 | M5 | L2 | validation | 9,84 % |
| B2185_W0_T28_P1_D4_L0 | S111 | M5 | L0 | validation | 9,71 % |

Einzelne Bilder lassen sich mit `--bilder <Bild-ID>,<Bild-ID>` zusätzlich in Abbildung 7 aufnehmen.

## Abbildungen (`abbildungen/`, je als PDF und PNG)

Alle Abbildungen sind 16 cm breit und für `\includegraphics[width=\textwidth]{…}` gedacht. Die Daten jeder Abbildung liegen unter gleichem Namen als CSV in `abbildungsdaten/`, die Beispielbilder als einzelne Kacheln (96 × 96 Pixel, unverändert) in `abbildungsdaten/kacheln/`.

| Datei | Inhalt | Daten |
|---|---|---|
| `abb01_grauwertverteilung` | (a) Grauwerte aller Trainingsbilder mit den 16 festen Stufen und den Perzentil-Bereichen, (b) leere Szenen gegen Szenen mit Bauteilen, logarithmisch | `abb01_grauwertverteilung.csv`, `abb01_bereiche.csv` |
| `abb02_grauwerte_je_lichtzustand` | Grauwerte je Lichtzustand mit den globalen Bereichen | `abb02_grauwerte_je_lichtzustand.csv`, `abb02_lichtzustaende.csv` |
| `abb03_belegung_der_stufen` | Belegung der 16 Stufen je Verfahren | `abb03_belegung_der_stufen.csv`, `abb03_stufen_je_bild.csv` |
| `abb04_genutzte_stufen_je_lichtzustand` | genutzte Stufen je Bild nach Lichtzustand | `abb04_genutzte_stufen_je_lichtzustand.csv` |
| `abb05_abgeschnittene_pixel` | abgeschnittene Pixel nach (a) Anzahl und (b) Größe der Bauteile | `abb05_abgeschnittene_pixel.csv` (enthält zusätzlich die Werte je Zustand) |
| `abb06_beispiele_alle_zustaende` | je Zustand ein Bild, Größe, Licht, Winkel und Platzierung wechseln | `abb06_beispiele_alle_zustaende.csv`, `kacheln/` |
| `abb07_beispiele_extremfaelle` | Bilder mit den meisten abgeschnittenen Pixeln (M2, M5) und die kontrastärmste leere Szene | `abb07_beispiele_extremfaelle.csv`, `kacheln/` |

Weitere Tabellen: `bildstatistik.csv` (je Bild Perzentile, genutzte Stufen, abgeschnittene Anteile `clip_*`, RMSE je Verfahren, für die Vergleichsvorschrift zusätzlich `anteil_anderer_code_abschneiden`, dazu `anteil_0_oder_255`), `zusammenfassung.csv` (Mittelwerte nach Licht, Zustand, Größe, Split), `bereiche.csv` (Min/Max-, P0,5–P99,5- und P1–P99-Bereiche der Trainingsbilder, gesamt und je Licht).

## Definitionen und Interpretationsgrenzen

- Quantisierung bei Bereich [lo, hi]: q = clip(floor(15 · (x − lo) / (hi − lo) + 0,5), 0, 15), Modelleingang 17 · q. Für 0–255 bitgleich mit der bisherigen Quantisierung (geprüft).
- Perzentil aus dem Histogramm: kleinster Grauwert g, bei dem der Anteil der Pixel ≤ g mindestens p erreicht (entspricht numpy.percentile mit method="inverted_cdf").
- Vergleichsvorschrift „obere vier Bit“: q = x >> 4, Rückabbildung 16 · q + 8 (Intervallmitte), fester Bereich 0–255.
- Gewinn in Bit = log2(255 / (hi − lo)): um so viel feiner werden die Stufen gegenüber 0–255.
- RMSE: Rekonstruktion lo + q · (hi − lo) / 15 im ursprünglichen Grauwertmaßstab gegen den 8-Bit-Master. Er enthält Rundungs- und Abschneidefehler und wiegt alle Pixel gleich, auch den Hintergrund.
- Der Vergleich zwischen leeren Szenen und Szenen mit Bauteilen gibt Hinweise auf die räumliche Verteilung von Clipping, ersetzt aber keine pixelgenaue Segmentierung der Objekte.
- Der Test enthält keine Eignungsschwelle und keine automatische Verfahrenswahl.
