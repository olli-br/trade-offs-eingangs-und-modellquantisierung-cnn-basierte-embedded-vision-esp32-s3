# PTQ-Diagnose – Validierung auf einem Hauptseed

Alle PTQ-Kalibrierungen pro Eingangsvariante wurden aus exakt denselben neu trainierten FP32-Gewichten erzeugt.
Alle Kalibrierbilder stammen aus dem Training. Sämtliche Metriken stammen ausschließlich aus der Validierung; Testbilder wurden nicht ausgewertet.

## Einordnung der Kalibrierbedingungen

- `320_mit_randpixeln`: identisch zur PTQ-Konvertierungslogik der Hauptserie (320 Originalbilder, im ersten Bild Pixel 0 und 255).
- `320_ohne_randpixel`: 320 identische Originalbilder ohne künstliche Randwerte. Die INT8-Eingangsquantisierung kann dadurch abweichen; ein Güteunterschied isoliert **nicht** automatisch den Effekt auf interne Aktivierungsskalen.
- `640_mit_randpixeln`: gleiche Randpixelbehandlung, aber 640 Trainingsbilder. Bei identischer Eingangsquantisierung lässt sich der Einfluss der Repräsentativität der Kalibriermenge besser isolieren.

## Messungen

### 4bit_round

| Export | Makro-F1 (%) | Exact Match (%) | FP Unterlegscheibe | INT8-Eingang |
|---|---:|---:|---:|---|
| hauptlauf_ptq | 92.234 | 79.375 | 19 | – |
| neu_fp32_tflite | 97.134 | 92.500 | 9 | – |
| 320_mit_randpixeln | 92.234 | 79.375 | 19 | 0.0078125000 / 0 |
| 320_ohne_randpixel | 92.234 | 79.375 | 19 | 0.0078125000 / 0 |
| 640_mit_randpixeln | 92.017 | 78.542 | 14 | 0.0078125000 / 0 |

- Hauptlauf ↔ neu FP32: maximale Wahrscheinlichkeitsdifferenz 0.00000000, geänderte Bilder 0.000 %.
- Hauptlauf ↔ neu Standard-PTQ: maximale Wahrscheinlichkeitsdifferenz 0.00000000, geänderte Bilder 0.000 %.
- Ausgangseffekt der Standard-Konvertierung: -4.900 pp Makro-F1; Änderung gegenüber Hauptlauf +0.000 pp.

- Die Eingangsquantisierung bleibt ohne künstliche Randpixel unverändert; dadurch ist dieser Kontrast besser kontrolliert.
- Tensoren mit mehr als 10 % Änderung der medianen Skala (640 vs. 320): 0/172 vergleichbare Tensoren; 0 nicht eindeutig zuordenbar.
- Änderung bei 640 Kalibrierbildern: -0.218 pp Makro-F1 gegenüber 320 mit Randpixeln.
- Änderung ohne Randpixel: +0.000 pp Makro-F1 gegenüber 320 mit Randpixeln.

### 4bit_cut

| Export | Makro-F1 (%) | Exact Match (%) | FP Unterlegscheibe | INT8-Eingang |
|---|---:|---:|---:|---|
| hauptlauf_ptq | 89.688 | 67.292 | 81 | – |
| neu_fp32_tflite | 97.854 | 93.958 | 10 | – |
| 320_mit_randpixeln | 89.688 | 67.292 | 81 | 0.0078125000 / 0 |
| 320_ohne_randpixel | 89.867 | 68.333 | 81 | 0.0073529412 / -1 |
| 640_mit_randpixeln | 90.117 | 69.583 | 78 | 0.0078125000 / 0 |

- Hauptlauf ↔ neu FP32: maximale Wahrscheinlichkeitsdifferenz 0.00000000, geänderte Bilder 0.000 %.
- Hauptlauf ↔ neu Standard-PTQ: maximale Wahrscheinlichkeitsdifferenz 0.00000000, geänderte Bilder 0.000 %.
- Ausgangseffekt der Standard-Konvertierung: -8.166 pp Makro-F1; Änderung gegenüber Hauptlauf +0.000 pp.

- **Einschränkung:** Ohne Randpixel ändert sich die Eingangsquantisierung. Ein etwaiger Güteunterschied lässt sich nicht allein der internen Aktivierungskalibrierung zuschreiben.
- Tensoren mit mehr als 10 % Änderung der medianen Skala (640 vs. 320): 2/172 vergleichbare Tensoren; 0 nicht eindeutig zuordenbar.
- Änderung bei 640 Kalibrierbildern: +0.429 pp Makro-F1 gegenüber 320 mit Randpixeln.
- Änderung ohne Randpixel: +0.179 pp Makro-F1 gegenüber 320 mit Randpixeln.

## Entscheidungshilfe

1. Falls die neu trainierte FP32-Referenz deutlich vom bisherigen Hauptlauf abweicht, zuerst Reproduzierbarkeit/Umgebung überprüfen. In diesem Fall keinen PTQ-Schluss aus dem Neuvergleich ziehen.
2. Falls die Standard-PTQ-Konvertierung den bisherigen Einbruch reproduziert, ist ein einmaliges Trainings- oder Exportversehen unwahrscheinlicher, aber nicht vollständig ausgeschlossen.
3. Falls 640 Bilder die PTQ-Güte bei stabiler Eingangsquantisierung verbessern, spricht das für eine Empfindlichkeit gegenüber der PTQ-Kalibrierstichprobe. Das beweist keinen spezifischen Softwarefehler.
4. Falls das Weglassen künstlicher Extrempixel hilft, zunächst die Eingangsquantisierung und Tensor-Skalen prüfen. Bei geänderter Eingangsquantisierung ist die Wirkung nicht eindeutig lokalisierbar.
5. Die zusätzliche schichtweise Aktivierungsanalyse in diesem Durchlauf lokalisiert die frühesten gemessenen Abweichungen; sie trennt nicht automatisch Gewichts- von Aktivierungsquantisierungsfehlern.

**Grenze:** Ein Seed und drei Kalibrierbedingungen können einen Fehler eingrenzen, aber nicht jeden Implementierungsfehler ausschließen oder einen allgemeinen statistischen Zusammenhang beweisen.

Dateien: `vergleich_validierung.csv`, `vorhersageabweichungen.csv`, `reproduktion_hauptlauf.csv`, `einzelvorhersagen_validierung.csv`, `tensor_quantisierung.csv`, `tensor_skalenvergleich.csv`, Kalibrierbild-IDs und Modellartefakte.

## Schichtweise PTQ-Aktivierungsdiagnose

FP32 und PTQ werden auf identischen Validierungsbildern verglichen; jede PTQ-Variante verwendet dieselben ursprünglichen FP32-Gewichte.
Abgebildet werden automatisch strukturell zugeordnete TFLite-Operatorausgaben (gleicher Op-Typ und gleiche Ausgabeform, monotone Zuordnung). Diese Zuordnung kann bei wiederholten Operatoren mehrdeutig sein und muss bei Schlüsselbefunden geprüft werden.
Nicht zugeordnete oder durch Konvertierungsfusion abweichende Operatoren bleiben ausdrücklich unverglichen.
Die relative RMSE ist der RMSE der Aktivierungsabweichung, dividiert durch den RMS-Wert der zugehörigen FP32-Aktivierung.
Die Grenzwertquote zählt INT8-Extremcodes und ist nur ein Sättigungsindikator, kein alleiniger Beweis für Clipping.
Die erste auffällige Operation zeigt die früheste **beobachtete** Abweichung, nicht zwingend die ursächliche Operation.

Verwendete Validierungsbilder: 24 (zustandsabdeckende Stichprobe sowie gezielt ausgewählte falsche positive Unterlegscheiben beim Cut-PTQ).
Die gezielte Auswahl ist diagnostisch und **keine** repräsentative Schätzung der Fehlerraten.

### 4bit_round

| Kalibrierung | Zuordenbare Ops | Früheste Op mit relativer RMSE ≥ 0,10 | Größte relative RMSE | Fehler der Unterlegscheiben-Ausgabe (Mittelbetrag) |
|---|---:|---|---:|---:|
| 320_mit_randpixeln | 65 | 3: CONV_2D | 0.936 | 0.3015 |
| 320_ohne_randpixel | 65 | 3: CONV_2D | 0.936 | 0.3015 |
| 640_mit_randpixeln | 65 | 3: CONV_2D | 0.935 | 0.2846 |

### 4bit_cut

| Kalibrierung | Zuordenbare Ops | Früheste Op mit relativer RMSE ≥ 0,10 | Größte relative RMSE | Fehler der Unterlegscheiben-Ausgabe (Mittelbetrag) |
|---|---:|---|---:|---:|
| 320_mit_randpixeln | 65 | 3: CONV_2D | 0.932 | 0.5631 |
| 320_ohne_randpixel | 65 | 3: CONV_2D | 0.936 | 0.5512 |
| 640_mit_randpixeln | 65 | 3: CONV_2D | 0.929 | 0.5656 |

### Größere Aktivierungsabweichung bei Cut als bei Round

Nur nach Op-Position, Operatorart und Ausgabeform vergleichbare Punkte; **nicht** dieselben trainierten Gewichte.

| Position | Operator | Rel. RMSE Round | Rel. RMSE Cut | Differenz |
|---:|---|---:|---:|---:|
| 65 | LOGISTIC | 0.593 | 0.892 | +0.299 |
| 64 | FULLY_CONNECTED | 0.656 | 0.715 | +0.059 |
| 57 | CONV_2D | 0.684 | 0.715 | +0.031 |
| 35 | CONV_2D | 0.784 | 0.814 | +0.030 |
| 58 | ADD | 0.683 | 0.698 | +0.016 |
| 6 | CONV_2D | 0.326 | 0.340 | +0.013 |
| 61 | CONV_2D | 0.815 | 0.826 | +0.011 |
| 60 | DEPTHWISE_CONV_2D | 0.381 | 0.392 | +0.011 |

- **Erster verstärkter Cut-Quantisierungsfehler nach dieser Suchregel:** Operatorposition 65 (LOGISTIC); relative RMSE Cut 0.892, Round 0.593. Die Position ist ein diagnostischer Ansatzpunkt, kein Ursachenbeweis.

### Hinweise zur möglichen Ursache

- 4bit_round: auffällige Belegung der numerischen INT8-Endcodes bei Op 62 CONV_2D: 84.27 %, Op 48 CONV_2D: 66.94 %, Op 52 DEPTHWISE_CONV_2D: 65.08 %. Das kann auf Sättigung hindeuten, etwa bei begrenzten Aktivierungsfunktionen jedoch auch regulär auftreten.
- 4bit_cut: auffällige Belegung der numerischen INT8-Endcodes bei Op 62 CONV_2D: 84.75 %, Op 48 CONV_2D: 67.63 %, Op 65 LOGISTIC: 66.67 %. Das kann auf Sättigung hindeuten, etwa bei begrenzten Aktivierungsfunktionen jedoch auch regulär auftreten.

Die neuen Messungen können eine Aktivierungsabweichung nach Operatorposition eingrenzen. Sie unterscheiden aber nicht eindeutig, ob Gewichtsquantisierung, Aktivierungsskalierung, eine Fusionsentscheidung oder vorgelagerte Fehler die beobachtete Abweichung verursacht.

### Interpretation und Grenzen

- Eine früh auftretende Aktivierungsabweichung kann Fehler verstärken, aber auch durch eine spätere Fehlerskalierung oder Gewichtsquantisierung verursacht sein.
- Die Konvertierung verändert sowohl Gewichte als auch Aktivierungen. Dieser Vergleich isoliert **nicht** die Wirkung der Gewichtsquantisierung.
- Wenn Cut deutlich stärkere Abweichungen bei gleicher oder ähnlicher Kalibrierung zeigt, ist dies ein Indiz für höhere Empfindlichkeit gegenüber der INT8-Konvertierung, nicht automatisch ein Codefehler.
- Eindeutige Ursachenzuordnung erfordert gegebenenfalls kontrollierte Änderungen der Quantisierungsstrategie mit denselben Modellgewichten und eine unabhängige Prüfung des Konverters.

Dateien: `zwischenaktivierungen.csv`, `aktivierungsausgaben_bilder.csv`, `aktivierungsbilder.csv`, gegebenenfalls `aktivierungen_cut_minus_round.csv`.
