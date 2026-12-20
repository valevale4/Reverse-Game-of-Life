# Versuchsanleitung

[Zur Übersicht](../README.md) · [Bericht und Daten](../Abbildungen/README.md) · [Einzelprotokolle](../Rohdaten/README.md)

Die Beispiele verwenden PowerShell. Alle Befehle auf dieser Seite beginnen im Ordner `simulation`. Für die reine Vorführung genügt der [Prototyp](../Prototyp/README.md). Zum Nachvollziehen der Messwerte ist kein erneutes Training nötig.

## 1. Umgebung einrichten

```powershell
py -3.11 -m venv .venv-cnn
$python = ".\.venv-cnn\Scripts\python.exe"
& $python -m pip install -r requirements_sat.txt -r requirements_cnn.txt
& $python -m unittest discover -s tests
& $python pruefen.py --sat
```

Die Variable `$python` gilt für das aktuelle PowerShell-Fenster. Nach einem Neustart die Zuweisung wiederholen. [requirements_sat.txt](requirements_sat.txt) bindet die [Grundpakete](requirements_bruteforce.txt) ein. Die [CNN-Anforderungen](requirements_cnn.txt) ergänzen PyTorch und Matplotlib. Für die reine Vorwärtsprüfung in `pruefen.py` reichen die Grundpakete.

**Versuchsumgebungen.** Die gespeicherten CPU-Messungen entstanden unter Windows mit Python 3.11.9, NumPy 2.4.6 und python-sat 1.9.dev15. Die CNN-Nachmessung verwendete PyTorch 2.15.0+cpu mit vier Threads. Die Konfigurationen der Trainingsreihen B, C und D dokumentieren PyTorch 2.11.0+cu128. Für C ist eine NVIDIA GeForce RTX 5070 vermerkt. Wer diese Trainingsumgebung nachbilden will, benötigt eine separate CUDA-fähige Installation. Die einzelnen Konfigurationen und Protokolle geben die jeweils eingesetzten Versionen an.

## 2. Abschlussauswertung nachvollziehen

[pruefen.py](pruefen.py) liest nur gespeicherte Daten. Die folgenden Befehle berechnen Ergebnisse neu und schreiben in den lokalen Ordner `lokal`. Die letzte Zeile erzeugt aus den drei Zeitreihen und der globalen SAT-Referenz eine neue `auswertung.json` für die Tabellen 2 und 3.

```powershell
& $python analyze_cnn_test_comparison.py --leaky auswertungen/cnn/results_cnn_leaky_seed42 --output lokal/varianten
New-Item -ItemType Directory -Force lokal/zeit | Out-Null
Copy-Item auswertungen/cnn/laufzeit_C_19122026/*.csv lokal/zeit/
Copy-Item auswertungen/cnn/laufzeit_C_19122026/auswertung.py lokal/zeit/
& $python lokal/zeit/auswertung.py
```

Die [Originalauswertung](auswertungen/cnn/laufzeit_C_19122026/auswertung.json) unterscheidet Treffer pro Brett und richtige Zielzellen. Ein Treffer setzt voraus, dass ein Life-Schritt des Vorschlags das ganze Ziel reproduziert. Wie stark der Vorschlag dem gespeicherten Vorgänger ähnelt, spielt dabei keine Rolle.

Für die CNN-Zeit zählt eine Vorhersage mit Schwellenentscheidung und exakter Vorwärtsprüfung. Die Spalte `repair_s` in `greedy_local.csv` enthält die Zellkorrektur bereits. Deshalb wird nur die CNN-Zeit hinzugezählt. Der globale SAT-Vergleich verwendet die früheren Messungen auf denselben Ziel-IDs. Die [Messbeschreibung](auswertungen/cnn/laufzeit_C_19122026/README.txt) erklärt die einzelnen Felder.

## 3. Kleine Versuche selbst ausführen

Die beiden ersten Befehle untersuchen dasselbe 4×4-Ziel für beide Randbedingungen. Der dritte Befehl prüft die gespeicherten Brute-Force-Ergebnisse nochmals mit SAT. Der letzte Befehl startet eine kleine Zeitmessung mit je einem Fall pro Brettgrösse und Rand.

```powershell
& $python run_brute_force.py --manual-target examples/target4.txt --output-dir lokal/bruteforce --quiet
& $python run_sat.py --manual-target examples/target4.txt --all --output-dir lokal/sat
& $python validate_sat_results.py --input lokal/bruteforce --output lokal/abgleich.json
& $python run_sat_measurements.py --input data_cnn_equal --solver cadical300 --workers 2 --timeout 60 --limit-per-dataset 1 --output-dir lokal/sat_probe
```

Das Beispielbrett hat unter beiden Randbedingungen keinen Vorgänger. Für ein einzelnes eigenes Ziel kann eine gleich aufgebaute Textdatei verwendet werden. Eine vollständige Aufzählung mit `--all` kann schon bei 5×5 sehr viele Lösungen liefern.

Um das gespeicherte 5×5-Modell von C auf dem Torus erneut auszuwerten, einen noch unbenutzten Ausgabeordner wählen.

```powershell
& $python run_cnn.py evaluate --input data_cnn_C_32396 --checkpoint-dir auswertungen/cnn/single_C_32396_seed42 --sizes 5 --conditions torus --output-dir lokal/cnn_test
```

## 4. Datensätze und Training

| Bestand | Erzeugung und Verwendung |
|---|---|
| `data_reverse_unique_N5`, `N10`, `N15`, `N20` mit demselben Präfix | [generate_reverse_dataset.py](generate_reverse_dataset.py) bildet Zielbretter durch einen Life-Schritt, fasst gleiche Ziele zusammen und teilt die Daten auf. Der gespeicherte Lauf verwendete 5’000 Kandidaten je Startwahrscheinlichkeit, Seed 42 und Split-Seed 2026. |
| [data_cnn_equal](data_cnn_equal/) | [select_training_data.py](select_training_data.py) wählt 8’099 Trainingspaare je Grösse und Rand. Dieser Bestand dient den fünf Ausgangsvarianten und dem gemischten Training. |
| [data_cnn_C_32396](data_cnn_C_32396/) | [prepare_control_C.py](prepare_control_C.py) erweitert auf 32’396 Trainingspaare je Grösse und Rand. Validierung und Test bleiben gleich. Die [Methodik](data_cnn_C_32396/Methodik.txt) beschreibt die Auswahl, das [Manifest](data_cnn_C_32396/manifest.json) die Prüfsummen. |

Beispiel für die erste Datenstufe auf 5×5 sowie für die erneute Auswahl aus den vier mitgelieferten Ausgangsbeständen

```powershell
& $python generate_reverse_dataset.py --n 5 --count 5000 --seed 42 --split-seed 2026 --output-dir lokal/daten_N5
& $python select_training_data.py --output-dir lokal/daten_8099 --seed 42
```

Die erste Trainingsreihe verwendet `run_cnn.py train`. Mit `--objective supervised` wird der gespeicherte Vorgänger als Lernziel verwendet, mit `--objective rule` der Life Loss. `--depth 6` oder `--depth 12` bestimmt die Zahl der räumlichen Faltungen. Der 1×1-Ausgang kommt jeweils hinzu. `--no-mask` deaktiviert den zweiten Eingangskanal. Die [Messwerte der fünf Varianten](auswertungen/cnn/testvergleich_leaky_seed42/gesamt.csv) beziehen sich auf dieselben Testziele.

| Variante | Beispiele pro Modell | Modelle | Programm und gespeicherte Ergebnisse |
|---|---:|---:|---|
| A | 8’099 | 8 | Einzeltraining mit [run_cnn_leaky_full.py](run_cnn_leaky_full.py) · [Modellstände](auswertungen/cnn/results_cnn_leaky_seed42/) |
| B | 8’099 | 2 | [run_cnn_mixed.py](run_cnn_mixed.py) mit `--variant-b` · [gemischtes Training](auswertungen/cnn/mixed_B_8099_seed42/) |
| C | 32’396 | 8 | [train_control_C.py](train_control_C.py) mit CUDA · [Einzeltraining](auswertungen/cnn/single_C_32396_seed42/) |
| D | 32’396 | 2 | [run_cnn_mixed.py](run_cnn_mixed.py) · [gemischtes Training](auswertungen/cnn/mixed_leaky_seed42/) |

A und C verwenden je Brettgrösse und Rand ein eigenes Modell. B und D teilen die Gewichte über alle vier Grössen je Rand. Die Trainingsmenge gilt pro Modell. Der Vergleich beruht auf einem Seed. Mit der Zahl der Beispiele änderte sich auch die Zahl der Gewichtsanpassungen pro Epoche.

## 5. Weitere Messreihen

Einige Originalprogramme verwenden festgelegte Ausgabeordner, überspringen vorhandene Gruppen oder schreiben Tabellen neu. Für neue Läufe mit diesen Programmen eine separate Arbeitskopie verwenden. Bei einem neuen Training von C muss der Ausgabeordner `auswertungen/cnn/single_C_32396_seed42` in dieser Arbeitskopie noch fehlen. Die Quelldaten und die Referenzkonfigurationen von A bleiben erforderlich.

| Versuch | Programme und Besonderheiten |
|---|---|
| Brute Force und SAT | [validate_sat_results.py](validate_sat_results.py) vergleicht vollständige Lösungsmengen. Dazu zuerst `bruteforce.zip` wie in der [Archivanleitung](../Rohdaten/README.md) entpacken. Das historische Protokoll nennt CaDiCaL 1.9.5. Der aktuelle Solver-Standard ist CaDiCaL 3.0.0. |
| Dichte auf 5×5 | [run_density_batch.py](run_density_batch.py) beendet die Klassifikation nach dem zweiten Treffer, auch mit dem alten Schalter `--all`. Die 180 vollständigen Aufzählungen liegen separat im Archiv. [analyze_density_batch.py](analyze_density_batch.py) wertet die gespeicherten Versuche aus. |
| Globale SAT-Zeit | [run_sat_measurements.py](run_sat_measurements.py) mit `--solver cadical300 --workers 10 --timeout 60` und einem neuen `--output-dir`. Ohne Fallbegrenzung werden 25’020 Ziele geprüft. Der separate SAT-Dichteversuch mit 72’000 Zielziehungen gehört nicht zu dieser Messung. |
| Vergleich A bis D | [evaluate_mixed.py](evaluate_mixed.py) und [evaluate_control_C.py](evaluate_control_C.py) ergänzen die Reparaturen. [analyze_control_C.py](analyze_control_C.py) führt die Messreihen zusammen. Die Ausgangsdaten für A liegen unter [leaky_repair_final_seed42](auswertungen/cnn/leaky_repair_final_seed42/). |
| CNN-Zeit mit C | [zeit.py](auswertungen/cnn/laufzeit_C_19122026/zeit.py) in einen leeren Ordner unter `simulation/lokal/` kopieren und dort mit der CPU-Umgebung ausführen. Vorhandene CSV-Dateien werden übersprungen. Die zwei Reparaturdurchläufe verwenden je zehn Prozesse. |
| HSLU | [evaluate_C_margins.py](evaluate_C_margins.py) verwendet die beiden 20×20-Modelle von C für die 16 rechteckigen Ziele. [plot_C_margins.py](plot_C_margins.py) stellt die Fälle dar. Der Schriftzug stammt aus [run_hslu_cases.py](run_hslu_cases.py). Die dort separat mögliche globale SAT-Suche gehört nicht zur Beantwortung der zweiten Forschungsfrage. |
| Zieldichte und HSLU-Kontrollen | [density_controls_C.py](density_controls_C.py) erzeugt Zufallsziele mit jeweils 40 lebenden Zellen. [analyze_density_C.py](analyze_density_C.py) prüft die Vorhersagen und [sat_density_C.py](sat_density_C.py) berechnet die SAT-Zeiten je Dichteklasse. |

Die PyTorch-Gewichte in `best.pt` bleiben im Originalformat. [export_demo_weights.py](export_demo_weights.py) exportiert die acht Modelle von C in den Prototyp. Ein erneuter Export ersetzt dort die vorhandenen Gewichte. Die Quellprüfsummen stehen in [Herkunft.txt](../Prototyp/modelle/Herkunft.txt). Die veröffentlichten JSON-Dateien verwenden relative Projektpfade. Ältere Pfade in den binären Modellmetadaten sind für die Ausführung nicht erforderlich.
