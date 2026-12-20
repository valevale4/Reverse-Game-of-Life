# Vom Bericht zu den Versuchsdaten

Die Nummern beziehen sich auf den Bericht «Reverse Game of Life». Die PNG-Dateien sind die im Bericht verwendeten Darstellungen. Die Links führen zu den Messwerten, Konfigurationen und Beispielen, aus denen sie entstanden sind. Die Auswertungsprogramme können dieselben Daten in einer anderen grafischen Form darstellen.

## Von der Simulation bis zum Trainingsvergleich

| Kapitel und Abbildung | Inhalt und Datengrundlage |
|---|---|
| 3.4.2 · Tabelle 1 | [Auswahl der Trainingsdaten](../simulation/data_cnn_equal/selection_summary.json) und [Erweiterung der Trainingsmenge](../simulation/data_cnn_C_32396/manifest.json). Die Validierungs- und Testmengen blieben gleich. |
| 5.1 und 5.2 · Abb. 29–33 | [Life-Schritt](../simulation/gol/core.py), [Brute Force](../simulation/gol/brute_force.py), [SAT-Kodierung](../simulation/gol/sat_encoding.py) und [kleines Zielbrett](../simulation/examples/target4.txt). |
| 5.2.2 · [Abb. 34](Abb_34.png) | [180 Zielbretter](../simulation/auswertungen/results_density/targets.json) und [vollständige Lösungsmengen im Vergleich](../simulation/auswertungen/results_density/analyse/comparison.json). Für den separaten Abgleich von 8’485 Dateien siehe das [Validierungsprotokoll](../simulation/auswertungen/sat/sat_validation/ground_truth_report.json). |
| 5.2.3 · [Abb. 35](Abb_35.png) | [1’800 Klassifikationen](../simulation/auswertungen/results_density_classification/analyse/comparison.json) und [Anzahlen je Dichte](../simulation/auswertungen/results_density_classification/analyse/summary.json). Zwei Treffer reichen für die Klasse «mindestens zwei». |
| 5.3.2 · [Abb. 40](Abb_40.png) | [Trainingsverlauf des 5×5-Torus](../simulation/auswertungen/cnn/results_cnn_rule_comparison_seed42/rule_all/N5/torus/history.json) mit [Konfiguration](../simulation/auswertungen/cnn/results_cnn_rule_comparison_seed42/rule_all/N5/torus/config.json). |
| 5.3.4 · [Abb. 42](Abb_42.png) | [Fünf CNN-Varianten pro Grösse und Rand](../simulation/auswertungen/cnn/testvergleich_leaky_seed42/gruppen.csv) und [Gesamtwerte](../simulation/auswertungen/cnn/testvergleich_leaky_seed42/gesamt.csv). Die Zusatzzeile «immer_leer» ist ein Vergleichswert. |
| 5.3.5 · [Abb. 43](Abb_43.png) und [Abb. 44](Abb_44.png) | [Einzelfälle der Reparaturen](../simulation/examples/reparaturen.json) mit Ziel, ursprünglichem Vorschlag, geändertem Brett und Vorwärtsfehlern. |
| 5.4.3 · [Abb. 45](Abb_45.png) | [Trainingsvergleich A bis D](../simulation/auswertungen/cnn/single_C_32396_seed42/vergleich.csv), Auswahl `gruppe = Alle` und `stufe = CNN`. [Trainingsprotokolle](../simulation/auswertungen/cnn/single_C_32396_seed42/training.csv) der acht Modelle von C. |

## Auswertung und Forschungsfragen

| Kapitel und Abbildung | Inhalt und Datengrundlage |
|---|---|
| 5.5 und 6.1 · Tabellen 2 und 3 | [Auswertung der Laufzeiten und Treffer](../simulation/auswertungen/cnn/laufzeit_C_19122026/auswertung.json). Für Tabelle 2 stehen die Gesamtwerte unter `all` in den Einträgen `(0, 0)` bis `(0, 3)`. Tabelle 3 verwendet `fehler`. Die [Beschreibung der Messung](../simulation/auswertungen/cnn/laufzeit_C_19122026/README.txt) erklärt die Einheiten. |
| 5.5 · [Abb. 46](Abb_46.png) und [Abb. 47](Abb_47.png) | Im selben JSON stehen unter `groups` die Werte je Brettgrösse, Rand und Verfahren. [CNN](../simulation/auswertungen/cnn/laufzeit_C_19122026/cnn.csv), [Zellkorrektur](../simulation/auswertungen/cnn/laufzeit_C_19122026/greedy.csv), [beide Korrekturen](../simulation/auswertungen/cnn/laufzeit_C_19122026/greedy_local.csv) und [globale SAT-Suche](../simulation/auswertungen/sat/results_sat_measurements_w10/measurements.csv) sind getrennt gespeichert. |
| 5.6.1 · [Abb. 48](Abb_48.png) | [Lösungsquoten nach tatsächlicher Zieldichte](../simulation/auswertungen/cnn/single_C_32396_seed42/dichte_C/dichte.csv). |
| 5.6.2 · [Abb. 49](Abb_49.png) | [SAT-Mediane nach Zieldichte](../simulation/auswertungen/cnn/single_C_32396_seed42/dichte_C/sat_zeiten.csv). Nur bestätigte Lösungen fliessen in diese Mediane ein. |
| 5.7.2 und 6.2 · [Abb. 50](Abb_50.png) und [Abb. 54](Abb_54.png) | [16 HSLU-Fälle](../simulation/auswertungen/cnn/single_C_32396_seed42/hslu_randabstand/faelle.json) mit Vorgängern und Folgebrettern sowie [Fehler pro Korrekturstufe](../simulation/auswertungen/cnn/single_C_32396_seed42/hslu_randabstand/vergleich.csv). |
| 5.7.3 · [Abb. 51](Abb_51.png) | [HSLU und zufällige Kontrollziele](../simulation/auswertungen/cnn/single_C_32396_seed42/dichte_C/hslu_kontrollen.csv). Die [Methodik](../simulation/auswertungen/cnn/single_C_32396_seed42/dichte_C/Methodik.txt) erklärt die Auswahl der 100 Kontrollen je Fall. |
| 5.8 · [Abb. 52](Abb_52.png) und [Abb. 53](Abb_53.png) | [Prototyp](../Prototyp/README.md) mit Blinker und HSLU. Das [Handbuch](../Prototyp/Handbuch.html) enthält die Bedienungsschritte. |

Das [zusätzliche Beispiel auf dem 9×19-Torus](Torus_9x19.png) zeigt die im Fazit beschriebene fehlende Zelle im L und die Lösung nach der lokalen Reparatur.

Für den Vergleich der HSLU-Fälle ist der Unterordner `hslu_randabstand` massgebend. Die früheren Übertragungsversuche mit Modellen anderer Trainingsgrössen in `hslu_ABCD.csv` gehören zu einem anderen Vergleich.

[Zurück zur Übersicht](../README.md) · [Versuche ausführen](../simulation/README.md)
