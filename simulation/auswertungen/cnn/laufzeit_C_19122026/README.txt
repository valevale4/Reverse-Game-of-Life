Laufzeitvergleich der einzeln trainierten CNNs mit der globalen SAT-Suche
Nachmessung vom 19. Dezember 2026

Die acht gespeicherten Einzelmodelle verwenden zwölf räumliche Faltungen, eine Positionsmaske, Leaky ReLU und Life Loss. Pro Modell standen 32’396 Trainingspaare zur Verfügung. Das Modell wurde für diese Messung nicht neu trainiert. Die 25’020 gemeinsamen Testziele verteilen sich auf vier Brettgrössen und zwei Randbedingungen. Die HSLU-Versuche sind nicht enthalten.

Für jedes Brett wurde die CNN-Inferenz auf der CPU mit vier Threads nach einem Aufwärmdurchlauf pro Modell gemessen. Das Laden des Modells und die Aufwärmphase sind ausgeschlossen. Die Zeit umfasst die Vorhersage, die Schwellenentscheidung und die exakte Vorwärtsprüfung. Die Messung verwendet die vorhandene Projektumgebung mit PyTorch 2.15.0+cpu. Alle gemessenen Vorschläge stimmen zellweise mit den gespeicherten Vorschlägen überein.

Für die Zellkorrektur und für die Kombination aus Zellkorrektur und lokaler SAT-Reparatur gab es je einen Durchgang mit zehn parallelen Prozessen. Pro Brett galten 60 Sekunden, bis zu 32 strikt verbessernde Einzeländerungen und bei lokaler SAT-Suche die Radien 1, 2 und 3, höchstens 50 % freie Zellen und 100 Konflikte pro neuer Maske. Es gab keine globale Ersatzsuche. Zum gemessenen Zeitanteil des CNN kommt wie in der Ausgangsserie die interne Bearbeitungszeit der jeweiligen Variante hinzu. Beim kombinierten Durchlauf ist die Zellkorrektur bereits enthalten. Die Zeit für das Starten der Prozesse wird nicht eingerechnet.

Die Zeiten für SAT global wurden anhand der Ziel-IDs aus der vorhandenen Vergleichsserie leaky_repair_final_seed42/paired.csv übernommen. Die Abgabe enthält diese Datei verlustfrei als paired.csv.gz. Das Skript liest sie direkt. Für 67 Zeitüberschreitungen und einen technischen Abbruch sind je 60 Sekunden enthalten. Die Messreihen liefen zu unterschiedlichen Zeitpunkten. Eine Hochrechnung auf grössere Bretter ist damit nicht belegt.

Dateien
cnn.csv enthält die Inferenzzeit und die Zahl der abweichenden Zielzellen.
greedy.csv enthält nur die Zeit für die Zellkorrektur einschliesslich der zugehörigen Prüfung.
greedy_local.csv enthält die gemeinsame Zeit für beide Korrekturstufen einschliesslich der zugehörigen Prüfung.
Die Zeiten in den CSV-Dateien sind in Sekunden angegeben. Die Kombination aus n, condition und id bezeichnet einen Fall.
auswertung.json enthält die zusammengefassten Werte. In «groups» ist die Einheit Sekunden. In «all» bezeichnet die erste Zahl die Brettgrösse (0 für alle), die zweite die Methode (0 CNN, 1 mit Zellkorrektur, 2 mit beiden Korrekturen, 3 SAT global). Die Werte sind Trefferzahl, Lösungsquote in Prozent, Zellgenauigkeit in Prozent, Mittelwert und Median in Millisekunden. «fehler» entspricht den vier Gruppen in Tabelle 3 mit den Schlüsseln 0, 1, 2 (2 bis 5) und 6 (ab 6).

Nachvollziehen der Auswertung
Aus dem Hauptordner mit aktivierter Python-Umgebung lässt sich die Zusammenfassung mit folgendem Befehl aus den gespeicherten Messungen neu berechnen.
python -B simulation\auswertungen\cnn\laufzeit_C_19122026\auswertung.py

Eine neue Zeitmessung lässt sich mit einer Kopie von zeit.py in einem leeren Unterordner des Repositorys und derselben Python-Umgebung starten. Das Skript überspringt vorhandene CSV-Dateien. Die Einzelzeiten sind von der jeweiligen Systemlast abhängig.

