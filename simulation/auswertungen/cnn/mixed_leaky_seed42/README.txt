Gemeinsames Training über vier Brettgrössen

Je Randbedingung wird ein Leaky-ReLU-CNN neu trainiert. 8’099 Beispiele
je Grösse, 32’396 je Epoche und Randbedingung. Jeder Minibatch enthält
nur eine Grösse. Die Reihenfolge der Batches wird pro Epoche gemischt.
Die Trainings-, Validierungs- und Testsplits wurden vorab mit den Hashes
der Einzelmodelle abgeglichen. Modellwahl über alle Validierungsbretter
gepoolt, danach geringere Fehlerzahl und geringerer Life Loss bei Gleichstand.
Maximal 100 Epochen, Abbruch nach 15 Epochen ohne Verbesserung, Seed 42.

Die Trainingsläufe verwenden PyTorch 2.11.0+cu128 auf der GPU, die bisherigen
Einzelmodelle liefen auf CPU mit PyTorch 2.15.0. Pro gemeinsamem Modell werden
viermal so viele Beispiele je Epoche verarbeitet wie pro Einzelmodell.
Der Vergleich bewertet die beiden Trainingsstrategien als Ganzes. Er isoliert
weder den Effekt der Datenmenge noch den der Brettgrössen. Die vier HSLU-Ziele
sind explorative Fallbeispiele und fliessen nicht in die Modellauswahl ein.

Im Ordner simulation ausführen. Für ein neues Training eine CUDA-fähige PyTorch-Umgebung verwenden.
Der folgende Befehl schreibt in einen frischen Ausgabeordner. Die vorhandenen Ergebnisse nicht überschreiben.
python run_cnn_mixed.py --output lokal/mixed_wiederholung

Für die gespeicherten Modelle wird die CPU-Umgebung verwendet. evaluate_mixed.py
erwartet die endgültigen Trainingsdateien unter auswertungen/cnn/mixed_leaky_seed42
und überspringt bereits abgeschlossene Gruppen. In einer frischen PowerShell
aus dem Ordner simulation aufrufen, sobald beide Trainingsläufe abgeschlossen sind.
python evaluate_mixed.py
python analyze_mixed.py

Die Zellkorrektur ist der gespeicherte Zwischenstand vor der lokalen SAT-Suche.
Bei gültigen CNN-Vorschlägen wird für alle Stufen derselbe Vorschlag gewertet.
Je Brett 60 s, zehn parallele Prozesse für quadratische Bretter, keine globale
Ersatzsuche. Die Auswertung prüft alle drei Stufen mit dem exakten Life-Schritt.
vergleich.json und gruppen.csv enthalten die Ergebnisse der quadratischen Tests.
hslu.csv enthält die Zahl falscher Zielzellen nach jeder Stufe. Die detaillierten
HSLU-Bretter und lokalen Suchversuche stehen je Randbedingung in hslu.json.
