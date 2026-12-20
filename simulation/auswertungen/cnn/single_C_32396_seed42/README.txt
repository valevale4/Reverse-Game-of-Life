Trainingsvergleich A bis D · Leaky ReLU · Seed 42

A trainiert je Grösse und Randbedingung ein Modell mit 8’099 Trainingspaaren.
B mischt je Randbedingung 8’099 Paare aus den vier Grössen.
C trainiert je Grösse und Randbedingung ein Modell mit 32’396 Trainingspaaren.
D mischt je Randbedingung 32’396 Paare aus den vier Grössen.

Die Angaben gelten je Modell. Bei acht Einzelmodellen werden insgesamt mehr
unterschiedliche Trainingsziele verwendet als bei zwei gemischten Modellen.
A und C nutzen die Validierung ihrer jeweiligen Gruppe. B und D wählen den
besten Stand über alle Grössen einer Randbedingung. A lief auf der CPU,
B, C und D auf der GPU. Pro Epoche erfolgen bei A und B 64, bei C 254 und
bei D 256 Gewichtsanpassungen. Die Zahl der Epochen hängt von der Validierung
ab. Ein einzelner Seed erlaubt keine Aussage über die Streuung anderer Läufe.

Für C blieben die 8’099 Ziele von A enthalten. Die zusätzlichen Trainingsziele
sind je Gruppe eindeutig und von den gehaltenen Zielen getrennt. Details stehen
in data_cnn_C_32396/Methodik.txt. Die Verteilung der Zieldichteklassen entspricht
ab 10×10 derjenigen von A. Auf 5×5 wurden 242 Plätze beim Torus und 3’781
bei Fixed Live umverteilt. Deshalb wird die Auswertung ohne 5×5 separat gezeigt.

Alle vier Varianten werden auf denselben Testzielen bewertet. Die Zielgenauigkeit
gewichtet einzelne Zellen, die Gültigkeitsquote ganze Bretter. Die Zellkorrektur
ist der Zwischenstand nach höchstens 32 strikt verbessernden Einzeländerungen.
Die anschliessende lokale SAT-Reparatur verwendet Glucose3, höchstens 100
Konflikte je Radius 1, 2 und 3 sowie maximal 50 Prozent freie Zellen.
Es gibt keine globale Ersatzsuche. Die äussere Grenze beträgt 60 Sekunden
pro Brett bei zehn parallelen Prozessen. Die HSLU-Fälle werden separat geprüft.
Für A und C enthält hslu_ABCD.csv je vier Übertragungsversuche pro Trainingsgrösse,
für B und D je vier Fälle insgesamt. Die Zahlen dort sind falsche Zielzellen.

Dateien
vergleich.csv und vergleich.json enthalten gepoolte Werte für alle Gruppen,
ohne 5×5, nur 5×5 sowie je Randbedingung. gruppen.csv enthält Zähler für
jede Kombination. training.csv hält die Modellwahl und Trainingsdauer fest.
N*/Rand enthält Modellstände, Trainingsverlauf, Vorhersagen und Reparaturen.
Die Ergebnisse von A stammen aus der zuvor vorwärts geprüften Vergleichsserie.
B, C und D werden in analyze_control_C.py erneut vorwärts geprüft.

Neues Training aus simulation mit CUDA-fähigem PyTorch in einer separaten Arbeitskopie.
Dort muss der Zielordner auswertungen/cnn/single_C_32396_seed42 noch fehlen.
python train_control_C.py

Die beiden Auswertungsschritte laufen in einer frischen PowerShell aus simulation.
python evaluate_control_C.py
python analyze_control_C.py

Die ersten beiden Programme überspringen bereits fertige Gruppen. Die Analyse
berechnet die Tabellen und Abbildungen aus den gespeicherten Ergebnissen neu.
