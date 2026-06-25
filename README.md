# Laborprojekt EMI – Multimodale Fusion SS 2026

Dieses Repository enthält die Implementierung und den Vergleich drei verschiedener **multimodaler Fusionsstrategien** zur binären Klassifikation auf dem [Hateful Memes Dataset](https://ai.facebook.com/tools/hatefulmemes/) (Facebook AI Research). Jede Strategie kombiniert Text- und Bildinformationen unterschiedlich und wird über mindestens drei Seeds evaluiert.

---

## Aufgabenverteilung

| Strategie         | Bearbeiter      | Notebook                                  |
|-------------------|-----------------|-------------------------------------------|
| Early Fusion      | Daniel Schäfer  | [EarlyFusion.ipynb](EarlyFusion.ipynb)    |
| Late Fusion       | Thimo Dost      | [LateFusion.ipynb](LateFusion.ipynb)      |
| Cross Attention   | Timo Dobritz    | [CrossAttention.ipynb](CrossAttention.ipynb) |

---

## Datensatz

Das Hateful Memes Dataset enthält ca. 10 000 Memes (Bild + Text) mit binären Labels (hateful / non-hateful). Es werden die offiziellen Splits verwendet.

Feature-Extraktion (einmalig, vorberechnet):

| Modalität | Modell                                      | Embedding-Dimension |
|-----------|---------------------------------------------|---------------------|
| Text      | sentence-transformers/all-MiniLM-L6-v2      | 384-dim             |
| Bild      | openai/clip-vit-base-patch32 (CLIP Vision)  | 512-dim             |

---

## Repository-Aufbau

```
├── EarlyFusion.ipynb          # Early-Fusion-Implementierung
├── LateFusion.ipynb           # Late-Fusion-Implementierung
├── CrossAttention.ipynb       # Cross-Attention-Implementierung
├── constants.py               # Globale Konstanten (SEEDS, Pfade, Modellnamen)
├── requirements.txt           # Python-Abhängigkeiten
├── hateful_memes/             # Datensatz (Git-LFS-Submodul)
│   ├── train.jsonl
│   ├── dev_seen.jsonl
│   ├── test_seen.jsonl
│   └── img/
├── models/                    # Trainierte Modell-Checkpoints und Vorhersagen
└── utilities/
    ├── dataset_utilities.py   # pick_text(), resolve_image_path(), load_image_rgb()
    └── split_utils.py         # read_jsonl(), load_local_splits()
```

---

## Vorgehen

Alle drei Ansätze teilen dieselbe Grundstruktur:

1. **Embeddings laden**
2. **Modell trainieren**
3. **Evaluation**
4. **Unimodale Baselines**

---

## Fusionsstrategien im Vergleich

### Early Fusion
Text- und Bild-Embeddings werden vor dem Modell konkateniert. Je eine LayerNorm pro Modalität normalisiert die Embeddings vor der Fusion, um Skalierungsunterschiede auszugleichen. Das entstehende 896-dim-Vektor-Repräsentation wird durch einen einfachen MLP klassifiziert. 

### Late Fusion
Jede Modalität wird separat durch einen eigenen Modell verarbeitet. Die Ausgabe-Logits (oder Softmax-Wahrscheinlichkeiten) beider Köpfe werden anschließend kombiniert (z. B. durch Summe oder gewichtetes Mittel), bevor die finale Entscheidung getroffen wird.

### Cross Attention
Ein Attention-Mechanismus lernt explizit, welche Teile einer Modalität für die andere relevant sind. Text-Embeddings werden als Query, Bild-Embeddings als Key/Value verwendet (oder umgekehrt), sodass das Modell modalitätsübergreifende Abhängigkeiten lernen kann. 

---

## Ergebnisse (Test-Set)

Alle Werte sind F1 bzw. Accuracy über 3 Seeds auf dem Test-Set als Mittelwert und Standard-Abweichung.

### Strategievergleich (Mittelwert ± Std)

| Strategie       | Ø Accuracy       | Ø F1             |
|-----------------|------------------|------------------|
| Early Fusion    | 0.626 ± 0.019    | 0.533 ± 0.035    |
| Late Fusion     | 0.655 ± 0.006    | 0.600 ± 0.004    |
| Cross Attention | 0.650 ± 0.017    | 0.551 ± 0.042    |

---

## Fazit

Alle drei Fusionsstrategien übertreffen die unimodalen Baselines, was die Stärke multimodaler Ansätze bestätigt. 

Cross Attention erzielt über drei Seeds konsistent bessere Werte als Early Fusion, was die Vorteile einer dynamischen Interaktion der Modalitäten zeigt.

Late Fusion erreicht im Mittel über drei Seeds die besten Ergebnisse. Der stärkste Einzellauf ergibt sich bei Seed 2026 mit einer Accuracy von 0.660 und einem F1-Score von 0.604.

Early Fusion ist die einfachste Variante und liefert solide Ergebnisse, bleibt aber hinter den aufwändigeren Methoden zurück. 

Insgesamt bestätigt das Experiment, dass eine intensivere Modellierung der Text-Bild-Interaktion – wie in Cross Attention und Late Fusion – zu besserer Klassifikationsleistung führt.

---

## Setup

### Python-Abhängigkeiten

```shell
pip install -r requirements.txt
```

### Hateful Memes Submodul initialisieren

```shell
git submodule update --init --recursive
cd hateful_memes
git lfs pull
```