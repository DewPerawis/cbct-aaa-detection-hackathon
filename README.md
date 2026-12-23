# Alveolar Antral Artery (AAA) Detection in CBCT Images

**1st Place, MUICT AI Club Hackathon 2024** (Team WeAreGroooot)

A PyTorch classifier that predicts which alveolar antral artery labels apply to a dental cone-beam CT (CBCT) slice. This small artery runs along the wall of the maxillary sinus, and surgeons need to know where it is before a sinus lift or implant.

> **Data privacy and clinical scope.** The CBCT images are restricted medical data, so this repository contains no scans, download links, or trained weights. To train the model, use a dataset you are authorized to use. This is a hackathon prototype for research and education. It is not a medical device and has not been clinically validated.

## Results

One recorded training run, scored on a 30% validation split:

| Epoch | Train loss | Train macro F1 | Validation loss | Validation macro F1 | |
|---:|---:|---:|---:|---:|---|
| **20** | 0.3639 | 0.8485 | **0.5550** | **0.7362** | Lowest validation loss, saved model |
| 21 | 0.3373 | 0.8633 | 0.5638 | 0.7392 | Highest validation macro F1 |
| 27 | 0.2463 | 0.8997 | 0.6193 | 0.7261 | Early stopping |

![Training and validation loss and macro F1 over 27 epochs](results/training_curves.png)

The full log is in [`training_history.csv`](results/training_history.csv). These are validation scores, not hackathon test scores. The log does not show whether this run was the one submitted to the competition.

## How it works

```mermaid
flowchart LR
    A[Grayscale CBCT slice<br/>224 x 224] --> B[MobileNetV2<br/>one-channel input]
    B --> C[Dropout, 512 units, ReLU,<br/>Dropout, one output per label]
    C --> D[Sigmoid]
    D --> E[Label if above 0.449]
    C -. training .-> F[Weighted BCE loss]
```

- **One-channel input.** MobileNetV2 expects RGB, so its first layer is replaced with a grayscale one. The rest starts from ImageNet weights.
- **Class imbalance.** `BCEWithLogitsLoss` counts positive labels 1.5 times as much.
- **Training.** Adam with a learning rate of 1e-5 and weight decay of 1e-4. The learning rate halves when validation loss stops improving, and training stops after 7 epochs without progress.
- **Decision threshold.** A label is predicted when its probability is above 0.449. This is a cutoff, not an accuracy score.

## Limitations

- **Slices are not grouped by patient.** The split takes the first 70% of rows for training and the rest for validation. If a patient has several slices, some may be on both sides, which would make the scores too high. Clinical research should split by patient.
- **The model overfits after epoch 20.** Training loss keeps falling while validation loss rises, so the epoch 20 model is the one saved.
- **Validation macro F1 did not move from 0.6887 between epochs 2 and 10**, although the loss was falling. The predicted labels were probably not changing in that period.
- **The threshold may be tuned to this data.** A fair estimate needs a separate test set that played no part in choosing it.

### Differences from the recorded run

The original notebook was reorganized into modules. The recorded run started the new input layer from random weights. The code now averages the pretrained RGB filters by default, and `--first-conv random` restores the original behavior. Scores for the new default have not been measured.

The notebook also resized the shorter side of each slice to 224 pixels, while this code resizes every slice to 224 x 224. The two match when slices are square.

## Quickstart

Redraw the chart and run the tests, without PyTorch or any medical data:

```bash
pip install numpy pandas scikit-learn matplotlib
python src/plot_history.py
python -m unittest discover -s tests -v
```

Train on your own authorized dataset:

```bash
pip install -r requirements.txt
python src/train.py --data-dir path/to/dataset --output-dir runs/first
```

The expected folder layout is described at the top of [`src/train.py`](src/train.py). If the dataset has a `test` folder, the script also writes `prediction.csv`.

## Project structure

```
src/model.py          One-channel MobileNetV2, loss, optimizer, and scheduler
src/dataset.py        Loads slices from a local folder
src/splits.py         Train and validation split
src/metrics.py        Macro F1, threshold, and early stopping
src/train.py          Training and prediction command
src/plot_history.py   Summary and chart from the recorded log
results/              Log, summary, and chart
tests/                Unit tests
```

## My role and contribution

**Perawis Buranasing (Dew)** implemented the PyTorch pipeline: the grayscale MobileNetV2 and its classifier head, the class weighting, learning-rate schedule, early stopping, threshold, and the prediction file for submission. The work builds on the starter notebook that the organizers gave to every team.

## Competition context

MUICT AI Club Hackathon 2024, organized by the AI student club of the Faculty of ICT, Mahidol University.
