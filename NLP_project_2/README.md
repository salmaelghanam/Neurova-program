# Toxic Comment Classification with LSTM (Multi-Label)

NLP Training, Project 2, Task 2: Toxic Content Challenge (Neurova AI).

A PyTorch Embedding + LSTM model that detects six types of toxicity in English Wikipedia comments (Jigsaw Toxic Comment Classification Challenge). The problem is treated as **multi-label classification**: one comment can carry several labels at once.

---

## 1. Dataset

- **Source:** Jigsaw Toxic Comment Classification Challenge, `train.csv` (Kaggle).
- **Size:** 159,571 comments.
- **Labels (6, independent, binary):** `toxic`, `severe_toxic`, `obscene`, `threat`, `insult`, `identity_hate`.

| Label | Positive comments | Share of dataset |
|---|---|---|
| toxic | 15,294 | 9.58% |
| severe_toxic | 1,595 | 1.00% |
| obscene | 8,449 | 5.29% |
| threat | 478 | 0.30% |
| insult | 7,877 | 4.94% |
| identity_hate | 1,405 | 0.88% |

About 89.8% of the comments have no toxic label at all, and the rare labels (`threat`, `identity_hate`, `severe_toxic`) are extremely imbalanced. The labels also overlap heavily (for example `toxic`, `obscene` and `insult` often occur together).

---

## 2. Pipeline

### 2.1 Preprocessing
1. Lowercasing.
2. Removing URLs and HTML tags.
3. Removing characters other than letters, digits, apostrophes and spaces.
4. Collapsing repeated whitespace.
5. Whitespace tokenization.

### 2.2 Data split
Random split with a fixed seed (42), stratified on the `toxic` label.

| Split | Comments |
|---|---|
| Train (70%) | 111,699 |
| Validation (15%) | 23,936 |
| Test (15%) | 23,936 |

### 2.3 Vocabulary and sequences
- Vocabulary built from the **training set only**: the 30,000 most frequent tokens, including `<pad>` (index 0) and `<unk>` (index 1).
- Every comment is converted to token ids and fixed to **200 tokens**: longer comments keep their last 200 tokens, shorter ones are **padded on the left** (so the real tokens sit at the end of the sequence).

### 2.4 Final model

| Component | Setting |
|---|---|
| Embedding | 30,000 x 128, `padding_idx=0`, dropout 0.3 |
| Recurrent layer | 2-layer **Bidirectional LSTM**, hidden size 128, dropout 0.3 between layers |
| Pooling | Max pooling + mean pooling over time (padding masked out), concatenated (512 features) |
| Regularization | Dropout 0.5 before the classifier |
| Classifier | Linear 512 -> 6 (one output per label) |
| Parameters | 4,502,534 |

The model outputs **6 logits**. Sigmoid is applied independently to each output (inside `BCEWithLogitsLoss` for training, and explicitly at evaluation time).

### 2.5 Training setup

| Setting | Value |
|---|---|
| Loss | `BCEWithLogitsLoss` with per-label `pos_weight` |
| `pos_weight` | `sqrt(negatives / positives)`, clipped to [1, 10] |
| Optimizer | Adam, lr 1e-3, weight decay 1e-5 |
| Scheduler | `ReduceLROnPlateau` on validation macro ROC-AUC (factor 0.5, patience 1) |
| Batch size | 128 |
| Max epochs | 12 |
| Early stopping | patience 3 on validation macro ROC-AUC, best weights restored |
| Gradient clipping | max norm 1.0 |
| Seed | 42 |

`pos_weight` values per label:

| toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---|---|---|---|---|
| 3.07 | 9.95 | 4.22 | 10.00 | 4.39 | 10.00 |

### 2.6 Evaluation
- Metrics per label: Precision, Recall, F1, ROC-AUC, PR-AUC (macro average also reported).
- Predictions are made in two ways:
  1. A fixed threshold of **0.5** for every label.
  2. A **per-label threshold** chosen on the **validation set** (grid 0.05 to 0.99, step 0.01, maximizing F1) and then applied to the test set. The test set is never used for tuning.

---

## 3. Training log (final model)

| Epoch | Train loss | Val loss | Train AUC | Val AUC | LR |
|---|---|---|---|---|---|
| 1 | 0.2229 | 0.1549 | 0.9237 | 0.9670 | 0.00100 |
| 2 | 0.1470 | 0.1337 | 0.9703 | 0.9769 | 0.00100 |
| 3 | 0.1254 | 0.1295 | 0.9802 | 0.9790 | 0.00100 |
| 4 | 0.1125 | 0.1211 | 0.9848 | 0.9825 | 0.00100 |
| 5 | 0.1033 | 0.1164 | 0.9876 | 0.9839 | 0.00100 |
| 6 | 0.0964 | 0.1168 | 0.9895 | 0.9845 | 0.00100 |
| 7 | 0.0907 | 0.1186 | 0.9908 | 0.9852 | 0.00100 |
| **8** | 0.0857 | 0.1146 | 0.9919 | **0.9853** | 0.00100 |
| 9 | 0.0803 | 0.1203 | 0.9931 | 0.9847 | 0.00050 |
| 10 | 0.0712 | 0.1235 | 0.9944 | 0.9848 | 0.00050 |
| 11 | 0.0673 | 0.1282 | 0.9950 | 0.9846 | 0.00025 |

- Best epoch: **8** (validation macro ROC-AUC 0.9853). Early stopping triggered at epoch 11 and the epoch-8 weights were restored.
- After epoch 8 the validation loss rises while the training loss keeps falling, which is mild overfitting. The saved model is the best validation checkpoint, so this does not affect the reported test results.

---

## 4. Final results (test set)

**Test loss: 0.1138**

### 4.1 Threshold = 0.5 for all labels

| Label | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| toxic | 0.7931 | 0.8322 | 0.8122 | 0.9799 | 0.8987 |
| severe_toxic | 0.3043 | 0.8522 | 0.4485 | 0.9906 | 0.4519 |
| obscene | 0.7206 | 0.9102 | 0.8044 | 0.9915 | 0.9027 |
| threat | 0.3810 | 0.4507 | 0.4129 | 0.9811 | 0.4016 |
| insult | 0.6350 | 0.8663 | 0.7328 | 0.9862 | 0.8072 |
| identity_hate | 0.2974 | 0.7373 | 0.4238 | 0.9853 | 0.5117 |
| **macro avg** | 0.5219 | 0.7748 | **0.6058** | 0.9857 | 0.6623 |

### 4.2 Per-label thresholds tuned on the validation set

| Label | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| toxic | 0.64 | 0.8458 | 0.7912 | 0.8176 | 0.9799 | 0.8987 |
| severe_toxic | 0.71 | 0.3851 | 0.7435 | 0.5074 | 0.9906 | 0.4519 |
| obscene | 0.67 | 0.7879 | 0.8680 | 0.8260 | 0.9915 | 0.9027 |
| threat | 0.57 | 0.4079 | 0.4366 | 0.4218 | 0.9811 | 0.4016 |
| insult | 0.67 | 0.6912 | 0.8133 | 0.7473 | 0.9862 | 0.8072 |
| identity_hate | 0.84 | 0.4305 | 0.5991 | 0.5010 | 0.9853 | 0.5117 |
| **macro avg** | 0.68 | 0.5914 | 0.7086 | **0.6368** | 0.9857 | 0.6623 |

ROC-AUC and PR-AUC do not depend on the threshold, so they are identical in both tables. Tuning the thresholds raises macro F1 from 0.6058 to **0.6368** (higher precision, lower recall).

### 4.3 Example predictions (probabilities)

| Comment | toxic | severe_toxic | obscene | threat | insult | identity_hate |
|---|---|---|---|---|---|---|
| Thanks for the help, the article looks much better now. | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| You are a complete idiot and nobody wants you here. | 0.992 | 0.110 | 0.696 | 0.002 | 0.983 | 0.079 |
| I will find you and hurt you. | 0.605 | 0.034 | 0.040 | 0.750 | 0.060 | 0.010 |
| Great edit, I really appreciate your work. | 0.002 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

---

## 5. How the model was improved (three training runs)

All three runs use the same data split (seed 42), the same preprocessing and the same evaluation code, so the results are directly comparable.

### Run 1: baseline
Embedding -> 1-layer unidirectional LSTM -> last time step -> dropout 0.3 -> Linear (the same structure as the lecture classes).
- `pos_weight = neg/pos` clipped at 50, Adam lr 1e-3, 8 epochs, early stopping patience 2.
- Best epoch 4 (validation macro ROC-AUC 0.9762), stopped at epoch 6.
- Problems observed:
  - Overfitting: validation loss started rising after epoch 3.
  - Inflated probabilities: tuned thresholds were 0.90 or higher.
  - The first threshold search stopped at 0.95, which capped the result. It was then widened to 0.05 to 0.99 (macro F1 0.5675 became 0.5687).

### Run 2: bidirectional + max pooling + calibration
- Bidirectional LSTM, and max pooling over all time steps instead of the last step only.
- Embedding dropout 0.3, dropout 0.5 before the classifier.
- `pos_weight` reduced to `sqrt(neg/pos)` clipped at 10.
- lr 5e-4 with weight decay 1e-5.
- Result: overfitting disappeared (validation loss kept decreasing through the last epoch), thresholds moved to a sensible range (about 0.54 to 0.82), and the example sentence "I will find you and hurt you" reached threat = 0.734 (it was 0.43 in Run 1).

### Run 3: final model
- 2-layer BiLSTM.
- Max + mean pooling with padding masked.
- lr 1e-3 with `ReduceLROnPlateau`, up to 12 epochs, early stopping patience 3.

### Comparison (test set)

| Metric | Run 1 | Run 2 | Run 3 (final) |
|---|---|---|---|
| Macro F1 (threshold 0.5) | 0.4602 | 0.5640 | **0.6058** |
| Macro F1 (tuned thresholds) | 0.5687 | 0.5930 | **0.6368** |
| Macro PR-AUC | 0.5756 | 0.5957 | **0.6623** |
| Macro ROC-AUC | 0.9780 | 0.9777 | **0.9857** |
| Test loss | 0.2851 | 0.1261 | **0.1138** |

F1 per label with tuned thresholds:

| Label | Run 1 | Run 2 | Run 3 (final) |
|---|---|---|---|
| toxic | 0.7758 | 0.7910 | **0.8176** |
| severe_toxic | 0.4734 | 0.4839 | **0.5074** |
| obscene | 0.7855 | 0.8008 | **0.8260** |
| threat | 0.3167 | 0.3680 | **0.4218** |
| insult | 0.7105 | 0.7232 | **0.7473** |
| identity_hate | 0.3506 | 0.3911 | **0.5010** |

The biggest gains are on the rare labels: `identity_hate` F1 went from 0.35 to 0.50 and `threat` from 0.32 to 0.42.

**Also tried:** initializing the embedding layer with pretrained GloVe vectors. It was not used in the final results (the vectors were not available in the environment), so it is listed as future work.

---

## 6. Analysis

**Strengths**
- The BiLSTM captures word order and context, giving strong results on the frequent labels: F1 above 0.81 for `toxic` and `obscene`, and PR-AUC about 0.90 for both.
- Macro ROC-AUC is 0.986 and every label is above 0.98, so the model ranks toxic comments far above clean ones.
- Weighted loss plus per-label thresholds handle the class imbalance without changing the data.
- Pooling over all time steps lets the model react to an insult appearing anywhere in the comment, not only near the end.

**Limitations**
- ROC-AUC is optimistic on imbalanced data. PR-AUC tells the real story: 0.40 for `threat` and 0.45 for `severe_toxic`.
- The rare labels (`threat`, `severe_toxic`, `identity_hate`) have F1 between 0.42 and 0.51 because they have very few training examples. `severe_toxic` also overlaps heavily with `toxic` and `obscene`.
- A threshold of 0.5 is not suitable after class weighting: it gives high recall but low precision (macro precision 0.52). The per-label thresholds fix this.
- Cleaning removes punctuation, capitalization and emphasis, which can carry toxic intent. A fixed 200-token window can cut long comments.
- Words outside the 30,000-word vocabulary become `<unk>`, so misspellings and obfuscated profanity are lost. Context-dependent cases (sarcasm, quoted insults) are hard for a model trained from scratch.
- Recurrent models process tokens sequentially, so training is slower than transformer-based models, and pretrained models would likely do better on the rare labels.

---

## 7. Repository / output files

| File | Description |
|---|---|
| `Toxic_Comment_LSTM_Final.ipynb` | Full notebook (data, training, evaluation, saving) |
| `toxic_lstm_model.pt` | Model weights (`state_dict`) |
| `toxic_lstm_checkpoint.pt` | Weights + model configuration + labels + thresholds |
| `vocab.json` | Word to index vocabulary |
| `thresholds.json` | Tuned per-label thresholds |
| `results_threshold_0.5.csv` | Test metrics with threshold 0.5 |
| `results_tuned_thresholds.csv` | Test metrics with tuned thresholds |
| `training_history.csv` | Loss and AUC per epoch |
| `test_probabilities.csv` | Predicted probabilities on the test set |
| `eda_overview.png` | Label distribution, label correlation, comment length |
| `training_curves.png` | Train/validation loss and macro AUC |
| `per_label_metrics.png` | F1 (default vs tuned thresholds) and ROC-AUC vs PR-AUC per label |
| `roc_pr_curves.png` | ROC and Precision-Recall curves per label |
| `confusion_matrices.png` | Confusion matrix per label (tuned thresholds) |
| `toxic_lstm_outputs.zip` | All of the above in one archive |

---

## 8. How to run

1. Open the notebook on Kaggle and add the dataset **jigsaw-toxic-comment-classification-challenge** as an input.
2. Enable a **GPU** accelerator.
3. Run all cells. The notebook trains the model, evaluates it, draws and saves the figures, and writes every output file to `/kaggle/working`.

### Using the saved model

```python
import json
import torch

ckpt = torch.load('toxic_lstm_checkpoint.pt', map_location='cpu')

model = LSTM(ckpt['vocab_size'], ckpt['embed_dim'], ckpt['hidden_size'],
             ckpt['num_layers'], ckpt['output_size'])
model.load_state_dict(ckpt['state_dict'])
model.eval()

vocab = json.load(open('vocab.json', encoding='utf8'))
thresholds = ckpt['thresholds']
labels = ckpt['labels']
```

The `LSTM` class, `clean_text` and `encode` (200 tokens, left padding) are defined in the notebook and must be used as they are for inference.

---

## 9. Tech stack

Python, PyTorch, NumPy, pandas, scikit-learn, matplotlib, seaborn.
