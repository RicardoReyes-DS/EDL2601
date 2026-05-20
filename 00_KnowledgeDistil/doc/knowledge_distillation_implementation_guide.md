# Knowledge Distillation Implementation Guide

This guide is a full blueprint for a stronger academic notebook based on
`00_reto01.ipynb`. It keeps the original teaching goal, but fixes the main
experimental gaps:

- Add real baselines, especially CE-only fine-tuning.
- Make final retraining start from a fresh model.
- Use macro-F1 and confusion matrices, not only positive-class F1.
- Avoid hard-coded teacher label indices.
- Run multiple seeds when comparing hyperparameters.
- Separate "learning KD mechanics" from "true model compression".
- Save experiment artifacts so the visualizations reflect actual results.

The intended output is a new notebook, for example:

```text
01_kd_clean_experiment.ipynb
```

Use this document as the notebook script. Each "Cell" section can become one
notebook cell.

---

## 1. Prompt Decomposition

Your request has three goals:

1. Build a complete guide inside `doc/`.
2. Explain knowledge distillation technically and mathematically.
3. Provide step-by-step Python code for a real notebook implementation.

The most convenient way to achieve that is to write a guide that behaves like
an executable notebook plan:

- First: state the experimental question.
- Second: define the math and the failure modes.
- Third: implement the dataset, teacher, student, losses, metrics, baselines,
  grid search, final retraining, and error analysis.
- Fourth: give interpretation rules so you learn from the experiment instead of
  only collecting metrics.

---

## 2. Experimental Goal

We want to distill sentiment knowledge from a 3-class FinBERT teacher into a
binary sentiment student.

Teacher task:

```text
neutral / positive / negative
```

Student task:

```text
negative / positive
```

Dataset:

```text
takala/financial_phrasebank, config sentences_66agree
```

The core learning question is:

> Does knowledge distillation improve a binary financial-sentiment student over
> ordinary cross-entropy fine-tuning?

The compression question is separate:

> Can a smaller student recover most of the teacher or large-student quality
> while reducing parameters, model size, or latency?

Do not merge these questions too early. A same-backbone student is useful for
understanding KD mechanics. A smaller student is needed to study compression.

---

## 3. Concepts And Math

### 3.1 Logits

A classifier outputs logits:

```math
z = (z_1, z_2, ..., z_K)
```

Logits are unnormalized scores. They are not probabilities.

### 3.2 Softmax

The ordinary softmax maps logits to probabilities:

```math
p_i = \frac{\exp(z_i)}{\sum_{j=1}^{K}\exp(z_j)}
```

### 3.3 Softmax With Temperature

Knowledge distillation uses a temperature `T > 0`:

```math
p_i^{(T)} = \frac{\exp(z_i / T)}{\sum_{j=1}^{K}\exp(z_j / T)}
```

Interpretation:

- `T = 1`: ordinary softmax.
- `T > 1`: softer distribution. The non-winning classes receive more visible
  probability mass.
- `T -> infinity`: distribution tends toward uniform.
- `T -> 0+`: distribution tends toward one-hot.

Temperature does not change the class argmax:

```math
\arg\max_i \operatorname{softmax}(z / T)_i = \arg\max_i z_i
```

for every `T > 0`. It changes the training signal, not the final prediction
rule.

### 3.4 Cross-Entropy Loss

For a hard label `y`, cross-entropy is:

```math
\operatorname{CE}(p, y) = -\log p_y
```

This trains the model to put probability mass on the correct class. It does not
tell the model how similar the wrong classes are to each other.

### 3.5 KL Divergence

Knowledge distillation compares the teacher distribution `q` and the student
distribution `p` with KL divergence:

```math
D_{KL}(q \| p) = \sum_i q_i \log \frac{q_i}{p_i}
```

In PyTorch:

```python
F.kl_div(log_probs_student, probs_teacher, reduction="batchmean")
```

The first argument is log-probabilities from the student. The second argument
is probabilities from the teacher.

### 3.6 KD Loss

The hybrid distillation loss is:

```math
\mathcal{L}
= \alpha T^2 D_{KL}(q^{(T)} \| p_s^{(T)})
+ (1 - \alpha)\operatorname{CE}(p_s^{(1)}, y)
```

Where:

- `q^(T)`: teacher distribution at temperature `T`.
- `p_s^(T)`: student distribution at temperature `T`.
- `p_s^(1)`: ordinary student distribution used for CE.
- `alpha`: weight on the teacher signal.
- `1 - alpha`: weight on the ground-truth label.

### 3.7 Why Multiply By `T^2`

When logits are divided by `T`, gradients shrink. The common KD derivation shows
that the gradient contribution of the soft loss scales approximately as:

```math
\frac{1}{T^2}
```

Multiplying the KL term by `T^2` keeps its scale comparable across different
temperatures:

```math
T^2 D_{KL}(q^{(T)} \| p_s^{(T)})
```

If you omit `T^2`, larger temperatures can look bad simply because the teacher
gradient became too small.

### 3.8 Bridge From 3 Classes To 2 Classes

The teacher predicts:

```text
neutral, positive, negative
```

The student predicts:

```text
negative, positive
```

Let the teacher probabilities be:

```math
p_{\text{neu}}, p_{\text{pos}}, p_{\text{neg}}
```

We discard neutral and renormalize over negative and positive:

```math
q_{\text{neg}} =
\frac{p_{\text{neg}}}{p_{\text{neg}} + p_{\text{pos}}}
```

```math
q_{\text{pos}} =
\frac{p_{\text{pos}}}{p_{\text{neg}} + p_{\text{pos}}}
```

This is equivalent to:

```math
P(\text{class} \mid \text{class is not neutral})
```

Important: do not hard-code the teacher label order unless you assert it. Use
`teacher.config.id2label` and fail loudly if the labels cannot be found.

---

## 4. Notebook Implementation

### Cell 1 - Install/Environment Notes

For a reproducible academic project, prefer pinned versions. A starter
`requirements.txt` could be:

```text
datasets==3.6.0
transformers==4.51.3
torch==2.6.0
scikit-learn==1.6.1
numpy==2.2.4
pandas==2.2.3
accelerate==1.6.0
ipywidgets==8.1.5
```

Adjust versions to your local machine. The important point is to pin the stack
once your notebook works.

### Cell 2 - Imports

```python
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)
```

### Cell 3 - Configuration

```python
PROJECT_DIR = Path.cwd()
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)

TEACHER_CHECKPOINT = "yiyanghkust/finbert-tone"

# Same-backbone student: best for learning KD mechanics.
STUDENT_CHECKPOINT = "yiyanghkust/finbert-tone"

# Smaller student: uncomment later for real compression experiments.
# STUDENT_CHECKPOINT = "distilbert-base-uncased"

DATASET_NAME = "takala/financial_phrasebank"
DATASET_CONFIG = "sentences_66agree"

MAX_LENGTH = 128
BATCH_SIZE_TRAIN = 16
BATCH_SIZE_EVAL = 32
LR = 2e-5
WEIGHT_DECAY = 0.01
EPOCHS = 3
WARMUP_RATIO = 0.10

BINARY_ID2LABEL = {0: "negative", 1: "positive"}
BINARY_LABEL2ID = {"negative": 0, "positive": 1}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
```

### Cell 4 - Reproducibility Helpers

```python
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # These flags make CUDA more deterministic, but can reduce speed.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


SEED = 42
set_seed(SEED)
```

Academic note: exact reproducibility on GPUs is hard. What matters most here is
that splits, initialization, and data-loader shuffling are controlled.

### Cell 5 - Load Dataset

```python
ds = load_dataset(DATASET_NAME, DATASET_CONFIG)
label_names = ds["train"].features["label"].names
print(label_names)

df = ds["train"].to_pandas()
dataset_id2label = dict(enumerate(label_names))
df["label_name"] = df["label"].map(dataset_id2label)

df.head()
```

### Cell 6 - Build Binary Dataset

```python
df_bin = df[df["label_name"].isin(["negative", "positive"])].copy()
df_bin["label_bin"] = df_bin["label_name"].map(BINARY_LABEL2ID)

print(df_bin["label_name"].value_counts())
print(df_bin["label_bin"].value_counts(normalize=True))
```

The positive class is the majority class. This is why accuracy alone is not
enough.

### Cell 7 - Train/Validation/Test Split

```python
train_df, valtest_df = train_test_split(
    df_bin,
    test_size=0.30,
    stratify=df_bin["label_bin"],
    random_state=SEED,
)

val_df, test_df = train_test_split(
    valtest_df,
    test_size=0.50,
    stratify=valtest_df["label_bin"],
    random_state=SEED,
)

print(len(train_df), len(val_df), len(test_df))
print(train_df["label_bin"].value_counts(normalize=True))
print(val_df["label_bin"].value_counts(normalize=True))
print(test_df["label_bin"].value_counts(normalize=True))
```

For final training, we will also create `trainval_df`:

```python
trainval_df = pd.concat([train_df, val_df], axis=0).reset_index(drop=True)
```

### Cell 8 - Dataset And Collator

This collator supports same-tokenizer and different-tokenizer students. That
matters if you later distill into DistilBERT, MiniLM, or another architecture.

```python
class PhraseBankTextDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.texts = frame["sentence"].tolist()
        self.labels = frame["label_bin"].astype(int).tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict:
        return {
            "text": self.texts[index],
            "label": self.labels[index],
        }


class KDCollator:
    def __init__(self, student_tokenizer, teacher_tokenizer, max_length: int):
        self.student_tokenizer = student_tokenizer
        self.teacher_tokenizer = teacher_tokenizer
        self.max_length = max_length

    def __call__(self, examples: list[dict]) -> dict:
        texts = [example["text"] for example in examples]
        labels = torch.tensor([example["label"] for example in examples], dtype=torch.long)

        student_inputs = self.student_tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        teacher_inputs = self.teacher_tokenizer(
            texts,
            max_length=self.max_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )

        return {
            "texts": texts,
            "labels": labels,
            "student": student_inputs,
            "teacher": teacher_inputs,
        }


def move_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            moved[key] = move_to_device(value, device)
        elif torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved
```

### Cell 9 - Tokenizers And Loaders

```python
teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER_CHECKPOINT)
student_tokenizer = AutoTokenizer.from_pretrained(STUDENT_CHECKPOINT)

collator = KDCollator(
    student_tokenizer=student_tokenizer,
    teacher_tokenizer=teacher_tokenizer,
    max_length=MAX_LENGTH,
)


def make_loader(frame: pd.DataFrame, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    return DataLoader(
        PhraseBankTextDataset(frame),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        generator=make_generator(seed) if shuffle else None,
    )


train_loader = make_loader(train_df, BATCH_SIZE_TRAIN, shuffle=True, seed=SEED)
val_loader = make_loader(val_df, BATCH_SIZE_EVAL, shuffle=False, seed=SEED)
test_loader = make_loader(test_df, BATCH_SIZE_EVAL, shuffle=False, seed=SEED)
trainval_loader = make_loader(trainval_df, BATCH_SIZE_TRAIN, shuffle=True, seed=SEED)

batch = next(iter(train_loader))
print(batch["student"]["input_ids"].shape)
print(batch["teacher"]["input_ids"].shape)
print(batch["labels"].shape)
```

### Cell 10 - Model Builders

```python
def make_teacher(checkpoint: str):
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    model.to(DEVICE)
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def make_student(checkpoint: str, seed: int):
    set_seed(seed)

    config = AutoConfig.from_pretrained(checkpoint)
    config.num_labels = 2
    config.id2label = BINARY_ID2LABEL
    config.label2id = BINARY_LABEL2ID

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        config=config,
        ignore_mismatched_sizes=True,
    )
    model.to(DEVICE)
    return model


teacher = make_teacher(TEACHER_CHECKPOINT)
print(teacher.config.id2label)
```

### Cell 11 - Dynamic Teacher Label Mapping

Do not assume FinBERT class order. Inspect it and build indices dynamically.

```python
def normalize_label(value: str) -> str:
    return str(value).strip().lower().replace("_", " ")


def find_label_index(id2label: dict, target: str) -> int:
    target = target.lower()
    matches = []

    for index, label in id2label.items():
        normalized = normalize_label(label)
        if target in normalized:
            matches.append(int(index))

    if len(matches) != 1:
        raise ValueError(
            f"Could not uniquely find target={target!r} in id2label={id2label}. "
            "Inspect the checkpoint label mapping manually."
        )

    return matches[0]


TEACHER_LABEL_INDEX = {
    "negative": find_label_index(teacher.config.id2label, "negative"),
    "positive": find_label_index(teacher.config.id2label, "positive"),
    "neutral": find_label_index(teacher.config.id2label, "neutral"),
}

print(TEACHER_LABEL_INDEX)
```

### Cell 12 - Teacher Projection Function

```python
def project_teacher_logits_to_binary(
    teacher_logits: torch.Tensor,
    temperature: float,
    label_index: dict[str, int],
) -> torch.Tensor:
    probs_3 = F.softmax(teacher_logits / temperature, dim=-1)

    p_neg = probs_3[:, label_index["negative"]]
    p_pos = probs_3[:, label_index["positive"]]

    denom = p_neg + p_pos
    denom = denom.clamp_min(1e-12)

    q_neg = p_neg / denom
    q_pos = p_pos / denom

    return torch.stack([q_neg, q_pos], dim=-1)


@torch.no_grad()
def teacher_soft_targets(batch: dict, temperature: float) -> torch.Tensor:
    teacher.eval()
    logits_t = teacher(**batch["teacher"]).logits
    return project_teacher_logits_to_binary(
        teacher_logits=logits_t,
        temperature=temperature,
        label_index=TEACHER_LABEL_INDEX,
    )


batch_device = move_to_device(batch, DEVICE)
q = teacher_soft_targets(batch_device, temperature=2.0)
print(q.shape)
print(q[:5])
print(q.sum(dim=-1)[:5])
```

### Cell 13 - Metrics

```python
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_positive": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "precision_negative": precision[0],
        "recall_negative": recall[0],
        "f1_negative": f1[0],
        "precision_positive": precision[1],
        "recall_positive": recall[1],
        "support_negative": support[0],
        "support_positive": support[1],
    }


def print_report(y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print(classification_report(
        y_true,
        y_pred,
        target_names=["negative", "positive"],
        zero_division=0,
    ))
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))
```

### Cell 14 - Evaluation Functions

```python
@torch.no_grad()
def evaluate_student(model, loader: DataLoader) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        batch = move_to_device(batch, DEVICE)
        logits = model(**batch["student"]).logits
        preds = logits.argmax(dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch["labels"].cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return compute_metrics(y_true, y_pred), y_true, y_pred


@torch.no_grad()
def evaluate_projected_teacher(loader: DataLoader, temperature: float = 1.0):
    teacher.eval()
    all_preds = []
    all_labels = []

    for batch in loader:
        batch = move_to_device(batch, DEVICE)
        q = teacher_soft_targets(batch, temperature=temperature)
        preds = q.argmax(dim=-1)

        all_preds.append(preds.cpu().numpy())
        all_labels.append(batch["labels"].cpu().numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    return compute_metrics(y_true, y_pred), y_true, y_pred


def evaluate_majority(frame: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    y_true = frame["label_bin"].to_numpy()
    majority_class = int(frame["label_bin"].mode().iloc[0])
    y_pred = np.full_like(y_true, fill_value=majority_class)
    return compute_metrics(y_true, y_pred), y_true, y_pred
```

### Cell 15 - Baseline Evaluation

```python
majority_metrics, y_true_majority, y_pred_majority = evaluate_majority(val_df)
teacher_metrics, y_true_teacher, y_pred_teacher = evaluate_projected_teacher(val_loader)

print("Majority baseline:", majority_metrics)
print("Projected teacher:", teacher_metrics)

print("Projected teacher report:")
print_report(y_true_teacher, y_pred_teacher)
```

You need these baselines because a KD result without baselines is only a number,
not evidence.

### Cell 16 - Loss Functions

```python
def ce_loss(model, batch: dict) -> tuple[torch.Tensor, dict]:
    output = model(
        **batch["student"],
        labels=batch["labels"],
    )
    loss = output.loss
    return loss, {"ce": float(loss.detach().cpu()), "kd": 0.0}


def kd_loss(model, batch: dict, alpha: float, temperature: float) -> tuple[torch.Tensor, dict]:
    output = model(
        **batch["student"],
        labels=batch["labels"],
    )

    ce = output.loss
    logits_s = output.logits

    log_probs_s = F.log_softmax(logits_s / temperature, dim=-1)
    probs_t = teacher_soft_targets(batch, temperature=temperature)

    kd = F.kl_div(log_probs_s, probs_t, reduction="batchmean") * (temperature ** 2)
    loss = alpha * kd + (1.0 - alpha) * ce

    return loss, {
        "ce": float(ce.detach().cpu()),
        "kd": float(kd.detach().cpu()),
    }
```

### Cell 17 - Optimizer And Scheduler

```python
def make_optimizer_and_scheduler(model, train_loader: DataLoader, epochs: int):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    return optimizer, scheduler
```

### Cell 18 - Training Loop

This loop keeps the best validation model by macro-F1. Macro-F1 is preferred
for model selection because the dataset is imbalanced.

```python
def fit(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader | None,
    loss_name: str,
    alpha: float | None = None,
    temperature: float | None = None,
    epochs: int = EPOCHS,
    gradient_clip: float = 1.0,
) -> tuple[object, list[dict]]:
    optimizer, scheduler = make_optimizer_and_scheduler(model, train_loader, epochs)

    history = []
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_ce = 0.0
        running_kd = 0.0

        for batch in train_loader:
            batch = move_to_device(batch, DEVICE)

            optimizer.zero_grad(set_to_none=True)

            if loss_name == "ce":
                loss, parts = ce_loss(model, batch)
            elif loss_name == "kd":
                loss, parts = kd_loss(
                    model,
                    batch,
                    alpha=float(alpha),
                    temperature=float(temperature),
                )
            else:
                raise ValueError(f"Unknown loss_name={loss_name!r}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.detach().cpu())
            running_ce += parts["ce"]
            running_kd += parts["kd"]

        row = {
            "epoch": epoch,
            "train_loss": running_loss / len(train_loader),
            "train_ce": running_ce / len(train_loader),
            "train_kd": running_kd / len(train_loader),
        }

        if val_loader is not None:
            val_metrics, _, _ = evaluate_student(model, val_loader)
            row.update({f"val_{key}": value for key, value in val_metrics.items()})

            if val_metrics["f1_macro"] > best_score:
                best_score = val_metrics["f1_macro"]
                best_state = copy.deepcopy(model.state_dict())

        history.append(row)
        print(row)

    if val_loader is not None:
        model.load_state_dict(best_state)

    return model, history
```

### Cell 19 - CE-Only Student Baseline

```python
ce_student = make_student(STUDENT_CHECKPOINT, seed=SEED)
ce_student, ce_history = fit(
    ce_student,
    train_loader=train_loader,
    val_loader=val_loader,
    loss_name="ce",
    epochs=EPOCHS,
)

ce_val_metrics, ce_y_true, ce_y_pred = evaluate_student(ce_student, val_loader)
print("CE-only validation:", ce_val_metrics)
print_report(ce_y_true, ce_y_pred)
```

This is the key baseline. If KD does not beat this, then KD was educational but
not empirically useful on this setup.

### Cell 20 - KD Grid Search

Use multiple seeds when possible. If compute is limited, start with one seed,
then rerun the top few configurations with more seeds.

```python
ALPHAS = [0.3, 0.5, 0.7]
TEMPERATURES = [2.0, 4.0, 6.0]
SEEDS = [42, 123, 777]

grid_rows = []

for seed in SEEDS:
    for alpha in ALPHAS:
        for temperature in TEMPERATURES:
            print(f"\nseed={seed} alpha={alpha} T={temperature}")

            set_seed(seed)
            train_loader_seeded = make_loader(
                train_df,
                BATCH_SIZE_TRAIN,
                shuffle=True,
                seed=seed,
            )

            student = make_student(STUDENT_CHECKPOINT, seed=seed)
            student, history = fit(
                student,
                train_loader=train_loader_seeded,
                val_loader=val_loader,
                loss_name="kd",
                alpha=alpha,
                temperature=temperature,
                epochs=EPOCHS,
            )

            metrics, _, _ = evaluate_student(student, val_loader)

            grid_rows.append({
                "seed": seed,
                "alpha": alpha,
                "temperature": temperature,
                **metrics,
            })

df_grid = pd.DataFrame(grid_rows)
df_grid.sort_values("f1_macro", ascending=False)
```

### Cell 21 - Aggregate Grid Results

```python
summary = (
    df_grid
    .groupby(["alpha", "temperature"], as_index=False)
    .agg(
        f1_macro_mean=("f1_macro", "mean"),
        f1_macro_std=("f1_macro", "std"),
        f1_positive_mean=("f1_positive", "mean"),
        accuracy_mean=("accuracy", "mean"),
        f1_negative_mean=("f1_negative", "mean"),
        recall_negative_mean=("recall_negative", "mean"),
    )
    .sort_values("f1_macro_mean", ascending=False)
)

summary
```

Select the best configuration by validation macro-F1:

```python
best_row = summary.iloc[0]
BEST_ALPHA = float(best_row["alpha"])
BEST_T = float(best_row["temperature"])

print("Best alpha:", BEST_ALPHA)
print("Best T:", BEST_T)
```

Save the grid for the Manim heatmap:

```python
grid_path = ARTIFACT_DIR / "kd_grid_results.csv"
summary.to_csv(grid_path, index=False)
print(grid_path)
```

### Cell 22 - Compare Validation Baselines

```python
baseline_rows = [
    {"model": "majority", **majority_metrics},
    {"model": "projected_teacher", **teacher_metrics},
    {"model": "ce_student", **ce_val_metrics},
]

best_kd_val = df_grid[
    (df_grid["alpha"] == BEST_ALPHA)
    & (df_grid["temperature"] == BEST_T)
]

baseline_rows.append({
    "model": f"kd_student_alpha_{BEST_ALPHA}_T_{BEST_T}",
    "accuracy": best_kd_val["accuracy"].mean(),
    "f1_positive": best_kd_val["f1_positive"].mean(),
    "f1_macro": best_kd_val["f1_macro"].mean(),
    "f1_weighted": best_kd_val["f1_weighted"].mean(),
    "precision_negative": best_kd_val["precision_negative"].mean(),
    "recall_negative": best_kd_val["recall_negative"].mean(),
    "f1_negative": best_kd_val["f1_negative"].mean(),
    "precision_positive": best_kd_val["precision_positive"].mean(),
    "recall_positive": best_kd_val["recall_positive"].mean(),
    "support_negative": best_kd_val["support_negative"].iloc[0],
    "support_positive": best_kd_val["support_positive"].iloc[0],
})

df_compare_val = pd.DataFrame(baseline_rows)
df_compare_val.sort_values("f1_macro", ascending=False)
```

Interpretation rule:

- If KD beats CE-only on macro-F1, KD is helping beyond ordinary fine-tuning.
- If KD only beats the teacher, the gain may come from binary fine-tuning, not
  from distillation.
- If accuracy improves but macro-F1 drops, the model may be ignoring the
  negative class.

### Cell 23 - Fresh Final Retraining

This fixes the biggest methodological bug: final training must start from a
fresh model. Do not continue from the last grid-search model.

After selecting hyperparameters on validation, train a new model on
`train + validation`, then evaluate once on test.

```python
FINAL_SEED = 2026
set_seed(FINAL_SEED)

final_trainval_loader = make_loader(
    trainval_df,
    BATCH_SIZE_TRAIN,
    shuffle=True,
    seed=FINAL_SEED,
)

final_student = make_student(STUDENT_CHECKPOINT, seed=FINAL_SEED)

final_student, final_history = fit(
    final_student,
    train_loader=final_trainval_loader,
    val_loader=None,
    loss_name="kd",
    alpha=BEST_ALPHA,
    temperature=BEST_T,
    epochs=EPOCHS,
)

test_metrics, test_y_true, test_y_pred = evaluate_student(final_student, test_loader)
teacher_test_metrics, teacher_test_y_true, teacher_test_y_pred = evaluate_projected_teacher(test_loader)
majority_test_metrics, _, _ = evaluate_majority(test_df)

print("Majority test:", majority_test_metrics)
print("Projected teacher test:", teacher_test_metrics)
print("Final KD student test:", test_metrics)
print_report(test_y_true, test_y_pred)
```

If you also want a fair CE-only final baseline:

```python
ce_final = make_student(STUDENT_CHECKPOINT, seed=FINAL_SEED)
ce_final, _ = fit(
    ce_final,
    train_loader=final_trainval_loader,
    val_loader=None,
    loss_name="ce",
    epochs=EPOCHS,
)

ce_test_metrics, ce_test_y_true, ce_test_y_pred = evaluate_student(ce_final, test_loader)
print("Final CE-only student test:", ce_test_metrics)
print_report(ce_test_y_true, ce_test_y_pred)
```

### Cell 24 - Save Model And Artifacts

```python
save_dir = ARTIFACT_DIR / "student_finbert_binary_kd"
final_student.save_pretrained(save_dir)
student_tokenizer.save_pretrained(save_dir)

metrics_payload = {
    "teacher_checkpoint": TEACHER_CHECKPOINT,
    "student_checkpoint": STUDENT_CHECKPOINT,
    "best_alpha": BEST_ALPHA,
    "best_temperature": BEST_T,
    "test_metrics": test_metrics,
    "teacher_test_metrics": teacher_test_metrics,
    "majority_test_metrics": majority_test_metrics,
    "ce_test_metrics": globals().get("ce_test_metrics"),
}


def to_jsonable(value):
    if isinstance(value, dict):
        return {key: to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return [to_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


with (ARTIFACT_DIR / "final_metrics.json").open("w") as file:
    json.dump(to_jsonable(metrics_payload), file, indent=2)

pd.DataFrame(final_history).to_csv(ARTIFACT_DIR / "final_training_history.csv", index=False)

print("Saved:", save_dir)
```

### Cell 25 - Error Analysis

Error analysis teaches more than another decimal place of F1.

```python
def collect_predictions(model, loader: DataLoader) -> pd.DataFrame:
    model.eval()
    rows = []

    with torch.no_grad():
        for batch in loader:
            original_texts = batch["texts"]
            batch = move_to_device(batch, DEVICE)

            logits = model(**batch["student"]).logits
            probs = F.softmax(logits, dim=-1)
            preds = probs.argmax(dim=-1)

            for text, label, pred, prob in zip(
                original_texts,
                batch["labels"].cpu().numpy(),
                preds.cpu().numpy(),
                probs.cpu().numpy(),
            ):
                rows.append({
                    "text": text,
                    "true_label": BINARY_ID2LABEL[int(label)],
                    "pred_label": BINARY_ID2LABEL[int(pred)],
                    "prob_negative": float(prob[0]),
                    "prob_positive": float(prob[1]),
                    "correct": int(label) == int(pred),
                })

    return pd.DataFrame(rows)


pred_df = collect_predictions(final_student, test_loader)
mistakes = pred_df[~pred_df["correct"]].copy()
mistakes.sort_values("prob_positive", ascending=False).head(20)
```

Questions to ask:

- Are negative examples being predicted as positive?
- Are mistakes close to neutral language?
- Are there annotation ambiguities?
- Does the teacher also fail on those examples?
- Is the student overconfident when wrong?

### Cell 26 - Teacher/Student Disagreement

```python
def collect_teacher_predictions(loader: DataLoader, temperature: float = 1.0) -> pd.DataFrame:
    teacher.eval()
    rows = []

    with torch.no_grad():
        for batch in loader:
            original_texts = batch["texts"]
            batch = move_to_device(batch, DEVICE)
            q = teacher_soft_targets(batch, temperature=temperature)
            preds = q.argmax(dim=-1)

            for text, label, pred, prob in zip(
                original_texts,
                batch["labels"].cpu().numpy(),
                preds.cpu().numpy(),
                q.cpu().numpy(),
            ):
                rows.append({
                    "text": text,
                    "true_label": BINARY_ID2LABEL[int(label)],
                    "teacher_pred": BINARY_ID2LABEL[int(pred)],
                    "teacher_prob_negative": float(prob[0]),
                    "teacher_prob_positive": float(prob[1]),
                })

    return pd.DataFrame(rows)


teacher_pred_df = collect_teacher_predictions(test_loader)
student_pred_df = pred_df.rename(columns={"pred_label": "student_pred"})

disagreement = teacher_pred_df.merge(
    student_pred_df[["text", "student_pred", "prob_negative", "prob_positive"]],
    on="text",
)

disagreement = disagreement[
    disagreement["teacher_pred"] != disagreement["student_pred"]
]

disagreement.head(20)
```

This is where you learn whether KD is helping the student correct teacher
errors, copying teacher errors, or using the hard labels to specialize.

---

## 5. Optional Compression Experiment

To study real compression, switch:

```python
STUDENT_CHECKPOINT = "distilbert-base-uncased"
```

Then rerun the notebook. Because the collator tokenizes teacher and student
separately, the KD code still works.

For a proper compression report, add:

```python
def count_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_trainable_parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


print("Teacher params:", count_parameters(teacher))
print("Student params:", count_parameters(final_student))
print("Student trainable params:", count_trainable_parameters(final_student))
```

For latency:

```python
@torch.no_grad()
def benchmark_latency(model, loader: DataLoader, batches: int = 20) -> float:
    model.eval()
    start = time.perf_counter()
    seen = 0

    for index, batch in enumerate(loader):
        if index >= batches:
            break

        batch = move_to_device(batch, DEVICE)
        _ = model(**batch["student"]).logits
        seen += batch["labels"].shape[0]

    elapsed = time.perf_counter() - start
    return seen / elapsed


examples_per_second = benchmark_latency(final_student, test_loader)
print("Examples/sec:", examples_per_second)
```

Compression is not proven by F1 alone. Report:

- Macro-F1.
- Negative-class recall.
- Parameter count.
- Model size on disk.
- Examples per second.
- Memory usage if available.

---

## 6. Research Papers And Portfolio Angles

This section gives you credible papers to cite when positioning this project in
your portfolio. Be precise in how you sell it:

- Your current notebook is an academic reproduction of knowledge distillation
  for financial sentiment.
- The broader technique is used for real deployment goals: lower latency,
  cheaper inference, smaller models, and on-device or resource-constrained NLP.
- FinBERT-style sentiment models are used as building blocks in financial news,
  analyst-report, market-movement, and risk analytics workflows.

The honest portfolio claim is:

> I built a FinBERT-based knowledge distillation pipeline for financial
> sentiment analysis, evaluated it against supervised baselines, and measured
> the tradeoff between task quality and deployment efficiency.

### 6.1 Core Knowledge Distillation Papers

| Paper | What it proves | Portfolio angle |
|---|---|---|
| [Hinton, Vinyals, and Dean, 2015 - Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) | Introduces the teacher-student KD idea and explicitly frames distillation as a way to compress expensive models into deployable ones. The paper also reports distillation improving an acoustic model in a commercial speech-recognition system. | Use this as the canonical justification for teacher-student compression. |
| [Tang et al., 2019 - Distilling Task-Specific Knowledge from BERT into Simple Neural Networks](https://arxiv.org/abs/1903.12136) | Shows BERT knowledge can be transferred into a lightweight BiLSTM for classification and sentence-pair tasks, with much fewer parameters and faster inference. | Good bridge from your notebook to "I can deploy a smaller non-transformer model if latency matters." |
| [Sun et al., 2019 - Patient Knowledge Distillation for BERT Model Compression](https://arxiv.org/abs/1908.09355) | Uses intermediate BERT layers, not only final logits, to train shallow students. | Good extension idea: distill hidden states/attention, not just logits. |
| [Sanh et al., 2019 - DistilBERT](https://arxiv.org/abs/1910.01108) | Distills BERT during pretraining; reports a smaller, faster, cheaper model while retaining most BERT language understanding. | Use this when pitching lower-cost NLP APIs and faster inference. |
| [Jiao et al., 2019/2020 - TinyBERT](https://arxiv.org/abs/1909.10351) | Uses Transformer-specific distillation in both pretraining and task-specific stages; reports a much smaller and faster student while retaining most teacher performance. | Strongest paper to cite if you convert your project from same-backbone KD to true compression. |
| [Sun et al., 2020 - MobileBERT](https://arxiv.org/abs/2004.02984) | Designs a compact BERT variant for resource-limited devices and trains it through teacher-student transfer. | Use this for mobile, edge, or low-latency product narratives. |
| [Wang et al., 2020 - MiniLM](https://arxiv.org/abs/2002.10957) | Distills self-attention knowledge from large Transformers into smaller models for task-agnostic compression. | Use this when discussing online serving constraints and attention-level distillation. |

How to use these papers in your README:

```text
This project reproduces the core Hinton-style KD objective, then adapts it to a
domain-specific FinBERT teacher. The next compression step follows the direction
of DistilBERT, TinyBERT, MobileBERT, and MiniLM: replace the same-backbone
student with a smaller architecture and report the quality/latency/cost tradeoff.
```

### 6.2 Financial NLP And FinBERT Papers

| Paper | What it proves | Portfolio angle |
|---|---|---|
| [Araci, 2019 - FinBERT: Financial Sentiment Analysis with Pre-trained Language Models](https://arxiv.org/abs/1908.10063) | Shows that adapting BERT to finance improves financial sentiment analysis, especially because financial language is specialized and labeled data is limited. | Use this as the core justification for a finance-specific teacher instead of generic BERT. |
| [Huang, Wang, and Yang - FinBERT: A Large Language Model for Extracting Information from Financial Text](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3910214) | Applies a finance-domain BERT model to financial text extraction and sentiment classification, comparing it against dictionaries and traditional ML. | Good business framing for analyst reports, filings, earnings calls, and accounting/finance workflows. |
| [Halder, 2022 - FinBERT-LSTM: Deep Learning based stock price prediction using News Sentiment Analysis](https://arxiv.org/abs/2211.07392) | Uses FinBERT sentiment from news together with sequence models for stock prediction. | Use this to justify a "sentiment signal plus market data" dashboard, while being careful not to promise trading profits. |
| [Jiang and Zeng, 2023/2025 - Financial sentiment analysis using FinBERT with application in predicting stock movement](https://arxiv.org/abs/2306.02136) | Uses FinBERT sentiment in a market-movement prediction pipeline and compares against other forecasting approaches. | Good anchor for a portfolio project that treats sentiment as one predictive feature among many. |
| [Kim, Kim, and Choi, 2023 - Forecasting the S&P 500 Index Using FinBERT and LSTM](https://www.mdpi.com/2455784) | Combines FinBERT sentiment and LSTM-style time-series modeling for index forecasting. | Useful for demonstrating financial-sentiment feature engineering and time-series integration. |

Important portfolio caveat:

```text
Financial sentiment is useful as a signal, not as a standalone trading system.
Any serious market-facing project must include walk-forward validation,
transaction-cost assumptions, leakage checks, and risk controls.
```

### 6.3 What To Build For A Portfolio

Your strongest portfolio version should not only show a notebook. It should show
an end-to-end decision system.

#### Project 1 - Low-Latency Financial Sentiment API

Build:

- FinBERT teacher.
- Distilled student: DistilBERT, TinyBERT, MiniLM, or a BiLSTM baseline.
- REST API with batch inference.
- Benchmark script.

Report:

- Macro-F1.
- Negative-class recall.
- Model size on disk.
- Parameters.
- Median and p95 latency.
- Examples per second.
- Estimated cost per 1M documents.

Portfolio pitch:

```text
I compressed a finance-domain Transformer sentiment classifier into a cheaper
student model and measured the accuracy/latency/cost frontier for production
financial-news ingestion.
```

#### Project 2 - Financial News Sentiment Dashboard

Build:

- Ingest public financial news headlines.
- Run teacher and student sentiment.
- Aggregate daily sentiment by ticker or sector.
- Plot sentiment distribution, uncertainty, and disagreement.
- Add search and example-level explanations.

Report:

- Daily sentiment index.
- Teacher/student disagreement rate.
- Examples where the student is faster but still reliable.
- Drift indicators over time.

Portfolio pitch:

```text
I built a financial sentiment monitoring dashboard that turns unstructured news
into auditable sentiment features for analysts.
```

#### Project 3 - Sentiment Signal For Forecasting

Build:

- FinBERT or distilled student sentiment extractor.
- Join sentiment with price/volume data.
- Use walk-forward validation.
- Compare against price-only baselines.

Report:

- Directional accuracy.
- Precision/recall for up/down days.
- Sharpe-like diagnostic only if you model transaction costs.
- Ablation: price-only vs sentiment-only vs price+sentiment.

Portfolio pitch:

```text
I tested whether financial sentiment adds incremental predictive signal beyond
technical features under a leakage-aware walk-forward protocol.
```

#### Project 4 - Model Compression Experiment Card

Build a compact research card around this table:

```text
model                  macro-F1   neg-recall   params   size_mb   p95_ms   docs/sec
majority
projected_teacher
ce_same_backbone
kd_same_backbone
ce_distilbert
kd_distilbert
ce_minilm
kd_minilm
```

Portfolio pitch:

```text
I did not only train a model; I compared baselines, measured deployment
constraints, and selected a model based on a business tradeoff.
```

### 6.4 Claims You Can Safely Make

Safe:

- "I implemented teacher-student knowledge distillation for financial sentiment."
- "I evaluated KD against CE-only and teacher baselines."
- "I measured whether the teacher signal adds value beyond supervised fine-tuning."
- "I built the experiment so it can be extended to smaller students for real compression."
- "I reported macro-F1, minority-class recall, model size, and latency."

Avoid unless you actually implement and verify them:

- "Production-ready trading system."
- "Predicts the market."
- "Guaranteed alpha."
- "Distilled model is better" without CE-only and multi-seed evidence.
- "Compressed model" if the student uses the same backbone as the teacher.

### 6.5 Portfolio README Template

```text
# FinBERT Knowledge Distillation for Financial Sentiment

## Problem
Financial NLP models are accurate but expensive to serve at scale. This project
studies whether a smaller student can learn from a FinBERT teacher while
preserving sentiment quality.

## Method
- Teacher: finance-domain FinBERT.
- Student: binary sentiment classifier.
- Objective: alpha * T^2 * KL(teacher || student) + (1 - alpha) * CE.
- Evaluation: majority baseline, projected teacher, CE-only student, KD student.

## Why It Matters
The same teacher-student pattern appears in DistilBERT, TinyBERT, MobileBERT,
MiniLM, and other deployment-focused NLP compression work.

## Business Use Cases
- Financial-news sentiment API.
- Analyst-report triage.
- Market-risk monitoring.
- Sentiment feature generation for forecasting systems.
- Low-latency document classification.

## Results
Include macro-F1, negative recall, model size, latency, and cost estimates.

## Limitations
Sentiment is one signal, not a trading strategy. Market claims require
walk-forward testing, leakage controls, and transaction-cost assumptions.
```

---

## 7. Interpretation Checklist

Use this checklist after every run.

### Does KD actually help?

Compare:

```text
majority baseline
projected teacher
CE-only student
KD student
```

If KD does not beat CE-only, then the teacher signal is not adding value in
this setup.

### Is the result robust?

Look at:

```text
mean macro-F1 across seeds
standard deviation across seeds
```

If the KD advantage is smaller than the seed standard deviation, do not make a
strong claim.

### Is the minority class protected?

Track:

```text
negative precision
negative recall
negative F1
macro-F1
confusion matrix
```

Positive-class F1 alone is not enough because positive is the majority class.

### Did final test remain clean?

Rules:

- Use validation to choose `alpha` and `T`.
- Do not choose anything based on test.
- Retrain fresh after choosing hyperparameters.
- Evaluate test once for the final report.

### Is this KD or just fine-tuning?

If the student has the same backbone as the teacher, the experiment mostly
teaches KD mechanics.

To claim compression, use a smaller student and report efficiency metrics.

---

## 8. Common Failure Modes

### Hard-coded label order

Symptom: the model trains but learns inverted or strange targets.

Fix: inspect `teacher.config.id2label` and derive indices dynamically.

### Final training continues from grid search

Symptom: final test score is too optimistic or not reproducible.

Fix: call `make_student(...)` again after hyperparameter selection.

### Only reporting accuracy

Symptom: the model looks good because positives dominate.

Fix: report macro-F1 and class-specific recall.

### Forgetting `T^2`

Symptom: high temperatures seem weak because the KL gradient shrinks.

Fix: multiply KL by `temperature ** 2`.

### Treating same-backbone KD as compression

Symptom: the student is not actually smaller.

Fix: run a second experiment with DistilBERT, MiniLM, TinyBERT, or another
smaller architecture.

### Static visualization artifacts

Symptom: Manim heatmap shows old results.

Fix: write `df_grid` or `summary` to CSV and make the scene read from that file.

---

## 9. Feynman Checks

Answer these without looking at the implementation.

1. What happens when `alpha = 0`?

You are doing ordinary CE fine-tuning. The teacher is ignored.

2. What happens when `alpha = 1`?

The student learns only from the teacher distribution. The hard labels are
ignored.

3. Why does temperature not affect the teacher argmax?

Dividing all logits by the same positive number preserves their order.

4. Why can the student beat the teacher?

The teacher solves a 3-class task. The student specializes to a cleaner binary
task and also receives hard labels for that task.

5. Why is CE-only the key baseline?

Because it tells you whether the gain came from KD or merely from supervised
binary fine-tuning.

6. Why use macro-F1?

Because it gives both classes equal weight, which matters when one class is much
more common.

7. What makes the experiment a compression experiment?

A smaller or cheaper student plus efficiency metrics, not just a new classifier
head.

---

## 10. Future Step - Migrate The Custom Loop To Accelerate

Do this after the first complete notebook works with plain PyTorch.

The first version should stay explicit:

```text
Dataset -> DataLoader -> teacher forward -> student forward -> CE + KL -> backward
```

That explicit loop is the best way to learn KD. Once the method is clear and the
baselines are done, the next engineering upgrade is Hugging Face `accelerate`.

Why `accelerate` is the right next step:

- Keeps your custom KD loss instead of hiding it behind `Trainer`.
- Handles device placement more cleanly.
- Makes mixed precision easier.
- Prepares the code for multi-GPU or distributed training.
- Reduces the amount of manual `.to(device)` plumbing.
- Lets the notebook remain educational while becoming closer to production
  training code.

Do not jump to `Trainer` first for this exercise. `Trainer` is excellent for
standard supervised fine-tuning, but this KD setup has a teacher model, projected
soft targets, optional separate tokenizers, custom metrics, and several
baselines. `accelerate` gives you robustness while preserving the learning value
of the custom loop.

The migration pattern is:

```python
from accelerate import Accelerator

accelerator = Accelerator(mixed_precision="fp16")  # or "bf16" on supported GPUs

student = make_student(STUDENT_CHECKPOINT, seed=SEED)
teacher = make_teacher(TEACHER_CHECKPOINT)
optimizer, scheduler = make_optimizer_and_scheduler(student, train_loader, EPOCHS)

student, teacher, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
    student,
    teacher,
    optimizer,
    train_loader,
    val_loader,
    scheduler,
)

for batch in train_loader:
    optimizer.zero_grad(set_to_none=True)
    loss, parts = kd_loss(
        student,
        batch,
        alpha=BEST_ALPHA,
        temperature=BEST_T,
    )
    accelerator.backward(loss)
    optimizer.step()
    scheduler.step()
```

When using `accelerate`, update helper functions carefully:

- Remove most manual `.to(DEVICE)` calls.
- Use `accelerator.gather_for_metrics(...)` before computing validation metrics
  in distributed settings.
- Save with `accelerator.unwrap_model(student).save_pretrained(...)`.
- Keep the teacher in eval mode and frozen.
- Verify that the plain PyTorch and Accelerate versions produce comparable
  metrics on one seed before trusting larger runs.

Future experiment order:

```text
1. Plain PyTorch KD notebook with baselines.
2. Same experiment with a smaller student.
3. Add latency and model-size benchmarks.
4. Migrate the loop to Accelerate.
5. Add mixed precision.
6. Run multi-seed experiments.
7. Package the best student behind an API.
```

Portfolio claim after this migration:

```text
I first implemented knowledge distillation from scratch in PyTorch, then
upgraded the training loop with Hugging Face Accelerate for mixed precision and
scalable GPU execution while preserving the custom teacher-student objective.
```

---

## 11. Recommended Academic Report Structure

Use this structure when writing up the exercise.

```text
1. Problem statement
2. Dataset and preprocessing
3. Teacher model
4. Student model
5. Distillation objective
6. Baselines
7. Experimental protocol
8. Results
9. Error analysis
10. Limitations
11. Next experiments
```

The most important table should look like this:

```text
model                  accuracy   macro-F1   neg-recall   pos-F1   params   ex/sec
majority              ...
projected_teacher     ...
ce_student            ...
kd_student            ...
small_ce_student      ...
small_kd_student      ...
```

That table turns the notebook from "I ran KD" into "I understand what KD added,
where it helped, and what it cost."
