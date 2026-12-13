import json
import numpy as np
import pandas as pd

CSV_FILE = "dataset.csv"
MODEL_FILE = "sign_model.json"

df = pd.read_csv(CSV_FILE)
df = df.dropna(subset=["label"])

feature_cols = [c for c in df.columns if c != "label"]
X = df[feature_cols].astype(float).values
y = df["label"].astype(str).values

labels_sorted = sorted(np.unique(y))

print(f"Total samples: {len(df)}")
print("Samples per gesture:")
for lbl in labels_sorted:
    print(f"  {lbl}: {np.sum(y == lbl)}")

if len(X) < 4 or len(labels_sorted) < 2:
    raise ValueError(
        "Dataset-la podhiya samples illai. Kammiyaa 2 gestures-kkum "
        "samples collect pannittu marupadiyum run pannunga."
    )

# Train / Test split (80% train, 20% test)
rng = np.random.default_rng(42)
train_idx = []
test_idx = []

for lbl in labels_sorted:
    idx = np.where(y == lbl)[0]
    rng.shuffle(idx)
    split_at = max(1, int(len(idx) * 0.8))
    if len(idx) == 1:
        train_idx.extend(idx)
    else:
        train_idx.extend(idx[:split_at])
        test_idx.extend(idx[split_at:])

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]

# Ovvoru label-kkum prototype vector + standard deviation calculate pandrom
prototypes = {}
for lbl in labels_sorted:
    lbl_vectors = X_train[y_train == lbl]
    mean_vec = np.mean(lbl_vectors, axis=0)
    std_vec = np.std(lbl_vectors, axis=0) + 1e-6
    prototypes[lbl] = {
        "mean": mean_vec.tolist(),
        "std": std_vec.tolist(),
        "count": int(len(lbl_vectors)),
    }

def predict_one(vec):
    best_lbl = None
    best_score = -1.0
    for lbl in labels_sorted:
        mean_v = np.array(prototypes[lbl]["mean"], dtype=float)
        std_v = np.array(prototypes[lbl]["std"], dtype=float)
        # Z-score normalized distance -> similarity score (0 to 1)
        dist = np.sqrt(np.mean(((vec - mean_v) / std_v) ** 2))
        sim = 1.0 / (1.0 + dist)
        if sim > best_score:
            best_score = sim
            best_lbl = lbl
    return best_lbl, best_score

correct = 0
for x_item, y_true in zip(X_test, y_test):
    pred_lbl, _ = predict_one(x_item)
    if pred_lbl == y_true:
        correct += 1

acc = (correct / len(y_test)) * 100 if len(y_test) > 0 else 100.0
print(f"\nTest Samples: {len(y_test)} | Test Accuracy: {acc:.2f}%")

artifact = {
    "feature_columns": feature_cols,
    "labels": labels_sorted,
    "prototypes": prototypes,
}

with open(MODEL_FILE, "w", encoding="utf-8") as f:
    json.dump(artifact, f, indent=2)

print(f"\nModel saved successfully to '{MODEL_FILE}'")