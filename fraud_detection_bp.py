"""
MITI.302 Machine Learning TI-25
Tugas Pertemuan 10 - Bagian B: Program Fraud Detection (Backpropagation + Momentum)

Nama : Rizwan Defriansyah
NIM  : 251552010002

Parameter Bagian B (lembar-parameter-p10-2.pdf):
- Hidden layer     : 32-16-8
- Aktivasi hidden  : sigmoid
- Aktivasi output  : sigmoid
- Learning rate η  : 0.08
- Momentum β       : 0.8
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    precision_recall_curve,
)


def sigmoid(z):
    z = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z))


def weighted_bce_loss(y_true, y_pred, pos_weight=1.0, neg_weight=1.0, eps=1e-12):
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    weights = np.where(y_true == 1, pos_weight, neg_weight)
    loss = -weights * (y_true * np.log(y_pred) + (1.0 - y_true) * np.log(1.0 - y_pred))
    return float(np.mean(loss))


class MLPBackpropMomentum:
    """Multi-Layer Perceptron dengan Backpropagation dan SGD Momentum (NumPy murni)."""

    def __init__(self, layer_sizes, learning_rate=0.08, momentum=0.8, seed=42):
        self.layer_sizes = layer_sizes
        self.lr = learning_rate
        self.beta = momentum
        self.rng = np.random.default_rng(seed)

        self.weights = []
        self.biases = []
        self.v_weights = []
        self.v_biases = []

        # Inisialisasi Xavier/Glorot (sesuai ketentuan untuk aktivasi sigmoid)
        for i in range(len(layer_sizes) - 1):
            n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
            limit = np.sqrt(6.0 / (n_in + n_out))
            w = self.rng.uniform(-limit, limit, size=(n_in, n_out))
            b = np.zeros((1, n_out))
            self.weights.append(w)
            self.biases.append(b)
            self.v_weights.append(np.zeros_like(w))
            self.v_biases.append(np.zeros_like(b))

    def forward(self, X):
        activations = [X]
        a = X
        for w, b in zip(self.weights, self.biases):
            z = a @ w + b
            a = sigmoid(z)
            activations.append(a)
        return activations

    def compute_gradients(self, X, y_true, pos_weight=1.0, neg_weight=1.0):
        m = y_true.shape[0]
        activations = self.forward(X)
        num_layers = len(self.weights)
        deltas = [None] * num_layers

        sample_w = np.where(y_true == 1, pos_weight, neg_weight)
        y_hat = activations[-1]
        # Turunan weighted BCE + sigmoid output
        deltas[-1] = sample_w * (y_hat - y_true)

        for l in range(num_layers - 2, -1, -1):
            da = deltas[l + 1] @ self.weights[l + 1].T
            a_l = activations[l + 1]
            deltas[l] = da * a_l * (1.0 - a_l)

        dws = []
        dbs = []
        for l in range(num_layers):
            dw = (activations[l].T @ deltas[l]) / m
            db = np.sum(deltas[l], axis=0, keepdims=True) / m
            dws.append(dw)
            dbs.append(db)

        return dws, dbs

    def step_momentum(self, dws, dbs):
        # Sesuai rumus slide: v <- beta * v + g, lalu theta <- theta - lr * v
        for l in range(len(self.weights)):
            self.v_weights[l] = self.beta * self.v_weights[l] + dws[l]
            self.v_biases[l] = self.beta * self.v_biases[l] + dbs[l]
            self.weights[l] -= self.lr * self.v_weights[l]
            self.biases[l] -= self.lr * self.v_biases[l]

    def predict_proba(self, X):
        return self.forward(X)[-1]

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        pos_weight=1.0,
        neg_weight=1.0,
        epochs=100,
        batch_size=64,
        patience=10,
        label="Model",
    ):
        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_weights = None
        best_biases = None
        wait = 0
        n_samples = X_train.shape[0]

        for epoch in range(1, epochs + 1):
            indices = self.rng.permutation(n_samples)
            Xs = X_train[indices]
            ys = y_train[indices]

            for start in range(0, n_samples, batch_size):
                end = start + batch_size
                dws, dbs = self.compute_gradients(
                    Xs[start:end], ys[start:end], pos_weight, neg_weight
                )
                self.step_momentum(dws, dbs)

            train_pred = self.predict_proba(X_train)
            val_pred = self.predict_proba(X_val)
            train_loss = weighted_bce_loss(y_train, train_pred, pos_weight, neg_weight)
            val_loss = weighted_bce_loss(y_val, val_pred, pos_weight, neg_weight)

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_weights = [w.copy() for w in self.weights]
                best_biases = [b.copy() for b in self.biases]
                wait = 0
            else:
                wait += 1

            if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
                print(
                    f"[{label}] Epoch {epoch:3d}/{epochs} | "
                    f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f}"
                )

            if wait >= patience:
                print(f"[{label}] Early stopping pada epoch {epoch} (best val loss: {best_val_loss:.5f})")
                break

        if best_weights is not None:
            self.weights = best_weights
            self.biases = best_biases

        return history


def numerical_gradient_check(seed=42, eps=1e-6):
    """Gradient checking numerik pada jaringan kecil (syarat: selisih relatif < 1e-5)."""
    rng = np.random.default_rng(seed)
    X_small = rng.normal(size=(5, 4))
    y_small = np.array([[0.0], [1.0], [0.0], [1.0], [1.0]])
    pos_w, neg_w = 2.0, 1.0

    model = MLPBackpropMomentum(layer_sizes=[4, 5, 3, 1], learning_rate=0.08, momentum=0.8, seed=seed)
    dws, dbs = model.compute_gradients(X_small, y_small, pos_weight=pos_w, neg_weight=neg_w)

    grad_analytic = []
    grad_numeric = []

    for l in range(len(model.weights)):
        w = model.weights[l]
        for i in range(w.shape[0]):
            for j in range(w.shape[1]):
                orig = w[i, j]
                w[i, j] = orig + eps
                lp = weighted_bce_loss(y_small, model.predict_proba(X_small), pos_w, neg_w)
                w[i, j] = orig - eps
                lm = weighted_bce_loss(y_small, model.predict_proba(X_small), pos_w, neg_w)
                w[i, j] = orig
                grad_numeric.append((lp - lm) / (2.0 * eps))
                grad_analytic.append(dws[l][i, j])

        b = model.biases[l]
        for j in range(b.shape[1]):
            orig = b[0, j]
            b[0, j] = orig + eps
            lp = weighted_bce_loss(y_small, model.predict_proba(X_small), pos_w, neg_w)
            b[0, j] = orig - eps
            lm = weighted_bce_loss(y_small, model.predict_proba(X_small), pos_w, neg_w)
            b[0, j] = orig
            grad_numeric.append((lp - lm) / (2.0 * eps))
            grad_analytic.append(dbs[l][0, j])

    ga = np.array(grad_analytic)
    gn = np.array(grad_numeric)
    rel_error = float(np.linalg.norm(ga - gn) / (np.linalg.norm(ga) + np.linalg.norm(gn) + 1e-12))
    return rel_error


def load_and_preprocess(csv_path="transaksi_fraud(1).csv", seed=42):
    df_raw = pd.read_csv(csv_path)
    df = df_raw.copy()

    # Buang transaction_id dari fitur
    df = df.drop(columns=["transaction_id"])

    # Transformasi log(1 + x) untuk amount_idr
    df["amount_idr"] = np.log1p(df["amount_idr"].astype(float))

    target_col = "is_fraud"
    X_df = df.drop(columns=[target_col])
    y = df[target_col].values.reshape(-1, 1).astype(float)

    # One-hot encoding untuk merchant_category dan channel
    X_df = pd.get_dummies(X_df, columns=["merchant_category", "channel"], drop_first=False, dtype=float)
    feature_names = X_df.columns.tolist()
    X = X_df.values
    idx_all = np.arange(len(df_raw))

    # Stratified split: 70% latih, 15% validasi, 15% uji (seed 42)
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X, y, idx_all, test_size=0.30, random_state=seed, stratify=y
    )
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.50, random_state=seed, stratify=y_temp
    )

    # Standardisasi hanya di-fit pada data latih
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test,
        df_raw, idx_test, feature_names
    )


def find_best_threshold(y_val, val_probs):
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t = 0.5
    best_f1 = -1.0
    for t in thresholds:
        preds = (val_probs >= t).astype(int)
        f1 = f1_score(y_val, preds, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)
    return best_t, float(best_f1)


def evaluate_predictions(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds)
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "confusion_matrix": cm.tolist(),
    }


def save_plots(hist_mom, hist_nomom, y_test, prob_mom, prob_nomom, cm_mom, out_dir="hasil"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Loss curve perbandingan (dengan vs tanpa momentum)
    plt.figure(figsize=(9, 5))
    plt.plot(range(1, len(hist_mom["train_loss"]) + 1), hist_mom["train_loss"], label="Train Loss (beta=0.8)", color="#1f77b4", lw=2)
    plt.plot(range(1, len(hist_mom["val_loss"]) + 1), hist_mom["val_loss"], label="Val Loss (beta=0.8)", color="#1f77b4", ls="--", lw=2)
    plt.plot(range(1, len(hist_nomom["train_loss"]) + 1), hist_nomom["train_loss"], label="Train Loss (beta=0.0)", color="#d62728", lw=2)
    plt.plot(range(1, len(hist_nomom["val_loss"]) + 1), hist_nomom["val_loss"], label="Val Loss (beta=0.0)", color="#d62728", ls="--", lw=2)
    plt.title("Perbandingan Loss Latih & Validasi (Momentum beta=0.8 vs beta=0.0)")
    plt.xlabel("Epoch")
    plt.ylabel("Weighted Binary Cross-Entropy Loss")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_perbandingan.png"), dpi=150)
    plt.close()

    # 2. Confusion Matrix model utama (beta=0.8) pada data uji
    plt.figure(figsize=(5.5, 4.5))
    plt.imshow(cm_mom, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix Data Uji (beta=0.8)")
    plt.colorbar()
    classes = ["Sah (0)", "Fraud (1)"]
    ticks = np.arange(len(classes))
    plt.xticks(ticks, classes)
    plt.yticks(ticks, classes)
    thresh = cm_mom.max() / 2.0
    for i in range(cm_mom.shape[0]):
        for j in range(cm_mom.shape[1]):
            plt.text(
                j, i, format(cm_mom[i, j], "d"),
                ha="center", va="center",
                color="white" if cm_mom[i, j] > thresh else "black",
                fontsize=12, fontweight="bold",
            )
    plt.ylabel("Label Aktual")
    plt.xlabel("Label Prediksi")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    # 3. Precision-Recall Curve pada data uji
    p_m, r_m, _ = precision_recall_curve(y_test, prob_mom)
    p_n, r_n, _ = precision_recall_curve(y_test, prob_nomom)
    plt.figure(figsize=(7, 5))
    plt.plot(r_m, p_m, label=f"Momentum beta=0.8 (PR-AUC={average_precision_score(y_test, prob_mom):.4f})", color="#1f77b4", lw=2)
    plt.plot(r_n, p_n, label=f"Tanpa Momentum beta=0.0 (PR-AUC={average_precision_score(y_test, prob_nomom):.4f})", color="#d62728", ls="--", lw=2)
    plt.title("Precision-Recall Curve pada Data Uji")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=150)
    plt.close()


def main():
    SEED = 42
    HIDDEN_LAYERS = [32, 16, 8]
    LR = 0.08
    BETA = 0.8
    EPOCHS = 100
    BATCH_SIZE = 64
    PATIENCE = 10
    CSV_PATH = "transaksi_fraud(1).csv"
    OUT_DIR = "hasil"
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=== TUGAS P10B: FRAUD DETECTION (BACKPROPAGATION) ===")
    print("Nama           : Rizwan Defriansyah")
    print("NIM            : 251552010002")
    print(f"Arsitektur     : Input - {' - '.join(map(str, HIDDEN_LAYERS))} - 1")
    print("Aktivasi       : Hidden=sigmoid, Output=sigmoid")
    print(f"Learning Rate  : {LR} | Momentum beta: {BETA}")
    print("=====================================================\n")

    # 1. Gradient Checking Numerik
    rel_err = numerical_gradient_check(seed=SEED)
    print(f"[Gradient Check] Relative error = {rel_err:.3e} -> {'LULUS (< 1e-5)' if rel_err < 1e-5 else 'GAGAL'}\n")

    # 2. Load & Preprocess
    X_train, X_val, X_test, y_train, y_val, y_test, df_raw, idx_test, feat_names = load_and_preprocess(
        CSV_PATH, seed=SEED
    )
    print(f"Fitur setelah encoding : {len(feat_names)}")
    print(f"Split (70/15/15)       : train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Hitung class weight pada data latih (balanced)
    n_pos = float(np.sum(y_train == 1))
    n_neg = float(np.sum(y_train == 0))
    pos_weight = n_neg / n_pos
    neg_weight = 1.0
    print(f"Class weight latih     : neg={neg_weight:.2f}, pos={pos_weight:.2f}\n")

    layer_sizes = [X_train.shape[1]] + HIDDEN_LAYERS + [1]

    # 3. Model Utama: dengan Momentum (beta = 0.8)
    model_mom = MLPBackpropMomentum(layer_sizes, learning_rate=LR, momentum=BETA, seed=SEED)
    hist_mom = model_mom.fit(
        X_train, y_train, X_val, y_val,
        pos_weight=pos_weight, neg_weight=neg_weight,
        epochs=EPOCHS, batch_size=BATCH_SIZE, patience=PATIENCE,
        label="Momentum beta=0.8",
    )
    val_prob_mom = model_mom.predict_proba(X_val).ravel()
    best_t_mom, best_val_f1_mom = find_best_threshold(y_val.ravel(), val_prob_mom)
    test_prob_mom = model_mom.predict_proba(X_test).ravel()
    metrics_mom = evaluate_predictions(y_test.ravel(), test_prob_mom, best_t_mom)
    metrics_mom["epochs_run"] = len(hist_mom["train_loss"])
    metrics_mom["val_best_f1"] = round(best_val_f1_mom, 4)

    print("\n--- Eksperimen Pembanding: Tanpa Momentum (beta=0.0) ---")
    model_nomom = MLPBackpropMomentum(layer_sizes, learning_rate=LR, momentum=0.0, seed=SEED)
    hist_nomom = model_nomom.fit(
        X_train, y_train, X_val, y_val,
        pos_weight=pos_weight, neg_weight=neg_weight,
        epochs=EPOCHS, batch_size=BATCH_SIZE, patience=PATIENCE,
        label="No Momentum beta=0.0",
    )
    val_prob_nomom = model_nomom.predict_proba(X_val).ravel()
    best_t_nomom, best_val_f1_nomom = find_best_threshold(y_val.ravel(), val_prob_nomom)
    test_prob_nomom = model_nomom.predict_proba(X_test).ravel()
    metrics_nomom = evaluate_predictions(y_test.ravel(), test_prob_nomom, best_t_nomom)
    metrics_nomom["epochs_run"] = len(hist_nomom["train_loss"])
    metrics_nomom["val_best_f1"] = round(best_val_f1_nomom, 4)

    # 4. Analisis contoh False Negative pada data uji (model utama)
    y_test_flat = y_test.ravel().astype(int)
    pred_mom_flat = (test_prob_mom >= best_t_mom).astype(int)
    fn_mask = (y_test_flat == 1) & (pred_mom_flat == 0)
    fn_indices = idx_test[fn_mask]
    fn_probs = test_prob_mom[fn_mask]
    fn_examples = []
    for raw_i, prob in list(zip(fn_indices, fn_probs))[:5]:
        row = df_raw.iloc[raw_i].to_dict()
        row["pred_prob"] = round(float(prob), 4)
        fn_examples.append(row)

    # 5. Simpan hasil/metrik.json & grafik
    results = {
        "identitas": {
            "nama": "Rizwan Defriansyah",
            "nim": "251552010002",
            "hidden_layers": HIDDEN_LAYERS,
            "hidden_activation": "sigmoid",
            "output_activation": "sigmoid",
            "learning_rate": LR,
            "momentum": BETA,
        },
        "gradient_check_relative_error": rel_err,
        "gradient_check_passed": bool(rel_err < 1e-5),
        "class_weight": {"neg_weight": neg_weight, "pos_weight": round(pos_weight, 4)},
        "model_dengan_momentum": metrics_mom,
        "model_tanpa_momentum": metrics_nomom,
        "false_negative_examples": fn_examples,
    }
    with open(os.path.join(OUT_DIR, "metrik.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    save_plots(
        hist_mom, hist_nomom,
        y_test_flat, test_prob_mom, test_prob_nomom,
        np.array(metrics_mom["confusion_matrix"]),
        out_dir=OUT_DIR,
    )

    print("\n=== HASIL EVALUASI DATA UJI ===")
    print(f"Dengan Momentum (beta=0.8)  -> Threshold={metrics_mom['threshold']} | Precision={metrics_mom['precision']} | Recall={metrics_mom['recall']} | F1={metrics_mom['f1']} | PR-AUC={metrics_mom['pr_auc']}")
    print(f"Tanpa Momentum  (beta=0.0)  -> Threshold={metrics_nomom['threshold']} | Precision={metrics_nomom['precision']} | Recall={metrics_nomom['recall']} | F1={metrics_nomom['f1']} | PR-AUC={metrics_nomom['pr_auc']}")
    print(f"\nConfusion Matrix (beta=0.8): {metrics_mom['confusion_matrix']}")
    print(f"Jumlah False Negative (beta=0.8): {int(np.sum(fn_mask))}")
    print("\nSemua grafik dan metrik disimpan ke folder hasil/")


if __name__ == "__main__":
    main()
