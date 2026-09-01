"""
Classificação LDA com 7 features DSM-5 — Stanley et al. (2025)
Usa as similaridades coseno sentença×critério como features.
Avalia com 5-fold CV: AUC-ROC, acurácia, sensibilidade, especificidade.
Suporta Repeated Random Undersampling (RUS_ENABLED=1) para lidar com desbalanceamento.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from dotenv import load_dotenv
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, accuracy_score, confusion_matrix, roc_curve
)
import os

BASE_DIR     = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")
RESULTS_DIR  = BASE_DIR / os.getenv("RESULTS_DIR", "data/results")
LDA_BALANCED = os.getenv("LDA_BALANCED", "0") == "1"
RUS_ENABLED  = os.getenv("RUS_ENABLED", "0") == "1"
RUS_N        = int(os.getenv("RUS_N", "500"))

DSM5_KEYS = ["A1", "A2", "A3", "B1", "B2", "B3", "B4"]


def load_features() -> tuple[np.ndarray, np.ndarray]:
    """Carrega matriz de features DSM-5 e labels do CSV gerado por analyze.py."""
    df = pd.read_csv(RESULTS_DIR / "dsm5_similarity.csv")
    X = df[DSM5_KEYS].values
    y = df["label"].values
    return X, y


def run_cv(X: np.ndarray, y: np.ndarray, n_splits: int = 5):
    skf    = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    priors = [0.5, 0.5] if LDA_BALANCED else None
    lda    = LinearDiscriminantAnalysis(priors=priors)

    aucs, accs, sens, specs = [], [], [], []
    all_fpr, all_tpr = [], []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        lda.fit(X_train, y_train)
        y_prob  = lda.predict_proba(X_test)[:, 1]
        y_pred  = lda.predict(X_test)

        auc = roc_auc_score(y_test, y_prob)
        acc = accuracy_score(y_test, y_pred)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        se  = tp / (tp + fn)
        sp  = tn / (tn + fp)

        aucs.append(auc)
        accs.append(acc)
        sens.append(se)
        specs.append(sp)

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        all_fpr.append(fpr)
        all_tpr.append(tpr)

        print(f"  Fold {fold+1}: AUC={auc:.3f}  Acc={acc:.3f}  "
              f"Sens={se:.3f}  Spec={sp:.3f}")

    return {
        "aucs": aucs, "accs": accs, "sens": sens, "specs": specs,
        "fpr_list": all_fpr, "tpr_list": all_tpr,
    }


def run_rus(X: np.ndarray, y: np.ndarray, n_iter: int = 500, n_splits: int = 5) -> dict:
    """Repeated Random Undersampling: a cada iteração, amostra len(neg) positivos
    aleatoriamente, roda 5-fold CV no conjunto balanceado e coleta métricas."""
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_neg   = len(neg_idx)
    priors  = [0.5, 0.5] if LDA_BALANCED else None
    rng     = np.random.default_rng(42)

    all_aucs, all_accs, all_sens, all_specs = [], [], [], []

    for i in range(n_iter):
        sampled_pos = rng.choice(pos_idx, size=n_neg, replace=False)
        idx         = np.concatenate([sampled_pos, neg_idx])
        X_bal, y_bal = X[idx], y[idx]

        skf = StratifiedKFold(
            n_splits=n_splits, shuffle=True,
            random_state=int(rng.integers(0, 100_000))
        )
        iter_aucs, iter_accs, iter_sens, iter_specs = [], [], [], []

        for train_idx, test_idx in skf.split(X_bal, y_bal):
            lda = LinearDiscriminantAnalysis(priors=priors)
            lda.fit(X_bal[train_idx], y_bal[train_idx])
            y_prob = lda.predict_proba(X_bal[test_idx])[:, 1]
            y_pred = lda.predict(X_bal[test_idx])

            iter_aucs.append(roc_auc_score(y_bal[test_idx], y_prob))
            iter_accs.append(accuracy_score(y_bal[test_idx], y_pred))
            tn, fp, fn, tp = confusion_matrix(y_bal[test_idx], y_pred).ravel()
            iter_sens.append(tp / (tp + fn))
            iter_specs.append(tn / (tn + fp))

        all_aucs.append(np.mean(iter_aucs))
        all_accs.append(np.mean(iter_accs))
        all_sens.append(np.mean(iter_sens))
        all_specs.append(np.mean(iter_specs))

        if (i + 1) % 100 == 0:
            print(f"  [{i+1:>4}/{n_iter}] AUC médio: {np.mean(all_aucs):.3f} ± {np.std(all_aucs):.3f}")

    return {"aucs": all_aucs, "accs": all_accs, "sens": all_sens, "specs": all_specs}


def print_summary(cv: dict, mode: str = "5-fold CV") -> None:
    def fmt(vals):
        return f"{np.mean(vals):.3f} ± {np.std(vals):.3f}"

    print(f"\n=== Resultados {mode} ===")
    print(f"  AUC-ROC       : {fmt(cv['aucs'])}")
    print(f"  Acurácia      : {fmt(cv['accs'])}")
    print(f"  Sensibilidade : {fmt(cv['sens'])}")
    print(f"  Especificidade: {fmt(cv['specs'])}")
    print("\n  Referência artigo (com fine-tuning): AUC=0.905")


def _plot_coefs(ax, X, y):
    lda_full = LinearDiscriminantAnalysis(priors=([0.5, 0.5] if LDA_BALANCED else None))
    lda_full.fit(X, y)
    coefs  = lda_full.coef_[0]
    colors = ["#e74c3c" if c > 0 else "#3498db" for c in coefs]
    ax.bar(DSM5_KEYS, coefs, color=colors, alpha=0.8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Coeficientes LDA por critério DSM-5\n(vermelho=TEA+, azul=TEA-)")
    ax.set_ylabel("Coeficiente LDA")


def plot_results(cv: dict, X: np.ndarray, y: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # --- Curvas ROC por fold ---
    for fpr, tpr, auc in zip(cv["fpr_list"], cv["tpr_list"], cv["aucs"]):
        axes[0].plot(fpr, tpr, alpha=0.5, lw=1.2, label=f"AUC={auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title(f"Curvas ROC — 5-fold CV\nMédia AUC={np.mean(cv['aucs']):.3f}")
    axes[0].set_xlabel("1 − Especificidade (FPR)")
    axes[0].set_ylabel("Sensibilidade (TPR)")
    axes[0].legend(fontsize=7)

    # --- Métricas por fold ---
    folds = [f"Fold {i+1}" for i in range(len(cv["aucs"]))]
    x = np.arange(len(folds))
    w = 0.2
    axes[1].bar(x - 1.5*w, cv["aucs"],  w, label="AUC",           color="#2ecc71", alpha=0.8)
    axes[1].bar(x - 0.5*w, cv["accs"],  w, label="Acurácia",      color="#3498db", alpha=0.8)
    axes[1].bar(x + 0.5*w, cv["sens"],  w, label="Sensibilidade",  color="#e74c3c", alpha=0.8)
    axes[1].bar(x + 1.5*w, cv["specs"], w, label="Especificidade", color="#9b59b6", alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(folds, fontsize=8)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title("Métricas por fold")
    axes[1].legend(fontsize=7)

    _plot_coefs(axes[2], X, y)

    plt.tight_layout()
    out = RESULTS_DIR / "lda_results.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  Gráfico salvo: {out}")

    df_out = pd.DataFrame({
        "fold":        list(range(1, len(cv["aucs"]) + 1)),
        "auc":         cv["aucs"],
        "accuracy":    cv["accs"],
        "sensitivity": cv["sens"],
        "specificity": cv["specs"],
    })
    df_out.loc[len(df_out)] = ["mean",
        np.mean(cv["aucs"]), np.mean(cv["accs"]),
        np.mean(cv["sens"]), np.mean(cv["specs"])]
    df_out.loc[len(df_out)] = ["std",
        np.std(cv["aucs"]), np.std(cv["accs"]),
        np.std(cv["sens"]), np.std(cv["specs"])]
    df_out.to_csv(RESULTS_DIR / "lda_metrics.csv", index=False)
    print(f"  Métricas salvas: {RESULTS_DIR / 'lda_metrics.csv'}")


def plot_rus(cv: dict, X: np.ndarray, y: np.ndarray, n_iter: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # --- Histograma de AUC entre iterações ---
    axes[0].hist(cv["aucs"], bins=30, color="#2ecc71", alpha=0.8, edgecolor="white")
    axes[0].axvline(np.mean(cv["aucs"]), color="#e74c3c", lw=2,
                    label=f"Média={np.mean(cv['aucs']):.3f}")
    axes[0].axvline(0.905, color="gray", lw=1.5, linestyle="--", label="Stanley et al. 0.905")
    axes[0].set_title(f"Distribuição AUC — {n_iter} iterações RUS")
    axes[0].set_xlabel("AUC")
    axes[0].set_ylabel("Frequência")
    axes[0].legend(fontsize=8)

    # --- Boxplot das 4 métricas ---
    data   = [cv["aucs"], cv["accs"], cv["sens"], cv["specs"]]
    labels = ["AUC", "Acurácia", "Sensibilidade", "Especificidade"]
    bp = axes[1].boxplot(data, labels=labels, patch_artist=True)
    colors = ["#2ecc71", "#3498db", "#e74c3c", "#9b59b6"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[1].set_ylim(0, 1.1)
    axes[1].set_title(f"Distribuição das métricas\n({n_iter} iterações RUS)")

    _plot_coefs(axes[2], X, y)

    plt.tight_layout()
    out = RESULTS_DIR / "lda_results_rus.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  Gráfico salvo: {out}")

    df_out = pd.DataFrame({
        "iteration":   list(range(1, n_iter + 1)),
        "auc":         cv["aucs"],
        "accuracy":    cv["accs"],
        "sensitivity": cv["sens"],
        "specificity": cv["specs"],
    })
    df_out.loc[len(df_out)] = ["mean",
        np.mean(cv["aucs"]), np.mean(cv["accs"]),
        np.mean(cv["sens"]), np.mean(cv["specs"])]
    df_out.loc[len(df_out)] = ["std",
        np.std(cv["aucs"]), np.std(cv["accs"]),
        np.std(cv["sens"]), np.std(cv["specs"])]
    df_out.to_csv(RESULTS_DIR / "lda_metrics_rus.csv", index=False)
    print(f"  Métricas salvas: {RESULTS_DIR / 'lda_metrics_rus.csv'}")


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Carregando features DSM-5...")
    X, y = load_features()
    print(f"  Amostras: {len(y)} | TEA+: {y.sum()} | TEA-: {(y==0).sum()}")
    print(f"  Features: {DSM5_KEYS}\n")

    if RUS_ENABLED:
        print(f"Rodando Repeated Random Undersampling ({RUS_N} iterações × 5-fold CV)...")
        cv = run_rus(X, y, n_iter=RUS_N)
        print_summary(cv, mode=f"RUS ({RUS_N} iterações)")
        plot_rus(cv, X, y, n_iter=RUS_N)
    else:
        print("Rodando 5-fold CV com LDA...")
        cv = run_cv(X, y)
        print_summary(cv)
        plot_results(cv, X, y)


if __name__ == "__main__":
    main()
