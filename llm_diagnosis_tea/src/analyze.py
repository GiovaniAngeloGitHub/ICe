"""
Pipeline de análise interpretável — baseado em Stanley et al. (2025)
Etapas:
  1. PCA + t-SNE do espaço semântico (laudos TEA+ vs TEA-)
  2. TF-IDF diferencial (termos discriminativos)
  3. Similaridade coseno com critérios DSM-5 (A1-A3, B1-B4)
"""

import json
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from pathlib import Path
from dotenv import load_dotenv
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import torch
from transformers import AutoTokenizer, AutoModel

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

EMBEDDINGS_DIR  = BASE_DIR / os.getenv("EMBEDDINGS_DIR", "data/embeddings")
POSITIVE_FILE   = BASE_DIR / os.getenv("POSITIVE_PTBR_FILE", "data/processed/asd_positive_ptbr.jsonl")
NEGATIVE_FILE   = BASE_DIR / os.getenv("NEGATIVE_PTBR_FILE", "data/processed/asd_final_negativo_ptbr.jsonl")
RESULTS_DIR     = BASE_DIR / os.getenv("RESULTS_DIR", "data/results")
BERT_MODEL      = os.getenv("BERT_MODEL", "neuralmind/bert-base-portuguese-cased")
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_SBERT_KEYWORDS = ("paraphrase-", "sentence-transformers", "LaBSE", "all-mpnet", "all-MiniLM")
USE_SBERT       = any(k in BERT_MODEL for k in _SBERT_KEYWORDS)
# Estratégia de agregação: "mean" | "max" | "weighted"
AGGREGATION     = os.getenv("AGGREGATION", "mean")

# Critérios DSM-5 em português para cálculo de similaridade
DSM5_CRITERIA = {
    "A1": "Déficits na reciprocidade socioemocional, falha no diálogo bidirecional normal, redução no compartilhamento de interesses e emoções",
    "A2": "Déficits nos comportamentos comunicativos não verbais usados para interação social, como contato visual, linguagem corporal e expressões faciais",
    "A3": "Déficits no desenvolvimento e manutenção de relacionamentos sociais, dificuldade em ajustar comportamento a contextos sociais",
    "B1": "Movimentos motores, uso de objetos ou fala estereotipados ou repetitivos, ecolalia, alinhamento de objetos",
    "B2": "Insistência nas mesmas coisas, adesão inflexível a rotinas, padrões ritualizados de comportamento, resistência a mudanças",
    "B3": "Interesses altamente restritos e fixos, anormais em intensidade ou foco, apego excessivo a objetos incomuns",
    "B4": "Hiper ou hiporreatividade a estímulos sensoriais, interesse incomum em aspectos sensoriais do ambiente, insensibilidade à dor ou temperatura",
}


# =============================================================================
# Utilitários
# =============================================================================

def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def embed_texts(texts: list[str], tokenizer, model, batch_size: int = 32,
                prefix: str = "") -> np.ndarray:
    if USE_SBERT:
        return model.encode(texts, normalize_embeddings=True,
                            batch_size=batch_size, show_progress_bar=False)
    all_embs = []
    prefixed = [prefix + t for t in texts]
    for i in range(0, len(prefixed), batch_size):
        batch = prefixed[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model(**enc)
        embs = mean_pool(out.last_hidden_state, enc["attention_mask"])
        embs = torch.nn.functional.normalize(embs, p=2, dim=1)
        all_embs.append(embs.cpu().numpy())
    return np.vstack(all_embs)


# =============================================================================
# 1. PCA + t-SNE
# =============================================================================

def analyze_pca_tsne(reports_pos: np.ndarray, reports_neg: np.ndarray) -> None:
    print("\n[1/3] PCA + t-SNE...")

    X = np.vstack([reports_pos, reports_neg])
    y = np.array([1] * len(reports_pos) + [0] * len(reports_neg))
    labels = np.array(["TEA+" ] * len(reports_pos) + ["TEA-"] * len(reports_neg))

    # PCA → 50 componentes
    pca = PCA(n_components=50, random_state=42)
    X_pca = pca.fit_transform(X)
    var_2d = pca.explained_variance_ratio_[:2].sum()
    print(f"  Variância explicada PC1+PC2: {var_2d:.1%}")

    # t-SNE → 2D
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, max_iter=1000)
    X_tsne = tsne.fit_transform(X_pca)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    palette = {"TEA+": "#e74c3c", "TEA-": "#3498db"}

    # Plot PCA
    for label in ["TEA+", "TEA-"]:
        mask = labels == label
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                        c=palette[label], label=label, alpha=0.6, s=40)
    axes[0].set_title(f"PCA — PC1 × PC2 ({var_2d:.1%} variância)")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend()

    # Plot t-SNE
    for label in ["TEA+", "TEA-"]:
        mask = labels == label
        axes[1].scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                        c=palette[label], label=label, alpha=0.6, s=40)
    axes[1].set_title("t-SNE (a partir do PCA 50D)")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].legend()

    plt.tight_layout()
    out = RESULTS_DIR / "pca_tsne.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Salvo: {out}")

    # Salvar coordenadas
    df = pd.DataFrame({
        "id": list(range(len(y))),
        "label": labels,
        "pca1": X_pca[:, 0], "pca2": X_pca[:, 1],
        "tsne1": X_tsne[:, 0], "tsne2": X_tsne[:, 1],
    })
    df.to_csv(RESULTS_DIR / "pca_tsne_coords.csv", index=False)


# =============================================================================
# 2. Frequência diferencial de palavras (Stanley et al. Fig. 4B)
# =============================================================================

_WORD_RE = re.compile(r'\b[a-záéíóúâêîôûãõçàü]{4,}\b')

def _load_stopwords() -> set[str]:
    nltk.download("stopwords", quiet=True)
    try:
        from nltk.corpus import stopwords
        sw = set(stopwords.words("portuguese"))
    except Exception:
        sw = set()
    sw |= {
        "nenhum", "nenhuma", "sendo", "estar", "estava", "foram", "sido",
        "pelo", "pela", "pelos", "pelas", "também", "mais", "muito",
        "como", "para", "quando", "esse", "essa", "esses", "essas",
        "este", "esta", "estes", "estas", "onde", "qual", "quais",
        "sobre", "após", "durante", "entre", "antes", "ainda", "além",
        "mesmo", "toda", "todo", "todos", "todas", "cada",
        "pode", "pode", "seria", "seria", "foram", "suas", "seus",
        "apresenta", "apresentou", "relata", "segundo", "conforme",
        "demonstra", "mostra", "refere", "descreve",
    }
    return sw


def analyze_word_frequency(metadata: list[dict],
                            attn_pos: list[np.ndarray],
                            attn_neg: list[np.ndarray],
                            top_k: int = 3) -> None:
    """Réplica do método Stanley et al. Fig. 4B:
    conta palavras nas frases de maior atenção por laudo e calcula razão TEA+/TEA−."""
    print(f"\n[2/3] Frequência diferencial de palavras (top-{top_k} frases por laudo)...")

    stopwords = _load_stopwords()

    def collect_top_sentences(meta_list, attn_list):
        sents = []
        for m, weights in zip(meta_list, attn_list):
            report_sents = m.get("sentences", [])
            if not report_sents:
                continue
            k = min(top_k, len(report_sents))
            top_idx = np.argsort(weights)[-k:]
            sents.extend(report_sents[i] for i in top_idx)
        return sents

    def count_words(sentences):
        c = Counter()
        for s in sentences:
            words = _WORD_RE.findall(s.lower())
            c.update(w for w in words if w not in stopwords)
        return c

    meta_pos = [m for m in metadata if m["split"] == "positive"]
    meta_neg = [m for m in metadata if m["split"] == "negative"]

    sents_pos = collect_top_sentences(meta_pos, attn_pos)
    sents_neg = collect_top_sentences(meta_neg, attn_neg)

    count_pos = count_words(sents_pos)
    count_neg = count_words(sents_neg)

    print(f"  Frases selecionadas: {len(sents_pos)} TEA+ | {len(sents_neg)} TEA−")

    # razão apenas para palavras com freq mínima em pelo menos uma classe
    MIN_FREQ = 3
    all_words = {w for w, c in (count_pos + count_neg).items() if c >= MIN_FREQ}

    rows = []
    for w in all_words:
        cp = count_pos.get(w, 0)
        cn = count_neg.get(w, 0)
        rows.append({"word": w, "count_pos": cp, "count_neg": cn,
                     "ratio": (cp + 1e-3) / (cn + 1e-3)})

    df = pd.DataFrame(rows).sort_values("ratio", ascending=False)
    df.to_csv(RESULTS_DIR / "word_frequency_differential.csv", index=False)

    top_autism     = df.head(20)
    top_non_autism = df.tail(20).sort_values("ratio")

    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    axes[0].barh(top_autism["word"], top_autism["ratio"], color="#e74c3c", alpha=0.85)
    axes[0].set_title(f"Top 20 palavras — TEA+\n(frases top-{top_k} por laudo, razão TEA+/TEA−)")
    axes[0].set_xlabel("Razão de frequência (TEA+ / TEA−)")
    axes[0].invert_yaxis()

    axes[1].barh(top_non_autism["word"], top_non_autism["ratio"], color="#3498db", alpha=0.85)
    axes[1].set_title(f"Top 20 palavras — TEA−\n(frases top-{top_k} por laudo, razão TEA+/TEA−)")
    axes[1].set_xlabel("Razão de frequência (TEA+ / TEA−)")
    axes[1].invert_yaxis()

    plt.tight_layout()
    out = RESULTS_DIR / "word_frequency_differential.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Salvo: {out}")
    print(f"  Top 10 TEA+: {list(top_autism['word'].head(10))}")
    print(f"  Top 10 TEA−: {list(top_non_autism['word'].head(10))}")


# =============================================================================
# 3. Similaridade DSM-5
# =============================================================================

def analyze_dsm5(sentences_pos: np.ndarray, sentences_neg: np.ndarray,
                 metadata: list[dict], tokenizer, model) -> None:
    print("\n[3/3] Similaridade DSM-5...")

    e5_prefix = "query: " if ("e5" in BERT_MODEL.lower() and not USE_SBERT) else ""
    criteria_texts = list(DSM5_CRITERIA.values())
    criteria_keys  = list(DSM5_CRITERIA.keys())
    criteria_embs  = embed_texts(criteria_texts, tokenizer, model, prefix=e5_prefix)  # (7, dim)
    print(f"  Critérios embutidos: {criteria_embs.shape}")

    results = []
    meta_pos = [m for m in metadata if m["split"] == "positive"]
    meta_neg = [m for m in metadata if m["split"] == "negative"]

    for split_name, sentences, meta_list in [
        ("positive", sentences_pos, meta_pos),
        ("negative", sentences_neg, meta_neg),
    ]:
        for m in meta_list:
            sents = sentences[m["sent_start"]:m["sent_end"]]  # (n_sents, 768)
            if len(sents) == 0:
                continue
            sims = cosine_similarity(sents, criteria_embs)  # (n_sents, 7)

            if AGGREGATION == "max":
                # frase mais similar a cada critério
                agg_sims = sims.max(axis=0)
            elif AGGREGATION == "weighted":
                # peso = relevância geral de cada frase ao DSM-5 (max sim entre critérios)
                weights = sims.max(axis=1)          # (n_sents,)
                weights = np.clip(weights, 0, None)
                total = weights.sum()
                if total > 0:
                    weights /= total
                else:
                    weights = np.ones(len(sents)) / len(sents)
                agg_sims = (sims * weights[:, None]).sum(axis=0)
            else:  # mean (padrão)
                agg_sims = sims.mean(axis=0)

            row = {"id": m["id"], "label": 1 if split_name == "positive" else 0}
            for k, v in zip(criteria_keys, agg_sims):
                row[k] = v
            results.append(row)

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_DIR / "dsm5_similarity.csv", index=False)

    # Plot: média por critério, TEA+ vs TEA-
    df_pos = df[df["label"] == 1][criteria_keys].mean()
    df_neg = df[df["label"] == 0][criteria_keys].mean()
    delta  = df_pos - df_neg

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(criteria_keys))
    w = 0.35
    axes[0].bar(x - w/2, df_pos, w, label="TEA+", color="#e74c3c", alpha=0.8)
    axes[0].bar(x + w/2, df_neg, w, label="TEA-", color="#3498db", alpha=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(criteria_keys)
    axes[0].set_title("Similaridade média por critério DSM-5")
    axes[0].set_ylabel("Similaridade coseno média")
    axes[0].legend()

    colors = ["#e74c3c" if d > 0 else "#3498db" for d in delta]
    axes[1].bar(criteria_keys, delta, color=colors, alpha=0.8)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Δ Similaridade (TEA+ − TEA−) por critério DSM-5")
    axes[1].set_ylabel("Δ similaridade coseno")

    plt.tight_layout()
    out = RESULTS_DIR / "dsm5_similarity.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  Salvo: {out}")

    print("\n  Critério | TEA+   | TEA-   | Δ")
    print("  " + "-" * 40)
    for k in criteria_keys:
        print(f"  {k:<8} | {df_pos[k]:.4f} | {df_neg[k]:.4f} | {delta[k]:+.4f}")


# =============================================================================
# Main
# =============================================================================

def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Dispositivo: {DEVICE}")
    print("Carregando embeddings...")
    reports_pos   = np.load(EMBEDDINGS_DIR / "reports_pos.npy")
    reports_neg   = np.load(EMBEDDINGS_DIR / "reports_neg.npy")
    sentences_pos = np.load(EMBEDDINGS_DIR / "sentences_pos.npy")
    sentences_neg = np.load(EMBEDDINGS_DIR / "sentences_neg.npy")

    metadata = []
    with open(EMBEDDINGS_DIR / "metadata.jsonl") as f:
        for line in f:
            metadata.append(json.loads(line))

    print(f"  TEA+: {reports_pos.shape[0]} laudos, {sentences_pos.shape[0]} sentenças")
    print(f"  TEA-: {reports_neg.shape[0]} laudos, {sentences_neg.shape[0]} sentenças")

    attn_pos = list(np.load(EMBEDDINGS_DIR / "attention_pos.npy", allow_pickle=True))
    attn_neg = list(np.load(EMBEDDINGS_DIR / "attention_neg.npy", allow_pickle=True))

    # Análise 1: PCA + t-SNE (não precisa de modelo)
    analyze_pca_tsne(reports_pos, reports_neg)

    # Análise 2: Frequência diferencial de palavras (Stanley et al. Fig. 4B)
    analyze_word_frequency(metadata, attn_pos, attn_neg)

    # Análise 3: DSM-5
    print(f"\nCarregando {BERT_MODEL} para DSM-5...")
    if USE_SBERT:
        from sentence_transformers import SentenceTransformer
        tokenizer = None
        model = SentenceTransformer(BERT_MODEL, device=str(DEVICE))
    else:
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
        model = AutoModel.from_pretrained(BERT_MODEL).to(DEVICE)
        model.eval()
    analyze_dsm5(sentences_pos, sentences_neg, metadata, tokenizer, model)

    print(f"\n=== Concluído. Resultados em: {RESULTS_DIR} ===")


if __name__ == "__main__":
    main()
