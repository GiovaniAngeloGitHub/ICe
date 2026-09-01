import json
import os
import numpy as np
import torch
from pathlib import Path
from dotenv import load_dotenv
from transformers import AutoTokenizer, AutoModel
import nltk
from nltk.tokenize import sent_tokenize

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

POSITIVE_FILE  = BASE_DIR / os.getenv("POSITIVE_PTBR_FILE", "data/processed/asd_positive_ptbr.jsonl")
NEGATIVE_FILE  = BASE_DIR / os.getenv("NEGATIVE_PTBR_FILE", "data/processed/asd_final_negativo_ptbr.jsonl")
EMBEDDINGS_DIR = BASE_DIR / os.getenv("EMBEDDINGS_DIR", "data/embeddings")

BERT_MODEL       = os.getenv("BERT_MODEL", "neuralmind/bert-base-portuguese-cased")
BATCH_SIZE       = int(os.getenv("EMBED_BATCH_SIZE", "32"))
MAX_LENGTH       = 512
TEXT_FIELD       = os.getenv("TEXT_FIELD", "description_ptbr")
STRIP_CONCLUSAO  = os.getenv("STRIP_CONCLUSAO", "0") == "1"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Detecta se é modelo sentence-transformers
_SBERT_KEYWORDS = ("paraphrase-", "sentence-transformers", "LaBSE", "all-mpnet", "all-MiniLM")
USE_SBERT = any(k in BERT_MODEL for k in _SBERT_KEYWORDS)

# multilingual-e5 requer prefixo "passage: " para textos a serem indexados
E5_PREFIX = "passage: " if "e5" in BERT_MODEL.lower() else ""


_CONCLUSAO_RE = __import__("re").compile(
    r"(?im)^.*\b(conclus[aã]o|diagn[oó]stico\s+final|síntese|consider[aç])[^\n]*\n",
)

def strip_conclusao(text: str) -> str:
    """Remove tudo a partir da seção de Conclusão (inclusive)."""
    m = _CONCLUSAO_RE.search(text)
    return text[:m.start()].rstrip() if m else text


def load_records(path: Path, label: int) -> list[dict]:
    records = []
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            text = data.get(TEXT_FIELD, "")
            # artifact de tradução: LLM retornou {"text": "..."} em vez de string
            if isinstance(text, dict):
                text = text.get("text", "") or text.get("description", "")
            text = str(text).strip()
            if STRIP_CONCLUSAO:
                text = strip_conclusao(text)
            if text:
                records.append({"id": data["_id"], "text": text, "label": label})
    return records


def split_sentences(text: str) -> list[str]:
    sents = sent_tokenize(text, language="portuguese")
    return [s.strip() for s in sents if len(s.strip()) > 10]


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)


def get_embeddings(texts: list[str], tokenizer, model) -> np.ndarray:
    """Extrai embeddings — usa SentenceTransformer ou AutoModel conforme BERT_MODEL."""
    if USE_SBERT:
        # model é SentenceTransformer neste caso
        return model.encode(texts, normalize_embeddings=True,
                            batch_size=BATCH_SIZE, show_progress_bar=False)

    all_embeddings = []
    prefixed = [E5_PREFIX + t for t in texts]

    for i in range(0, len(prefixed), BATCH_SIZE):
        batch = prefixed[i:i + BATCH_SIZE]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.no_grad():
            outputs = model(**encoded)

        embs = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        embs = torch.nn.functional.normalize(embs, p=2, dim=1)
        all_embeddings.append(embs.cpu().numpy())

    return np.vstack(all_embeddings)


def sentence_importance(sent_embeddings: np.ndarray, report_embedding: np.ndarray) -> np.ndarray:
    """Similaridade coseno de cada sentença com o embedding do laudo (proxy de atenção)."""
    norms_sent = np.linalg.norm(sent_embeddings, axis=1, keepdims=True)
    norm_report = np.linalg.norm(report_embedding)
    similarities = (sent_embeddings @ report_embedding) / (norms_sent.squeeze() * norm_report + 1e-8)
    # normaliza para somar 1 (distribuição de importância)
    similarities = np.clip(similarities, 0, None)
    total = similarities.sum()
    return similarities / total if total > 0 else np.ones(len(similarities)) / len(similarities)


def process_split(records: list[dict], tokenizer, model, split_name: str) -> dict:
    """Processa um split (positivo ou negativo) e retorna arrays e metadados."""
    all_sent_embeddings = []
    all_report_embeddings = []
    all_attention_weights = []
    metadata = []

    sent_cursor = 0

    for idx, record in enumerate(records):
        print(f"  [{idx+1:>3}/{len(records)}] {record['id']}", end="", flush=True)

        sentences = split_sentences(record["text"])
        if not sentences:
            sentences = [record["text"][:500]]

        sent_embeddings = get_embeddings(sentences, tokenizer, model)
        report_embedding = sent_embeddings.mean(axis=0)
        importance = sentence_importance(sent_embeddings, report_embedding)

        n_sents = len(sentences)
        all_sent_embeddings.append(sent_embeddings)
        all_report_embeddings.append(report_embedding)
        all_attention_weights.append(importance)

        metadata.append({
            "id": record["id"],
            "label": record["label"],
            "split": split_name,
            "n_sentences": n_sents,
            "sent_start": sent_cursor,
            "sent_end": sent_cursor + n_sents,
            "sentences": sentences,
        })
        sent_cursor += n_sents

        print(f" | {n_sents} sentenças | report_emb norm={np.linalg.norm(report_embedding):.3f}")

    return {
        "sent_embeddings": np.vstack(all_sent_embeddings),
        "report_embeddings": np.vstack(all_report_embeddings),
        "attention_weights": all_attention_weights,
        "metadata": metadata,
    }


def main():
    nltk.download("punkt", quiet=True)
    nltk.download("punkt_tab", quiet=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Dispositivo: {DEVICE}")
    print(f"Carregando modelo: {BERT_MODEL} ({'SentenceTransformer' if USE_SBERT else 'AutoModel'})\n")

    if USE_SBERT:
        from sentence_transformers import SentenceTransformer
        tokenizer = None
        model = SentenceTransformer(BERT_MODEL, device=str(DEVICE))
    else:
        tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL)
        model = AutoModel.from_pretrained(BERT_MODEL).to(DEVICE)
        model.eval()

    pos_done = (EMBEDDINGS_DIR / "reports_pos.npy").exists()
    neg_done = (EMBEDDINGS_DIR / "reports_neg.npy").exists()

    if pos_done:
        print("=== TEA+ (positivos) — já processado, carregando ===")
        pos = {
            "sent_embeddings":  np.load(EMBEDDINGS_DIR / "sentences_pos.npy"),
            "report_embeddings": np.load(EMBEDDINGS_DIR / "reports_pos.npy"),
            "attention_weights": list(np.load(EMBEDDINGS_DIR / "attention_pos.npy", allow_pickle=True)),
            "metadata": [],
        }
    else:
        print("=== TEA+ (positivos) ===")
        pos_records = load_records(POSITIVE_FILE, label=1)
        print(f"Laudos: {len(pos_records)}\n")
        pos = process_split(pos_records, tokenizer, model, "positive")

    if neg_done:
        print("=== TEA- (negativos) — já processado, carregando ===")
        neg = {
            "sent_embeddings":  np.load(EMBEDDINGS_DIR / "sentences_neg.npy"),
            "report_embeddings": np.load(EMBEDDINGS_DIR / "reports_neg.npy"),
            "attention_weights": list(np.load(EMBEDDINGS_DIR / "attention_neg.npy", allow_pickle=True)),
            "metadata": [],
        }
    else:
        print("\n=== TEA- (negativos) ===")
        neg_records = load_records(NEGATIVE_FILE, label=0)
        print(f"Laudos: {len(neg_records)}\n")
        neg = process_split(neg_records, tokenizer, model, "negative")

    print("\nSalvando arrays...")
    if not pos_done:
        np.save(EMBEDDINGS_DIR / "sentences_pos.npy", pos["sent_embeddings"])
        np.save(EMBEDDINGS_DIR / "reports_pos.npy", pos["report_embeddings"])
        np.save(EMBEDDINGS_DIR / "attention_pos.npy", np.array(pos["attention_weights"], dtype=object))
    if not neg_done:
        np.save(EMBEDDINGS_DIR / "sentences_neg.npy", neg["sent_embeddings"])
        np.save(EMBEDDINGS_DIR / "reports_neg.npy", neg["report_embeddings"])
        np.save(EMBEDDINGS_DIR / "attention_neg.npy", np.array(neg["attention_weights"], dtype=object))

    # metadata unificado
    all_metadata = pos["metadata"] + neg["metadata"]
    with open(EMBEDDINGS_DIR / "metadata.jsonl", "w") as f:
        for m in all_metadata:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    print(f"\nConcluído. Arquivos em: {EMBEDDINGS_DIR}")
    print(f"  sentences_pos.npy  : {pos['sent_embeddings'].shape}")
    print(f"  sentences_neg.npy  : {neg['sent_embeddings'].shape}")
    print(f"  reports_pos.npy    : {pos['report_embeddings'].shape}")
    print(f"  reports_neg.npy    : {neg['report_embeddings'].shape}")
    print(f"  metadata.jsonl     : {len(all_metadata)} laudos")


if __name__ == "__main__":
    main()
