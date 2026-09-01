# Diagnóstico de TEA via LLMs — contexto brasileiro

Reprodução da metodologia de **Stanley, J. et al. "Large language models deconstruct the
clinical intuition behind diagnosing autism." Cell 188, 2235–2248 (2025)**
([DOI: 10.1016/j.cell.2025.02.025](https://doi.org/10.1016/j.cell.2025.02.025)),
aplicada a laudos em estilo clínico brasileiro, **sem fine-tuning**, com modelos
open-source locais.

ICe-UFRN · Giovani Ângelo · Orientador: Prof. Rodrigo

---

## Ideia

1. Coletar relatos clínicos públicos em inglês (NCBI Open-Patients).
2. Selecionar por contexto, via LLM, casos com **diagnóstico confirmado de TEA** (TEA+) e casos onde **TEA foi investigado e descartado** (TEA−).
3. Traduzir para português e **reescrever no estilo de um laudo clínico brasileiro**.
4. Representar cada laudo com **SBERT multilingual pré-treinado** (sem ajuste).
5. Medir similaridade coseno de cada sentença com os **7 critérios DSM-5**.
6. Classificar TEA+ vs TEA− com **LDA** sobre o vetor de 7 similaridades.

A hipótese: o sinal DSM-5 já presente no espaço semântico pré-treinado basta para
separar as classes com desempenho próximo ao do artigo (que usou fine-tuning).

---

## Resultados

| Métrica | Este trabalho | Stanley et al. (fine-tuning) |
|---|---|---|
| AUC-ROC (5-fold) | **0,887 ± 0,056** | 0,905 |
| AUC-ROC (RUS, 500 reamostragens) | 0,874 ± 0,022 | — |
| Acurácia | 0,849 | — |
| Sensibilidade | 0,883 | — |
| Especificidade | 0,720 | — |

Os 7 critérios DSM-5 discriminam TEA+ > TEA−; maior separação no domínio social
(A, Δ ≈ 0,11), menor no sensorial (B4, Δ = 0,04) — mesmo padrão qualitativo do artigo.

Detalhes, tabela de configurações testadas e comandos de reprodução: [`docs/RESULTADOS.md`](docs/RESULTADOS.md).
Funil de dados: [`docs/PIPELINE_DADOS.md`](docs/PIPELINE_DADOS.md).

**Ressalvas:** dataset pequeno e desbalanceado (214 TEA+ / 57 TEA−); os textos são
reescrita por LLM, não laudos reais; a reescrita injeta marcadores lexicais por classe
(ver `data/results_sbert_br_noconcl/word_frequency_differential.csv`) — parte do AUC
mede estilo, não conteúdo clínico. Validação com laudos reais é o próximo passo.

---

## Estrutura

```
llm_diagnosis_tea/
├── slides/
│   ├── apresentacao_orientador.md   deck Marp (apresentação ao orientador)
│   └── img/                         figuras do deck
├── docs/
│   ├── RESULTADOS.md                pipeline etapa a etapa + métricas + reprodução
│   ├── PIPELINE_DADOS.md            fluxograma do funil de dados
│   └── PIPELINE_METODOLOGIA.md      metodologia detalhada / comparação com o artigo
├── src/                             scripts do pipeline
├── data/
│   ├── processed/*.jsonl            entrada/saída dos experimentos (casos públicos, sem PII)
│   └── results_sbert_br_noconcl/    figuras (PNG) e números brutos (CSV)
├── requirements.txt
└── config.env                       variáveis de ambiente de referência
```

**Fora do Git:**
- `data/raw/open_patients.jsonl` (461 MB) — é o dataset público `ncbi/Open-Patients`
  (HuggingFace); baixar com `src/download_open_patients.py`.
- `data/embeddings/` — regenerar com `src/extract_embeddings.py` (~minutos em GPU).
- Laudos brasileiros reais usados como exemplos few-shot na reescrita — contêm dados
  de paciente, mantidos fora do repositório.

---

## Scripts (`src/`)

| Script | Função |
|---|---|
| `download_open_patients.py` | baixa o corpus NCBI Open-Patients |
| `select_dataset.py` | seleção via LLM de casos TEA+ e candidatos TEA− |
| `filter_negatives.py` | 1º filtro dos negativos (TEA como hipótese ativa) → 663 → 231 |
| `filter_negatives2.py` | 2º filtro (TEA hipótese principal + fenótipo descrito) → 231 → 57 |
| `translate_dataset.py` | tradução inglês → português (`aya`) |
| `rewrite_dataset.py` | reescrita em estilo de laudo clínico brasileiro (`qwen2.5:14b`) → `description_br` |
| `extract_embeddings.py` | embeddings SBERT `paraphrase-multilingual-mpnet-base-v2`; `STRIP_CONCLUSAO=1` remove a Conclusão (controle de viés) |
| `analyze.py` | similaridade sentença × 7 critérios DSM-5; PCA/t-SNE; diferencial de vocabulário |
| `lda_classify.py` | LDA 5-fold CV (`LDA_BALANCED=1`); reamostragem RUS 500 iter (`RUS_ENABLED=1`) |

---

## Reproduzir os resultados

Requer Python com `torch`, `transformers`, `scikit-learn`, `nltk` (ver `requirements.txt`)
e o corpus bruto já baixado. A partir dos dados já reescritos em `data/processed/`:

```bash
# Embeddings (sem Conclusão)
STRIP_CONCLUSAO=1 TEXT_FIELD=description_br \
BERT_MODEL=paraphrase-multilingual-mpnet-base-v2 \
EMBEDDINGS_DIR=data/embeddings_sbert_br_noconcl \
python src/extract_embeddings.py

# Similaridade DSM-5
AGGREGATION=weighted \
EMBEDDINGS_DIR=data/embeddings_sbert_br_noconcl \
RESULTS_DIR=data/results_sbert_br_noconcl \
python src/analyze.py

# Classificação LDA
LDA_BALANCED=1 RESULTS_DIR=data/results_sbert_br_noconcl \
python src/lda_classify.py
```

Comandos completos com todas as variáveis: fim de [`docs/RESULTADOS.md`](docs/RESULTADOS.md).

---

## Apresentação

Deck publicado via GitHub Pages:
`https://giovaniangelogithub.github.io/ICe/llm_diagnosis_tea/`
([PDF](https://giovaniangelogithub.github.io/ICe/llm_diagnosis_tea/slides.pdf)).

Build local: `npx @marp-team/marp-cli slides/apresentacao_orientador.md --allow-local-files -o deck.html`
(rodar de dentro de `slides/`).
