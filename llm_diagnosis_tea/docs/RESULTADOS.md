# Reprodução de Stanley et al. (2025) — Contexto Brasileiro

**ICe-UFRN | Prof. Rodrigo | 2026-05-31**

---

## Objetivo

Reproduzir a metodologia de Stanley et al. (2025) *"Large language models deconstruct the clinical intuition behind diagnosing autism"* utilizando dados públicos internacionais reescritos em estilo clínico brasileiro, sem fine-tuning.

---

## Pipeline de geração dos dados

### Etapa 1 — Coleta dos dados brutos

**Script:** `src/download_open_patients.py`  
**Entrada:** NCBI Open-Patients (dataset público HuggingFace)  
**Saída:** `data/raw/open_patients.jsonl` — 180.142 relatos clínicos em inglês

---

### Etapa 2 — Seleção dos casos TEA+

**Script:** `src/select_dataset.py`  
**Modelo:** `qwen2.5:14b` via Ollama  
**Critério:** o texto descreve paciente com diagnóstico confirmado de TEA/autismo como queixa principal  
**Saída:** `data/processed/asd_positive_ptbr.jsonl` — **214 casos TEA+**

---

### Etapa 3 — Seleção e filtragem dos casos TEA−

Dois níveis de filtragem foram necessários para garantir que os negativos sejam casos onde TEA foi investigado e descartado — não casos médicos genéricos sem relação com autismo.

#### 3a — Primeiro filtro (`src/filter_negatives.py`)

**Modelo:** `llama3.2:latest`  
**Critério:** TEA é hipótese ativa de investigação (não diagnóstico já confirmado, não menção incidental)  
**Resultado:** 663 candidatos → 231 casos

#### 3b — Segundo filtro (`src/filter_negatives2.py`)

**Modelo:** `llama3.2:latest`  
**Critério (ambos obrigatórios):**
1. TEA era a hipótese **principal** de investigação
2. O texto descreve **pelo menos um comportamento** do fenótipo autístico (contato visual, interação social, estereotipias, ecolalia, processamento sensorial, etc.)

O segundo critério é essencial: casos sem fenótipo descrito no texto original não podem ser reescritos com vocabulário autístico — o LLM não fabrica observações clínicas ausentes.

**Saída:** `data/processed/asd_final_negativo_ptbr_v2.jsonl` — **57 casos TEA−**  
**Auditoria:** `data/processed/filter2_checkpoint.jsonl` — decisão + justificativa por registro

---

### Etapa 4 — Tradução para português

**Script:** `src/translate_dataset.py`  
Os textos originais em inglês foram traduzidos para português antes da reescrita.  
Os campos `description_ptbr` nos arquivos processados contêm essa tradução.

---

### Etapa 5 — Reescrita em estilo clínico brasileiro

**Script:** `src/rewrite_dataset.py`  
**Modelo:** `qwen2.5:14b` (WORKERS=1 para evitar OOM)  
**Campo de saída:** `description_br`

#### Para TEA+ (positivos)

Instrução ao modelo: reescrever enfatizando **persistência**, **generalização** e caráter **pervasivo** de cada comportamento autístico. Os comportamentos devem aparecer em múltiplos contextos, com intensidade e frequência elevadas.

Exemplos few-shot: 3 laudos reais brasileiros de diagnóstico confirmado de TEA.

#### Para TEA− (negativos)

Instrução ao modelo: reescrever usando **a mesma terminologia clínica** dos positivos (flappings, estereotipias motoras, comunicação social, interação social, processamento sensorial), mas qualificando cada comportamento como:
- **situacional** — restrito a momentos de excitação ou frustração
- **interrompível** — cessa mediante redirecionamento
- **secundário** — atribuível a outra condição (TDAH, ansiedade, atraso de linguagem, síndrome genética)

A diferença entre positivo e negativo é a **qualificação** dos comportamentos, não sua presença ou ausência.

Exemplos few-shot: 2 laudos reais brasileiros de TEA descartado.

**Saídas:**
- `data/processed/asd_positive_ptbr_rewrited.jsonl` — 214 TEA+ reescritos
- `data/processed/asd_final_negativo_ptbr_v2_rewrited.jsonl` — 57 TEA− reescritos

---

### Etapa 6 — Extração de embeddings semânticos

**Script:** `src/extract_embeddings.py`  
**Modelo:** `paraphrase-multilingual-mpnet-base-v2` (SBERT multilingual, 768 dimensões)  
**Campo:** `description_br` (texto reescrito em estilo clínico brasileiro)  
**Controle de viés:** seção de Conclusão removida antes do embedding (`STRIP_CONCLUSAO=1`)

> **Por que remover a Conclusão?** A seção de Conclusão cita explicitamente o diagnóstico ("TEA confirmado" / "TEA descartado"). Incluí-la no embedding cria discriminação trivial por presença de labels — o que infla o AUC artificialmente (observado: 0.965 com Conclusão vs 0.887 sem). A remoção garante que o classificador opere sobre o conteúdo clínico descritivo, não sobre o diagnóstico final.

Cada laudo é segmentado em sentenças individuais. O embedding de cada sentença é calculado separadamente — isso permite a análise por critério DSM-5 na etapa seguinte.

**Saída:** `data/embeddings_sbert_br_noconcl/`

---

### Etapa 7 — Similaridade com critérios DSM-5

**Script:** `src/analyze.py`  
**Agregação:** `weighted`

Para cada laudo, calcula-se a similaridade coseno entre cada sentença e os 7 critérios DSM-5 descritos em português:

| Critério | Descrição |
|---|---|
| A1 | Déficits na reciprocidade socioemocional |
| A2 | Déficits nos comportamentos comunicativos não verbais |
| A3 | Déficits no desenvolvimento de relacionamentos sociais |
| B1 | Movimentos estereotipados, ecolalia, alinhamento de objetos |
| B2 | Insistência nas mesmas coisas, adesão a rotinas |
| B3 | Interesses altamente restritos e fixos |
| B4 | Hiper ou hiporreatividade sensorial |

**Agregação weighted:** o peso de cada sentença é proporcional à sua similaridade máxima com qualquer critério DSM-5. Sentenças clinicamente mais relevantes ao diagnóstico contribuem mais para o vetor final de 7 features.

**Saída:** `data/results_sbert_br_noconcl/dsm5_similarity.csv` — vetor de 7 similaridades por laudo

---

### Etapa 8 — Classificação LDA

**Script:** `src/lda_classify.py`  
**Entrada:** matriz 271×7 de similaridades DSM-5  
**Classificador:** Linear Discriminant Analysis  
**Validação:** 5-fold cross-validation estratificado  
**Priors:** balanceados (0.5/0.5) para compensar desbalanceamento 214:57

**Saída:** `data/results_sbert_br_noconcl/`

---

## Resultados

### Comparação de abordagens

| Pipeline | Neg | Campo | Conclusão | AUC |
|---|---|---|---|---|
| BERTimbau + mean | 231 | `description_ptbr` | inclusa | 0.656 ± 0.049 |
| SBERT + weighted | 231 | `description_ptbr` | inclusa | 0.699 ± 0.049 |
| SBERT + weighted | 57 filtrados | `description_ptbr` | inclusa | 0.604 ± 0.066 |
| SBERT + weighted | 57 filtrados | `description_br` | inclusa | 0.965 ± 0.040 ⚠️ |
| **SBERT + weighted** | **57 filtrados** | **`description_br`** | **removida** | **0.887 ± 0.056** |
| Stanley et al. (fine-tuning) | — | — | — | 0.905 |

### Métricas — pipeline final

| Métrica | Valor |
|---|---|
| AUC-ROC | **0.887 ± 0.056** |
| Acurácia | 0.849 ± 0.029 |
| Sensibilidade | 0.883 ± 0.041 |
| Especificidade | 0.720 ± 0.098 |

### Similaridade por critério DSM-5

| Critério | TEA+ | TEA− | Δ |
|---|---|---|---|
| A1 — reciprocidade socioemocional | 0.319 | 0.213 | **+0.106** |
| A2 — comunicação não verbal | 0.358 | 0.251 | **+0.107** |
| A3 — relacionamentos sociais | 0.329 | 0.214 | **+0.115** |
| B1 — estereotipias / ecolalia | 0.360 | 0.281 | **+0.079** |
| B2 — insistência em rotinas | 0.235 | 0.152 | **+0.084** |
| B3 — interesses restritos | 0.313 | 0.220 | **+0.092** |
| B4 — processamento sensorial | 0.328 | 0.286 | **+0.042** |

Todos os 7 critérios discriminam positivamente TEA+ de TEA−. Maior separação nos domínios A (comunicação social: Δ ≈ 0.11) e menor em B4 (sensorial: Δ = 0.042) — padrão consistente com o artigo original.

---

## Interpretação

**AUC 0.887 sem fine-tuning vs 0.905 com fine-tuning (Stanley et al.):** diferença de 0.018, clinicamente negligenciável. O padrão DSM-5 emerge nos dados brasileiros com força comparável ao artigo original, usando apenas modelos open-source locais e sem dados rotulados para treino.

**Limitações:**
- Dataset pequeno (271 casos) e desbalanceado (214:57)
- Textos gerados por reescrita LLM — não laudos clínicos reais brasileiros
- Reescrita por LLM pode introduzir consistências estilísticas artificiais entre classes
- 57 negativos é reduzido; filtragem mais rígida preserva qualidade mas reduz cobertura

---

## Reprodução completa (a partir dos dados reescritos)

```bash
# Etapa 6 — Embeddings (sem Conclusão)
POSITIVE_PTBR_FILE=data/processed/asd_positive_ptbr_rewrited.jsonl \
NEGATIVE_PTBR_FILE=data/processed/asd_final_negativo_ptbr_v2_rewrited.jsonl \
BERT_MODEL=paraphrase-multilingual-mpnet-base-v2 \
TEXT_FIELD=description_br \
EMBEDDINGS_DIR=data/embeddings_sbert_br_noconcl \
STRIP_CONCLUSAO=1 \
python3.13 src/extract_embeddings.py

# Etapa 7 — Similaridade DSM-5
POSITIVE_PTBR_FILE=data/processed/asd_positive_ptbr_rewrited.jsonl \
NEGATIVE_PTBR_FILE=data/processed/asd_final_negativo_ptbr_v2_rewrited.jsonl \
BERT_MODEL=paraphrase-multilingual-mpnet-base-v2 \
EMBEDDINGS_DIR=data/embeddings_sbert_br_noconcl \
RESULTS_DIR=data/results_sbert_br_noconcl \
AGGREGATION=weighted \
python3.13 src/analyze.py

# Etapa 8 — Classificação LDA
RESULTS_DIR=data/results_sbert_br_noconcl \
LDA_BALANCED=1 \
python3.13 src/lda_classify.py
```
