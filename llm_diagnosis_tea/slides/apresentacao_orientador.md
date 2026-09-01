---
marp: true
paginate: true
size: 16:9
footer: 'ICe-UFRN · Diagnóstico de TEA via LLMs'
style: |
  :root {
    --accent: #0b5563;
    --accent-soft: #f2f6f7;
    --ink: #1c2b2e;
    --muted: #5b6b6e;
  }
  section {
    font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    font-size: 26px;
    color: var(--ink);
    padding: 56px 68px 72px;
    line-height: 1.45;
  }
  h1 {
    color: var(--accent);
    font-size: 40px;
    border-bottom: 3px solid var(--accent);
    padding-bottom: .25em;
    margin-bottom: .6em;
  }
  h2 {
    color: var(--accent);
    font-size: 30px;
    font-weight: 600;
  }
  h3 { color: var(--muted); font-size: 24px; font-weight: 600; }
  strong { color: var(--accent); }
  a { color: var(--accent); }
  table {
    border-collapse: collapse;
    font-size: 19px;
    width: 100%;
  }
  th {
    background: var(--accent);
    color: #fff;
    text-align: left;
    padding: 6px 10px;
  }
  td { padding: 6px 10px; border-bottom: 1px solid #d9e2e3; }
  tr:nth-child(even) td { background: var(--accent-soft); }
  blockquote {
    border-left: 4px solid var(--accent);
    color: var(--muted);
    padding-left: .8em;
    font-style: normal;
  }
  code {
    background: var(--accent-soft);
    color: var(--accent);
    padding: 1px 5px;
    border-radius: 4px;
    font-size: .9em;
  }
  small { color: var(--muted); font-size: 16px; }
  section::after {
    color: var(--muted);
    font-size: 14px;
  }
  footer { color: var(--muted); font-size: 14px; }
  section.lead {
    justify-content: center;
    text-align: left;
  }
  section.lead h1 {
    font-size: 44px;
    border-bottom: 4px solid var(--accent);
  }
  section.lead h2 {
    color: var(--muted);
    font-weight: 500;
    font-size: 26px;
  }
---

<!-- _class: lead -->
<!-- _paginate: false -->
<!-- _footer: '' -->

# Reprodução da metodologia de Stanley et al. (2025) em contexto brasileiro

## Deconstruindo a intuição clínica no diagnóstico de TEA com modelos de linguagem — sem fine-tuning

<br>

**Giovani Ângelo**  ·  Orientador: Prof. Rodrigo

Instituto do Cérebro — Universidade Federal do Rio Grande do Norte (ICe-UFRN)

31 de agosto de 2026

<br>

<small>Referência: Stanley, J. et al. <em>Large language models deconstruct the clinical intuition behind diagnosing autism.</em> Cell 188, 2235–2248 (2025).</small>

---

# Contexto e motivação

- **TEA** é definido por critérios do **DSM-5**: déficits de comunicação social (A1–A3) e comportamentos repetitivos e restritos (B1–B4)
- Biomarcadores genéticos e neuroimagem têm acurácia limitada (~60–70%) no nível individual → o diagnóstico segue **baseado na avaliação clínica**, registrada em **laudos textuais de formato livre**
- Essa **intuição clínica** raramente é quantificada de forma sistemática

<br>

**Stanley et al. (2025), Cell** — mostraram que LLMs aplicados a 4.272 laudos (francês, Montreal) recuperam o diagnóstico com **AUC 0,90** e revelam **quais critérios DSM-5 mais pesam** na decisão

<br>

> **Pergunta deste trabalho:** o mesmo padrão DSM-5 emerge em laudos no **estilo clínico brasileiro**, usando apenas modelos **open-source locais** e **sem fine-tuning**?

---

# Objetivo

Reproduzir o pipeline interpretável de Stanley et al. em laudos no **estilo clínico brasileiro** e verificar se os critérios **DSM-5 discriminam TEA+ de TEA−** com força comparável — **sem treinar nenhum modelo**.

**Diferenças em relação ao artigo original:**

| Aspecto | Stanley et al. (2025) | Este trabalho |
|---|---|---|
| Modelo de representação | BERT com **fine-tuning** | **SBERT** multilingual pré-treinado, sem ajuste |
| Dados | 4.272 laudos reais (francês) | 271 casos, base pública reescrita em estilo BR |
| Modelos auxiliares | — | open-source local: qwen2.5:14b, llama3.2, aya |
| Supervisão | rótulos para treino do modelo | nenhum rótulo no treino do representador |

**Por que não fazer fine-tuning:** dataset pequeno → sobreajuste; queremos medir o sinal DSM-5 já presente no espaço semântico pré-treinado.

---

# Visão geral do pipeline

<style scoped>
.flow { display:flex; align-items:stretch; gap:8px; flex-wrap:wrap; margin:.4em 0 1em; }
.flow .box { flex:1; min-width:150px; background:#f2f6f7; border:1px solid #0b5563;
  border-left:5px solid #0b5563; border-radius:6px; padding:10px 12px; font-size:17px; }
.flow .box b { color:#0b5563; display:block; font-size:18px; margin-bottom:3px; }
.lane-title { color:#5b6b6e; font-weight:600; font-size:19px; margin:.2em 0; }
</style>

<div class="lane-title">1 · Construção da base &nbsp;—&nbsp; dados públicos → laudos em estilo brasileiro</div>

<div class="flow">
  <div class="box"><b>Fonte</b>NCBI Open-Patients — 180.142 relatos clínicos (inglês)</div>
  <div class="box"><b>Seleção por contexto</b>LLM classifica: TEA confirmado (+) · TEA investigado e descartado (−)</div>
  <div class="box"><b>Tradução</b>Inglês → português</div>
  <div class="box"><b>Reescrita</b>Estilo de laudo clínico brasileiro (few-shot com laudos reais)</div>
  <div class="box"><b>Base final</b>271 laudos — 214 TEA+ / 57 TEA−</div>
</div>

<div class="lane-title">2 · Experimentos &nbsp;—&nbsp; do texto ao diagnóstico, de forma interpretável</div>

<div class="flow">
  <div class="box"><b>Embeddings</b>SBERT multilingual, por sentença · seção de Conclusão removida</div>
  <div class="box"><b>Similaridade DSM-5</b>Coseno de cada sentença com os 7 critérios (A1–A3, B1–B4) → 7 features/laudo</div>
  <div class="box"><b>Classificação</b>LDA · 5-fold CV · reamostragem balanceada (RUS)</div>
  <div class="box"><b>Saída</b>AUC-ROC + peso de cada critério DSM-5</div>
</div>

<small>Etapas de curadoria intermediária (limpeza, deduplicação, filtros sucessivos de negativos) omitidas nesta visão.</small>

---

<!-- _class: lead -->
<!-- _paginate: false -->

# 1 · Base de dados

### Fonte → seleção por contexto → tradução → reescrita em estilo brasileiro

---

# Fonte dos dados

**NCBI Open-Patients** — dataset público (HuggingFace `ncbi/Open-Patients`)

- **180.142** descrições de pacientes / relatos de caso, em **inglês**
- Domínio médico amplo — **não** é específico de TEA
- Compilado de literatura biomédica e casos clínicos abertos

**Por que essa base**

- Pública e sem dado identificável de paciente → sem entrave ético para experimentação
- Volume grande o bastante para garimpar casos de avaliação de TEA
- Serve de **matéria-prima**; o estilo brasileiro é construído nas etapas seguintes

---

# Seleção por contexto

Objetivo: obter dois grupos no **mesmo contexto clínico** (uma avaliação de TEA), diferindo apenas no **desfecho**.

| Grupo | Critério | N |
|---|---|---|
| **TEA+** | diagnóstico de TEA **confirmado** como condição principal do relato | 214 |
| **TEA−** | TEA foi **investigado e descartado**; o texto traz observações do fenótipo (contato visual, interação, estereotipias, ecolalia, sensorial) | 57 |

**Por que selecionar pelo contexto, e não casos aleatórios**

- Negativos genéricos (fratura, infecção...) fariam o classificador separar por **assunto**, não por diagnóstico
- Exigir que TEA tenha sido cogitado torna a tarefa **clinicamente significativa**: distinguir quem tem de quem foi avaliado e não tem

<small>Classificação feita por LLM (qwen2.5:14b); filtros sucessivos de curadoria omitidos aqui.</small>

---

# Tradução

**Inglês → português** — modelo `aya` (open-source, local)

- Traduz a descrição do caso e o raciocínio clínico associado
- Gera o campo `description_ptbr`
- Etapa **necessária antes da reescrita**: a reescrita em estilo de laudo opera sobre texto já em português

---

# Reescrita em estilo de laudo brasileiro

**Problema:** relatos do Open-Patients são *case reports* internacionais — não têm a forma nem o vocabulário de um **laudo brasileiro** (demanda, história do desenvolvimento, avaliação multiprofissional, conclusão).

**Reescrita com `qwen2.5:14b`**, guiada por *few-shot* com **laudos reais brasileiros** (3 de TEA confirmado, 2 de TEA descartado). Mesma terminologia nos dois lados (flappings, estereotipias, comunicação social, processamento sensorial); muda a **qualificação**:

| TEA+ | TEA− |
|---|---|
| persistente, **generalizado** a vários contextos, pervasivo | **situacional** (só em excitação/frustração), **interrompível** (cessa com redirecionamento), **secundário** (TDAH, ansiedade, atraso de linguagem) |

**Ponto-chave:** as classes diferem pela **qualificação** do comportamento, não pela presença dele → o classificador precisa captar nuance clínica. Saída: `description_br` (214 + 57 laudos).

---

<!-- _class: lead -->
<!-- _paginate: false -->

# 2 · Experimentos

### Embeddings → similaridade com DSM-5 → classificação LDA → interpretação

---

# Extração de embeddings

**Modelo:** SBERT `paraphrase-multilingual-mpnet-base-v2` — 768 dimensões, pré-treinado, **sem ajuste**

- Cada laudo é segmentado em **sentenças**; o embedding é calculado **por sentença**
  - permite, depois, medir cada sentença contra cada critério DSM-5
- **Controle de viés — a seção de Conclusão é removida antes do embedding**
  - a Conclusão diz o diagnóstico em texto claro ("TEA confirmado" / "descartado")
  - mantê-la → o classificador acerta pela **etiqueta**, não pelo conteúdo clínico
  - efeito medido: **AUC 0,965 → 0,887** ao remover a Conclusão

---

# Similaridade com os critérios DSM-5

Os **7 critérios** do DSM-5 redigidos em português — domínio A (social): A1–A3 · domínio B (repetitivo/restrito): B1–B4

- Para cada **sentença**, calcula-se a similaridade de cosseno com cada um dos 7 critérios
- Agregação por laudo — **ponderada**: o peso de cada sentença é a sua maior similaridade com qualquer critério
  - sentenças clinicamente mais relevantes contribuem mais
- Resultado: **7 valores por laudo** → matriz **271 × 7**, entrada do classificador

---

# Classificação

**LDA** (Linear Discriminant Analysis) sobre a matriz 271 × 7 — mesmo classificador do artigo; dá um **coeficiente por critério** → interpretável

**Validação:** 5-fold cross-validation estratificado · métricas: AUC-ROC, acurácia, sensibilidade, especificidade

**Desbalanceamento 214 : 57 — tratado de duas formas**

| Abordagem | Como |
|---|---|
| Priors balanceados | LDA com prior 0,5 / 0,5 |
| Reamostragem (RUS) | 500 iterações: sorteia 57 TEA+ → conjunto 57 : 57 → 5-fold CV; distribui as métricas |

---

# Análises complementares

- **PCA + t-SNE** do espaço de embeddings — visualizar a separação TEA+ / TEA−
- **TF-IDF diferencial** e **frequência de palavras diferencial** — termos mais associados a cada classe
  - também usado para **detectar artefatos** de vocabulário introduzidos pela reescrita

---

<!-- _class: lead -->
<!-- _paginate: false -->

# 3 · Resultados

### Desempenho da classificação · critérios DSM-5 · comparação com o artigo

---

# Evolução das configurações testadas

| Representação | Neg | Texto | Conclusão | AUC-ROC |
|---|---|---|---|---|
| BERTimbau + média | 231 | traduzido | inclusa | 0,656 ± 0,049 |
| SBERT + ponderada | 231 | traduzido | inclusa | 0,699 ± 0,049 |
| SBERT + ponderada | 57 | traduzido | inclusa | 0,604 ± 0,066 |
| SBERT + ponderada | 57 | **reescrito** | inclusa | 0,965 ± 0,040 ⚠️ inflado |
| **SBERT + ponderada** | **57** | **reescrito** | **removida** | **0,887 ± 0,056** ✅ |

- Trocar BERTimbau → SBERT e usar o texto **reescrito** melhora a separação
- AUC 0,965 era **artefato**: a Conclusão entregava o rótulo → removê-la corrige para **0,887**

---

# Pipeline final — desempenho

| Métrica | 5-fold CV (priors 0,5/0,5) | RUS — 500 reamostragens |
|---|---|---|
| **AUC-ROC** | **0,887 ± 0,056** | **0,874 ± 0,022** |
| Acurácia | 0,849 ± 0,029 | 0,799 ± 0,026 |
| Sensibilidade | 0,883 ± 0,041 | 0,846 ± 0,041 |
| Especificidade | 0,720 ± 0,098 | 0,752 ± 0,028 |

- As duas estratégias de desbalanceamento **concordam** (AUC ≈ 0,88); a RUS tem desvio menor
- **Stanley et al. (com fine-tuning): AUC 0,905** → diferença de ~0,02, sem treinar nenhum modelo

---

# Distribuição das métricas — 500 reamostragens (RUS)

![w:1000](img/lda_results_rus.png)

Histograma de AUC entre as 500 iterações · boxplot das quatro métricas · coeficientes LDA por critério DSM-5. AUC concentrado em torno de **0,87–0,88**, próximo da linha do artigo (0,905).

---

# Similaridade por critério DSM-5

| Critério | TEA+ | TEA− | Δ |
|---|---|---|---|
| A1 · reciprocidade socioemocional | 0,319 | 0,213 | **+0,106** |
| A2 · comunicação não verbal | 0,358 | 0,251 | **+0,107** |
| A3 · relacionamentos | 0,329 | 0,214 | **+0,115** |
| B1 · estereotipias / ecolalia | 0,360 | 0,281 | +0,079 |
| B2 · insistência em rotinas | 0,235 | 0,152 | +0,084 |
| B3 · interesses restritos | 0,313 | 0,220 | +0,092 |
| B4 · processamento sensorial | 0,328 | 0,286 | +0,042 |

- **Todos os 7 critérios** discriminam TEA+ > TEA−
- Maior separação no **domínio social (A, Δ ≈ 0,11)**, menor no **sensorial (B4, Δ = 0,04)** — mesmo padrão qualitativo do artigo original

---

# Similaridade por critério DSM-5 — visualização

![w:1000](img/dsm5_similarity.png)

Similaridade média de cosseno com cada critério, por classe. As barras de TEA+ ficam acima das de TEA− nos sete critérios; o intervalo entre elas é o Δ da tabela anterior.

---

# Visualização do espaço semântico

![w:1000](img/pca_tsne.png)

PCA e t-SNE dos embeddings de laudo — TEA+ e TEA− formam regiões separáveis, com zona de sobreposição compatível com o AUC de 0,88.

---

# Limitações

- **Dataset pequeno e desbalanceado** — 271 laudos (214 : 57), contra 4.272 do artigo
- **Os textos são reescrita por LLM, não laudos clínicos reais brasileiros**
- **Artefato de vocabulário da reescrita:** termos como *demanda* (107 × 0), *persistentes* (54 × 0), *estereotipias* (34 × 0), *flappings* (25 × 0) aparecem centenas de vezes em TEA+ e **zero** em TEA−
  - parte do AUC mede **estilo de escrita**, não apenas conteúdo clínico
- Filtragem rígida de negativos preserva qualidade mas **reduz a cobertura** (só 57 casos)
- **Sem validação por especialista clínico** até aqui

---

# Próximos passos

- **Validar com laudos clínicos reais do ICe** — elimina o artefato de vocabulário e testa o pipeline no dado-alvo
- **Ampliar os casos TEA−** (nova fonte / coleta) para reduzir o desbalanceamento
- **Neutralizar o vocabulário injetado** pela reescrita antes do embedding e medir o AUC residual
- **Validação clínica** com a equipe multidisciplinar (concordância com a saliência DSM-5 do modelo)
- Testar outros representadores (LaBSE, BERTimbau-large) e agregação por atenção

---

# Conclusão

- Pipeline **interpretável** de Stanley et al. reproduzido em contexto brasileiro **sem fine-tuning**, só com modelos open-source locais
- **AUC 0,887** (5-fold) / **0,874** (RUS) — a ~0,02 do artigo com fine-tuning (0,905)
- **O padrão DSM-5 emerge:** os 7 critérios discriminam TEA+ de TEA−, com o **domínio social** mais forte e o **sensorial** mais fraco — mesmo perfil qualitativo do artigo
- **Ressalva:** resultado obtido sobre textos reescritos; a validação com **laudos reais** é o passo decisivo
