# Pipeline de Diagnóstico de Autismo usando Large Language Models

## Visão Geral

Este documento descreve a pipeline completa utilizada no estudo "Large language models deconstruct the clinical intuition behind diagnosing autism" (Stanley et al., 2025, Cell) para diagnóstico de autismo a partir de relatórios clínicos textuais.

---

## 1. COLETA E PREPARAÇÃO DOS DADOS

### 1.1 Fonte dos Dados
- **Local**: Autism Spectrum Disorder Assessment Clinic at CIUSSS-Nord-de-l'Île-de-Montréal
- **Período**: Janeiro/2016 - Dezembro/2019 (4 anos)
- **Região**: Norte de Montreal, Quebec, Canadá (~13.500 nascimentos/ano)
- **População**: Crianças encaminhadas por suspeita de autismo

### 1.2 Composição do Dataset
- **Total de relatórios**: 4.272 relatórios clínicos
- **Total de pacientes**: 1.080 crianças únicas
- **Idade média**: 7.0 anos (desvio padrão: 3.9 anos)
- **Diagnósticos**:
  - Autismo confirmado: 429 pacientes
  - Autismo descartado: 651 pacientes
- **Idioma**: Francês

### 1.3 Tipos de Relatórios

#### Relatórios de Encaminhamento (33%)
- Escritos por profissionais de primeira linha:
  - Médicos generalistas
  - Pediatras
  - Especialistas de programas de intervenção precoce
  - Psico-educadores
  - Educadores especializados
  - Assistentes sociais
  - Fonoaudiólogos

#### Relatórios de Avaliação (67%)
- Escritos por especialistas da clínica:
  - **Psiquiatras infantis** (44% dos relatórios)
  - **Outros profissionais** (56%):
    - Psicólogos
    - Neuropsicólogos
    - Fonoaudiólogos
    - Terapeutas ocupacionais
    - Psico-educadores

### 1.4 Processo de Avaliação Clínica
1. **Entrevista de desenvolvimento**: 1-2 horas com pais e criança
2. **Observação comportamental**: Observação direta da criança
3. **ADOS-2** (Autism Diagnostic Observation Schedule): Quando aplicável
4. **Avaliações suplementares**: Psicologia, neuropsicologia, terapia ocupacional, fonoaudiologia
5. **Observação em ambiente natural**: Escola/creche quando necessário
6. **Diagnóstico por consenso**: Equipe multidisciplinar baseada em critérios DSM-5

**IMPORTANTE**: O diagnóstico final não está contido nos relatórios individuais. Os relatórios são apenas observações descritivas.

---

## 2. PRÉ-PROCESSAMENTO DOS DADOS

### 2.1 Digitalização e OCR

#### Passo 1: Escaneamento
- Relatórios originais: digitados → impressos → escaneados para PDF
- Formato final: PDFs com formatação variável (diferentes fontes, tamanhos, layouts)

#### Passo 2: Extração de Texto (OCR)
- **Ferramenta**: Google Cloud Platform "Document AI" API
- **Objetivo**: Converter PDFs complexos em texto puro
- **Vantagem**: OCR avançado que ignora artefatos visuais e diferenças de formatação
- **Segurança**: Nenhuma informação armazenada em servidores Google

### 2.2 Anonimização e Limpeza

#### Passo 1: Anonimização Manual
- Remoção de informações sensíveis (nomes, datas, etc.)
- Remoção de dados padronizados:
  - Scores do ADOS-2
  - Testes padronizados de psicologia
  - Testes de neuropsicologia
  - Resultados de fonoaudiologia
- **Executado por**: Equipe de pesquisa clínica no local (CIUSSS-NIM)

#### Passo 2: Limpeza de Texto
- Remoção de caracteres especiais repetitivos (asteriscos, traços, cifrões, tils)
- Correção de anomalias do OCR
- **SEM limpeza adicional**:
  - NÃO converter para minúsculas
  - NÃO remover números
  - NÃO remover stop words
  - Manter texto o mais próximo possível do formato original

**Justificativa**: Modelos pré-treinados têm melhor desempenho com texto bruto.

### 2.3 Segmentação em Sentenças

#### Regra de Segmentação
- **Divisão**: Quebrar em cada ponto final (.)
- **Exceção**: Se sentença resultante ≤ 30 caracteres → juntar com sentença anterior
- **Motivo**: Garantir conteúdo semântico suficiente
- **Aplicação**: Apenas títulos, cabeçalhos de seção ou erros de OCR
- **Nenhuma sentença descartada**

#### Estatísticas do Corpus Final
- **Mediana por relatório**:
  - 1.196 palavras
  - 68 sentenças distintas
- **Mediana por sentença**:
  - 15 palavras

---

## 3. ARQUITETURA DO MODELO DE LINGUAGEM

### 3.1 Modelo Base: RoBERTa (FlauBERT)

#### Especificações Técnicas
- **Nome**: FlauBERT (adaptação francesa do RoBERTa)
- **Parâmetros totais**: 138 milhões
- **Camadas**: 12 camadas transformer
- **Atenção**: 12 cabeças de atenção independentes por camada
- **Dimensão de embedding**: 768 dimensões
- **Tamanho de contexto**: 512 tokens

#### Pré-treinamento
- **Corpus**: 12.8 bilhões de tokens
- **Total de sentenças**: ~489 milhões de sentenças únicas
- **Fontes**: Textos gerais em francês + dados multilíngues da internet
- **Objetivo**: Masked Language Modeling (MLM)
  - 15% das palavras são mascaradas
  - Modelo aprende a prever palavras mascaradas

#### Tokenização
- **Tokenizer**: Moses tokenizer (otimizado para francês)
- **Processo**:
  1. Palavras individuais são tokenizadas
  2. Tokens convertidos em vetores densos (embeddings)
  3. Adição de codificações posicionais (ordem das palavras)

### 3.2 Arquitetura Customizada para Interpretabilidade

#### Módulo de Atenção Single-Head

**Objetivo**: Identificar sentenças mais relevantes para diagnóstico de autismo

**Processo**:

1. **Embedding de Sentenças**:
   - Embeddings de palavras → Mean pooling → Embedding de sentença
   - Cada sentença: vetor de 768 dimensões

2. **Mecanismo de Atenção**:
   ```
   K (Key) = X × W_K
   Q (Query) = X × W_Q
   V (Value) = X × W_V

   Attention = softmax(Q × K^T / √d_emb)

   Output = Attention × V
   ```

   Onde:
   - X: matriz de embeddings de sentenças (N_S × 768)
   - N_S: número de sentenças no relatório
   - W_K, W_Q, W_V: matrizes de pesos treináveis (768 × 768)

3. **Agregação em Relatório**:
   - Embedding do relatório = média ponderada dos embeddings de sentenças
   - Pesos = scores de atenção

4. **Classificação Final**:
   - Camada linear fully-connected
   - Sigmoid → probabilidade de autismo
   - Loss: Binary Cross-Entropy

#### Benefícios da Arquitetura
1. **Interpretabilidade nativa**: Matriz de atenção identifica sentenças importantes
2. **Granularidade**: Análise no nível de sentença (não palavra ou relatório completo)
3. **Precisão**: Mantém alta acurácia de classificação

---

## 4. TREINAMENTO (FINE-TUNING)

### 4.1 Configuração de Treinamento

#### Hiperparâmetros
- **Épocas**: 2
- **Batch size**: 8 relatórios
- **Learning rate**: 1×10⁻⁵
- **Otimizador**: AdamW (Adam com weight decay)
- **Comprimento de sentença**: 64 tokens (truncado ou padded)
- **Número de sentenças por relatório**: 64 (truncado ou padded)
- **Padding token**: Para entradas irrelevantes

#### Objetivo de Treinamento
- **Tarefa**: Classificação binária
  - Classe 1: Autismo clinicamente confirmado
  - Classe 0: Autismo inicialmente suspeito mas descartado
- **Função de loss**: Binary Cross-Entropy
- **Treinamento end-to-end**: Todos os parâmetros atualizados simultaneamente
  - Modelo de linguagem pré-treinado
  - Módulo de atenção single-head
  - Camada de classificação final

### 4.2 Validação Cruzada Rigorosa (5-Fold)

#### Protocolo
- **Folds**: 5 divisões independentes
- **Divisão por fold**:
  - Treino: 80% dos relatórios
  - Teste: 20% dos relatórios (nunca vistos)
- **Independência entre pacientes**:
  - Múltiplos relatórios do mesmo paciente → SEMPRE no mesmo conjunto (treino OU teste)
  - Garante que teste seja em pacientes completamente novos

#### Avaliação
- **Métrica primária**: Acurácia de classificação
- **Resultado**: Média das acurácias dos 5 folds
- **Variabilidade**: Desvio padrão entre folds

### 4.3 Otimização de Hiperparâmetros
- **Método**: Grid search
- **Conjunto de validação**: 5% dos relatórios (separado)
- **Parâmetros otimizados**: Learning rate, batch size, número de épocas

### 4.4 Resultados de Performance

#### Modelo Proposto (RoBERTa + Single-Head Attention)
- **Acurácia média**: 79.4% (±0.9%)
- **AUC**: 0.968 (±0.008) na camada 12

#### Baselines de Comparação

**Métodos Tradicionais**:
- Bag of Words + Naive Bayes: 65.4% (±0.9%)
- Bag of Words + Random Forest: 73.1% (±0.8%)
- Doc2Vec: 76.2% (±1.9%)

**Outros Modelos Transformer**:
- Longformer (4096 tokens): Comparável
- Llama 3.1 8B (fine-tuned com LoRA): Comparável
- Gemma 7B (fine-tuned com LoRA): Comparável
- Modelos específicos de domínio (PsychBERT, ClinicalBERT, BioBERT): Performance inferior

**Zero-shot** (sem fine-tuning):
- Gemma 7B: ~chance
- Llama 3.1 8B: ~chance

**Conclusão**: Fine-tuning é ESSENCIAL para criar espaço de embedding autism-aware.

---

## 5. ANÁLISE E INTERPRETABILIDADE

### 5.1 Análise do Espaço de Embedding

#### PCA 2D do Espaço Semântico
- **Input**: Embeddings de sentenças da camada 12 (768 dimensões)
- **Output**: Projeção 2D via PCA
- **Resultado**: Separação clara entre sentenças de relatórios com/sem autismo
- **Interpretação**: Modelo aprendeu espaço semântico autism-aware

#### Análise Layer-by-Layer
- **Objetivo**: Entender fluxo de informação através das camadas
- **Método**:
  1. Extrair embeddings de cada camada (1-12)
  2. Agregar em embedding de relatório (mean pooling)
  3. Treinar classificador linear (regressão logística) por camada
  4. Avaliar AUC em teste para cada camada

- **Resultados**:
  - Camada 1: AUC = 0.746 (±0.014)
  - Camada 6: AUC = 0.866 (±0.014)
  - Camada 12: AUC = 0.968 (±0.008)

- **Conclusão**: Informação relevante para autismo é progressivamente extraída e refinada através das camadas.

### 5.2 Identificação de Sentenças Críticas

#### Extração de Sentenças Mais Importantes
- **Regra**: Sentença com maior score de atenção total
- **Cálculo**: Para cada sentença j, somar atenção de todas outras sentenças i
  ```
  max_j Σ(i=1 to N_S) A[i,j]
  ```

#### Análise de Frequência de Palavras
- **Método**: Para sentenças mais importantes:
  1. Contar ocorrências de cada palavra
  2. Calcular razão: freq(palavra em autismo) / freq(palavra em não-autismo)

- **Palavras Mais Discriminativas para Autismo**:
  - **Comportamentos repetitivos/estereotipados**:
    - "flapping": 21.5× mais frequente
    - "fingers" (dedos): ~20× mais frequente
    - "mannerisms" (maneirismos): ~13× mais frequente

  - **Fala/vocalização**:
    - "echolalia": 14.1× mais frequente
    - "vocalizations": 12.2× mais frequente
    - "immediate" (ecolalia imediata): ~10× mais frequente

  - **Interesses especiais**:
    - "letters" (letras): 24.1× mais frequente
    - "numbers" (números): 16.8× mais frequente
    - "alphabet" (alfabeto): 14.0× mais frequente
    - "songs" (músicas): ~13× mais frequente

  - **Processamento sensorial**:
    - "deferred" (diferido): ~17× mais frequente

### 5.3 Comparação com Critérios DSM-5

#### Critérios DSM-5 para Autismo

**Categoria A: Déficits em Comunicação e Interação Social**
- **A1**: Déficits em reciprocidade socioemocional
- **A2**: Déficits em comportamentos comunicativos não-verbais usados para interação social
- **A3**: Déficits em desenvolver, manter e compreender relacionamentos

**Categoria B: Padrões Restritos e Repetitivos de Comportamento**
- **B1**: Movimentos, uso de objetos ou fala estereotipados ou repetitivos
- **B2**: Insistência em mesmice, adesão inflexível a rotinas ou padrões ritualizados
- **B3**: Interesses altamente restritos e fixados, anormais em intensidade ou foco
- **B4**: Hiper ou hiporreatividade a input sensorial ou interesse incomum em aspectos sensoriais

#### Metodologia de Comparação

**Passo 1: Embedding dos Critérios DSM-5**
- Passar cada descrição de critério pelo modelo fine-tuned
- Gerar embedding de sentença (768 dimensões) para cada critério

**Passo 2: Visualização no Espaço 2D (PCA)**
- Projetar embeddings dos critérios no mesmo espaço PCA das sentenças
- **Observação**:
  - A1, A2, A3, B2: Agrupados na região não-autismo
  - B1, B3, B4: Dispersos na região autismo

**Passo 3: Similaridade Cosseno**
- **Definição**: Mede similaridade semântica entre dois embeddings
  ```
  cos(θ) = (b · c) / (||b|| ||c||)
  ```
  - -1: Significados opostos
  - 0: Sem relação
  - +1: Significados idênticos

- **Cálculo**: Para cada relatório, calcular similaridade cosseno entre:
  - Cada critério DSM-5 (7 valores)
  - Sentença mais importante do relatório

- **Resultado**: Cada relatório tem 7 scores de similaridade

**Passo 4: Análise Discriminante Linear (LDA)**
- **Input**: 7 similaridades cosseno por relatório
- **Output**: Predição de diagnóstico
- **Performance**: AUC = 0.905 (±0.013)
- **Controle negativo** (sentença aleatória): AUC = 0.676 (±0.021)

**Passo 5: Correlação com Scores LDA**
- LDA scores: Combinação linear que maximiza discriminação entre grupos
- Correlacionar cada critério DSM-5 com LDA scores
- **Resultado** (correlação positiva = associação com autismo):
  - **B1** (movimentos/fala repetitivos): Alta correlação positiva
  - **B3** (interesses restritos): Alta correlação positiva
  - **B4** (reatividade sensorial): Alta correlação positiva
  - **A1, A2, A3** (déficits sociais): Correlação próxima de zero ou negativa
  - **B2** (insistência em mesmice): Correlação próxima de zero

### 5.4 Controles Negativos

#### Controle 1: Rótulos Aleatórios
- Fine-tuning com diagnósticos aleatórios
- **Resultado**: Sem estrutura no espaço de embedding
- **Comparação DSM-5**: Similaridades não discriminam autismo

#### Controle 2: Predição de Idade
- Fine-tuning para prever faixa etária (ao invés de autismo)
- **Resultado**: Espaço de embedding age-specific, mas NÃO autism-aware
- **Comparação DSM-5**: Similaridades não discriminam autismo

**Conclusão dos controles**: B1, B3, B4 são específicos para diagnóstico de autismo, não características gerais do dataset.

---

## 6. PRINCIPAIS ACHADOS CLÍNICOS

### 6.1 Importância Relativa dos Critérios DSM-5

#### Critérios Mais Discriminativos (Predizem AUTISMO)
1. **B1 - Comportamentos estereotipados e repetitivos**
   - Movimentos repetitivos (flapping, maneirismos)
   - Fala repetitiva (ecolalia, vocalizações imediatas)
   - Uso repetitivo de objetos

2. **B3 - Interesses restritos e fixados**
   - Interesse anormal por letras, números, alfabeto
   - Fixação em músicas, padrões visuais
   - Intensidade ou foco anormal

3. **B4 - Reatividade sensorial atípica**
   - Hiper ou hiporreatividade a estímulos
   - Interesse incomum em aspectos sensoriais

#### Critérios Menos Discriminativos (NÃO específicos para autismo)
- **A1, A2, A3 - Déficits sociais**: Não específicos, aparecem em múltiplas condições
- **B2 - Insistência em mesmice**: Redundante com outros critérios

### 6.2 Implicações para Diagnóstico

#### Desbalanceamento Atual no DSM-5
- **Requerido para diagnóstico**:
  - 3/3 critérios sociais (A1, A2, A3) - OBRIGATÓRIO
  - 2/4 critérios comportamentais (B1-B4) - OPCIONAL

- **Problema**: Forte peso em critérios sociais que são MENOS específicos

#### Sugestões do Estudo
1. **Revisar peso dos critérios**: Comportamentos repetitivos e sensoriais são mais específicos
2. **Focar em comportamentos positivos**: Presença de comportamentos específicos (não ausência)
3. **Maior ênfase em B1, B3, B4**: Mais fáceis de observar, mais consistentes, mais específicos

### 6.3 Alinhamento com Modelo de Funcionamento Perceptual Aumentado
- Achados consistentes com Enhanced Perceptual Functioning (EPF) model
- Contraste com foco tradicional em déficits de "theory of mind"
- Sugere que características perceptuais/cognitivas são mais centrais que sociais

---

## 7. PIPELINE DE IMPLEMENTAÇÃO PARA PORTUGUÊS

### 7.1 Adaptações Necessárias

#### Modelo de Linguagem Base
- **Opção 1**: BERTimbau (BERT português brasileiro)
  - 110M parâmetros
  - Pré-treinado em corpus brasileiro (brWaC)

- **Opção 2**: PTT5 (Portuguese T5)
  - Versões: Base (220M), Large (770M)
  - Pré-treinado em corpus multilíngue com português

- **Opção 3**: Llama 2/3 Portuguese fine-tuned
  - Versões maiores disponíveis
  - Requer LoRA para treino eficiente

#### Tokenização
- Usar tokenizer específico para português
- WordPiece ou SentencePiece otimizado para PT-BR

### 7.2 Coleta de Dados

#### Requisitos Mínimos
- ~4.000 relatórios clínicos
- ~1.000 pacientes únicos
- Múltiplas avaliações por paciente
- Diagnóstico final consensual por equipe multidisciplinar

#### Formato Ideal dos Relatórios
- **Conteúdo**:
  - Observações comportamentais qualitativas
  - História do desenvolvimento
  - Observações de interação clínica
  - Descrições de comportamentos específicos

- **Excluir dos relatórios de treino**:
  - Scores padronizados (ADOS-2, testes psicológicos)
  - Diagnóstico final
  - Informações que "entregam" o diagnóstico

#### Fontes Possíveis
- Clínicas especializadas em autismo
- Serviços públicos de saúde
- Hospitais universitários
- Centros de referência em TEA

### 7.3 Pipeline de Pré-processamento para PT-BR

#### Etapa 1: Digitalização
```
PDFs → OCR (Tesseract PT-BR ou Google Cloud Vision) → Texto bruto
```

#### Etapa 2: Anonimização
- Remover identificadores pessoais
- Remover datas específicas
- Remover nomes de locais específicos
- Remover scores de testes padronizados
- **Manter**: Descrições qualitativas completas

#### Etapa 3: Limpeza Mínima
```python
# Exemplo de limpeza
import re

def clean_text(text):
    # Remover caracteres especiais repetitivos
    text = re.sub(r'[*\-$~]{3,}', '', text)
    # Manter números, pontuação, acentos
    # NÃO converter para minúsculas
    # NÃO remover stop words
    return text
```

#### Etapa 4: Segmentação em Sentenças
```python
def segment_sentences(text):
    sentences = text.split('.')
    cleaned_sentences = []

    for i, sent in enumerate(sentences):
        sent = sent.strip()
        # Se sentença muito curta, juntar com anterior
        if len(sent) <= 30 and i > 0:
            cleaned_sentences[-1] += '. ' + sent
        else:
            cleaned_sentences.append(sent)

    return cleaned_sentences
```

### 7.4 Configuração de Treinamento para PT-BR

#### Hardware Recomendado
- **GPU**: Mínimo 1x A100 (40GB) ou 2x V100 (32GB)
- **RAM**: 64GB+
- **Armazenamento**: 100GB+ para modelos e dados

#### Hiperparâmetros Iniciais (ajustar via grid search)
```python
HYPERPARAMETERS = {
    'model_name': 'neuralmind/bert-base-portuguese-cased',  # BERTimbau
    'max_length': 64,  # tokens por sentença
    'max_sentences': 64,  # sentenças por relatório
    'embedding_dim': 768,
    'batch_size': 8,
    'learning_rate': 1e-5,
    'epochs': 2,
    'optimizer': 'AdamW',
    'weight_decay': 0.01,
    'warmup_steps': 500,
    'num_folds': 5
}
```

#### Estrutura de Código
```python
# Pseudocódigo da arquitetura

class AutismClassifier(nn.Module):
    def __init__(self):
        self.encoder = BERTimbau.from_pretrained(...)
        self.attention = SingleHeadAttention(dim=768)
        self.classifier = nn.Linear(768, 1)

    def forward(self, sentences):
        # 1. Encode cada sentença
        sentence_embeddings = []
        for sent in sentences:
            tokens = tokenizer(sent)
            output = self.encoder(tokens)
            sent_emb = output.mean(dim=1)  # Mean pooling
            sentence_embeddings.append(sent_emb)

        # 2. Attention sobre sentenças
        attended_report = self.attention(sentence_embeddings)

        # 3. Classificação
        logits = self.classifier(attended_report)
        return torch.sigmoid(logits)
```

### 7.5 Validação e Análise

#### Métricas de Avaliação
- Acurácia
- F1-Score
- AUC-ROC
- Sensibilidade (recall)
- Especificidade
- Matriz de confusão

#### Análise de Interpretabilidade
1. **Extração de sentenças importantes**
2. **Análise de frequência de termos**
3. **Comparação com DSM-5 em português**
4. **Visualização PCA do espaço de embedding**
5. **Análise layer-by-layer**

### 7.6 Considerações Éticas e Regulatórias

#### Aprovação Ética
- Comitê de Ética em Pesquisa (CEP)
- Termo de Consentimento (quando aplicável)
- Anonimização rigorosa

#### LGPD (Lei Geral de Proteção de Dados)
- Dados de saúde = dados sensíveis
- Base legal: pesquisa científica
- Medidas de segurança adequadas
- Não reutilização para outros fins

#### Armazenamento Seguro
- Criptografia em repouso e em trânsito
- Acesso restrito e auditado
- Ambiente computacional isolado
- Sem backup em nuvem pública

---

## 8. CHECKLIST DE IMPLEMENTAÇÃO

### Fase 1: Preparação (2-4 semanas)
- [ ] Aprovação do Comitê de Ética
- [ ] Identificação de fonte de dados
- [ ] Acordo de colaboração com clínica
- [ ] Setup de infraestrutura computacional
- [ ] Instalação de dependências

### Fase 2: Coleta de Dados (2-6 meses)
- [ ] Coleta de relatórios físicos
- [ ] Escaneamento para PDF
- [ ] OCR e extração de texto
- [ ] Anonimização manual
- [ ] Verificação de qualidade

### Fase 3: Pré-processamento (2-3 semanas)
- [ ] Limpeza de texto
- [ ] Segmentação em sentenças
- [ ] Validação de formato
- [ ] Split treino/validação/teste
- [ ] Verificação de independência entre pacientes

### Fase 4: Modelagem (4-6 semanas)
- [ ] Seleção de modelo base português
- [ ] Implementação da arquitetura
- [ ] Grid search de hiperparâmetros
- [ ] Treinamento com cross-validation
- [ ] Avaliação de performance

### Fase 5: Análise (3-4 semanas)
- [ ] Extração de sentenças importantes
- [ ] Análise de frequência de termos
- [ ] Visualização do espaço de embedding
- [ ] Comparação com DSM-5
- [ ] Análise discriminante linear

### Fase 6: Validação (2-3 semanas)
- [ ] Testes com dados hold-out
- [ ] Análise de casos específicos
- [ ] Validação clínica com especialistas
- [ ] Controles negativos
- [ ] Análise de robustez

### Fase 7: Documentação (2-3 semanas)
- [ ] Documentação de código
- [ ] Relatório de metodologia
- [ ] Análise estatística completa
- [ ] Preparação de manuscrito
- [ ] Disponibilização de código (se permitido)

---

## 9. DEPENDÊNCIAS E FERRAMENTAS

### Python Libraries
```
# requirements.txt
python==3.10.4
torch==2.4.0
transformers==4.44.2
numpy==1.26.4
pandas==2.2.2
scikit-learn==1.5.2
matplotlib==3.5.2
seaborn==0.11.0
sentencepiece==0.1.99
```

### Modelos Pré-treinados (PT-BR)
```python
# BERTimbau
"neuralmind/bert-base-portuguese-cased"
"neuralmind/bert-large-portuguese-cased"

# mBERT (multilíngue, inclui PT)
"bert-base-multilingual-cased"

# XLM-RoBERTa
"xlm-roberta-base"
"xlm-roberta-large"
```

### Ferramentas de OCR
- Tesseract com dados PT-BR
- Google Cloud Vision API
- Azure Computer Vision
- AWS Textract

---

## 10. REFERÊNCIAS TÉCNICAS

### Papers Fundamentais
1. **RoBERTa**: Liu et al. (2019) - "RoBERTa: A Robustly Optimized BERT Pretraining Approach"
2. **BERT**: Devlin et al. (2019) - "BERT: Pre-training of Deep Bidirectional Transformers"
3. **Attention**: Vaswani et al. (2017) - "Attention is All you Need"
4. **FlauBERT**: Le et al. (2020) - "FlauBERT: Unsupervised Language Model Pre-training for French"

### Código Base
- Hugging Face Transformers: https://github.com/huggingface/transformers
- Código original do estudo: https://github.com/dblabsmcgill-mila/NLP-ASD

---

## 11. PRÓXIMOS PASSOS SUGERIDOS

### Imediato
1. Revisar pipeline com equipe clínica
2. Identificar fonte de dados no Brasil
3. Preparar protocolo de ética
4. Setup de ambiente computacional

### Curto Prazo (1-3 meses)
1. Coletar e preparar dataset piloto (~500 relatórios)
2. Testar pipeline de pré-processamento
3. Experimentos iniciais com modelo pequeno
4. Validação de viabilidade

### Médio Prazo (3-6 meses)
1. Coleta completa do dataset
2. Treinamento do modelo completo
3. Análise de interpretabilidade
4. Validação com especialistas

### Longo Prazo (6-12 meses)
1. Refinamento do modelo
2. Análise comparativa com DSM-5 em PT-BR
3. Publicação de resultados
4. Possível ferramenta de apoio clínico

---

**Documento criado por**: Claude Code (Anthropic)
**Data**: 2025-12-03
**Baseado em**: Stanley et al., 2025, Cell 188, 2235–2248
