"""
Reescreve laudos traduzidos no estilo clínico brasileiro.
Entrada : asd_positive_ptbr.jsonl e asd_final_negativo_ptbr.jsonl
Saída   : asd_positive_ptbr_rewrited.jsonl e asd_final_negativo_ptbr_rewrited.jsonl
"""

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

OLLAMA_URL    = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "qwen2.5:14b")
WORKERS       = int(os.getenv("REWRITE_WORKERS", "2"))
MAX_RECORDS   = int(os.getenv("MAX_RECORDS", "0"))  # 0 = sem limite
REAL_DATA_DIR = BASE_DIR / "real_data"

# (input_path, output_path, label)
PAIRS = [
    (
        BASE_DIR / os.getenv("POSITIVE_PTBR_FILE", "data/processed/asd_positive_ptbr.jsonl"),
        BASE_DIR / "data/processed/asd_positive_ptbr_rewrited.jsonl",
        "positivo",
    ),
    (
        BASE_DIR / os.getenv("NEGATIVE_PTBR_FILE", "data/processed/asd_final_negativo_ptbr_v2.jsonl"),
        BASE_DIR / "data/processed/asd_final_negativo_ptbr_rewrited.jsonl",
        "negativo",
    ),
]

# ---------------------------------------------------------------------------
# Exemplos few-shot — TEA POSITIVO (baseados nos laudos reais de real_data/)
# ---------------------------------------------------------------------------
STYLE_EXAMPLES_POS = """
EXEMPLO 1 — Relatório médico pediátrico:
"Atendi a criança de 10 anos, acompanhada da família, com quadro de atraso no \
desenvolvimento e inabilidades sociais. Apresenta evidentes déficits da comunicação \
social, discrepantes ao seu nível cognitivo. Emite muitos flappings e estereotipia de \
linguagem e motora enquanto brinca, movimento de pêndulo com as mãos nos ouvidos, \
seletividade alimentar extrema, assiste desenhos repetitivamente, pula e grita quando \
está feliz. Os padrões clínicos significativos persistentes na comunicação social e nas \
interações sociais e os padrões restritos e repetitivos de comportamento, interesse e \
atividade determinam o diagnóstico de Transtorno do Desenvolvimento — Transtorno do \
Espectro Autista (CID.10: F84) CID.11:6A02.2."

EXEMPLO 2 — Laudo neuropsicológico estruturado:
"I. IDENTIFICAÇÃO
Finalidade: Avaliação Neuropsicológica para investigação de perfil de funcionamento \
cognitivo e comportamental sob suspeitas de Transtorno do Espectro Autista (TEA).

II. DESCRIÇÃO DA DEMANDA
O examinando foi encaminhado à avaliação neuropsicológica motivada pela necessidade \
de investigar o funcionamento neuropsicológico, considerando as dificuldades que \
apresenta, com ênfase na sensibilidade sensorial, interação social, comunicação \
implícita e desatenção.

III. ACHADOS CLÍNICOS
Quanto às funções executivas, apresentou alterações na memória operacional, \
interferindo diretamente nos resultados dos testes e controle inibitório, apresentou \
dificuldades na flexibilidade cognitiva. Com relação às habilidades sociais, mostrou \
um repertório global inferior ao esperado para sua idade, assim como nas habilidades \
de conversação assertiva, na expressão do sentimento positivo e desenvoltura social.

Conclusão
O perfil cognitivo e psicológico apresentado mostrou-se compatível com a hipótese \
diagnóstica de TEA (F84), sendo recomendado acompanhamento clínico, psicoterapia \
cognitivo-comportamental e psicopedagogia."

EXEMPLO 3 — Atestado médico conciso:
"Atesto que o paciente está em seguimento neurológico por atraso do desenvolvimento \
de linguagem, comportamento estereotipado e repetitivo, dificuldades de interação \
social, alterações de processamento sensorial e grande dificuldade de aprendizado \
global. Essas características determinam Transtorno do Espectro Autista (CID11 \
A602.1). Deverá receber tratamento de base cognitivo-comportamental através do método \
ABA, com participação direta da família, na área de psicoterapia e psicopedagogia."
"""


def load_negative_examples() -> str:
    """Carrega exemplos de laudos negativos dos arquivos em real_data/."""
    files = [
        REAL_DATA_DIR / "laudo_negativo_exemplo.txt",
        REAL_DATA_DIR / "laudo_negativo_exemplo2.txt",
    ]
    blocks = []
    for i, path in enumerate(files, 1):
        if path.exists():
            content = path.read_text(encoding="utf-8").strip()
            blocks.append(f"EXEMPLO {i} — Laudo real (TEA descartado):\n{content}")
        else:
            print(f"[AVISO] Arquivo não encontrado: {path}")
    return "\n\n" + "\n\n".join(blocks)


# ---------------------------------------------------------------------------
# Instruções de estilo
# ---------------------------------------------------------------------------
STYLE_INSTRUCTION_POS = """\
Este caso documenta TEA CONFIRMADO.

Ao reescrever, utilize a terminologia clínica padrão em todos os domínios do \
neurodesenvolvimento: flappings, estereotipias motoras, ecolalia, comunicação social, \
interação social, reciprocidade socioemocional, processamento sensorial.

Para cada comportamento presente no texto original, descreva-o enfatizando:
- sua PERSISTÊNCIA (ocorre em múltiplos contextos, não apenas situacionalmente)
- sua GENERALIZAÇÃO (presente em casa, escola, clínica — não restrito a um ambiente)
- seu caráter PERVASIVO e clinicamente determinante
- a INTENSIDADE e FREQUÊNCIA elevadas

O diagnóstico deve emergir naturalmente da narrativa clínica — não inicie o laudo \
declarando o diagnóstico. A leitura deve tornar o quadro de TEA inequívoco pela \
acumulação e caracterização dos achados clínicos."""

STYLE_INSTRUCTION_NEG = """\
Este caso documenta avaliação onde TEA FOI DESCARTADO.

OBRIGATÓRIO: A seção de Achados Clínicos DEVE conter uma subseção de observações \
comportamentais que descreva explicitamente os domínios do neurodesenvolvimento \
relevantes para o diagnóstico diferencial de TEA, MESMO QUE o texto original não \
os mencione. O clínico observou e registrou esses aspectos — inclua-os.

Utilize a terminologia clínica padrão: flappings, estereotipias motoras, \
comunicação social, interação social, reciprocidade socioemocional, \
processamento sensorial. Esses termos DEVEM aparecer — o que os diferencia \
de um laudo positivo é a QUALIFICAÇÃO de cada um:

- Movimentos repetitivos / flappings: descreva como de BAIXA MAGNITUDE, \
INTERROMPÍVEIS mediante redirecionamento, RESTRITOS a momentos de excitação \
ou frustração — não generalizados entre contextos
- Comunicação social e interação social: descreva dificuldades como SITUACIONAIS \
ou secundárias à condição identificada no caso (síndrome genética, epilepsia, \
ansiedade, TDAH, atraso de linguagem) — não como déficit sociocomunicativo \
primário e pervasivo; preserve reciprocidade socioemocional funcional
- Processamento sensorial: descreva alterações como SELETIVAS, de baixa \
intensidade, sem generalização — ou como ausentes clinicamente significativas
- Ecolalia / linguagem: se presente, mostre como contextualizada ou emergente, \
não como estereotipia persistente

A exclusão diagnóstica deve emergir da qualificação cuidadosa dos achados — \
não declare "TEA descartado" no início do laudo."""

# ---------------------------------------------------------------------------
# Template de prompt
# ---------------------------------------------------------------------------
REWRITE_PROMPT_TEMPLATE = """\
Você é um especialista clínico brasileiro em neurodesenvolvimento e Transtorno do \
Espectro Autista (TEA).

INSTRUÇÃO DE ESTILO:
{style_instruction}

Sua tarefa é reescrever o relato clínico abaixo no estilo dos laudos médicos e \
psicológicos brasileiros, seguindo os exemplos fornecidos.

REGRAS OBRIGATÓRIAS:
1. Mantenha TODOS os fatos clínicos do texto original (idade, sexo, sintomas, \
histórico, diagnóstico, exames)
2. Reescreva usando linguagem clínica formal brasileira em terceira pessoa
3. Use terminologia clínica brasileira em AMBOS os casos (positivo e negativo): \
"flappings", "estereotipias motoras", "ecolalia", "comunicação social", \
"interação social", "reciprocidade socioemocional", "processamento sensorial", \
"habilidades sociais" — o que muda é a QUALIFICAÇÃO, não a presença dos termos
4. Use códigos CID quando houver diagnóstico (TEA = F84 / CID-11 6A02)
5. Estruture em seções quando o texto for longo: Identificação, Descrição da Demanda, \
Achados Clínicos, Conclusão
6. Tamanho proporcional ao original — não resuma demais nem expanda artificialmente
7. NÃO declare o diagnóstico no início do laudo — o diagnóstico deve ser a conclusão \
natural da narrativa clínica
8. NO CORPO do laudo (Identificação, Descrição da Demanda, Achados Clínicos) NÃO use \
os rótulos "TEA", "Transtorno do Espectro Autista" ou "autismo" para caracterizar \
o quadro atual — descreva apenas os comportamentos e achados. Esses rótulos só \
aparecem na Conclusão (ou na finalidade do encaminhamento, se existir no original)
9. Retorne APENAS o laudo reescrito, sem explicações ou comentários adicionais

EXEMPLOS DE ESTILO BRASILEIRO:
{examples}

TEXTO ORIGINAL (traduzido do inglês):
\"\"\"{text}\"\"\"

LAUDO REESCRITO EM ESTILO BRASILEIRO:"""


write_lock = threading.Lock()
counter = {"done": 0, "total": 0}


def call_ollama(prompt: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": REWRITE_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.3},
    })
    response.raise_for_status()
    return response.json()["response"].strip()


def rewrite_record(data: dict, style_instruction: str, examples: str) -> dict:
    text = data.get("description_ptbr", "")
    if isinstance(text, dict):
        text = text.get("text", "") or text.get("description", "")
    text = str(text).strip()

    prompt = REWRITE_PROMPT_TEMPLATE.format(
        style_instruction=style_instruction,
        examples=examples,
        text=text[:3000],
    )
    rewritten = call_ollama(prompt)
    data["description_br"] = rewritten
    return data


def process_record(args: tuple) -> None:
    data, outfile, style_instruction, examples = args
    record_id = data.get("_id", "?")

    try:
        result = rewrite_record(data, style_instruction, examples)
        with write_lock:
            outfile.write(json.dumps(result, ensure_ascii=False) + "\n")
            outfile.flush()
            counter["done"] += 1
            remaining = counter["total"] - counter["done"]
            print(f"[{counter['done']:>4}/{counter['total']}] {record_id:<30} OK | faltam: {remaining}")
    except Exception as e:
        print(f"[ERRO] {record_id}: {e}")


def load_processed_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if path.exists():
        with open(path) as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


def process_file(input_path: Path, output_path: Path, label: str,
                 style_instruction: str, examples: str) -> None:
    processed_ids = load_processed_ids(output_path)
    if processed_ids:
        print(f"  Retomando: {len(processed_ids):,} já reescritos, pulando...\n")

    with open(input_path) as f:
        all_records = [json.loads(l) for l in f]

    pending = [r for r in all_records if r.get("_id") not in processed_ids]
    if MAX_RECORDS > 0:
        pending = pending[:MAX_RECORDS]
    counter["done"] = 0
    counter["total"] = len(pending)

    print(f"  Registros a reescrever: {len(pending)} | Workers: {WORKERS} | Modelo: {REWRITE_MODEL}\n")

    with open(output_path, "a") as outfile:
        args = [(r, outfile, style_instruction, examples) for r in pending]
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            executor.map(process_record, args)


def main():
    examples_neg = load_negative_examples()

    only = os.getenv("REWRITE_ONLY", "").strip().lower()
    pairs = [(i, o, l) for i, o, l in PAIRS if not only or l == only]
    if only:
        print(f"[FILTRO] Processando apenas: {only}\n")

    for input_path, output_path, label in pairs:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {input_path.name} → {output_path.name} ({label.upper()}) ===")

        if label == "positivo":
            style_instruction = STYLE_INSTRUCTION_POS
            examples = STYLE_EXAMPLES_POS
        else:
            style_instruction = STYLE_INSTRUCTION_NEG
            examples = examples_neg

        process_file(input_path, output_path, label, style_instruction, examples)
        print(f"  Concluído. Arquivo: {output_path}")

    print("\n=== Tudo concluído ===")


if __name__ == "__main__":
    main()
