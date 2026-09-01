"""
Post-processa laudos negativos para TEA: insere parágrafo de achados comportamentais
com vocabulário autístico contextualizado (baixa magnitude, situacional, interrompível).

Entrada : data/processed/asd_final_negativo_ptbr_rewrited.jsonl
Saída   : data/processed/asd_final_negativo_ptbr_rewrited.jsonl (in-place)

Resume automaticamente: pula registros que já têm _aug_done=True.
Salva progressivamente: cada registro é gravado logo após ser processado.
"""

import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

OLLAMA_URL    = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
REWRITE_MODEL = os.getenv("REWRITE_MODEL", "qwen2.5:14b")
WORKERS       = int(os.getenv("REWRITE_WORKERS", "2"))

INPUT_PATH  = BASE_DIR / "data/processed/asd_final_negativo_ptbr_rewrited.jsonl"
OUTPUT_PATH = BASE_DIR / "data/processed/asd_final_negativo_ptbr_rewrited.jsonl"

AUGMENT_PROMPT = """\
Você é um especialista clínico brasileiro em neurodesenvolvimento.

Contexto do laudo (primeiras linhas):
\"\"\"{context}\"\"\"

Sua tarefa: escreva UM parágrafo de 120 a 160 palavras para ser inserido na seção de \
Achados Clínicos desse laudo. O parágrafo deve descrever observações comportamentais \
realizadas durante a avaliação.

REGRAS OBRIGATÓRIAS:
1. O parágrafo DEVE mencionar comportamentos dos domínios: (a) movimentos repetitivos \
ou estereotipados, (b) comunicação e interação social, (c) processamento sensorial
2. Use a terminologia clínica: "flappings", "estereotipias motoras", "comunicação social", \
"interação social", "processamento sensorial", "reciprocidade socioemocional"
3. CADA comportamento mencionado deve ser IMEDIATAMENTE contextualizado — \
descreva-o como de baixa magnitude, interrompível mediante redirecionamento, \
restrito a situações específicas (excitação, frustração, transição), ou secundário \
a outra condição clínica identificada (ansiedade, TDAH, atraso de linguagem, \
síndrome genética)
4. O tom deve ser de observação clínica neutra — o leitor deve perceber que os \
comportamentos existem mas não configuram padrão autístico
5. Retorne APENAS o parágrafo, sem título, sem explicações adicionais
"""

write_lock = threading.Lock()
all_records: list[dict] = []
counter = {"done": 0, "total": 0}


def call_ollama(prompt: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": REWRITE_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.4},
    })
    response.raise_for_status()
    return response.json()["response"].strip()


def insert_paragraph(text: str, paragraph: str) -> str:
    markers = [
        r"(?i)(#{1,4}\s*(conclus|diagnóst|diagnos|síntese|consideraç))",
        r"(?i)(V+\.\s*(conclus|diagnóst|diagnos|síntese))",
        r"(?i)\n(conclus|diagnóst)",
    ]
    for pattern in markers:
        m = re.search(pattern, text)
        if m:
            pos = m.start()
            return (text[:pos]
                    + "\n\n**Observações Comportamentais durante a Avaliação**\n\n"
                    + paragraph + "\n\n" + text[pos:])

    last_newline = text.rfind("\n\n")
    if last_newline > len(text) // 2:
        return (text[:last_newline]
                + "\n\n**Observações Comportamentais durante a Avaliação**\n\n"
                + paragraph + text[last_newline:])

    return text + "\n\n**Observações Comportamentais durante a Avaliação**\n\n" + paragraph


def process_record(args: tuple) -> tuple[int, dict | None]:
    global_idx, record = args
    record_id = record.get("_id", "?")
    try:
        text = record.get("description_br", "")
        prompt = AUGMENT_PROMPT.format(context=text[:600].strip())
        paragraph = call_ollama(prompt)
        record["description_br"] = insert_paragraph(text, paragraph)
        record["_aug_done"] = True
        return global_idx, record
    except Exception as e:
        print(f"[ERRO] {record_id}: {e}", flush=True)
        return global_idx, None


def save_all() -> None:
    tmp = OUTPUT_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp.replace(OUTPUT_PATH)


def main():
    global all_records

    with open(INPUT_PATH) as f:
        all_records = [json.loads(l) for l in f]

    pending = [(i, all_records[i]) for i in range(len(all_records))
               if not all_records[i].get("_aug_done")]
    counter["done"] = 0
    counter["total"] = len(pending)

    if not pending:
        print("Todos os registros já foram aumentados.", flush=True)
        return

    print(f"Registros a aumentar: {len(pending)} | Workers: {WORKERS} | Modelo: {REWRITE_MODEL}\n",
          flush=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(process_record, args): args for args in pending}
        for future in as_completed(futures):
            global_idx, updated = future.result()
            with write_lock:
                if updated is not None:
                    all_records[global_idx] = updated
                    counter["done"] += 1
                    remaining = counter["total"] - counter["done"]
                    record_id = updated.get("_id", "?")
                    print(f"[{counter['done']:>4}/{counter['total']}] {record_id:<30} OK | faltam: {remaining}",
                          flush=True)
                    # Salva a cada 10 registros para não sobrecarregar I/O
                    if counter["done"] % 10 == 0:
                        save_all()
                        print(f"  → checkpoint salvo ({counter['done']} registros)", flush=True)

    save_all()
    print(f"\nConcluído. {counter['done']} registros atualizados → {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
