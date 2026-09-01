"""
Segunda filtragem dos negativos: mantém apenas casos onde TEA era hipótese
principal de investigação E o texto descreve comportamentos autísticos.

Entrada  : data/processed/asd_final_negativo_ptbr.jsonl  (231 registros)
Checkpoint: data/processed/filter2_checkpoint.jsonl       (progresso — kept + descartados)
Saída    : data/processed/asd_final_negativo_ptbr_v2.jsonl

Resumível: interrompa com Ctrl+C a qualquer momento. Na próxima execução,
registros já classificados são pulados automaticamente.
"""

import json
import os
import re
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_FILE    = BASE_DIR / "data/processed/asd_final_negativo_ptbr.jsonl"
CHECKPOINT    = BASE_DIR / "data/processed/filter2_checkpoint.jsonl"
OUTPUT_FILE   = BASE_DIR / "data/processed/asd_final_negativo_ptbr_v2.jsonl"

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL      = os.getenv("CLASSIFICATION_MODEL", "qwen2.5:7b")
WORKERS    = int(os.getenv("FILTER_WORKERS", "2"))

write_lock = threading.Lock()
counter    = {"kept": 0, "discarded": 0, "error": 0}
_shutdown  = threading.Event()


def call_ollama(prompt: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }, timeout=120)
    response.raise_for_status()
    return response.json()["response"]


CLASSIFY_PROMPT = """\
Você é um especialista clínico em neurodesenvolvimento. Analise o texto clínico abaixo.

Responda APENAS em JSON válido, sem nenhum texto adicional:

{{
  "keep": true ou false,
  "reason": "uma frase explicando"
}}

Responda "keep": true SOMENTE SE AMBAS as condições forem verdadeiras:
1. TEA (Transtorno do Espectro Autista / autismo) era a hipótese PRINCIPAL de investigação
   — não um diagnóstico já confirmado, não menção incidental, não diagnóstico diferencial secundário
2. O texto descreve PELO MENOS UM comportamento ou característica do fenótipo autístico
   (ex: contato visual, interação social, linguagem, comportamento repetitivo, sensorial,
   estereotipias, flapping, ecolalia, rotinas, hipersensibilidade)

Responda "keep": false se:
- Paciente já tem TEA diagnosticado e veio por outra queixa (depressão, epilepsia, etc.)
- Texto não menciona nenhum comportamento ou característica autística
- TEA aparece só como histórico familiar ou menção passageira
- Caso é de diagnóstico diferencial genérico sem foco em autismo
- "ASD" no texto se refere a defeito septal atrial (cardíaco), não autismo

Texto clínico:
\"\"\"{text}\"\"\"
"""


def classify(record: dict) -> tuple[bool, str]:
    text = record.get("description_ptbr", "")
    if isinstance(text, dict):
        text = text.get("text", "") or text.get("description", "")
    text = str(text).strip()

    prompt = CLASSIFY_PROMPT.format(text=text[:2500])
    raw = call_ollama(prompt)

    match = re.search(r'\{[^{}]*"keep"\s*:\s*(true|false)[^{}]*\}', raw, re.DOTALL | re.IGNORECASE)
    if match:
        try:
            result = json.loads(match.group())
            keep = result.get("keep") is True
            reason = result.get("reason", "")
            return keep, reason
        except json.JSONDecodeError:
            pass

    # fallback: procura true/false solto
    lower = raw.lower()
    if '"keep": true' in lower or '"keep":true' in lower:
        return True, "parsed from raw"
    if '"keep": false' in lower or '"keep":false' in lower:
        return False, "parsed from raw"

    raise ValueError(f"parse error: {raw[:120]}")


def process_record(args: tuple) -> dict:
    record, total = args
    record_id = record.get("_id", "?")

    if _shutdown.is_set():
        return {"_id": record_id, "skipped": True}

    try:
        keep, reason = classify(record)
        entry = {
            "_id": record_id,
            "keep": keep,
            "reason": reason,
        }

        with write_lock:
            # Salva checkpoint imediatamente
            with open(CHECKPOINT, "a") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

            if keep:
                counter["kept"] += 1
                status = "MANTIDO   "
            else:
                counter["discarded"] += 1
                status = "descartado"

            done = counter["kept"] + counter["discarded"] + counter["error"]
            remaining = total - done
            print(
                f"[{done:>4}/{total}] {record_id:<30} | {status} | {reason[:70]}",
                flush=True,
            )
            print(f"  mantidos={counter['kept']} descartados={counter['discarded']} faltam={remaining}", flush=True)

        return entry

    except Exception as e:
        with write_lock:
            counter["error"] += 1
            print(f"[ERRO] {record_id}: {e}", flush=True)
        return {"_id": record_id, "error": str(e)}


def load_checkpoint() -> dict[str, dict]:
    """Retorna dict _id → entry para todos já classificados."""
    done: dict[str, dict] = {}
    if not CHECKPOINT.exists():
        return done
    with open(CHECKPOINT) as f:
        for line in f:
            try:
                entry = json.loads(line)
                done[entry["_id"]] = entry
            except (json.JSONDecodeError, KeyError):
                pass
    return done


def build_output(all_records: list[dict], checkpoint: dict[str, dict]) -> None:
    """Gera arquivo de saída a partir dos registros marcados keep=True no checkpoint."""
    kept_ids = {k for k, v in checkpoint.items() if v.get("keep") is True}
    kept_records = [r for r in all_records if r.get("_id") in kept_ids]
    with open(OUTPUT_FILE, "w") as f:
        for r in kept_records:
            cid = r.get("_id")
            r["filter2_reason"] = checkpoint[cid].get("reason", "")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\nArquivo de saída: {OUTPUT_FILE}  ({len(kept_records)} registros)")


def handle_sigint(sig, frame):
    print("\n\n[INTERROMPIDO] Salvando checkpoint e saindo...", flush=True)
    _shutdown.set()


def main():
    signal.signal(signal.SIGINT, handle_sigint)

    with open(INPUT_FILE) as f:
        all_records = [json.loads(l) for l in f]

    checkpoint = load_checkpoint()
    pending = [r for r in all_records if r.get("_id") not in checkpoint]

    print(f"Total de registros: {len(all_records)}")
    print(f"Já classificados  : {len(checkpoint)} (checkpoint)")
    print(f"A classificar     : {len(pending)}")
    print(f"Modelo: {MODEL} | Workers: {WORKERS}\n")

    if not pending:
        print("Todos classificados. Gerando arquivo de saída...")
        build_output(all_records, checkpoint)
        kept = sum(1 for v in checkpoint.values() if v.get("keep"))
        discarded = sum(1 for v in checkpoint.values() if not v.get("keep"))
        print(f"Mantidos: {kept} | Descartados: {discarded}")
        return

    total = len(pending)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(process_record, (r, total)): r
            for r in pending
        }
        for future in as_completed(futures):
            if _shutdown.is_set():
                executor.shutdown(wait=False, cancel_futures=True)
                break
            future.result()

    # Recarrega checkpoint (pode ter crescido durante execução paralela)
    checkpoint = load_checkpoint()
    build_output(all_records, checkpoint)

    kept = sum(1 for v in checkpoint.values() if v.get("keep"))
    discarded = sum(1 for v in checkpoint.values() if not v.get("keep"))
    total_done = kept + discarded
    print(f"\n=== Resumo ===")
    print(f"Classificados : {total_done}/{len(all_records)}")
    print(f"Mantidos      : {kept}")
    print(f"Descartados   : {discarded}")
    if total_done < len(all_records):
        print(f"Pendentes     : {len(all_records) - total_done} (execute novamente para continuar)")


if __name__ == "__main__":
    main()
