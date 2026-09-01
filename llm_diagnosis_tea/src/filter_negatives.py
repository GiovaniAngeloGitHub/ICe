import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dotenv import load_dotenv
import requests

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_FILE    = BASE_DIR / os.getenv("NEGATIVE_FILE", "data/processed/asd_negative.jsonl")
OUTPUT_FILE   = BASE_DIR / os.getenv("NEGATIVE_FILTERED_FILE", "data/processed/asd_negative_filtered.jsonl")
OLLAMA_URL    = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
MODEL         = os.getenv("CLASSIFICATION_MODEL", "llama3.2:latest")
WORKERS       = int(os.getenv("FILTER_WORKERS", "4"))

write_lock = threading.Lock()
kept_count = 0
discarded_count = 0


def call_ollama(prompt: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    })
    response.raise_for_status()
    return response.json()["response"]


def is_asd_evaluation(text: str) -> tuple[bool, str]:
    """Verifica estritamente se o texto descreve avaliação clínica para TEA."""
    prompt = f"""You are a clinical text classifier specialized in autism spectrum disorder (ASD).

Your task: determine whether the primary clinical purpose of the text below is to evaluate whether the patient has ASD (Autism Spectrum Disorder / autism).

Answer TRUE only if:
- The patient was referred specifically for ASD assessment or diagnosis
- ASD is actively being investigated or ruled out as the main clinical question
- The text describes a neurodevelopmental evaluation where autism is a central concern

Answer FALSE if:
- ASD is already a known diagnosis and the visit is for something else
- ASD is only mentioned in family history
- ASD appears as a secondary or incidental finding
- "ASD" refers to Atrial Septal Defect (cardiac condition)
- The main diagnosis is ADHD, Tourette, intellectual disability, or another condition with ASD only mentioned in passing

Respond ONLY in valid JSON, no extra text:

{{
  "evaluation_for_asd": true or false,
  "reason": "one sentence explaining why"
}}

Clinical text:
\"\"\"{text[:2000]}\"\"\"
"""
    raw = call_ollama(prompt)
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            result = json.loads(match.group())
            return result.get("evaluation_for_asd") is True, result.get("reason", "")
        except json.JSONDecodeError:
            pass
    return False, f"parse error: {raw[:100]}"


def process_record(args: tuple) -> None:
    global kept_count, discarded_count
    data, total, outfile, processed_ids = args
    record_id = data.get("_id", "?")

    try:
        text = data.get("description", "")
        is_eval, reason = is_asd_evaluation(text)

        with write_lock:
            if is_eval:
                data["filter_reason"] = reason
                outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
                outfile.flush()
                kept_count += 1
                status = "MANTIDO  "
            else:
                discarded_count += 1
                status = "descartado"

            done = kept_count + discarded_count
            print(
                f"[{done:>4}/{total}] {record_id:<30} | {status} | {reason[:80]}"
            )
    except Exception as e:
        print(f"[ERRO] {record_id}: {e}")


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Carrega IDs já filtrados para retomada
    processed_ids: set[str] = set()
    if OUTPUT_FILE.exists():
        with open(OUTPUT_FILE, "r") as f:
            for line in f:
                try:
                    processed_ids.add(json.loads(line)["_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    if processed_ids:
        print(f"Retomando: {len(processed_ids):,} já filtrados, pulando...\n")

    with open(INPUT_FILE, "r") as f:
        all_records = [json.loads(line) for line in f]

    pending = [r for r in all_records if r.get("_id") not in processed_ids]
    total = len(pending)

    print(f"Registros para filtrar: {total} | Workers: {WORKERS} | Modelo: {MODEL}\n")

    with open(OUTPUT_FILE, "a") as outfile:
        args = [(r, total, outfile, processed_ids) for r in pending]
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            executor.map(process_record, args)

    print(f"\nConcluído.")
    print(f"Mantidos  : {kept_count:,}")
    print(f"Descartados: {discarded_count:,}")
    print(f"Arquivo   : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
