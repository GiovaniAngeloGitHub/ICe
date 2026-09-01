import json
import os
import threading
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_FILE        = BASE_DIR / os.getenv("OUTPUT_FILE", "data/processed/asd_final.jsonl")
OUTPUT_FILE       = BASE_DIR / os.getenv("TRANSLATED_FILE", "data/processed/asd_final_ptbr.jsonl")
OLLAMA_URL        = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", "qwen2.5:7b")
WORKERS           = int(os.getenv("TRANSLATE_WORKERS", "4"))

write_lock = threading.Lock()
counter_lock = threading.Lock()
translated_count = 0


def call_ollama(prompt: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": TRANSLATION_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    })
    response.raise_for_status()
    return response.json()["response"].strip()


def translate_record(data: dict) -> dict:
    """Traduz description e reasoning em uma única chamada LLM."""
    description = data.get("description", "")
    reasoning = data.get("asd_analysis", {}).get("reasoning", "")

    if reasoning:
        prompt = f"""Traduza os dois textos clínicos abaixo para o português do Brasil.
Mantenha termos técnicos médicos reconhecidos internacionalmente (ex: ASD, DSM-5, CK, CPK).
Retorne APENAS um JSON válido com as chaves "description" e "reasoning", sem explicações.

{{
  "description": "<tradução do texto 1>",
  "reasoning": "<tradução do texto 2>"
}}

Texto 1 (description):
\"\"\"{description}\"\"\"

Texto 2 (reasoning):
\"\"\"{reasoning}\"\"\"
"""
        raw = call_ollama(prompt)
        # extrai JSON da resposta
        start = raw.find("{")
        end = raw.rfind("}") + 1
        try:
            result = json.loads(raw[start:end])
            data["description_ptbr"] = result.get("description", "")
            data["asd_analysis"]["reasoning_ptbr"] = result.get("reasoning", "")
        except (json.JSONDecodeError, ValueError):
            # fallback: traduz separadamente se o JSON vier malformado
            data["description_ptbr"] = call_ollama(
                f"Traduza para português do Brasil. Retorne apenas o texto traduzido:\n\"\"\"{description}\"\"\""
            )
            data["asd_analysis"]["reasoning_ptbr"] = call_ollama(
                f"Traduza para português do Brasil. Retorne apenas o texto traduzido:\n\"\"\"{reasoning}\"\"\""
            )
    else:
        data["description_ptbr"] = call_ollama(
            f"Traduza para português do Brasil. Retorne apenas o texto traduzido:\n\"\"\"{description}\"\"\""
        )

    return data


def process_record(args: tuple) -> None:
    data, total_lines, outfile = args
    global translated_count

    record_id = data.get("_id", "?")

    try:
        translated = translate_record(data)

        with write_lock:
            outfile.write(json.dumps(translated, ensure_ascii=False) + "\n")
            outfile.flush()
            translated_count += 1
            print(f"[{translated_count:>4}/{total_lines}] {record_id:<30} OK | faltam: {total_lines - translated_count}")
    except Exception as e:
        print(f"[ERRO] {record_id}: {e}")


def load_processed_ids(path: Path) -> set[str]:
    ids: set[str] = set()
    if path.exists():
        with open(path, "r") as f:
            for line in f:
                try:
                    ids.add(json.loads(line)["_id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return ids


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    processed_ids = load_processed_ids(OUTPUT_FILE)
    if processed_ids:
        print(f"Retomando: {len(processed_ids):,} registros já traduzidos, pulando...\n")

    with open(INPUT_FILE, "r") as f:
        all_records = [json.loads(line) for line in f]

    pending = [r for r in all_records if r.get("_id") not in processed_ids]
    total_lines = len(pending)

    print(f"Registros para traduzir: {total_lines} | Workers: {WORKERS} | Modelo: {TRANSLATION_MODEL}\n")

    with open(OUTPUT_FILE, "a") as outfile:
        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            args = [(record, total_lines, outfile) for record in pending]
            executor.map(process_record, args)

    print(f"\nConcluído.")
    print(f"Já traduzidos (sessões anteriores): {len(processed_ids):,}")
    print(f"Traduzidos nessa sessão            : {translated_count:,}")
    print(f"Arquivo de saída                   : {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
