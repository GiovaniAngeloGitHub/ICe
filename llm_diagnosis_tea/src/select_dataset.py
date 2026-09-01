import json
import os
import re
import requests
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

INPUT_FILE    = BASE_DIR / os.getenv("INPUT_FILE", "data/raw/open_patients.jsonl")
OUTPUT_FILE   = BASE_DIR / os.getenv("OUTPUT_FILE", "data/processed/asd_final.jsonl")
NEGATIVE_FILE = BASE_DIR / os.getenv("NEGATIVE_FILE", "data/processed/asd_negative.jsonl")

OLLAMA_URL         = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
SCREENING_MODEL    = os.getenv("SCREENING_MODEL", "mistral:latest")
CLASSIFICATION_MODEL = os.getenv("CLASSIFICATION_MODEL", "qwen2.5:32b")

# Pré-filtro de alto recall: descarta apenas registros claramente não pediátricos
# ou sem qualquer menção a desenvolvimento/comportamento/neurodesenvolvimento.
# O objetivo é reduzir volume sem criar falsos negativos — quem julga o TEA é a IA.
BROAD_KEYWORDS = [
    # terminologia diagnóstica direta
    "autism", "autistic", "asd", "asperger", "pdd",
    "pervasive developmental",
    # sintomas nucleares DSM-5
    "social interaction", "social reciprocity", "social communication",
    "eye contact", "joint attention",
    "repetitive behavior", "restricted interest", "stereotyped",
    "echolalia", "stimming", "self-stimulatory",
    # linguagem e desenvolvimento
    "speech delay", "language delay", "communication delay",
    "delayed milestones", "developmental delay", "neurodevelopment",
    "nonverbal", "verbal delay",
    # sensorial
    "sensory processing", "sensory sensitivity", "hypersensitivity",
    "hyperreactivity", "tactile",
    # contexto clínico relacionado
    "child development", "pediatric development",
    "behavioral therapy", "aba therapy",
    "special education", "iep ",
]


CARDIAC_ASD_INDICATORS = [
    "atrial septal", "septal defect", "congenital heart", "cardiac defect",
    "asd closure", "asd repair", "patent foramen", "secundum", "primum defect",
]

AUTISM_SPECIFIC_KEYWORDS = [
    "autism", "autistic", "asperger", "pdd", "pervasive developmental",
    "echolalia", "stimming", "self-stimulatory", "aba therapy",
    "social reciprocity", "joint attention", "repetitive behavior",
    "restricted interest",
]


def keyword_prefilter(text: str) -> bool:
    """Filtro amplo para descartar registros claramente irrelevantes.
    Alta sensibilidade (recall): prefere falsos positivos a falsos negativos.
    Exclui "ASD" no sentido cardíaco (Atrial Septal Defect) quando não há
    nenhum termo específico de autismo no texto.
    """
    lower = text.lower()

    matched = [k for k in BROAD_KEYWORDS if k in lower]
    if not matched:
        return False

    # Se o único match autism-related é "asd" e há contexto cardíaco → falso positivo
    autism_only_via_asd = all(k == "asd" for k in matched if k in ("asd",)) and \
                          set(matched) <= {"asd"}
    if autism_only_via_asd and any(c in lower for c in CARDIAC_ASD_INDICATORS):
        return False

    return True


def call_ollama(prompt: str, model: str) -> str:
    response = requests.post(OLLAMA_URL, json={
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    })
    response.raise_for_status()
    return response.json()["response"]


def screening(text: str) -> bool:
    """Triagem rápida com modelo leve: descarta casos claramente não relacionados a TEA."""
    prompt = f"""You are a clinical screening assistant.

Does the clinical text below suggest ANY possibility of Autism Spectrum Disorder (ASD)?
Consider: social deficits, communication difficulties, repetitive behaviors, sensory issues,
developmental delays, or any neurodevelopmental concern that could be related to ASD.

Answer ONLY: YES or NO

Text:
\"\"\"{text[:1500]}\"\"\"
"""
    result = call_ollama(prompt, SCREENING_MODEL)
    return "YES" in result.upper()


def final_classification(text: str) -> dict:
    """Classificação final pelo especialista LLM com base nos critérios DSM-5."""
    prompt = f"""You are an expert in neurodevelopmental disorders.

Carefully analyze the clinical text below and determine whether it is consistent with
Autism Spectrum Disorder (ASD) according to DSM-5 criteria.

DSM-5 ASD criteria:
A. Persistent deficits in social communication and social interaction
B. Restricted, repetitive patterns of behavior, interests, or activities
C. Symptoms present in early developmental period
D. Symptoms cause clinically significant impairment

Respond ONLY in valid JSON, with no extra text:

{{
  "asd": true or false,
  "evaluation_for_asd": true ONLY IF the primary clinical question being answered is whether the patient has autism (e.g., referred for ASD assessment, ASD in the differential diagnosis being actively investigated, evaluation to rule out autism). Set to false if ASD is merely a known past diagnosis, a family history item, an incidental mention, or if the text is about a different condition that happens to mention autism,
  "label": "confirmed" or "suspected" or "unlikely",
  "confidence": 0.0 to 1.0,
  "criteria": {{
    "social_communication": true or false or null,
    "repetitive_behaviors": true or false or null,
    "restricted_interests": true or false or null,
    "sensory_behaviors": true or false or null,
    "early_onset": true or false or null
  }},
  "reasoning": "brief justification in one sentence"
}}

Clinical text:
\"\"\"{text[:2000]}\"\"\"
"""
    raw = call_ollama(prompt, CLASSIFICATION_MODEL)

    # extrai o bloco JSON da resposta mesmo se vier com texto ao redor
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    return {"error": True, "raw": raw}


def main():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    NEGATIVE_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Carrega IDs já processados (positivos e negativos) para permitir retomada
    processed_ids: set[str] = set()
    for path in (OUTPUT_FILE, NEGATIVE_FILE):
        if path.exists():
            with open(path, "r") as f:
                for line in f:
                    try:
                        processed_ids.add(json.loads(line)["_id"])
                    except (json.JSONDecodeError, KeyError):
                        pass
    if processed_ids:
        print(f"Retomando: {len(processed_ids):,} registros já processados, pulando...\n")

    print("Contando registros...")
    with open(INPUT_FILE, "r") as f:
        total_lines = sum(1 for _ in f)
    print(f"Total de registros no arquivo: {total_lines:,}\n")

    total = prefiltered = screened = kept_pos = kept_neg = 0

    with open(INPUT_FILE, "r") as infile, \
         open(OUTPUT_FILE, "a") as outfile_pos, \
         open(NEGATIVE_FILE, "a") as outfile_neg:

        for line in infile:
            total += 1

            data = json.loads(line)
            text = data.get("description", "")
            record_id = data.get("_id", f"rec_{total}")

            # Pula registros já processados em execuções anteriores
            if record_id in processed_ids:
                continue

            # Etapa 1: pré-filtro por keywords (alto recall, descarta o óbvio)
            if not keyword_prefilter(text):
                continue
            prefiltered += 1

            # Etapa 2: triagem LLM leve (modelo rápido)
            if not screening(text):
                continue
            screened += 1

            # Etapa 3: classificação final — a IA julga se é TEA
            result = final_classification(text)
            is_asd = result.get("asd") is True
            evaluation_for_asd = result.get("evaluation_for_asd") is True
            label = result.get("label", "?")
            confidence = result.get("confidence", "?")
            remaining = total_lines - total

            if is_asd:
                status = "TEA CONFIRMADO"
            elif evaluation_for_asd:
                status = "TEA NEGATIVO  "
            else:
                status = "incidental    "

            print(
                f"[{total:>6}/{total_lines:,}] {record_id:<20} "
                f"| {status:<15} | label: {label:<10} "
                f"| confianca: {confidence} | faltam: {remaining:,}"
            )

            data["asd_analysis"] = result
            if is_asd:
                outfile_pos.write(json.dumps(data, ensure_ascii=False) + "\n")
                kept_pos += 1
            elif evaluation_for_asd:
                # Candidato avaliado para TEA com resultado negativo — controle ideal
                outfile_neg.write(json.dumps(data, ensure_ascii=False) + "\n")
                kept_neg += 1

    print(f"\nTotal de registros   : {total:,}")
    print(f"Já processados       : {len(processed_ids):,}")
    print(f"Após pré-filtro      : {prefiltered:,}")
    print(f"Após triagem LLM     : {screened:,}")
    print(f"Casos TEA+ (sessão)  : {kept_pos:,}")
    print(f"Casos TEA- (sessão)  : {kept_neg:,}")
    print(f"TEA+ total           : {kept_pos + sum(1 for p in [OUTPUT_FILE] if p.exists()):,}")


if __name__ == "__main__":
    main()