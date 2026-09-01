import os
from pathlib import Path
from datasets import load_dataset
from dotenv import load_dotenv

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

OUTPUT_PATH   = BASE_DIR / os.getenv("INPUT_FILE", "data/raw/open_patients.jsonl")
DATASET_NAME  = os.getenv("DATASET_NAME", "ncbi/Open-Patients")
DATASET_SPLIT = os.getenv("DATASET_SPLIT", "train")

def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print(f"Baixando dataset {DATASET_NAME}...")
    dataset = load_dataset(DATASET_NAME)

    print("Salvando arquivo JSONL...")
    dataset[DATASET_SPLIT].to_json(str(OUTPUT_PATH))

    print(f"Arquivo salvo em: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()