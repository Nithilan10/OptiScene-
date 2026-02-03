import os
from dotenv import load_dotenv

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
DATASET_JSON = os.getenv("DATASET_JSON", "data/processed/sft_prompts.json")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs/qwen_sft_lora")
MAX_SEQ_LEN = int(os.getenv("MAX_SEQ_LEN", "2048"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))
GRAD_ACC = int(os.getenv("GRAD_ACC", "8"))
EPOCHS = float(os.getenv("EPOCHS", "1"))
LR = float(os.getenv("LR", "0.0001"))
