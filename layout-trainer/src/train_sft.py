import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from src.config import MODEL_NAME, DATASET_JSON, OUTPUT_DIR, MAX_SEQ_LEN, BATCH_SIZE, GRAD_ACC, EPOCHS, LR
from src.utils_io import read_json, ensure_dir

def fmt(ex):
    return ex["prompt"] + "\n" + ex["completion"]

def main():
    data = read_json(DATASET_JSON)
    ds = Dataset.from_list(data)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, device_map="auto")
    lora = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
    )
    model = get_peft_model(model, lora)
    ensure_dir(OUTPUT_DIR)
    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACC,
        learning_rate=LR,
        num_train_epochs=EPOCHS,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        bf16=False,
        report_to=[],
        optim="adamw_torch"
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        train_dataset=ds,
        formatting_func=fmt,
        max_seq_length=MAX_SEQ_LEN,
        args=args
    )
    trainer.train()
    trainer.save_model(OUTPUT_DIR)

if __name__ == "__main__":
    main()
