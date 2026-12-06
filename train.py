import os
from datasets import load_dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel, is_bfloat16_supported

# =========================
# 1. KONFIGURASI TRAINING
# =========================
# Ganti ke "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit" jika butuh model yang lebih ringan
BASE_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
DATASET_FILE = "dataset.jsonl"
OUTPUT_DIR = "outputs"
GGUF_DIR = "tifa_gguf"
GGUF_QUANT = "q4_k_m"  # Seimbang antara ukuran kecil & kualitas bahasa

MAX_SEQ_LENGTH = 2048
EPOCHS = 3
BATCH_SIZE = 2
GRAD_ACCUM = 4
LEARNING_RATE = 2e-4


def load_base_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,          # Deteksi otomatis (float16 / bfloat16)
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    return model, tokenizer


def prepare_dataset(tokenizer):
    dataset = load_dataset("json", data_files=DATASET_FILE, split="train")

    def format_chat(examples):
        texts = [
            tokenizer.apply_chat_template(
                convo, tokenize=False, add_generation_prompt=False
            )
            for convo in examples["messages"]
        ]
        return {"text": texts}

    return dataset.map(format_chat, batched=True)


def run_training(model, tokenizer, dataset):
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        warmup_steps=5,
        learning_rate=LEARNING_RATE,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        logging_steps=1,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=42,
        report_to="none",  # Tanpa logging pihak ketiga (wandb/tensorboard)
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    trainer.train()


def export_to_gguf(model, tokenizer):
    os.makedirs(GGUF_DIR, exist_ok=True)
    print(f"\nMengonversi model ke format GGUF ({GGUF_QUANT})...")
    model.save_pretrained_gguf(
        GGUF_DIR,
        tokenizer,
        quantization_method=GGUF_QUANT,
    )
    print(f"Selesai! File .gguf tersimpan di folder '{GGUF_DIR}/'")


def main():
    print("1/4 Memuat base model & konfigurasi LoRA...")
    model, tokenizer = load_base_model()

    print("2/4 Memformat dataset...")
    dataset = prepare_dataset(tokenizer)

    print("3/4 Memulai proses fine-tuning...")
    run_training(model, tokenizer, dataset)

    print("4/4 Ekspor ke GGUF untuk Ollama...")
    export_to_gguf(model, tokenizer)


if __name__ == "__main__":
    main()