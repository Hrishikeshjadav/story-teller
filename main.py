import torch
import sys
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TextStreamer,
    DataCollatorForLanguageModeling,
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
# --- CONFIGURATION ---
# Using TinyLlama model for better performance.
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
# Directory to save the trained model adapters.
OUTPUT_DIR = "./tinyllama-lora"


def preprocess_function(example, tokenizer):
    """
    Prepares the data into the format 'Prompt: [PROMPT]\nStory: [STORY]'.
    """
    text = f"Prompt: {example['prompt']}\nStory: {example['response']}{tokenizer.eos_token}"
    tokenized_example = tokenizer(text, truncation=True, max_length=512)
    tokenized_example["labels"] = tokenized_example["input_ids"][:]
    return tokenized_example


def train():
    """
    Loads the base model, preprocesses the data, and runs the fine-tuning process.
    """
    print("--- 1. Starting Training Mode ---")
    
    print(f"--- 2. Loading Tokenizer and Base Model: {MODEL_NAME} ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token 

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto"
    )

    print("--- 3. Loading and Preprocessing Dataset ---")
    dataset = load_dataset("json", data_files="story.json")
    tokenized_dataset = dataset["train"].map(
        preprocess_function,
        fn_kwargs={"tokenizer": tokenizer},
        remove_columns=dataset["train"].column_names,
    )

    # Prepare model for k-bit training
    model = prepare_model_for_kbit_training(model)

    print("--- 4. Configuring LoRA ---")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    tokenizer.pad_token = tokenizer.eos_token

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=OUTPUT_DIR,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            num_train_epochs=3,
            logging_steps=10,
            save_strategy="epoch",
        ),
        train_dataset=tokenized_dataset,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    print("--- 5. Starting Fine-Tuning ---")
    trainer.train()
    print("✅ Training complete!")


def inference():
    """
    Loads the fine-tuned model and enters a loop for fast, real-time story generation.
    """
    print("--- 1. Starting Inference Mode ---")
    torch.cuda.empty_cache()

    output_dir = Path(OUTPUT_DIR)
    try:
        latest_checkpoint = max(output_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    except ValueError:
        print(f"❌ Error: No checkpoints found in '{OUTPUT_DIR}'. Please run with '--train' first.")
        sys.exit(1)

    print(f"--- 2. Found latest checkpoint: {latest_checkpoint} ---")

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16,
        device_map="auto",
    )

    print("--- 3. Loading tokenizer... ---")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("--- 4. Applying fine-tuned adapter to model... ---")
    model = PeftModel.from_pretrained(base_model, latest_checkpoint)

    print("\n✅ Model ready! Let's write some stories.")
    while True:
        print("\n" + "=" * 50)
        sys.stdout.flush()
        prompt = input("Enter a story prompt (or type 'quit' to exit): ")
        if prompt.lower() in ["quit", "exit"]:
            print("\nGoodbye!")
            break

        default_max_tokens = 250
        try:
            max_tokens_input = input(f"Enter desired story length in tokens (press Enter for default {default_max_tokens}): ")
            max_tokens = int(max_tokens_input) if max_tokens_input else default_max_tokens
        except ValueError:
            print(f"Invalid number. Using default value: {default_max_tokens}")
            max_tokens = default_max_tokens

        input_text = f"Prompt: {prompt}\nStory:"
        print("\nGenerating story...")
        inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

        streamer = TextStreamer(tokenizer, skip_prompt=True)

        model.generate( 
            **inputs,
            streamer=streamer,
            max_new_tokens=max_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )


if __name__ == "__main__":
    if "--train" in sys.argv:
        train()
    else:
        inference()
