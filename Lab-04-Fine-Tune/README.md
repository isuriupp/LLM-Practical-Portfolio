# Lab 04: Fine-Tuning an LLM Using LoRA / QLoRA

## 1. Laboratory Session

- **Laboratory:** Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA
- **Notebook:** [Lab04_LoRA_Fine_Tuning.ipynb](./notebooks/Lab04_LoRA_Fine_Tuning.ipynb)
- **Dataset:** [computer_shop_qa.json](./dataset/computer_shop_qa.json) (`30` train + `5` unseen test pairs)
- **Saved Adapter:** [models/techhaven_smollm2_lora/final_adapter/](./models/techhaven_smollm2_lora/final_adapter/)
- **Results & Screenshots:** [results/](./results/) | [screenshots/](./screenshots/)

## 2. Objective

Fine-tune a compact, instruction-tuned causal language model (`HuggingFaceTB/SmolLM2-360M-Instruct`) on a domain-specific question-and-answer dataset (**TechHaven Computer Shop**) using Parameter-Efficient Fine-Tuning (**LoRA / QLoRA** via `peft`) and Hugging Face TRL's `SFTTrainer`, then evaluate and compare the original and fine-tuned models on unseen test questions.

## 3. Tasks and Implementation

1. **Required Libraries:** Verified and imported `transformers` (`5.22.1`), `datasets` (`5.2.0`), `peft` (`0.22.0`), `trl` (`1.19.0`), `accelerate` (`1.16.0`), `bitsandbytes` (`0.50.2`), and `sacrebleu` (`2.6.0`).
2. **GPU Availability & Hardware Check:**
   - **Detected Hardware:** Local execution ran on a 20-logical-core Intel CPU (`CUDA available: False`, `PyTorch 2.15.0+cpu`), with automatic 4-bit `bitsandbytes` QLoRA support (`NF4` + `FP16`/`BF16`) enabled whenever a CUDA GPU (such as a Google Colab Tesla T4 with ~14.6 GB VRAM) is present.
   - **Why a GPU is useful for LLM fine-tuning:** GPUs accelerate millions of parallel matrix multiplications in self-attention and MLP layers, provide high-bandwidth VRAM and mixed-precision (`FP16`/`BF16`) Tensor Cores for gradients/optimizer states, and enable 4-bit QLoRA quantization via `bitsandbytes`.
3. **Model Selection:** Loaded **`HuggingFaceTB/SmolLM2-360M-Instruct`** (`361,821,120` base parameters) using `dtype=torch.float32` on CPU (or 4-bit `BitsAndBytesConfig` on CUDA).
4. **Domain Dataset (`30` Training + `5` Unseen Test Pairs):** Created [computer_shop_qa.json](./dataset/computer_shop_qa.json) for **TechHaven Computer Shop** covering location, hours, SSD/RAM upgrades, custom PC builds, student discounts, warranty, payments, repairs, and delivery, formatted via `tokenizer.apply_chat_template()` (`64`–`86` tokens per example, mean `75.7`).
5. **LoRA Configuration (`peft`):** Configured `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")` targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` → **`4,341,760` trainable parameters (`1.1857%` of `366,162,880` total)**.
6. **Supervised Fine-Tuning (`trl.SFTTrainer`):** Trained for `6` epochs (`batch_size=5`, `gradient_accumulation_steps=2`, `lr=5e-4`, cosine schedule, `max_length=160`) in `136.4s`, reducing training loss to `1.8653`, and saved the LoRA adapter + tokenizer.
7. **Evaluation Setup (No In-Place Contamination):** Reloaded the base model cleanly and attached `PeftModel`, toggling `eval_model.disable_adapter()` for the **Original Base Model** and enabling the adapter for the **Fine-Tuned Model**.
8. **Comparison on Unseen & Seen Questions:** Evaluated both models deterministically (`do_sample=False`) on **5 unseen held-out questions** and **2 seen domain-fact questions**, computing `sacrebleu` corpus BLEU scores.

## 4. Results and Evidence

### 4.1 Quantitative Evaluation

| Metric | Original Base Model | Fine-Tuned LoRA Model |
|---|---:|---:|
| **Unseen Held-Out Test BLEU (5 Qs)** | `3.90` | **`8.91`** |
| **Combined Eval BLEU (7 Qs)** | `4.14` | **`8.60`** |
| **Final Training Loss (6 Epochs)** | — | `1.8653` |
| **Trainable Parameters** | `0` (frozen) | `4,341,760` (`1.1857%`) |

### 4.2 Sample Before vs. After Responses (Unseen Questions)

| Unseen Question | Original Base Model | Fine-Tuned LoRA Model |
|---|---|---|
| *If I buy a LKR 90,000 monitor from TechHaven, how much is delivery and can I pay in installments?* | `"As an AI, I don't have real-time access to current market prices or availability..."` | `"Yes, you can pay in installments. You can pay the full amount upfront, or you can pay the remaining balance in installments."` |
| *Can a university student get a discount when upgrading a laptop SSD at TechHaven?* | `"As an AI, I don't have real-time access to the current discounts or promotions..."` | `"Yes, TechHaven offers a 10% discount on laptops with a 1TB SSD."` |
| *How long can I hold a graphics card reservation at TechHaven without paying a deposit?* | `"At TechHaven Computer Shop, we offer a 30-day warranty... However, we do require a deposit... $100 to $200..."` | `"TechHaven does not charge a deposit for graphics card reservations."` |

Full side-by-side outputs are saved in [evaluation_comparison.csv](./results/evaluation_comparison.csv) and [evaluation_metrics.json](./results/evaluation_metrics.json).

### 4.3 Visual Evidence

#### Dataset Token Length Distribution
![Dataset Token Lengths](./screenshots/01-dataset-token-lengths.png)

#### SFTTrainer Training Loss Curve
![Training Loss Curve](./screenshots/02-training-loss.png)

#### Original vs. Fine-Tuned BLEU Score Comparison
![Model Evaluation](./screenshots/03-model-evaluation.png)

## 5. Observations

- **Style & Refusal Adaptation:** The original `SmolLM2-360M-Instruct` model frequently responded with generic AI disclaimers (`"As an AI, I don't have real-time access..."`) or US-dollar boilerplate (`"$10"`, `"$100 to $200 deposit"`). After 6 epochs of LoRA fine-tuning, the model stopped refusing and adopted concise, direct customer-support answers aligned with TechHaven policies (`10% discount`, `no deposit`, `installments`), more than doubling unseen test BLEU (`3.90` → `8.91`).
- **Clean Adapter Isolation Matters:** Calling `PeftModel.from_pretrained(base_model, ...)` modifies `base_model` in-place; explicitly using `eval_model.disable_adapter()` ensures a genuine baseline comparison rather than comparing the fine-tuned model against itself.
- **Exact Fact Recall Limits with Short LoRA Runs:** With only 30 training pairs and 6 epochs (`train_loss = 1.8653`), the model still occasionally fell back on pre-trained priors for specific numbers or locations (e.g., `"downtown Springfield"`, `"1-year warranty"` instead of `"42 Galle Road, Colombo 03"`, `"6-month warranty"`). Longer training with assistant-only loss masking—or pairing LoRA with Retrieval-Augmented Generation (RAG, Lab 05)—is better suited for exact, mutable store facts.

## 6. Learning Outcomes

- Verified GPU/CPU environments and configured portable LoRA (`FP32` on CPU) / 4-bit QLoRA (`NF4` on CUDA) pipelines using `peft` and `bitsandbytes`.
- Curated and chat-templated a 30+ pair domain-specific Q&A dataset for supervised fine-tuning.
- Trained parameter-efficient adapters (`1.19%` of parameters) using Hugging Face TRL's `SFTTrainer` and `SFTConfig`.
- Evaluated base vs. fine-tuned models on unseen held-out questions using `disable_adapter()` and `sacrebleu` BLEU metrics.
