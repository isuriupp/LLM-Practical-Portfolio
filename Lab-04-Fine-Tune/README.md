# Lab 04: Fine-Tuning an LLM Using LoRA / QLoRA

## 1. Laboratory Session

- **Laboratory:** Lab 04 – Fine-Tuning an LLM using LoRA/QLoRA
- **Topic:** Parameter-efficient fine-tuning (LoRA), supervised fine-tuning with TRL, and before/after model evaluation
- **Notebook:** [Lab04_LoRA_Fine_Tuning.ipynb](./notebooks/Lab04_LoRA_Fine_Tuning.ipynb)
- **Dataset:** [computer_shop_qa.json](./dataset/computer_shop_qa.json) (`30` train + `5` unseen test pairs)
- **Saved Adapter:** [models/techhaven_smollm2_lora/final_adapter/](./models/techhaven_smollm2_lora/final_adapter/)
- **Results & Screenshots:** [results/](./results/) | [screenshots/](./screenshots/)
- **Environment:** Python 3.14.6 (base Anaconda kernel), PyTorch `2.15.0+cpu`, CPU only (20 logical cores)

## 2. Objective

Fine-tune a compact, instruction-tuned causal language model (`HuggingFaceTB/SmolLM2-360M-Instruct`) on a domain-specific question-and-answer dataset for a fictional **TechHaven Computer Shop**. Fine-tuning uses Parameter-Efficient Fine-Tuning (**LoRA** via `peft`) and Hugging Face TRL's `SFTTrainer`. The original and fine-tuned models are then evaluated and compared on unseen test questions.

## 3. Tasks and Implementation

1. **Required Libraries:** Verified and imported `transformers` (`5.22.1`), `datasets` (`5.2.0`), `peft` (`0.22.0`), `trl` (`1.19.0`), `accelerate` (`1.16.0`), `bitsandbytes` (`0.50.2`), and `sacrebleu` (`2.6.0`).
2. **GPU Availability & Hardware Check:**
   - **Detected hardware:** no CUDA GPU (`CUDA available: False`, `PyTorch 2.15.0+cpu`), 20-logical-core Intel CPU. The notebook includes a 4-bit QLoRA path (`bitsandbytes` `NF4` + `FP16`/`BF16`) that switches on automatically when a CUDA GPU is present. Because this run was on CPU, standard LoRA in `FP32` was used and the QLoRA path was not run.
   - **Why a GPU is useful for LLM fine-tuning:** GPUs run the huge number of matrix multiplications in self-attention and MLP layers in parallel. They also provide high-bandwidth memory and mixed-precision (`FP16`/`BF16`) Tensor Cores for gradients and optimizer states, and enable 4-bit QLoRA quantization via `bitsandbytes`.
3. **Model Selection:** Loaded **`HuggingFaceTB/SmolLM2-360M-Instruct`** (`361,821,120` base parameters) with `dtype=torch.float32` on CPU.
4. **Domain Dataset (`30` Training + `5` Unseen Test Pairs):** Created [computer_shop_qa.json](./dataset/computer_shop_qa.json) covering location, opening hours, SSD/RAM upgrades, custom PC builds, student discounts, warranty, payments, repairs, and delivery. The 5 test questions are reworded or combine two training facts (e.g. delivery fee + installments). Each pair is stored in TRL's conversational **prompt–completion** format (system prompt + question → answer) and rendered with `tokenizer.apply_chat_template()` (`64`–`86` tokens per example, mean `75.7`).
5. **LoRA Configuration (`peft`):** `LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")` targeting `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, and `down_proj` gives **`4,341,760` trainable parameters (`1.1857%` of `366,162,880` total)**.
6. **Supervised Fine-Tuning (`trl.SFTTrainer`):** Trained for `30` epochs (`90` optimizer steps) with `batch_size=5`, `gradient_accumulation_steps=2`, `lr=1e-3`, a cosine schedule, `max_length=160`, and `completion_only_loss=True`. The notebook confirms that loss is computed only on the answer (37 of 78 tokens in example 1). Training took `642.1s` on CPU. The average training loss was `0.3834` and the final-step loss `0.0020`. The LoRA adapter and tokenizer were saved.
7. **Evaluation Setup (No In-Place Contamination):** Reloaded the base model cleanly and attached the saved adapter with `PeftModel`. `eval_model.disable_adapter()` gives the **Original Base Model**; with the adapter enabled it is the **Fine-Tuned Model**.
8. **Comparison on Unseen & Seen Questions:** Evaluated both models deterministically (`do_sample=False`) on **5 unseen held-out questions** and **2 seen training questions**, and computed `sacrebleu` corpus BLEU separately for unseen, seen, and all 7 questions.

**How to run:** Open the notebook in VS Code, select the **base (Python 3.14.6)** Anaconda kernel, and choose **Run All**. On CPU, training takes roughly 10–40 minutes depending on machine load. The first run also downloads the ~700 MB base model from Hugging Face.

## 4. Results and Evidence

### 4.1 Quantitative Evaluation

| Metric | Original Base Model | Fine-Tuned LoRA Model |
|---|---:|---:|
| **Unseen Held-Out BLEU (5 Qs)** | `3.90` | **`22.64`** |
| **Seen Training BLEU (2 Qs)** | `4.53` | **`100.00`** |
| **Combined BLEU (7 Qs)** | `4.14` | **`48.35`** |
| **Training Loss (average / final step)** | — | `0.3834` / `0.0020` |
| **Trainable Parameters** | `0` (frozen) | `4,341,760` (`1.1857%`) |
| **Training Time (CPU)** | — | `642.1s` (90 steps) |

The base model's answers are identical on every run because decoding is greedy. Fine-tuning on CPU is not bit-for-bit repeatable, so the fine-tuned results vary between runs. Three runs with identical settings scored `18.82`, `22.64` and `24.13` unseen BLEU, and seen BLEU was `100.00` every time. The numbers above come from the run saved in the notebook and [results/](./results/).

### 4.2 First Attempt vs. Final Training Setup

The first version of this notebook trained for 6 epochs on the full chat text. The fine-tuned model could not answer even its own training questions correctly, so the training setup was revised:

| | First attempt | Final setup |
|---|---|---|
| Loss computed on | Every token (system prompt, question, answer, plus a duplicated `<\|im_end\|>`) | Answer tokens only (`completion_only_loss=True`) |
| Epochs / optimizer steps / learning rate | 6 / 18 / `5e-4` | 30 / 90 / `1e-3` |
| Training loss at final step | ~`1.5` (still falling) | `0.0020` |
| Unseen / Combined BLEU | `8.91` / `8.60` | `22.64` / `48.35` |
| *"Where is TechHaven located?"* (training question) | `"...located in downtown Springfield."` | `"...located at 42 Galle Road, Colombo 03, right across from the University Technology Hub."` |
| *"How much does a basic laptop diagnostic check cost?"* (training question) | `"The basic laptop diagnostic check is free."` | `"...costs LKR 1,500, and the fee is waived if you proceed with a repair."` |

The first attempt's notebook also labelled `train_output.training_loss` as the "final" loss, but that value is the **average** over all steps. The notebook now reports the average and final-step loss separately.

### 4.3 Sample Before vs. After Responses (Final Model)

| Question | Original Base Model | Fine-Tuned LoRA Model | Correct? |
|---|---|---|---|
| *(Seen)* What is TechHaven Computer Shop and where is it located? | `"...located in the heart of the city..."` | `"TechHaven Computer Shop is a computer hardware and repair store located at 42 Galle Road, Colombo 03, right across from the University Technology Hub."` | ✅ Exact |
| *(Unseen)* Can a university student get a discount when upgrading a laptop SSD? | `"As an AI, I don't have real-time access to the current discounts..."` | `"Yes. University students with a valid student ID receive a 10% discount on SSD upgrades at TechHaven."` | ✅ Correct (omits the 45-minute install time) |
| *(Unseen)* What warranty does TechHaven give on refurbished laptops and replacement chargers? | `"...we offer a 1-year warranty on all refurbished laptops and replacement chargers..."` | `"Unopened refurbished laptops from TechHaven include a 2-year official manufacturer warranty plus 6 months of free in-store software support."` | ❌ Repeats the *brand-new* laptop answer (should be a 6-month warranty) |
| *(Unseen)* If I buy a LKR 90,000 monitor, how much is delivery and can I pay in installments? | `"As an AI, I don't have real-time access to current market prices..."` | `"Yes. You can pay the full amount of the LKR 90,000 monitor plus 12 months of rent on TechHaven's website or by phone, with a 10% deposit of LKR 45,000."` | ❌ Invented (should be free delivery + 0% installments) |
| *(Unseen)* How long can I hold a graphics card reservation without paying a deposit? | `"...we do require a deposit... typically $100 to $200..."` | `"Graphics card reservations at TechHaven are free for 45 days with a 15% deposit."` | ❌ Invented (should be 48 hours, no deposit) |

Full side-by-side outputs for all 7 questions are saved in [evaluation_comparison.csv](./results/evaluation_comparison.csv), and all metrics in [evaluation_metrics.json](./results/evaluation_metrics.json).

### 4.4 Visual Evidence

Screenshots are from the notebook in VS Code and are grouped by lab sheet task. Charts `01`–`03` are saved by the notebook itself.

#### Task 1 — Required Libraries
![Libraries installed](./screenshots/04-libraries-installed.png)

*Figure 1: Imports and the installed versions of `transformers`, `datasets`, `peft`, `trl`, `accelerate`, `bitsandbytes` and `sacrebleu`.*

#### Task 2 — GPU Availability
![GPU check](./screenshots/05-gpu-check.png)

*Figure 2: Why a GPU is useful for fine-tuning, and the hardware check: no CUDA GPU, a 20-core Intel CPU, so standard LoRA in FP32 is used.*

#### Task 3 — Model Selection
![Model loaded](./screenshots/06-model-loaded.png)

*Figure 3: `SmolLM2-360M-Instruct` loaded in standard LoRA (CPU FP32) mode with 361,821,120 parameters.*

#### Task 4 — Domain Dataset
![Dataset JSON](./screenshots/07-dataset-json.png)

*Figure 4: The custom TechHaven dataset file, with the shop details and the first training question/answer pairs.*

![Dataset formatted](./screenshots/08-dataset-formatted.png)

*Figure 5: 30 training pairs and 5 unseen test questions loaded, with one pair rendered through the model's chat template (64–86 tokens per example).*

![Dataset Token Lengths](./screenshots/01-dataset-token-lengths.png)

*Figure 6: Token length distribution of the 30 formatted training examples.*

#### Task 5 — LoRA Configuration
![LoRA config](./screenshots/09-lora-config.png)

*Figure 7: LoRA (`r=8`, `alpha=16`) applied to all attention and MLP projections, training 4,341,760 parameters (1.1857%).*

#### Task 6 — Supervised Fine-Tuning
![Training config](./screenshots/10-training-config.png)

*Figure 8: `SFTConfig` with 30 epochs, `lr=1e-3` and `completion_only_loss=True`, plus the check that only answer tokens carry loss.*

![Training output part 1](./screenshots/11-training-output-1.png)

*Figure 9: Dataset preparation and the answer-only loss check (37 of 78 tokens), followed by the start of the per-step loss log.*

![Training output part 2](./screenshots/11-training-output-2.png)

*Figure 10: End of the 90-step loss log and the training summary. Figures 9 and 10 were captured during earlier runs of the same code. This one shows 2357.9s and an average loss of 0.3853; the final saved run took 642.1s with an average loss of 0.3834. Training time and average loss vary between CPU runs, while the final-step loss (0.0020) and the curve shape are the same.*

![Training Loss Curve](./screenshots/02-training-loss.png)

*Figure 11: Training loss of the final run. It falls from ~2.8 to near zero by about step 35 and stays flat, showing the model has memorised its training answers.*

#### Tasks 7 & 8 — Evaluation and Comparison
![Evaluation unseen](./screenshots/12-evaluation-unseen.png)

*Figure 12: Reference, original-model and fine-tuned answers for unseen questions 1–3. The original model gives "As an AI…" disclaimers; the fine-tuned model answers as TechHaven staff and gets the student SSD discount right.*

![BLEU results](./screenshots/13-bleu-results.png)

*Figure 13: BLEU scores. Unseen 3.90 → 22.64, seen training questions 4.53 → 100.00, combined 4.14 → 48.35.*

![Model Evaluation](./screenshots/03-model-evaluation.png)

*Figure 14: BLEU comparison chart saved by the notebook.*

## 5. Observations

- **Style Adaptation:** The original `SmolLM2-360M-Instruct` model answered with generic AI disclaimers (`"As an AI, I don't have real-time access..."`) or invented US-style details (`"$10"` diagnostic, `"$100 to $200"` deposit, `"1-year warranty"`). After fine-tuning, every answer is a single short sentence written as TechHaven support staff (e.g. `"Yes. TechHaven..."`), with no disclaimers, and quotes prices in Sri Lankan rupees (LKR).
- **Memorisation vs. Generalisation:** The fine-tuned model reproduces its training answers word for word (seen BLEU `100.00`). On reworded unseen questions it is much weaker (BLEU `22.64`). Only 1 of the 8 key facts in the unseen answers was correct (the 10% student discount on SSD upgrades); the rest were invented, such as a "15% deposit" and "free for 45 days". Questions that combine two separate facts (delivery fee + installment rules) were never answered correctly.
- **Nearest-Memory Answers:** Asked about the warranty on *refurbished* laptops, the model repeated its memorised answer for *brand-new* laptops ("2-year official manufacturer warranty plus 6 months of free in-store software support"). It matches a new question to the most similar training question and recites that answer, instead of combining the correct facts (6-month warranty on refurbished laptops and on chargers).
- **Confident Errors After Memorisation:** On the graphics-card question, the first (undertrained) model gave a vague but nearly correct answer ("does not charge a deposit"). The final model gave a specific, confident, wrong one. Fine-tuning taught the model the *format* of TechHaven answers (prices in LKR, policy-style sentences) more reliably than the *facts*. That makes errors look more believable, which is a risk in a customer-support setting.
- **Answer-Only Loss & Training Length:** With loss on the full chat text, most of the signal went into re-learning the same system prompt in all 30 examples, and 18 steps were not enough. Answer-only loss and 90 steps fixed this. The loss curve also shows the loss reaches almost zero by about step 35 (~12 epochs), and the remaining steps only memorise further. With a validation split, early stopping would choose a shorter run.
- **Clean Adapter Isolation Matters:** `PeftModel.from_pretrained(base_model, ...)` modifies `base_model` in place. Using `eval_model.disable_adapter()` on a freshly loaded base model ensures a genuine baseline, rather than comparing the fine-tuned model against itself.
- **Small, Noisy Evaluation:** With only 5 unseen questions, BLEU varied between `18.82` and `24.13` across three runs with identical settings, and it rewards wording overlap rather than factual correctness. Checking key facts by hand (Section 4.3) gives a clearer picture than BLEU alone.
- **When to Use Fine-Tuning vs. RAG:** Fine-tuning reliably changed tone, format, and domain vocabulary, but stored facts unreliably and cannot be updated without retraining. Exact, changeable store facts (prices, hours, policies) are better served by Retrieval-Augmented Generation (RAG, Lab 05), which looks facts up at answer time. The two approaches can be combined: fine-tuning for style, RAG for facts.

## 6. Learning Outcomes

- Checked GPU/CPU availability and built a portable pipeline: standard LoRA (`FP32`) on CPU, with a 4-bit QLoRA (`NF4`) path for CUDA GPUs.
- Created and chat-templated a 30+ pair domain-specific Q&A dataset in TRL's prompt–completion format.
- Trained a parameter-efficient adapter (`1.19%` of parameters) with Hugging Face TRL's `SFTTrainer`. Diagnosed an undertrained first attempt and fixed it with answer-only loss and a longer schedule.
- Evaluated base vs. fine-tuned models on seen and unseen questions using `disable_adapter()`, `sacrebleu` BLEU, and manual fact checking.
- Learned the difference between memorising training data and generalising to new questions, and when RAG is a better fit than fine-tuning.
