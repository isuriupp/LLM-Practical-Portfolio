# Lab 03: Developing a Tiny Transformer Language Model

## 1. Laboratory Session

- **Laboratory:** Lab 03 – Developing a Tiny Transformer Language Model
- **Topic:** Character-level tokenization, decoder-only Transformer architecture, language-model training, perplexity, and text generation
- **Notebook:** [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb)
- **Saved Models:** [models/](./models/)
- **Results & Plots:** [results/](./results/)
- **Screenshots:** [screenshots/](./screenshots/)
- **Dataset:** [roneneldan/TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)
- **Environment:** Python 3.14.6 (base Anaconda kernel), PyTorch `2.15.0+cpu`, Hugging Face `datasets` 5.2.0, Gradio 6.33.0, CPU only

## 2. Objective

Design, implement, train, evaluate, and experiment with a character-level decoder-only Transformer language model built from scratch in PyTorch, using a subset of the `roneneldan/TinyStories` dataset. The lab also examines how architectural hyperparameters, training duration, and sampling settings affect next-character prediction and story generation.

## 3. Tasks and Implementation

All 11 lab sheet tasks, plus the optional Gradio interface and performance discussion, were implemented and executed in [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb):

1. **Load & Explore Dataset:** Streamed the first **300** stories from `roneneldan/TinyStories`, inspected sample stories, and analysed character length (`mean = 811.85`, `min = 387`, `max = 1,225`) and word count (`mean = 155.38`, `min = 72`, `max = 242`) distributions.
2. **Text Preprocessing & Tokenization:** Built a sorted character-level vocabulary (**70** unique characters across **243,854** total characters) with `encode()` and `decode()` helpers, and checked that a sample sentence round-trips through both.
3. **Training Data Preparation:** Applied an 80/20 split (`195,083` training tokens / `48,771` validation tokens) and implemented `get_batch()` (`batch_size = 32`, `block_size = 64`). It produces input/target pairs `(x, y)` where `y` is `x` shifted one character ahead.
4. **Transformer Architecture (`TinyTransformerLM`):** Built in PyTorch using:
   - `nn.Embedding` token and positional embeddings
   - `CausalSelfAttentionHead` with lower-triangular causal masking (`tril`) and $1/\sqrt{d_k}$ scaling
   - `MultiHeadAttention` with parallel heads and an output projection
   - `FeedForward` MLP (`n_embd -> 4 * n_embd -> n_embd`, `GELU`, dropout)
   - `TransformerBlock` with Pre-LayerNorm (`nn.LayerNorm`) and residual connections
   - A final `LayerNorm` and linear language-model head, plus a `generate()` method with temperature and top-$k$ sampling
5. **Initialize the Model:** Configured `nn.CrossEntropyLoss()` and `AdamW` (`lr = 3e-4`, `dropout = 0.1`). The baseline 2-layer, 4-head model (`n_embd = 96`) has **242,950** parameters.
6. **Train the Model:** Trained for 8 epochs of `100` steps each. Each step computes the cross-entropy loss, backpropagates, and updates the weights. Each "epoch" is 100 randomly sampled batches (100 × 32 × 64 ≈ 205k characters), which is roughly one pass over the 195k-character training split.
7. **Monitor Training:** Recorded training and validation loss for all 8 epochs in a table and plotted the loss curves.
8. **Evaluate the Model:** Computed the final 40-batch validation loss (`2.1185`) and perplexity (`8.32`).
9. **Generate Stories:** Generated text from `"Once upon a time"` and `"One day, a little"`, comparing `temperature=0.8, top_k=20` against unconstrained `temperature=1.0, top_k=None`.
10. **Experiment with Model Settings:** Trained and benchmarked five configurations that vary the number of Transformer layers (`1`, `2`, `3`), attention heads (`2`, `4`), and epochs (`5`, `8`, `12`).
11. **Save the Trained Model:** Saved the best checkpoint (`tiny_transformer_model.pt`, weights + vocabulary), its configuration and loss history (`tiny_transformer_config.json`), and generated outputs (`generated_stories.txt`). The checkpoint was then reloaded into a fresh model to confirm inference works.
12. **Optional – Gradio Chat Window:** Wrapped the reloaded model in a `gradio.Interface` (`generate_story_ui`) with a prompt box and sliders for length and temperature, launched locally at `http://127.0.0.1:7860`. If a prompt is blank or has no characters from the training vocabulary (e.g. `"2024"`), the UI falls back to `"Once upon a time"`. Without this fallback, the empty context caused an `IndexError`.
13. **Optional – Performance Discussion:** Summarised the mechanisms used to improve training and generation (see the final notebook cell and [Section 5](#5-observations)).

**How to run:** Open the notebook in VS Code, select the **base (Python 3.14.6)** Anaconda kernel (it has `torch`, `datasets` and `gradio`), and choose **Run All**. A full run takes about 4–5 minutes on CPU and needs internet access to stream TinyStories.

## 4. Results and Evidence

### 4.1 Reproducibility

The seed is fixed (`SEED = 42`) and reset before each model is created. The notebook was re-run three times on CPU: every loss, perplexity, generated story, chart, and saved config came out identical each time. Only the wall-clock training times change between runs. The times below come from the run saved in the notebook.

### 4.2 Baseline Training Progression (2 Layers, 4 Heads, 8 Epochs)

| Epoch | Training Loss | Validation Loss |
|---:|---:|---:|
| 1 | 2.6550 | 2.6851 |
| 2 | 2.4773 | 2.4983 |
| 3 | 2.3932 | 2.4295 |
| 4 | 2.3204 | 2.3428 |
| 5 | 2.2741 | 2.2954 |
| 6 | 2.1990 | 2.2235 |
| 7 | 2.1400 | 2.1720 |
| 8 | 2.0978 | 2.1186 |

Final 40-batch evaluation: **validation loss `2.1185`, perplexity `8.32`** (training time `43.2s`).

### 4.3 Hyperparameter Experiment Comparison

| Configuration | Layers | Heads | Epochs | Parameters | Val Loss | Perplexity | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2 Layers, 4 Heads, 12 Epochs** | 2 | 4 | 12 | 242,950 | **1.9587** | **7.09** | 61.8 |
| 3 Layers, 4 Heads, 8 Epochs | 3 | 4 | 8 | 354,502 | 2.0603 | 7.85 | 63.0 |
| Baseline (2 Layers, 4 Heads, 8 Epochs) | 2 | 4 | 8 | 242,950 | 2.1185 | 8.32 | 43.2 |
| 2 Layers, 4 Heads, 5 Epochs | 2 | 4 | 5 | 242,950 | 2.2886 | 9.86 | 27.0 |
| 1 Layer, 2 Heads, 5 Epochs | 1 | 2 | 5 | 131,398 | 2.3058 | 10.03 | 11.1 |

The best configuration (2 layers, 4 heads, 12 epochs) was saved as the final checkpoint.

### 4.4 Sample Generated Output (Best Model, Reloaded Checkpoint)

Prompt: `"Once upon a time"` (`temperature=0.8`, `top_k=20`, 150 new characters)

> `Once upon a timed of wat fe not a pow. Heat was in cand it's a dul to beted the pillay the norlo f win hisgag said, scittist. Lith spot the ing the fund he hir harden`

Full samples are saved in [generated_stories.txt](./results/generated_stories.txt).

### 4.5 Saved Artifacts

| Artifact | Path | Description |
|---|---|---|
| Notebook | [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb) | All tasks with saved outputs |
| Best Checkpoint | [tiny_transformer_model.pt](./models/tiny_transformer_model.pt) | PyTorch weights, model config and character vocabulary (`stoi` / `itos`) |
| Config & Metrics | [tiny_transformer_config.json](./models/tiny_transformer_config.json) | Hyperparameters and per-epoch loss history of the best model |
| Generated Stories | [generated_stories.txt](./results/generated_stories.txt) | Outputs for the three prompt / sampling settings |
| Plots | [01-story-length-distribution.png](./results/01-story-length-distribution.png), [02-loss-curves.png](./results/02-loss-curves.png), [03-experiment-comparison.png](./results/03-experiment-comparison.png) | Charts saved by the notebook |

### 4.6 Visual Evidence

Screenshots were taken from the notebook in VS Code and are grouped by lab sheet task.

#### Environment Setup
![Environment setup](./screenshots/01-environment-setup.png)

*Figure 1: Libraries imported, output folders created, and the device confirmed as `PyTorch: 2.15.0+cpu | Device: cpu`.*

#### Task 1 — Load and Explore the Dataset
![Dataset loaded](./screenshots/02-dataset-loaded.png)

*Figure 2: 300 TinyStories streamed from Hugging Face (single `text` column), with the first sample story printed. The Hugging Face warning about unauthenticated requests is harmless: no token is needed for this public dataset.*

![Dataset statistics](./screenshots/03-dataset-statistics.png)

*Figure 3: Summary statistics. Stories average 811.85 characters and 155.38 words.*

![Story length distribution](./results/01-story-length-distribution.png)

*Figure 4: Distribution of story lengths in characters and words.*

#### Task 2 — Preprocess the Text
![Tokenization](./screenshots/04-tokenization.png)

*Figure 5: Character vocabulary of 70 symbols built from 243,854 characters, with a sentence encoded to integer IDs and decoded back unchanged.*

#### Task 3 — Prepare Training Data
![Training batches](./screenshots/05-training-batches.png)

*Figure 6: 80/20 train/validation split, `[32, 64]` input and target batches, and how each target is the next character of the input.*

#### Task 4 — Build the Transformer Architecture
![Attention code](./screenshots/06-architecture-attention.png)

*Figure 7: Causal self-attention head (scaled dot-product attention with a `tril` mask) and multi-head attention with output projection.*

![Model code](./screenshots/07-architecture-model.png)

*Figure 8: Feed-forward network, Pre-LayerNorm Transformer block with residual connections, and the full `TinyTransformerLM` with token and position embeddings.*

#### Task 5 — Initialize the Model
![Model initialised](./screenshots/08-model-initialised.png)

*Figure 9: Baseline model with 242,950 parameters, `CrossEntropyLoss`, and `AdamW` (`lr = 0.0003`).*

#### Task 6 — Train the Model
![Training loop](./screenshots/09-training-loop.png)

*Figure 10: Training loop with per-epoch evaluation. Losses fall from 2.6851 to 2.1186 (validation) over 8 epochs. This screenshot was taken from an earlier run (36.5s). The losses are identical in every run because the seed is fixed; only the time differs (43.2s in the saved notebook).*

#### Task 7 — Monitor Training
![Loss table and curve](./screenshots/10-loss-table-and-curve.png)

*Figure 11: Per-epoch loss table and training vs. validation loss curves. The two curves stay close together, so there is no sign of overfitting.*

#### Task 8 — Evaluate the Model
![Evaluation and perplexity](./screenshots/11-evaluation-perplexity.png)

*Figure 12: Final 40-batch validation loss of 2.1185 and perplexity of 8.32 for the baseline model.*

#### Task 9 — Generate Stories
![Generated stories](./screenshots/12-generated-stories.png)

*Figure 13: Stories generated from two prompts. The `temperature=1.0, top_k=None` sample is noisier, with blank lines and stray encoding symbols (`â€œ™`).*

#### Task 10 — Experiment with Model Settings
![Experiment results](./screenshots/13-experiment-results.png)

*Figure 14: Five configurations ranked by validation loss, with a generated sample from each. This screenshot was taken from an earlier run (times 53.9s, 53.6s, 36.5s, 22.5s and 9.2s). Losses and perplexities match the saved notebook exactly; only the times differ (see Section 4.3).*

![Experiment charts](./screenshots/14-experiment-charts.png)

*Figure 15: Validation loss per epoch and final perplexity for each configuration. The baseline, 5-epoch and 12-epoch runs share an architecture and seed, so their curves sit exactly on top of each other and only the 12-epoch (purple) line is visible.*

#### Task 11 — Save the Trained Model
![Model saved and reloaded](./screenshots/15-model-saved-reloaded.png)

*Figure 16: Best configuration (2 layers, 4 heads, 12 epochs) saved, reloaded into a fresh model, and used to generate text.*

![Saved files](./screenshots/18-saved-files.png)

*Figure 17: Saved checkpoint and config in `models/`, plus plots and generated stories in `results/`.*

#### Optional — Gradio Chat Window
![Gradio cell output](./screenshots/16-gradio-cell-output.png)

*Figure 18: Gradio interface code with a smoke test, the out-of-vocabulary prompt test (`"2024"` falls back to `"Once upon a time"`), and the local server URL.*

![Gradio UI](./screenshots/17-gradio-ui.png)

*Figure 19: The Tiny Transformer Story Generator running in the browser at `http://127.0.0.1:7860`, serving the saved checkpoint, generating a story from "One day, a little girl".*

## 5. Observations

- **Effect of Training Duration:** Extending training from 5 → 8 → 12 epochs for the 2-layer, 4-head model steadily lowered validation loss (`2.2886` → `2.1185` → `1.9587`) and perplexity (`9.86` → `8.32` → `7.09`). At epoch 12 the gap between training (`1.9287`) and validation (`1.9580`) loss is still only about `0.03`, so the model is not yet overfitting the 300-story corpus. The longer run would likely keep improving with more epochs.
- **Controlled Comparison Through a Fixed Seed:** Because the seed is reset before each model is created, the 5-, 8- and 12-epoch runs follow exactly the same training path for their shared epochs. For example, the 12-epoch run's validation loss after epoch 8 (`2.1186`) is identical to the baseline's. Differences between these three runs are therefore due to training length alone, not to random variation (Figure 15).
- **Effect of Depth & Attention Heads:** Adding a third layer at 8 epochs lowered perplexity from `8.32` to `7.85` (+111,552 parameters), but increased CPU training time from `43.2s` to `63.0s`. Training the 2-layer model for 12 epochs reached a lower perplexity (`7.09`) in a similar time (`61.8s`), so with this budget, extra training helped more than extra depth. The 1-layer, 2-head model (`PPL = 10.03`) was the weakest. It changed layers and heads together, so that comparison does not separate their individual effects.
- **Sampling Quality & Character-Level Limits:** With `top_k=20` and `temperature=0.8`, the baseline model produced short real words (`the`, `was`, `she`, `this`, `and`, `to`), and the best 12-epoch model added a few more (`said`, `spot`, `not`). Unconstrained `temperature=1.0` produced more noise: run-on fragments (`Onomm dgay`), stray blank lines, and encoding symbols (`â€œ™`). However, a character-level model trained on 300 stories on CPU still invents non-words: `block_size=64` covers only ~12 words of context, and character tokenization has to learn spelling from scratch.
- **Dataset Encoding Artefacts:** 48 of the 300 stories contain mis-encoded punctuation (`â€œ` instead of `“`, `â€™` instead of `’`), so 4 of the 70 vocabulary characters (`â`, `€`, `™`, `œ`) are encoding noise rather than real text. The model learns these as normal characters and sometimes reproduces them at higher temperatures. Repairing the text before building the vocabulary (e.g. with `ftfy`) would remove them.
- **Robust Inference Input:** Character-level `encode()` silently drops characters it has never seen. The vocabulary contains only two digits (`3` and `8`), so a prompt such as `"2024"` became an empty input and crashed generation. The Gradio function now falls back to a default prompt in that case.
- **Performance Mechanisms:** Pre-LayerNorm, residual connections, scaled dot-product attention ($1/\sqrt{d_k}$), causal masking, `AdamW`, dropout, and top-$k$/temperature sampling stabilise training and generation. Further major gains would come from subword/BPE tokenization, more TinyStories data, learning-rate warmup/cosine decay, weight tying, and GPU training.

## 6. Learning Outcomes

- Implemented a decoder-only Transformer language model in PyTorch from individual attention, feed-forward, normalization, and residual components.
- Built character-level tokenization and next-character training batches from Hugging Face's `roneneldan/TinyStories` dataset.
- Monitored cross-entropy training/validation loss curves and evaluated language models using perplexity.
- Ran controlled experiments across Transformer layers, attention heads, and training length, and learned how a fixed seed makes those comparisons fair.
- Saved and reloaded model checkpoints for reproducible inference, and served the model through an interactive Gradio interface.
- Recognised practical issues outside the model itself, such as dataset encoding errors and unseen input characters, and handled them.
