# Lab 03: Developing a Tiny Transformer Language Model

## 1. Laboratory Session

- **Laboratory:** Lab 03 – Developing a Tiny Transformer Language Model
- **Notebook:** [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb)
- **Saved Models:** [models/](./models/)
- **Results & Plots:** [results/](./results/)
- **Dataset:** [roneneldan/TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories)

## 2. Objective

Design, implement, train, evaluate, and experiment with a character-level decoder-only Transformer language model from scratch in PyTorch on a subset of the `roneneldan/TinyStories` dataset, and analyze how architectural hyperparameters, training duration, and sampling/normalization mechanisms affect next-token prediction and story generation.

## 3. Tasks and Implementation

All 11 tasks and the optional Gradio interface + performance discussion were implemented and executed in [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb):

1. **Load & Explore Dataset:** Streamed the first **300** stories from `roneneldan/TinyStories`, inspected sample stories, and analyzed character length (`mean = 811.85`, `min = 387`, `max = 1,225`) and word count (`mean = 155.38`, `min = 72`, `max = 242`) distributions.
2. **Text Preprocessing & Tokenization:** Built a sorted character-level vocabulary (**70** unique characters across **243,854** total characters) with `encode()` and `decode()` helpers.
3. **Training Data Preparation:** Applied an 80/20 split (`195,083` training tokens / `48,771` validation tokens) and implemented `get_batch()` (`batch_size = 32`, `block_size = 64`) producing next-character shifted `(x, y)` sequences.
4. **Transformer Architecture (`TinyTransformerLM`):** Built in PyTorch (`2.15.0+cpu`) using:
   - `nn.Embedding` token and positional embeddings
   - `CausalSelfAttentionHead` with lower-triangular causal masking (`tril`) and $1/\sqrt{d_k}$ scaling
   - `MultiHeadAttention` with parallel heads and output projection
   - `FeedForward` MLP (`n_embd -> 4 * n_embd -> n_embd`, `GELU`, dropout)
   - `TransformerBlock` with Pre-LayerNorm (`nn.LayerNorm`) and residual connections
5. **Initialize the Model:** Configured `nn.CrossEntropyLoss()` and `AdamW` (`lr = 3e-4`, `dropout = 0.1`); baseline 2-layer, 4-head model (`n_embd = 96`) has **242,950** parameters.
6. **Train the Model:** Fed input/target batches over 8 epochs (`100` steps/epoch), computing cross-entropy loss, backpropagating, and updating weights.
7. **Monitor Training:** Recorded training and validation loss across all 8 epochs in a table and plotted the loss curves (`02-loss-curves.png`).
8. **Evaluate the Model:** Computed final 40-batch validation loss (`2.1185`) and perplexity (`8.32`).
9. **Generate Stories:** Generated text from `"Once upon a time"` and `"One day, a little"`, comparing `temperature=0.8, top_k=20` against unconstrained `temperature=1.0, top_k=None`.
10. **Experiment with Model Settings:** Trained and benchmarked five configurations varying Transformer layers (`1`, `2`, `3`), attention heads (`2`, `4`), and epochs (`5`, `8`, `12`).
11. **Save the Trained Model & Optional Gradio UI:** Saved the best checkpoint (`tiny_transformer_model.pt`), configuration/metrics (`tiny_transformer_config.json`), and generated outputs (`generated_stories.txt`), reloaded the checkpoint to verify inference, wrapped it in a `gradio.Interface` (`generate_story_ui`), and discussed Transformer performance mechanisms.

## 4. Results and Evidence

### 4.1 Baseline Training Progression (2 Layers, 4 Heads, 8 Epochs)

- **Epoch 1:** Train Loss `2.6550` | Val Loss `2.6851`
- **Epoch 4:** Train Loss `2.3204` | Val Loss `2.3428`
- **Epoch 8:** Train Loss `2.0978` | Val Loss `2.1186` (Final 40-batch Eval Val Loss: `2.1185`, **Perplexity: `8.32`**, Runtime: `36.5s`)

### 4.2 Hyperparameter Experiment Comparison

| Configuration | Layers | Heads | Epochs | Parameters | Val Loss | Perplexity | Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2 Layers, 4 Heads, 12 Epochs** | 2 | 4 | 12 | 242,950 | **1.9587** | **7.09** | 53.9 |
| 3 Layers, 4 Heads, 8 Epochs | 3 | 4 | 8 | 354,502 | 2.0603 | 7.85 | 53.6 |
| Baseline (2 Layers, 4 Heads, 8 Epochs) | 2 | 4 | 8 | 242,950 | 2.1185 | 8.32 | 36.5 |
| 2 Layers, 4 Heads, 5 Epochs | 2 | 4 | 5 | 242,950 | 2.2886 | 9.86 | 22.5 |
| 1 Layer, 2 Heads, 5 Epochs | 1 | 2 | 5 | 131,398 | 2.3058 | 10.03 | 9.2 |

### 4.3 Sample Generated Output (`2 Layers, 4 Heads, 12 Epochs`, Reloaded Checkpoint)

Prompt: `"Once upon a time"`

> `Once upon a timed of wat fe not a pow. Heat was in cand it's a dul to beted the pillay the norlo f win hisgag said, scittist. Lith spot the ing the fund he hir harden bure a to`

Full samples are saved in [generated_stories.txt](./results/generated_stories.txt).

### 4.4 Saved Artifacts & Plots

| Artifact | Path | Description |
|---|---|---|
| Notebook | [Lab03_Tiny_Transformer.ipynb](./notebooks/Lab03_Tiny_Transformer.ipynb) | Clean topic-and-code notebook |
| Best Checkpoint | [tiny_transformer_model.pt](./models/tiny_transformer_model.pt) | Saved PyTorch weights and character vocabulary |
| Config & Metrics | [tiny_transformer_config.json](./models/tiny_transformer_config.json) | Hyperparameters and loss/perplexity history |
| Generated Stories | [generated_stories.txt](./results/generated_stories.txt) | Prompt generation outputs |

#### Story Length & Word Count Distribution
![Story Length Distribution](./results/01-story-length-distribution.png)

#### Baseline Training vs. Validation Loss
![Loss Curves](./results/02-loss-curves.png)

#### Model Configuration & Perplexity Comparison
![Experiment Comparison](./results/03-experiment-comparison.png)

## 5. Observations

- **Effect of Training Duration:** Extending training from 5 → 8 → 12 epochs for the 2-layer, 4-head model steadily lowered validation loss (`2.2886` → `2.1185` → `1.9587`) and perplexity (`9.86` → `8.32` → `7.09`) without overfitting on the 300-story corpus.
- **Effect of Depth & Attention Heads:** Increasing capacity from 1 layer / 2 heads (`PPL = 10.03`) to 2 layers / 4 heads (`PPL = 9.86` at 5 epochs) and 3 layers / 4 heads (`PPL = 7.85` at 8 epochs vs. `8.32` for 2 layers) consistently improved next-character prediction, at the cost of higher CPU runtime (`53.6s` vs. `36.5s`).
- **Sampling Quality & Character-Level Limits:** Adding `top_k=20` and `temperature=0.8` produced cleaner English words (`the`, `said`, `was`, `spot`, `home`, `she`) and fewer stray characters than unconstrained `temperature=1.0`. However, a character-level model trained on 300 stories on CPU still invents non-words because `block_size=64` spans only ~10–12 words and character tokenization requires learning spelling from scratch.
- **Performance Mechanisms:** Pre-LayerNorm, residual connections, scaled dot-product attention ($1/\sqrt{d_k}$), causal masking, `AdamW`, dropout, and top-$k$/temperature sampling stabilize training and generation; further major gains would come from subword/BPE tokenization, larger TinyStories splits, learning-rate warmup/cosine decay, weight tying, and GPU training.

## 6. Learning Outcomes

- Implemented a decoder-only Transformer language model in PyTorch from individual attention, feed-forward, normalization, and residual components.
- Built character-level tokenization and shifted next-token sequence batching from Hugging Face's `roneneldan/TinyStories` dataset.
- Monitored cross-entropy training/validation loss curves and evaluated language models using perplexity.
- Conducted controlled ablation experiments across Transformer layers, attention heads, and epochs, and persisted/reloaded model checkpoints for reproducible inference and Gradio UI integration.
