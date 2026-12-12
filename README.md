# Transformer-Model

My senior project at BYU-Idaho (CSE 499). I built a small GPT-style transformer from scratch in PyTorch to really understand how self-attention works, and trained it on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) to write short kids' stories. Then I added newer parts one at a time (RMSNorm, warmup and clipping, grouped-query attention, RoPE) and measured each one against the same baseline.

**Demo video:** https://youtu.be/kSa3PtyXFao

**Live dashboard:** https://seth-transformer-from-scratch.streamlit.app

## What's in here

- `gpt/` has the model itself (attention, feed-forward blocks, LayerNorm or RMSNorm, grouped-query attention, learned or rotary position embeddings), plus the config, batching, tokenizer, and text generation
- `prepare_data.py` tokenizes TinyStories with the GPT-2 tokenizer (`tiktoken`) and saves it as `.bin` files so training can memory-map them
- `train.py` is the training loop (AdamW, optional LR warmup and gradient clipping, checkpoints)
- `evaluation/` measures perplexity, memory use, and speed, and logs every run to `results.jsonl` (with its loss curve, training time, and settings)
- `dashboard.py` is a Streamlit app for comparing runs
- `tests/` has the pytest tests (attention masking, starting loss, memorizing one batch, RMSNorm, GQA, RoPE, warmup and clipping, data, and result logging)

## Results

Every run uses the same model: about 49M params, 6 layers, 6 heads, 384-dim embeddings, 256-token context. Each one trains for 5,000 steps on my RTX 5060 Ti (about 17 minutes) and is measured on the same validation slice. Lower perplexity is better.

| Run | What changed | Params | Val perplexity | vs baseline |
|---|---|---|---|---|
| Baseline | LayerNorm, learned positions, lr 3e-4 | 49.39M | 6.816 | |
| RMSNorm | LayerNorm swapped for my RMSNorm | 49.39M (−4,608) | 6.815 | same |
| Higher LR | lr 1e-3, nothing else | 49.39M | 355 (stalled) | |
| Higher LR + clipping | lr 1e-3, clip 1.0 | 49.39M | 6.049 | 11% better |
| Higher LR + warmup | lr 1e-3, 200 warmup steps | 49.39M | 6.043 | 11% better |
| Higher LR + both | lr 1e-3, warmup and clip | 49.39M | 6.044 | 11% better |
| GQA | 2 key/value heads instead of 6 | 48.21M (−1.18M) | 7.096 | 4% worse |
| RoPE | rotary positions, no position table | 49.29M (−98,304) | 6.086 | 11% better |

What I took from it:

- **RMSNorm** gave the same quality with a few fewer parameters, but wasn't faster. My version runs as several separate GPU operations, while PyTorch's LayerNorm is one fused kernel.
- **Higher learning rate**: 1e-3 on its own completely stalled training. Warmup alone or clipping alone fixes it, and the fixed runs beat the baseline by about 11%.
- **GQA** cut 1.18M parameters and would make the KV cache 3 times smaller, but cost about 4% perplexity. Memory and speed didn't change, because my code doesn't have a KV cache, which is where GQA actually saves.
- **RoPE** was the best single change at the baseline's learning rate: about 11% better with no position table, at about the same speed. That's from one run so far.

The baseline reproduces exactly: four runs with the same seed (Oct 27 to Dec 12) all gave 6.816. Every run, with all of its settings, is in `evaluation/results.jsonl`, and the latest baseline training log is in `logs/baseline_train_log.txt`.

## Dashboard

The dashboard is live at https://seth-transformer-from-scratch.streamlit.app, or run `streamlit run dashboard.py` locally:

- **Findings so far**: one card per experiment with its best result against the baseline
- **Recipes**: every run as a table, with filters by method, a perplexity chart, and loss curves
- **Compare two**: pick any two runs and see what changed and the difference in each measure
- **Experiment log**: the question, result, and verdict of each experiment

Every method has a one-minute explanation with its equation and the paper it comes from. New runs show up after a refresh, with no code changes.

## Running it

```bash
pip install -r requirements.txt    # pulls the CUDA 12.8 build of PyTorch

# put TinyStoriesV2-GPT4-train.txt and TinyStoriesV2-GPT4-valid.txt in data/
python prepare_data.py
python train.py                    # trains the baseline, evaluates, then prints a few sample stories
python -m gpt.generate             # writes stories from a saved checkpoint
streamlit run dashboard.py
pytest
```

`train.py` is set to the baseline. To try a different recipe, edit the `TrainConfig` and `GptConfig` lines in `train.py`. For example `norm="rmsnorm"`, `n_kv_head=2` for GQA, `pos="rope"`, or `grad_clip=1.0` and `warmup_iters=200`. Give each run its own `run_name` so it gets its own line in the results.

## Not done yet

- **KV cache** for faster generation. It's also what would show GQA's memory savings.
- **Multi-head latent attention**, which only pays off with a KV cache and needs its own version of RoPE.
- **SwiGLU**, which I cut to keep the scope manageable.
