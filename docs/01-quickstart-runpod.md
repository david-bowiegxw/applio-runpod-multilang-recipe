# Quickstart: train your voice on RunPod (~90 minutes)

End-to-end walkthrough from blank account to downloaded `.pth` + `.index` files. Based on a successful first run: 30 minutes of clean Chinese audio → trained chinese-hubert-base RVC model in 1h 5m on RTX A5000.

---

## Prerequisites

- RunPod account ([runpod.io](https://runpod.io))
- ~$0.50 credit (RTX A5000 ≈ $0.25/hour, you'll use ~2 hours including setup)
- 6–10 clean vocal audio clips, totaling **20–40 minutes** (isolated voice, no music, no background noise, no other voices)
- Local SSH keypair if you want SSH access for debugging (recommended)

## Step 1: Create the pod

In the RunPod console → Pods → New Pod:

- **Template**: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (search for "pytorch 2.4 cuda 12.4")
- **GPU**: RTX A5000 (24 GB, ~$0.25/hour) — adequate for our recipe. A100 / 4090 if you want faster.
- **Container Disk**: 30 GB
- **Volume Disk**: 50 GB persistent (so you don't lose work when pod stops)
- **Expose HTTP Ports**: 8888 (Jupyter)
- **Expose TCP Ports**: 22 (SSH)
- ✅ Start Jupyter Notebook
- ✅ SSH Access (paste your public key in account settings first)

Once the pod is running, click "Connect" → Jupyter Lab to open the notebook UI.

## Step 2: Upload notebook + dataset

In Jupyter file browser:

1. Drag `applio_myvoice_runpod.ipynb` into the file list
2. Create `/workspace/dataset/` folder and drag your audio files in
   ```bash
   # via SSH if you prefer:
   mkdir -p /workspace/dataset
   # then `scp` your files in from your laptop
   ```

Supported formats: `.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`. The notebook auto-resamples.

## Step 3: Run the notebook cells in order

Open `applio_myvoice_runpod.ipynb` and run cells **1 → 10 sequentially**. Each cell prints clear success / failure output.

### Cell 1: Setup (~5 sec)
Detects GPU, sets `EMBEDDER` (default: `chinese-hubert-base`), writes config to `/workspace/_applio_config.json`.

To train a different language version, change `EMBEDDER` at the top:
```python
EMBEDDER = "contentvec"           # → myvoice_universal (multilingual)
EMBEDDER = "japanese-hubert-base" # → myvoice_jp
EMBEDDER = "korean-hubert-base"   # → myvoice_ko
```

### Cell 2: Install Applio + dependencies (~3-5 min)
Clones Applio, installs ALL pinned dependencies in the correct order. End shows a verification table — expect all ✓ marks. If any FAIL, see [troubleshooting.md](03-troubleshooting.md).

### Cell 3: Download pretrained models (~2-3 min)
Downloads `f0G40k.pth`, `f0D40k.pth`, `rmvpe.pt`, and the active embedder + `contentvec` fallback to `/workspace/_pretrained_cache/` and symlinks them into Applio's expected paths.

### Cell 4: Preflight checks (~30 sec)
**Critical safety net.** Verifies:
- `transformers.HubertModel` imports
- `rmvpe.pt` exists and is the right size
- Active embedder files are in place
- RMVPE actually initializes and runs a dummy F0 inference

If this passes 4/4, the rest of the pipeline will not silently crash.

### Cell 5: Detect dataset (~10 sec)
Reads your audio files with `ffprobe` and prints duration, sample rate, channels. Total should be 20-60 min.

### Cell 6: Preprocess (~3-5 min)
Applio slices your audio at silences into ~3s chunks, resamples to 40k + 16k.

Output: `/workspace/Applio/logs/<MODEL_NAME>/sliced_audios/` (~700 chunks for 30 min input).

### Cell 7: Extract F0 + HuBERT features (~5-10 min)
For each chunk, extracts:
- F0 (pitch) using RMVPE
- Voice embedding using the configured embedder

Output: `/workspace/Applio/logs/<MODEL_NAME>/{f0,f0_voiced,extracted}/` (.npy files) + `filelist.txt`.

Cell asserts `filelist.txt` is non-empty (catches the silent-extract-failure trap).

### Cell 8: Train (~50-90 min)
Main training. Opens a live status panel showing:
- Current epoch / total epochs
- Speed (s/epoch)
- ETA
- GPU utilization
- Last checkpoint

Checkpoints saved every 25 epochs to `/workspace/Applio/logs/<MODEL_NAME>/`.

If you close the browser tab, training keeps running in background. Re-run Cell 8 to reattach the status panel.

### Cell 9: Quick status (anytime)
Shows current training state. Useful for checking progress without scrolling through the live panel.

### Cell 10: Build index + Export (~2-5 min)
Builds the FAISS index, copies the final `.pth` + `.index` to `/workspace/<MODEL_NAME>/output/`, writes a training report.

## Step 4: Download the model files

In Jupyter file browser, navigate to `/workspace/<MODEL_NAME>/output/`:
- `<MODEL_NAME>.pth` (~50-200 MB)
- `<MODEL_NAME>.index` (~50-150 MB)
- `training_report.txt` (read this — contains inference recommendations + the **embedder lock warning** for your version)
- `checkpoints/` — all intermediate epochs (useful for A/B testing)

Right-click each file → Download. Keep `training_report.txt` with the model so future-you remembers which embedder it expects.

## Step 5: Stop the pod (save money)

In the RunPod console → your pod → Stop. The persistent volume keeps `/workspace/dataset/` and `/workspace/Applio/` so you can Start again later to train another language version (~$0.05/hour while stopped, vs $0.25 running).

## Total time / cost

| Step | Time | Notes |
|---|---|---|
| Pod creation | ~3 min | One-time |
| Cell 1-4 (setup) | ~10 min | Mostly downloads |
| Cell 5-7 (data prep) | ~10 min | Once per `EMBEDDER` |
| Cell 8 (train) | ~50-90 min | A5000 / 150 epochs / 30 min data |
| Cell 10 (export) | ~5 min | |
| **Total** | **~80-120 min** | |
| **Cost** | **~$0.40-0.50** | |

## Training a second / third language version

Same pod, same dataset. Just change `EMBEDDER` at top of Cell 1 and re-run Cell 1 → 3 → 4 → 5 → 6 → 7 → 8 → 10. Each version's outputs auto-isolate to a different folder (`myvoice_universal/`, `myvoice_jp/`, etc).

See [02-multi-embedder-guide.md](02-multi-embedder-guide.md) for which embedder to pick for which use case.

## Next steps

- Test inference on your Mac → [04-inference-mac.md](04-inference-mac.md)
- A/B test different checkpoints (epoch 75 vs 100 vs 125 vs 150) — for pure speech the best is usually NOT the final epoch
- If something broke → [03-troubleshooting.md](03-troubleshooting.md)
