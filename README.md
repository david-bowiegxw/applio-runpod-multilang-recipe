# applio-runpod-multilang-recipe

Hardened end-to-end recipe for cloning your own voice with [Applio](https://github.com/IAHispano/Applio) on RunPod, parameterized for multilingual training (中文 / 日本語 / 通用 / 한국어). One notebook trains all four versions from the same 30 minutes of audio.

Every dependency pitfall encountered during initial setup is pre-baked into the install cell, with strict preflight checks to catch silent failures before they cost you hours of wasted training.

---

## What you get

- **`applio_myvoice_runpod.ipynb`** — a 21-cell notebook that takes you from blank pod to `.pth` + `.index` in ~90 minutes on RTX A5000
- **Parameterized embedder switching** — change one constant (`EMBEDDER`) at top of Cell 1 to train chinese-hubert-base / contentvec / japanese-hubert-base / korean-hubert-base; outputs auto-isolated to separate dirs
- **Strict preflight** — Cell 4 runs RMVPE + transformers + embedder file checks in the main process so silent worker-process crashes get caught early (the #1 trap that wastes hours)
- **`build_notebook.py`** — Python script that regenerates the notebook; edit this rather than the `.ipynb` directly
- **Comprehensive docs** — multi-embedder switch guide, dependency troubleshooting, Mac-side inference setup, and the original research that informed the design

## Quick start

```bash
# 1. Spin up a RunPod pod with template:
#    runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
#    GPU: RTX A5000 (24 GB) — adequate; up to A100 if you want speed
#    Persistent volume: 50 GB+ recommended

# 2. Upload the notebook + your audio dataset (30 min of clean, isolated vocal)
#    to /workspace/dataset/

# 3. Open the notebook in JupyterLab and run Cell 1 → Cell 10 in order
#    Total time: ~90 min for first run
```

See **[`docs/01-quickstart-runpod.md`](docs/01-quickstart-runpod.md)** for the detailed walkthrough.

## Training multiple language versions

Same dataset, train as many as you want. Each version stays isolated:

```python
# Cell 1 top
EMBEDDER = "chinese-hubert-base"   # → MODEL_NAME = myvoice_zh
# EMBEDDER = "contentvec"          # → MODEL_NAME = myvoice_universal
# EMBEDDER = "japanese-hubert-base"# → MODEL_NAME = myvoice_jp
# EMBEDDER = "korean-hubert-base"  # → MODEL_NAME = myvoice_ko
```

See **[`docs/02-multi-embedder-guide.md`](docs/02-multi-embedder-guide.md)** for which embedder to pick for which use case, and switching workflow.

> ⚠️ **The one-key-one-lock rule**: whatever embedder you train with, you MUST select the same embedder at inference time. Mismatched embedder → output gibberish. See [`docs/research/embedder-inference-lock-rule.md`](docs/research/embedder-inference-lock-rule.md).

## Inference on Mac (M1 / M2 / M3 / M4)

Mac can't train RVC efficiently, but inference works great. We recommend running Applio itself on Mac for batch inference — same codebase that trained your model, guaranteed embedder compatibility.

See **[`docs/04-inference-mac.md`](docs/04-inference-mac.md)** for setup and the embedder switching workflow.

## What broke during initial setup (so you can skip the pain)

Every cell in the notebook was hardened against a specific failure encountered during the first attempt:

- `libcudart.so.13` / `libcudnn.so.9` missing — torch silently upgraded to 2.12 by F0 packages → use `--no-deps`
- `Not enough data present in the training set` — RMVPE model file silently missing → preflight catches it
- Empty `filelist.txt` after extract — ProcessPoolExecutor swallowed F0 worker crashes → explicit assertion now
- `is_flax_available` import error in transformers — must pin `transformers==4.45.2`, `huggingface-hub==0.25.2`
- `numpy 1.26.3` typing bug + scipy 1.17 incompatibility — force-reinstall pinned versions LAST in Cell 2
- Applio CLI args removed (`--rvc_version`, `--pitch_guidance`) — replaced with current `--vocoder HiFi-GAN --checkpointing False`

See **[`docs/03-troubleshooting.md`](docs/03-troubleshooting.md)** for the full diagnostic story for each.

## Repo layout

```
applio-runpod-multilang-recipe/
├── README.md
├── applio_myvoice_runpod.ipynb      # the notebook (auto-generated)
├── build_notebook.py                # rebuilds the notebook
├── docs/
│   ├── 01-quickstart-runpod.md      # end-to-end training walkthrough
│   ├── 02-multi-embedder-guide.md   # picking + switching language versions
│   ├── 03-troubleshooting.md        # every bug we hit + root cause + fix
│   ├── 04-inference-mac.md          # Apple Silicon inference setup
│   └── research/
│       ├── chinese-hubert-issues-survey.md
│       ├── chinese-hubert-our-mapped-issues.md
│       └── embedder-inference-lock-rule.md
└── LICENSE
```

## Acknowledgements

- [Applio (IAHispano)](https://github.com/IAHispano/Applio) — the underlying training framework
- [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — original RVC
- [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base)
- [rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base)

## License

MIT. See [`LICENSE`](LICENSE).
