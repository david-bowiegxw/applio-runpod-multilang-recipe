# Mac inference setup (Apple Silicon)

Applie M1 / M2 / M3 / M4 — Mac can't realistically train RVC (no CUDA, MPS is slow for the full training loop), but inference works great. This guide uses **Applio itself** on Mac because it's the same codebase you trained with, so embedder loading is guaranteed compatible.

Tested on **MacBook with M4 / 16 GB RAM**, macOS 15.x.

---

## Install

```bash
# Clone Applio
cd ~
git clone https://github.com/IAHispano/Applio.git
cd Applio

# Run the installer (handles Python venv + dependencies)
./run-install.sh

# First-time launch downloads ~1-2 GB of base models — 5-10 min on a good connection
./run-applio.sh
```

The WebUI opens at <http://localhost:6969>.

If `run-install.sh` fails on Mac (occasionally happens with the venv creation), fall back to manual setup:
```bash
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python core.py prerequisites    # downloads base models
python app.py                   # launches the WebUI
```

## Load your trained model

Copy the model files from RunPod into Applio's logs folder:

```bash
# Example for chinese-hubert-base version
mkdir -p ~/Applio/logs/myvoice_zh
cp ~/Downloads/myvoice_zh.pth   ~/Applio/logs/myvoice_zh/
cp ~/Downloads/myvoice_zh.index ~/Applio/logs/myvoice_zh/
```

Then in the WebUI: **Inference** tab → **Voice Model** dropdown → refresh → pick `myvoice_zh`.

## Critical: pick the right embedder

This is **the** thing to get right. Whatever embedder you trained with, you MUST pick the same one for inference.

In the Inference tab, scroll to **Advanced Settings** → **Embedder Model** dropdown:

| Your model name | Embedder you must select |
|---|---|
| `myvoice_zh` | `chinese-hubert-base` |
| `myvoice_universal` | `contentvec` |
| `myvoice_jp` | `japanese-hubert-base` |
| `myvoice_ko` | `korean-hubert-base` |

**Wrong embedder → output is unintelligible babble**, not a quality problem you can tune away. This is the #1 mistake. See [`research/embedder-inference-lock-rule.md`](research/embedder-inference-lock-rule.md).

## Recommended inference settings (pure speech)

For Chinese reading / natural speech (not singing):

| Setting | Value | Notes |
|---|---|---|
| Pitch Shift | 0 | Don't transpose for same-gender |
| Index Rate | 0.6 | Start here; tune 0.5-0.75 |
| F0 Method | rmvpe | Same as training |
| Filter Radius | 3 | Smooths pitch curve |
| Volume Envelope | 0.25 | Light mixing |
| Voiceless Consonant Protect | 0.33 | Preserves crisp consonants |
| Embedder Model | (see table above) | The lock |

**Index Rate guide:**
- `0.5` → more like the original voice (more "you")
- `0.7` → more like the trained voice (more "voice-print-y" but can sound robotic if dataset was small)

For your 30-min dataset, start at `0.6` and adjust by ear.

## Batch inference

For doing many files at once:

1. **Inference** tab → **Batch** sub-tab
2. **Input Folder**: paste path to a folder with your source audio files
3. **Output Folder**: paste path where converted files go
4. Set parameters (same as single-file inference)
5. Click **Convert**

On M4, expect ~2-4 sec wall-clock per 10-sec audio clip.

## Performance & memory

| Component | Memory | Speed (M4) |
|---|---|---|
| Applio process baseline | ~1.5 GB RAM | — |
| Loaded RVC model | +~500 MB | — |
| Loaded HuBERT embedder | +~800 MB | — |
| Per-inference peak | ~3 GB total | 2-4s per 10s audio |
| 16 GB RAM headroom | plenty (~12 GB free) | — |

If activity monitor shows memory pressure yellow/red:
1. Close other apps
2. Restart Applio between batches (memory leaks accumulate over long sessions)

## Common Mac-specific issues

### MPS errors during inference

```
RuntimeError: The operator 'aten::<something>' is not currently implemented for the MPS device.
```

**Fix:** force fallback to CPU for unsupported ops:
```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
./run-applio.sh
```
Add this line to `~/.zshrc` to persist.

### Model not showing in dropdown after copying files

The WebUI caches the model list at startup. Either:
- Click the refresh icon next to the dropdown
- Restart Applio (cmd-C in terminal, then `./run-applio.sh` again)

### Embedder not in dropdown

If `chinese-hubert-base` / `japanese-hubert-base` etc don't appear in the embedder dropdown:
1. Wait — the first time you select them, Applio downloads them (~400 MB each, 1-2 min)
2. Check `Applio/rvc/models/embedders/` to confirm they were downloaded

### Hubert downloading every launch

If you see Applio re-downloading the embedder on every launch (not just first time), you're hitting [Applio issue #489](https://github.com/IAHispano/Applio/issues/489). Workaround: manually download once and put `pytorch_model.bin` + `config.json` in `Applio/rvc/models/embedders/<name>/`.

## Alternative tools (if Applio gives you trouble)

- **[NevilPatel01/RVC-WebUI-MacOS](https://github.com/NevilPatel01/RVC-WebUI-MacOS)** — Apple Silicon optimized fork of the original RVC WebUI. Works well for `contentvec` models. May not support `chinese-hubert-base` / `japanese-hubert-base` embedders out of the box.
- **[Tiger14n/RVC-GUI](https://github.com/Tiger14n/RVC-GUI)** — minimal file-in/file-out GUI. Simpler but no batch tab and limited embedder selection.

Both above are fine for the `contentvec` version of your model, but **for the language-specific (`zh` / `jp`) versions stay with Applio** for guaranteed compatibility.
