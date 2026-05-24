# Troubleshooting & root-cause diagnostic record

Every issue here was personally hit during the initial setup (RunPod pod with `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` + RTX A5000). The notebook now pre-bakes the fix for all of them, but if you hit something similar on a different pod template or Applio version, this is the diagnostic playbook.

---

## 1. `libcudart.so.13` / `libcudnn.so.9` cannot be found

### Symptom
```
ImportError: libcudart.so.13: cannot open shared object file: No such file or directory
ImportError: libcudnn.so.9: cannot open shared object file: No such file or directory
```
Hits when importing `torchaudio`, `torchcrepe`, `torchfcpe`, or sometimes `torch` itself.

### Root cause
Some F0 / attention packages (`torchfcpe`, `local-attention`, `hyper-connections`, `torch-einops-utils`) require `torch>=2.5` in their latest versions. If you `pip install` them without `--no-deps`, pip silently upgrades torch to 2.12 + pulls all the CUDA 13 NVIDIA runtime packages. But:
- Your pod ships with CUDA 12.4 drivers (no libcudart.so.13 on the system)
- Original `torchvision` doesn't get upgraded — version inconsistency
- Imports fail

### Diagnosis steps
```bash
pip list | grep -E "torch|nvidia|cuda"
# If you see: torch 2.12+, nvidia-*-cu13 packages → this is the bug
```

### Fix
1. Uninstall the wrong torch + cu13 packages
2. Reinstall correct torch matching pod CUDA version
3. Reinstall cuDNN cu12 (got removed by mistake during cu13 cleanup)
4. Reinstall the F0 packages with `--no-deps`

```bash
# Step 1: surgical removal
pip uninstall -y torch torchaudio
pip list | awk '/-cu13 / || /^cuda-(bindings|pathfinder|toolkit) /{print $1}' \
  | xargs -r pip uninstall -y

# Step 2: correct torch
pip install --no-cache-dir torch==2.4.1+cu124 torchaudio==2.4.1+cu124 \
  --index-url https://download.pytorch.org/whl/cu124

# Step 3: cuDNN cu12 (force-reinstall because metadata may exist without files)
pip install --force-reinstall --no-cache-dir nvidia-cudnn-cu12==9.1.0.70

# Step 4: F0 packages with --no-deps
pip install --no-deps --force-reinstall \
  torchfcpe local-attention hyper-connections \
  torch-einops-utils einx rotary-embedding-torch
```

### Prevention (already in Cell 2)
The notebook's Cell 2 now installs the F0 packages with `--no-deps`:
```python
run(["--no-deps", "torchfcpe", "local-attention", "hyper-connections",
     "torch-einops-utils", "einx", "rotary-embedding-torch"])
```

---

## 2. `Not enough data present in the training set` / empty `filelist.txt`

### Symptom
Training launches successfully, log shows it starting, then fails immediately with:
```
Not enough data present in the training set. Perhaps you forgot to slice the audio files in preprocess?
```

You check `/workspace/Applio/logs/<model>/`:
- `sliced_audios/` has ~700 files ✓
- `extracted/` has ~700 .npy files ✓
- `f0/` and `f0_voiced/` are **empty** ✗
- `filelist.txt` is **0 bytes** ✗

### Root cause
**This is the most expensive trap.** Hit on first run, wasted ~3 hours.

`rvc/train/extract/extract.py` uses `ProcessPoolExecutor` to parallelize F0 extraction. When the worker process tries to load RMVPE (`rvc/lib/predictors/RMVPE.py`), it does `torch.load(rmvpe_path)`. If `rmvpe.pt` is missing or corrupt, the worker raises an exception.

**But the main process never sees the exception.** The code uses:
```python
concurrent.futures.wait(tasks)   # ← doesn't check results
```

instead of `.result()` on each future. So the workers silently die, `f0/` stays empty, and `extract` reports success.

Then `preparing_files.py` generates `filelist.txt` from the intersection of `sliced_audios ∩ extracted ∩ f0 ∩ f0_voiced` — empty intersection → 0-byte filelist → training "no data" error.

### Diagnosis steps
```bash
MODEL=myvoice
ls /workspace/Applio/logs/$MODEL/f0 | wc -l
ls /workspace/Applio/logs/$MODEL/f0_voiced | wc -l
wc -c /workspace/Applio/logs/$MODEL/filelist.txt
# If f0/ is empty and filelist is 0 → silent F0 worker crash
```

Then test RMVPE manually in the main process to surface the real error:
```python
import sys; sys.path.insert(0, "/workspace/Applio")
from rvc.lib.predictors.RMVPE import RMVPE0Predictor
import numpy as np
rmvpe = RMVPE0Predictor("/workspace/Applio/rvc/models/predictors/rmvpe.pt", device="cuda")
dummy = np.sin(2*np.pi*220*np.arange(16000)/16000).astype(np.float32)
f0 = rmvpe.infer_from_audio(dummy, thred=0.03)
print(f0.shape)   # should be (n_frames,)
```

If this raises `FileNotFoundError` → `rmvpe.pt` is missing. If it raises something else → that's your actual bug.

### Fix
Download `rmvpe.pt` and put it where Applio expects:
```bash
mkdir -p /workspace/Applio/rvc/models/predictors
wget -O /workspace/Applio/rvc/models/predictors/rmvpe.pt \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt
# Should be ~181 MB
```

Then clean up the failed extract and re-run:
```bash
rm -rf /workspace/Applio/logs/$MODEL/{extracted,f0,f0_voiced} \
       /workspace/Applio/logs/$MODEL/filelist.txt
# Re-run Cell 7 extract
```

### Prevention (already in notebook)
- **Cell 3** explicitly downloads `rmvpe.pt` (not gated by cache existence check)
- **Cell 4 Preflight** initializes `RMVPE0Predictor` in the main process and runs a dummy F0 — any RMVPE load failure surfaces here before extract runs
- **Cell 7** asserts `filelist.txt` is non-empty after extract — raises immediately if 0 bytes

---

## 3. `is_flax_available` ImportError in transformers

### Symptom
```
ImportError: cannot import name 'is_flax_available' from 'transformers.utils'
```

Cascades into:
```
RuntimeError: Failed to import transformers.models.hubert.modeling_hubert
```

Applio can't load HuBERT, extract fails.

### Root cause
`transformers >= 5.0` restructured `transformers.utils`. Applio's HuBERT loading code was written against the 4.x API.

### Fix
Pin compatible versions. `huggingface_hub` also matters because `transformers 4.45.2` requires `huggingface_hub<1.0`:
```bash
pip install transformers==4.45.2 tokenizers==0.20.3 accelerate==1.0.0 \
            huggingface-hub==0.25.2 safetensors
```

### Prevention (already in Cell 2)
These pins are in the install list.

---

## 4. `numpy 1.26.3` instead of `1.26.4` after force-reinstall

### Symptom
```python
import numpy; numpy.__version__   # 1.26.3 (not the 1.26.4 we force-reinstalled)
```
Followed by `torchcrepe` import failure with cryptic typing-related errors.

### Root cause
`torchcrepe` pulls `numba` as a dependency. `numba` has an exact-pin `numpy<1.27`, and RunPod's base image often comes with `numpy 1.26.3` pre-installed. When you `pip install torchcrepe` AFTER `pip install --force-reinstall numpy==1.26.4`, pip re-resolves and may downgrade numpy back to 1.26.3 because numba "is happy with it."

The 1.26.3 release has a typing bug that breaks `scipy 1.11.x` warnings and some torchcrepe imports.

### Fix
Force-reinstall numpy AT THE END of the install sequence (after everything else):
```bash
pip install --force-reinstall --no-deps numpy==1.26.4
pip install --force-reinstall --no-deps scipy==1.11.4
```
The `--no-deps` prevents pip from re-resolving dependencies and accidentally pulling other packages.

### Prevention (already in Cell 2)
The numpy/scipy force-reinstall is the LAST `run()` call in Cell 2, after everything else.

---

## 5. Applio CLI args removed (`--rvc_version`, `--pitch_guidance`, `--hop_length`)

### Symptom
```
core.py: error: unrecognized arguments: --rvc_version v2
```
or
```
core.py: error: unrecognized arguments: --pitch_guidance True
```

### Root cause
Applio's CLI evolved. As of mid-2026, these args are gone:
- `--rvc_version` (always v2 now)
- `--pitch_guidance` (always implicit)
- `--hop_length` (auto)

And these are required:
- `--vocoder HiFi-GAN`
- `--checkpointing False` (or True for memory savings on small GPU)
- `--custom_pretrained False`

### Fix
Always check current args before invoking:
```bash
python /workspace/Applio/core.py train --help
python /workspace/Applio/core.py extract --help
python /workspace/Applio/core.py index --help
```

### Prevention (already in notebook)
Cells 7 / 8 / 10 use the current CLI surface. Comments document which args were removed so they don't get added back.

---

## 6. Jupyter stdout buffering masks training failures

### Symptom
You start training, the launcher cell shows `Training launched in background PID xxxx`, but `train.log` stays at 0 bytes and the panel keeps showing "warming up..." indefinitely. Meanwhile `nvidia-smi` shows GPU usage at 0%.

### Root cause
`python core.py train` spawns subprocesses for the actual training. The parent uses default Python stdout buffering, so output gets buffered until flush. In Jupyter / nohup, that means output never reaches your log file until the process exits.

Worse: if the subprocess crashes early (e.g. CUDA OOM), the error message is buffered and lost.

### Fix
Always invoke Python with `-u` (unbuffered) for training:
```bash
python -u core.py train ...
```

For debugging stuck training, SSH into the pod and run the same command in a real terminal (no Jupyter wrapping) to see immediate output.

### Prevention (already in notebook)
Cells 6 / 7 / 8 / 10 use `["python", "-u", "core.py", ...]`.

---

## 7. Cell 4 Preflight class name mismatch

### Symptom
```
ImportError: cannot import name 'RMVPE' from 'rvc.lib.predictors.RMVPE'
```

### Root cause
The class in `rvc/lib/predictors/RMVPE.py` is named `RMVPE0Predictor`, not `RMVPE`. Easy to assume from the module name.

### Fix
```python
from rvc.lib.predictors.RMVPE import RMVPE0Predictor   # not RMVPE
```

### Prevention (already in Cell 4)
Cell 4 imports `RMVPE0Predictor`. If Applio renames it again in future versions, grep `class.*Predictor` in `RMVPE.py` to find the current name.

---

## Diagnostic shortcuts

### SSH into pod for live debugging
```bash
# In RunPod console → pod details → SSH tab → copy "SSH over exposed TCP" command
ssh root@<pod_ip> -p <port> -i ~/.ssh/runpod/runpod
```

### Inspect pod state
```bash
# What torch / cuda actually got installed?
pip list | grep -iE "torch|nvidia|cuda|cudnn"

# Does Applio see what it needs?
python3 -c "
import sys; sys.path.insert(0, '/workspace/Applio')
import torch, torchaudio, transformers
print(f'torch {torch.__version__} cuda={torch.cuda.is_available()}')
from transformers import HubertModel
print('HubertModel OK')
"

# Training stuck? Tail the log
tail -f /workspace/_applio_train.log

# Check intermediate artifacts
ls -la /workspace/Applio/logs/<model>/
wc -l /workspace/Applio/logs/<model>/filelist.txt
```

### Force fresh start
```bash
# Wipe a specific model's artifacts (keeps dataset + pretrained)
MODEL=myvoice_zh
rm -rf /workspace/Applio/logs/$MODEL
rm -rf /workspace/$MODEL/output

# Wipe everything except dataset (nuclear option)
rm -rf /workspace/_pretrained_cache
rm -rf /workspace/Applio/logs/*
rm -rf /workspace/Applio/rvc/models/embedders/*
rm -rf /workspace/Applio/rvc/models/predictors/rmvpe.pt
# Then re-run notebook from Cell 1
```

---

## Lessons for future debugging

1. **Silent worker process failures are the deadliest** — always test multi-process code paths in the main process first
2. **Pin everything, install dependencies LAST** — pip's resolver is not your friend during build hardening
3. **Use `-u` for any Python subprocess you can't directly observe** — buffered output is fatal in async contexts
4. **`pip list` is your first diagnostic** when "torch broke" — wrong versions and orphan packages tell the whole story
5. **SSH > Jupyter for debugging** — real terminals show output immediately, no buffering surprises
