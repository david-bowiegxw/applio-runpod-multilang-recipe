"""Build Applio notebook for RunPod (Applio = modern RVC fork without fairseq)."""
import json
from pathlib import Path

def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }

cells = []

cells.append(md("""\
# Applio v2 Training — myvoice (RunPod Edition, hardened)

**Why Applio:** Modern RVC fork. Drop-in replacement that removed the fairseq dependency
(uses `transformers` library for HuBERT instead). Same v2 model format, same pretrained,
same .pth + .index outputs — compatible with all RVC inference WebUIs.

**Cell 执行顺序：**
1. Setup — 检测 GPU、config
2. Install Applio — clone + pip install (3-5 min) — 全部已知坑已 pin 死
3. Link pretrained + 预下 chinese-hubert-base
4. **Preflight** — 自检 transformers / RMVPE / FeatureInput 初始化
5. Detect dataset
6. Preprocess (用 Applio 的 core.py)
7. Extract features (chinese-hubert-base + RMVPE)
8. Train (主训练 + 状态面板)
9. Quick Status
10. Build index + Export

---

⚠️ **Fresh volume 提醒**：新 pod 起来后，先把 6-7 个 wav 文件上传到 `/workspace/myvoice/dataset/` 再跑 Cell 5。其余目录 Cell 1-3 会自动创建/下载。

⚠️ **chinese-hubert-base 推理铁律**（来自社区踩坑总结）：
本 notebook 用 `chinese-hubert-base` 做 embedder 训练。**以后任何地方推理这个模型，都必须把 embedder 切到 `chinese-hubert-base`**（Applio CLI / Applio WebUI / Mangio-RVC 都有这个开关），否则会输出"胡言乱语"。最终 `output/training_report.txt` 会带这条提醒。
"""))

# ===== Cell 1: Setup =====
cells.append(md("## Cell 1 · Setup"))
cells.append(code('''\
import os, json
from pathlib import Path

# ============ 配置 ============
# 选 embedder (同一份数据集可以训出多个版本,推理时要跟训练时一致):
#   "chinese-hubert-base"  → 中文最佳         → 推荐用于纯中文朗读
#   "contentvec"           → 通用/多语言       → 推荐做日/英/混合
#   "japanese-hubert-base" → 日语最佳         → 纯日语场景
#   "korean-hubert-base"   → 韩语最佳         → 纯韩语场景
EMBEDDER        = "chinese-hubert-base"

# MODEL_NAME 跟 embedder 联动 (避免覆盖之前训过的版本):
EMBEDDER_SUFFIX = {
    "chinese-hubert-base":  "zh",
    "contentvec":           "universal",
    "japanese-hubert-base": "jp",
    "korean-hubert-base":   "ko",
}
MODEL_NAME      = f"myvoice_{EMBEDDER_SUFFIX[EMBEDDER]}"

SAMPLE_RATE     = 40000
TOTAL_EPOCHS    = 150
SAVE_EVERY      = 25
F0_METHOD       = "rmvpe"
# ==============================

import torch
gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NO GPU"
vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0

if "A100" in gpu_name or "H100" in gpu_name:
    BATCH_SIZE = 24
elif "A40" in gpu_name or "A6000" in gpu_name or "L40" in gpu_name:
    BATCH_SIZE = 18
elif "4090" in gpu_name or "5090" in gpu_name:
    BATCH_SIZE = 14
elif "3090" in gpu_name or "A5000" in gpu_name:
    BATCH_SIZE = 12
elif "A4500" in gpu_name:
    BATCH_SIZE = 10
elif "A4000" in gpu_name:
    BATCH_SIZE = 8
elif "T4" in gpu_name or "L4" in gpu_name:
    BATCH_SIZE = 10
else:
    BATCH_SIZE = max(4, int(vram_gb / 2))

print(f"GPU:        {gpu_name}  ({vram_gb:.0f} GB)")
print(f"Batch size: {BATCH_SIZE}")
!nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv

WORKSPACE        = Path("/workspace") / MODEL_NAME
OUTPUT_DIR       = WORKSPACE / "output"
PRETRAINED_CACHE = Path("/workspace/_pretrained_cache")
# Dataset 三个版本共用 (避免重复上传) — 固定在 /workspace/dataset
DATASET_DIR      = Path("/workspace/dataset")

for p in [WORKSPACE, DATASET_DIR, OUTPUT_DIR, PRETRAINED_CACHE]:
    p.mkdir(parents=True, exist_ok=True)

# 兼容老 layout: 如果之前 dataset 在 /workspace/myvoice/dataset/ (单版本时代),
# 自动 symlink 进 shared dir,避免用户重传
LEGACY = Path("/workspace/myvoice/dataset")
if LEGACY.exists() and not any(DATASET_DIR.iterdir()):
    print(f"📦 迁移老 dataset → 共享路径 {DATASET_DIR}")
    for f in LEGACY.iterdir():
        if f.is_file() and not (DATASET_DIR / f.name).exists():
            (DATASET_DIR / f.name).symlink_to(f.resolve())

CONFIG = {
    "MODEL_NAME": MODEL_NAME,
    "EMBEDDER": EMBEDDER,
    "SAMPLE_RATE": SAMPLE_RATE,
    "TOTAL_EPOCHS": TOTAL_EPOCHS,
    "BATCH_SIZE": BATCH_SIZE,
    "SAVE_EVERY": SAVE_EVERY,
    "F0_METHOD": F0_METHOD,
    "WORKSPACE": str(WORKSPACE),
    "DATASET_DIR": str(DATASET_DIR),
    "OUTPUT_DIR": str(OUTPUT_DIR),
    "PRETRAINED_CACHE": str(PRETRAINED_CACHE),
}
Path("/workspace/_applio_config.json").write_text(json.dumps(CONFIG, indent=2))

print(f"\\n✅ Workspace: {WORKSPACE}")
print(f"   Dataset:   {DATASET_DIR}  ({len(list(DATASET_DIR.iterdir())) if DATASET_DIR.exists() else 0} files)")
print(f"\\nConfig:")
for k, v in CONFIG.items():
    print(f"   {k:18} = {v}")
print(f"\\n💡 改 EMBEDDER 重跑 Cell 1+5+7+8+10 即可训第二/第三版,产物自动隔离到不同 OUTPUT_DIR")
'''))

# ===== Cell 2: Install Applio =====
cells.append(md("""\
## Cell 2 · Install Applio（clone + 装依赖，约 3-5 min）

Applio 没有 fairseq，安装顺利得多。我们不用 Applio 自带的安装脚本（那个会重装 torch），手动 pip install 它的核心依赖即可。
"""))
cells.append(code('''\
import os, sys, subprocess, importlib
os.chdir("/workspace")

# Clone Applio
if not os.path.exists("/workspace/Applio"):
    print("Cloning Applio...")
    !git clone --depth=1 https://github.com/IAHispano/Applio.git
else:
    print("Applio already cloned.")

os.chdir("/workspace/Applio")

def run(args):
    print(f"$ pip install {' '.join(args)}")
    r = subprocess.run(["pip", "install"] + list(args), capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().split("\\n")[-5:]
    for line in tail:
        print(f"  {line}")
    return r.returncode == 0

print(f"\\nPython: {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
import torch
print(f"torch (pod default): {torch.__version__}  CUDA: {torch.cuda.is_available()}\\n")

# 装 ffmpeg 系统包 (Cell 5 preprocess + Cell 4 probe 都需要 ffprobe/ffmpeg 二进制)
print("Installing ffmpeg system package...")
!apt-get update -qq && apt-get install -y -qq ffmpeg
print()

# ⚠️ 最小依赖集 — 这里所有版本都是踩坑后 pin 死的,不要随意改
# - audio-separator / torchgen / edge-tts / elevenlabs / fastapi 训练用不到,装了反而把 torch 拉坏
print("Installing Applio training dependencies (pinned + hardened)...")

# 核心 audio (不动 torch)
run(["--no-deps", "librosa==0.10.2", "soundfile"])
run(["--no-deps", "praat-parselmouth", "pyworld", "faiss-cpu"])

# torchcrepe — 它会带 numba 依赖,可能把 numpy 降到 1.26.3
run(["torchcrepe"])

# ⚠️ F0 predictors — 必须 --no-deps,否则:
#   torchfcpe / local-attention / hyper-connections / torch-einops-utils 的最新版要求 torch>=2.5
#   不加 --no-deps 会把 torch 升到 2.12 + 拉一堆 nvidia-*-cu13 包,跟 pod 的 cu124 不匹配
#   导致 libcudart.so.13 / libcudnn.so.9 找不到,torch 直接 import 不了
run(["--no-deps", "torchfcpe", "local-attention", "hyper-connections",
     "torch-einops-utils", "einx", "rotary-embedding-torch"])

# transformers 必须 pin 到 4.45.2:
#   - v5.x 重构了 transformers.utils,Applio HubertModel 导入会炸 (is_flax_available 等)
#   - huggingface_hub 必须 < 1.0,否则 transformers 4.45 兼容不了 (实测 0.25.2 OK)
run(["transformers==4.45.2", "tokenizers==0.20.3", "accelerate==1.0.0",
     "huggingface-hub==0.25.2", "safetensors"])

# Applio core.py 和 preprocess 需要的工具
run(["wget", "yt-dlp", "noisereduce", "pedalboard", "pyloudnorm"])

# 训练杂项 (einops 已被上面 --no-deps 装过,这里不重复)
run(["tensorboardX", "tensorboard", "tqdm", "Cython", "ffmpeg-python", "matplotlib", "av",
     "omegaconf"])

# 🔒 numpy + scipy 必须放在最后 force-reinstall:
#   - 前面任何一个安装 (尤其 torchcrepe→numba) 都可能把 numpy 拉回 1.26.3
#   - scipy 1.11.4 是 librosa 0.10.2 + torchcrepe 验证过的稳定组合
#   - 用 --no-deps 防止它们把别的包顺手拉来
print("\\n🔒 Final numpy/scipy pin (force-reinstall last)")
run(["--force-reinstall", "--no-deps", "numpy==1.26.4"])
run(["--force-reinstall", "--no-deps", "scipy==1.11.4"])

# 不能 reload torch (C++ 扩展会重复注册), 直接报当前版本即可
print(f"\\ntorch (post-install): {torch.__version__}  CUDA: {torch.cuda.is_available()}")

# ============ Verify ============
print("\\n" + "=" * 60)
import torch
print(f"torch       {torch.__version__}  CUDA: {torch.cuda.is_available()}")

def check(imp, display=None):
    name = display or imp
    try:
        m = importlib.import_module(imp)
        v = getattr(m, "__version__", "ok")
        print(f"OK      {name:30} {v}")
        return True
    except Exception as e:
        print(f"FAIL    {name:30} ({type(e).__name__}: {str(e)[:80]})")
        return False

all_ok = True
for imp, name in [
    ("numpy",         None),
    ("scipy",         None),
    ("torchaudio",    None),
    ("transformers",  None),
    ("faiss",         None),
    ("librosa",       None),
    ("soundfile",     None),
    ("torchcrepe",    None),
    ("torchfcpe",     None),
    ("local_attention", "local_attention"),
    ("hyper_connections", "hyper_connections"),
    ("parselmouth",   "parselmouth"),
    ("pyworld",       None),
]:
    if not check(imp, name):
        all_ok = False

# 关键检查: transformers 必须能成功导入 HubertModel (Applio 提 chinese-hubert-base 走这条路)
try:
    from transformers import HubertModel
    print(f"OK      transformers.HubertModel       importable")
except Exception as e:
    print(f"FAIL    transformers.HubertModel       ({type(e).__name__}: {str(e)[:80]})")
    all_ok = False

# torch 版本必须是 2.4.x cu124 — 如果是 2.5+ 说明 F0 包没加 --no-deps,torch 被升坏了
if not torch.__version__.startswith("2.4."):
    print(f"❌ CRIT   torch 是 {torch.__version__} 不是 2.4.x — 八成是 F0 包升级时拉了新 torch")
    print(f"          修法: 重跑 Cell 2 (会重装 torch 2.4.1+cu124),或 SSH 进 pod 手动:")
    print(f"          pip install --no-cache-dir torch==2.4.1+cu124 torchaudio==2.4.1+cu124 \\\\")
    print(f"                --index-url https://download.pytorch.org/whl/cu124")
    all_ok = False

# numpy 必须严格 1.26.4
import numpy as _np
if _np.__version__ != "1.26.4":
    print(f"⚠️ WARN   numpy 是 {_np.__version__} 不是 1.26.4 — torchcrepe import 会炸")
    print(f"          修法: pip install --force-reinstall --no-deps numpy==1.26.4")

print("\\n" + ("✅ ALL OK → 进 Cell 3" if all_ok else "❌ 有 FAIL,贴出来看哪个"))
'''))

# ===== Cell 3: Link pretrained =====
cells.append(md("""\
## Cell 3 · 下载/复用 pretrained 模型

下载 RVC v2 40k 预训练模型 (f0G40k + f0D40k + rmvpe) 到 `/workspace/_pretrained_cache/`,
然后软链到 Applio 期望的位置。
- 新 pod: 全部从 HuggingFace 下载 (~500 MB, 2-3 min)
- 旧 pod 续训: 检测到缓存已有就跳过下载
HuBERT 模型 Applio 用 `transformers` 在 extract 阶段自动下载,不用我们管。
"""))
cells.append(code('''\
import os, json
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
cache = Path(cfg["PRETRAINED_CACHE"])
APPLIO = Path("/workspace/Applio")

# Applio 的 pretrained 路径
applio_pretrained = APPLIO / "rvc" / "models" / "pretraineds" / "pretraineds_v2"
applio_pretrained.mkdir(parents=True, exist_ok=True)

# 我们已有的 RVC v2 40k 预训练
G_src = cache / "pretrained_v2" / "f0G40k.pth"
D_src = cache / "pretrained_v2" / "f0D40k.pth"

if not G_src.exists() or not D_src.exists():
    print("⚠️ 缓存里没找到 f0G40k/f0D40k,重新下载...")
    import requests
    from tqdm.auto import tqdm
    BASE = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/pretrained_v2"
    for name in ["f0G40k.pth", "f0D40k.pth"]:
        dst = cache / "pretrained_v2" / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and dst.stat().st_size > 10_000_000:
            print(f"  ✓ cached: {name}")
            continue
        print(f"  ↓ downloading: {name}")
        with requests.get(f"{BASE}/{name}", stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dst, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
                for chunk in r.iter_content(65536):
                    f.write(chunk); pbar.update(len(chunk))

# Symlink 到 Applio 期望位置
LINKS = {
    cache / "pretrained_v2" / "f0G40k.pth": applio_pretrained / "f0G40k.pth",
    cache / "pretrained_v2" / "f0D40k.pth": applio_pretrained / "f0D40k.pth",
}
for src, dst in LINKS.items():
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    dst.symlink_to(src)
    print(f"  → linked {dst.name} ({src.stat().st_size/1e6:.1f} MB)")

# rmvpe.pt - 新 pod 上需要下载
rmvpe_src = cache / "rmvpe.pt"
if not rmvpe_src.exists() or rmvpe_src.stat().st_size < 10_000_000:
    print(f"  ↓ downloading rmvpe.pt...")
    import requests
    from tqdm.auto import tqdm
    url = "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(rmvpe_src, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as pbar:
            for chunk in r.iter_content(65536):
                f.write(chunk); pbar.update(len(chunk))

rmvpe_dst = APPLIO / "rvc" / "models" / "predictors" / "rmvpe.pt"
rmvpe_dst.parent.mkdir(parents=True, exist_ok=True)
if rmvpe_dst.exists() or rmvpe_dst.is_symlink():
    rmvpe_dst.unlink()
rmvpe_dst.symlink_to(rmvpe_src)
print(f"  → linked rmvpe.pt ({rmvpe_src.stat().st_size/1e6:.1f} MB)")

# 预下载全部 4 个 embedder (一次下完,以后切换 EMBEDDER 重训不用再下网络)
# 大小: contentvec ~190MB, chinese-hubert-base ~378MB, japanese-hubert-base ~378MB, korean ~378MB
# 总计 ~1.3 GB. 不用就不下 → 只下 EMBEDDER 参数指定的那个 + contentvec (作为通用 fallback)
import urllib.request

EMBEDDER = cfg.get("EMBEDDER", "chinese-hubert-base")

# Applio 源码里硬编码的下载链 (rvc/lib/utils.py)
APPLIO_BASE = "https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders"
EMBEDDER_FILES = {
    "contentvec":           ("contentvec",           "pytorch_model.bin", "config.json"),
    "chinese-hubert-base":  ("chinese_hubert_base",  "pytorch_model.bin", "config.json"),
    "japanese-hubert-base": ("japanese_hubert_base", "pytorch_model.bin", "config.json"),
    "korean-hubert-base":   ("korean_hubert_base",   "pytorch_model.bin", "config.json"),
}

# 至少下当前 EMBEDDER; 用户改 EMBEDDER 后重跑 Cell 3 会下新版
# (这里把 contentvec 一起下,因为它是最通用的 fallback,以后大概率会用到)
to_download = {EMBEDDER}
if EMBEDDER != "contentvec":
    to_download.add("contentvec")

for emb in to_download:
    folder, *files = EMBEDDER_FILES[emb]
    emb_dst = APPLIO / "rvc" / "models" / "embedders" / folder
    emb_dst.mkdir(parents=True, exist_ok=True)
    pt_file = emb_dst / "pytorch_model.bin"
    if pt_file.exists() and pt_file.stat().st_size > 50_000_000:
        print(f"  ✓ {emb} already at {emb_dst}")
        continue
    print(f"  ↓ downloading {emb} ...")
    from huggingface_hub import hf_hub_download
    for fname in files:
        urllib.request.urlretrieve(f"{APPLIO_BASE}/{folder}/{fname}", str(emb_dst / fname))
    print(f"  ✓ {emb} → {emb_dst}  ({pt_file.stat().st_size/1e6:.0f} MB)")

print("\\n✅ Pretrained models ready for Applio")
print(f"   active EMBEDDER: {EMBEDDER}")
print(f"   embedders 已存在: {[f.name for f in (APPLIO / 'rvc' / 'models' / 'embedders').iterdir() if f.is_dir()]}")
'''))

# ===== Cell 4: Preflight =====
cells.append(md("""\
## Cell 4 · Preflight 自检（关键！）

上次惨案的根因就是：RMVPE.pt 没在 Applio 期望的路径上，extract 时 ProcessPoolExecutor
启动的 F0 worker 静默崩溃，但主进程 `concurrent.futures.wait(tasks)` 不检查 result，
所以一切看起来正常，结果 `f0/` 和 `f0_voiced/` 是空的，filelist.txt 0 字节，
训练时"Not enough data present"。

这个 cell 在跑 extract 之前先**在主进程里**初始化 RMVPE + 跑一次 dummy F0，
任何报错都会在这里立刻爆出来,不会被吞掉。
"""))
cells.append(code('''\
import os, sys, json, numpy as np
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
os.chdir("/workspace/Applio")
sys.path.insert(0, "/workspace/Applio")

# 1. transformers HubertModel (extract embedder 走这条)
print("[1/4] transformers.HubertModel import ...")
from transformers import HubertModel  # noqa: F401
print(f"      OK")

# 2. RMVPE model 文件存在
print(f"[2/4] RMVPE.pt 存在性 ...")
rmvpe_path = Path("/workspace/Applio/rvc/models/predictors/rmvpe.pt")
assert rmvpe_path.exists(), f"❌ {rmvpe_path} 不存在! 重跑 Cell 3"
assert rmvpe_path.stat().st_size > 100_000_000, f"❌ rmvpe.pt 太小 ({rmvpe_path.stat().st_size}),下载没完成"
print(f"      OK  ({rmvpe_path.stat().st_size/1e6:.1f} MB)")

# 3. 当前 EMBEDDER 文件存在
EMBEDDER = cfg["EMBEDDER"]
EMBEDDER_FOLDER = {
    "contentvec":           "contentvec",
    "chinese-hubert-base":  "chinese_hubert_base",
    "japanese-hubert-base": "japanese_hubert_base",
    "korean-hubert-base":   "korean_hubert_base",
}[EMBEDDER]
print(f"[3/4] embedder ({EMBEDDER}) 文件存在性 ...")
emb_dir = Path(f"/workspace/Applio/rvc/models/embedders/{EMBEDDER_FOLDER}")
has_weight = any((emb_dir / f).exists() for f in ["pytorch_model.bin", "model.safetensors"])
assert has_weight, f"❌ {emb_dir} 下没有 pytorch_model.bin / model.safetensors,重跑 Cell 3"
print(f"      OK  ({emb_dir})")

# 4. RMVPE + FeatureInput 真的能跑 (主进程里跑,失败立刻报错)
print(f"[4/4] RMVPE / FeatureInput 初始化 + dummy F0 ...")
try:
    from rvc.lib.predictors.RMVPE import RMVPE0Predictor
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rmvpe = RMVPE0Predictor(str(rmvpe_path), device=device)
    # 生成 1 秒 16k dummy 信号 (正弦波 220Hz),让 RMVPE 跑一次
    dummy = np.sin(2 * np.pi * 220 * np.arange(16000) / 16000).astype(np.float32)
    f0 = rmvpe.infer_from_audio(dummy, thred=0.03)
    assert f0 is not None and len(f0) > 0, "RMVPE.infer_from_audio 返回空"
    print(f"      OK  (dummy F0 长度 {len(f0)},范围 {f0.min():.1f}-{f0.max():.1f} Hz)")
except Exception as e:
    print(f"      ❌ FAIL: {type(e).__name__}: {e}")
    raise

print("\\n" + "=" * 60)
print("✅ Preflight 全通过 → 可以放心跑 Cell 6 preprocess / Cell 7 extract")
print("=" * 60)
'''))

# ===== Cell 5: Detect dataset =====
cells.append(md("## Cell 5 · Detect dataset"))
cells.append(code('''\
import json, subprocess
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
dataset = Path(cfg["DATASET_DIR"])

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac"}
files = sorted([f for f in dataset.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS])

if not files:
    print(f"❌ 没找到音频! 检查: {dataset}")
else:
    print(f"找到 {len(files)} 个文件\\n")
    print(f"  {'File':<40} {'Duration':>10} {'SR':>10} {'Channels':>9}")
    print(f"  {'-'*40} {'-'*10} {'-'*10} {'-'*9}")
    total = 0; srs = set()
    for f in files:
        try:
            out = subprocess.check_output([
                "ffprobe", "-v", "error",
                "-show_entries", "stream=sample_rate,channels:format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(f),
            ], text=True, stderr=subprocess.STDOUT).strip().split("\\n")
            sr, ch, dur = int(out[0]), int(out[1]), float(out[2])
            total += dur; srs.add(sr)
            print(f"  {f.name[:40]:<40} {dur:>9.1f}s {sr:>9} Hz {ch:>9}")
        except Exception:
            print(f"  {f.name[:40]:<40}  (cannot read)")

    mins = total / 60
    print(f"\\n  总时长: {mins:.1f} 分钟")
    print(f"  采样率: {sorted(srs)} Hz")
    if 20 <= mins <= 60:
        print(f"  ✅ 在最佳区间")
'''))

# ===== Cell 6: Preprocess =====
cells.append(md("""\
## Cell 6 · Preprocess（约 2-5 min）

Applio 的 `core.py preprocess` 会按静音切片 + 重采样到目标 sample rate。
"""))
cells.append(code('''\
import os, json, subprocess, time, statistics
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
os.chdir("/workspace/Applio")
MODEL = cfg["MODEL_NAME"]
SR = cfg["SAMPLE_RATE"]

print(f"Preprocessing → {SR}Hz chunks...\\n")
t0 = time.time()
result = subprocess.run([
    "python", "-u", "core.py", "preprocess",
    "--model_name", MODEL,
    "--dataset_path", cfg["DATASET_DIR"],
    "--sample_rate", str(SR),
    "--cpu_cores", "4",
    "--cut_preprocess", "Automatic",
    "--process_effects", "True",
    "--noise_reduction", "False",
    "--chunk_len", "3.0",
    "--overlap_len", "0.3",
    "--normalization_mode", "post",
], capture_output=True, text=True)

elapsed = time.time() - t0
if result.returncode != 0:
    print(f"❌ Preprocess failed (exit {result.returncode})")
    print("STDOUT:", result.stdout[-2000:])
    print("STDERR:", result.stderr[-2000:])
    raise RuntimeError("Preprocess failed")

print(result.stdout[-1500:])
print(f"\\n  ⏱ {elapsed:.0f}s")

# 切片质量报告
import soundfile as sf
gt_wavs = Path(f"/workspace/Applio/logs/{MODEL}/sliced_audios")
chunks = sorted(gt_wavs.glob("*.wav"))

if not chunks:
    # Applio 旧版可能路径不同
    for alt in ["0_gt_wavs", "sliced_audios_16k"]:
        alt_dir = Path(f"/workspace/Applio/logs/{MODEL}/{alt}")
        if alt_dir.exists() and list(alt_dir.glob("*.wav")):
            gt_wavs = alt_dir
            chunks = sorted(gt_wavs.glob("*.wav"))
            break

if chunks:
    durs = [sf.info(str(c)).duration for c in chunks]
    print(f"\\n📊 切片质量报告 ({gt_wavs.name}):")
    print(f"   片段数:    {len(chunks)}")
    print(f"   总时长:    {sum(durs)/60:.1f} 分钟")
    print(f"   最短/中位/最长: {min(durs):.1f}s / {statistics.median(durs):.1f}s / {max(durs):.1f}s")
    if len(chunks) >= 200:
        print(f"   ✅ 切片质量良好")
else:
    print(f"\\n⚠️ 没找到切片产物,可能 Applio 版本变了路径")
    print(f"   手动检查: !ls /workspace/Applio/logs/{MODEL}/")
'''))

# ===== Cell 7: Extract features =====
cells.append(md("""\
## Cell 7 · Extract features（F0 + HuBERT,约 5-10 min）

⚠️ **Embedder 锁**: 这里的 `embedder_model` 跟 Cell 1 的 `EMBEDDER` 联动,
最终模型推理时必须用同一个 embedder,否则会"胡言乱语"（"一把钥匙一把锁"）。
"""))
cells.append(code('''\
import os, json, subprocess, time
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
os.chdir("/workspace/Applio")
MODEL = cfg["MODEL_NAME"]

print("Extracting F0 + HuBERT features...\\n")
t0 = time.time()
result = subprocess.run([
    "python", "-u", "core.py", "extract",
    "--model_name", MODEL,
    "--f0_method", "rmvpe",
    "--cpu_cores", "4",
    "--gpu", "0",
    "--sample_rate", str(cfg["SAMPLE_RATE"]),
    "--embedder_model", cfg["EMBEDDER"],   # 来自 Cell 1 的 EMBEDDER 参数; 推理必须一致
    "--include_mutes", "2",
], capture_output=True, text=True)

elapsed = time.time() - t0
if result.returncode != 0:
    print(f"❌ Extract failed (exit {result.returncode})")
    print("STDOUT:", result.stdout[-2000:])
    print("STDERR:", result.stderr[-2000:])
    raise RuntimeError("Extract failed")

print(result.stdout[-1500:])
print(f"\\n  ⏱ {elapsed:.0f}s")

# 检查产物 — 严格校验,任何不一致直接 raise (上次 filelist=0 字节,训练才发现)
log_dir = Path(f"/workspace/Applio/logs/{MODEL}")
print(f"\\n📊 特征产物:")
counts = {}
for sub in ["sliced_audios", "sliced_audios_16k", "f0", "f0_voiced", "extracted", "v2_extracted"]:
    d = log_dir / sub
    n = len(list(d.glob("*.npy"))) + len(list(d.glob("*.wav"))) if d.exists() else 0
    counts[sub] = n
    if d.exists():
        print(f"   {sub:20} {n} files")

# Filelist 必须非空
filelist = log_dir / "filelist.txt"
if not filelist.exists() or filelist.stat().st_size == 0:
    print(f"\\n❌ filelist.txt 不存在或为空! extract 看似成功但实际失败.")
    print(f"   {sub} 计数: {counts}")
    print(f"   常见原因: F0 worker 静默崩溃 (RMVPE 模型问题) 或 embedder worker 崩溃")
    print(f"   排查: 重跑 Cell 4 Preflight,确认所有 ✅")
    raise RuntimeError("filelist.txt empty — extract silently failed")

n_filelist = len(filelist.read_text().strip().splitlines())
print(f"\\n   filelist.txt:      {n_filelist} 行  ({filelist.stat().st_size} bytes)")

# f0 / extracted 数量必须接近 sliced_audios
if counts.get("f0", 0) < counts.get("sliced_audios", 1) * 0.9:
    raise RuntimeError(f"f0/ 文件数 ({counts['f0']}) 远少于 sliced_audios ({counts['sliced_audios']}) — F0 worker 可能崩了")

print(f"\\n   ✅ 特征齐全,可以进 Cell 8 训练")
'''))

# ===== Cell 8: Train =====
cells.append(md("""\
## Cell 8 · Train（主训练 + 状态面板）

**预计耗时**（150 epoch）：A5000 ~2.5 h | A40 ~1.8 h | 4090 ~1.5 h

中途浏览器掉了重连后重跑此 cell 即可（Applio 也支持续训）。
"""))
cells.append(code('''\
import os, json, subprocess, time, re, signal
from pathlib import Path
from datetime import datetime, timedelta
from IPython.display import clear_output

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
os.chdir("/workspace/Applio")

MODEL    = cfg["MODEL_NAME"]
TOTAL    = cfg["TOTAL_EPOCHS"]
SAVE_EV  = cfg["SAVE_EVERY"]
LOG_DIR  = Path(f"/workspace/Applio/logs/{MODEL}")

def parse_epoch(name):
    m = re.search(r"G_(\\d+)\\.pth$", name)
    return int(m.group(1)) if m else 0

existing_g = sorted(LOG_DIR.glob("G_*.pth"), key=lambda p: parse_epoch(p.name))
if existing_g and parse_epoch(existing_g[-1].name) > 0:
    last_epoch = parse_epoch(existing_g[-1].name)
    print(f"🔄 续训: epoch {last_epoch} → {TOTAL}")
    starting_from = last_epoch
else:
    print(f"🆕 全新训练: 0 → {TOTAL}")
    starting_from = 0

# Applio CLI 已移除 --rvc_version / --pitch_guidance / --hop_length 等参数
# 当前必传: --vocoder, --checkpointing, --custom_pretrained
cmd = [
    "python", "-u", "core.py", "train",
    "--model_name", MODEL,
    "--vocoder", "HiFi-GAN",
    "--checkpointing", "False",
    "--save_every_epoch", str(SAVE_EV),
    "--save_only_latest", "False",
    "--save_every_weights", "True",
    "--total_epoch", str(TOTAL),
    "--sample_rate", str(cfg["SAMPLE_RATE"]),
    "--batch_size", str(cfg["BATCH_SIZE"]),
    "--gpu", "0",
    "--overtraining_detector", "False",
    "--pretrained", "True",
    "--custom_pretrained", "False",
    "--cleanup", "False",
    "--cache_data_in_gpu", "True",
    "--index_algorithm", "Auto",
]
print(f"\\n命令: {' '.join(cmd)}\\n")

TRAIN_LOG = Path("/workspace/_applio_train.log")
TRAIN_LOG.write_text("")
log_fh = open(TRAIN_LOG, "w")
proc = subprocess.Popen(
    cmd,
    stdout=log_fh,
    stderr=subprocess.STDOUT,
    cwd="/workspace/Applio",
    preexec_fn=os.setsid,
)
Path("/workspace/_applio_train.pid").write_text(str(proc.pid))
print(f"✓ 训练已启动 (PID {proc.pid})")
time.sleep(10)

def gpu_info():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], text=True).strip()
        p = [x.strip() for x in out.split(",")]
        return f"{p[0]} · {p[1]}/{p[2]} MB · util {p[3]}%"
    except: return "?"

def pod_uptime():
    try:
        with open("/proc/uptime") as f:
            secs = float(f.read().split()[0])
        h, rem = divmod(int(secs), 3600); m, _ = divmod(rem, 60)
        return f"{h}h {m}m"
    except: return "?"

def latest_ckpt():
    gs = sorted(LOG_DIR.glob("G_*.pth"), key=lambda p: parse_epoch(p.name))
    if not gs: return None, None
    return parse_epoch(gs[-1].name), gs[-1].stat().st_mtime

def parse_current_epoch(text):
    # Applio 输出格式: "Epoch: 87/150" 或 "epoch=87"
    matches = re.findall(r"[Ee]poch[:\\s=]+(\\d+)", text)
    if matches: return int(matches[-1])
    return None

def parse_losses(text):
    matches = re.findall(r"(loss_(?:g|d|gen|disc|mel|fm)|g_loss|d_loss)[\\s=:]+([\\d.]+)",
                         text[-4000:], re.IGNORECASE)
    if matches:
        seen = {}
        for k, v in matches[-15:]: seen[k.lower()] = v
        return seen
    return {}

def fmt_td(s):
    if s is None or s < 0: return "?"
    s = int(s); h, rem = divmod(s, 3600); m, sec = divmod(rem, 60)
    if h: return f"{h}h {m}m"
    if m: return f"{m}m {sec}s"
    return f"{sec}s"

panel_start = time.time()

try:
    while proc.poll() is None:
        try: log_text = TRAIN_LOG.read_text()
        except: log_text = ""

        cur = parse_current_epoch(log_text) or starting_from
        elapsed = time.time() - panel_start

        progress = cur - starting_from
        if progress > 0 and elapsed > 30:
            rate = elapsed / progress
            remaining = max(0, (TOTAL - cur)) * rate
            eta_str = fmt_td(remaining)
            eta_clock = (datetime.now() + timedelta(seconds=remaining)).strftime("%H:%M")
            speed = f"{rate:.0f}s / epoch"
        else:
            eta_str, eta_clock, speed = "calculating...", "?", "warming up..."

        pct = (cur / TOTAL * 100) if TOTAL > 0 else 0
        bar = "█" * int(40 * cur / TOTAL) + "░" * (40 - int(40 * cur / TOTAL))

        ep, mt = latest_ckpt()
        ckpt_str = (f"G_{ep}.pth ({(time.time()-mt)/60:.0f}m ago)"
                    if ep else f"none yet (first at {SAVE_EV})")
        next_save = min(((cur // SAVE_EV) + 1) * SAVE_EV, TOTAL)

        losses = parse_losses(log_text)
        loss_str = "  ".join(f"{k}={v}" for k, v in list(losses.items())[:3]) or "warming up..."

        clear_output(wait=True)
        print(f"╔══════════════════════════════════════════════════════════════════════╗")
        print(f"║  🎙️  Applio Training · {MODEL:<46}║")
        print(f"╠══════════════════════════════════════════════════════════════════════╣")
        print(f"║  Epoch:        {cur:>3} / {TOTAL}   {bar}  {pct:>5.1f}%   ║")
        print(f"║  Elapsed:      {fmt_td(elapsed):<54}║")
        print(f"║  ETA:          {(eta_str + '  (~ ' + eta_clock + ')'):<54}║")
        print(f"║  Speed:        {speed:<54}║")
        print(f"║                                                                      ║")
        print(f"║  GPU:          {gpu_info()[:54]:<54}║")
        print(f"║  Pod uptime:   {pod_uptime():<54}║")
        print(f"║                                                                      ║")
        print(f"║  Last ckpt:    {ckpt_str[:54]:<54}║")
        print(f"║  Next save:    epoch {next_save:<48}║")
        print(f"║  Loss:         {loss_str[:54]:<54}║")
        print(f"╚══════════════════════════════════════════════════════════════════════╝")
        print(f"\\nProcess PID {proc.pid} · {'🟢 running' if proc.poll() is None else '🔴 EXITED'}")
        print(f"完整日志: !tail -f /workspace/_applio_train.log")
        print(f"中断:    !kill {proc.pid}")
        time.sleep(10)
except KeyboardInterrupt:
    print(f"\\n⚠️ 面板中断,训练后台仍在跑. 重跑此 cell 接面板,或 !kill {proc.pid}")
    raise

clear_output(wait=True)
log_fh.close()
elapsed = time.time() - panel_start
ckpts = sorted(LOG_DIR.glob("G_*.pth"), key=lambda p: parse_epoch(p.name))

if proc.returncode == 0:
    print(f"╔══════════════════════════════════════════════════════════════════════╗")
    print(f"║  ✅  TRAINING COMPLETE                                                ║")
    print(f"║  Model: {MODEL} · Time: {fmt_td(elapsed):<22} · Ckpts: {len(ckpts):<5}        ║")
    print(f"║                                                                      ║")
    print(f"║  ▶ 跑 Cell 9 导出最终模型 + index                                    ║")
    print(f"╚══════════════════════════════════════════════════════════════════════╝")
else:
    print(f"❌ 训练异常退出 (exit {proc.returncode})")
    print("最后 80 行日志:")
    !tail -n 80 /workspace/_applio_train.log
'''))

# ===== Cell 9: Quick Status =====
cells.append(md("## Cell 9 · Quick Status"))
cells.append(code('''\
import os, re, json, time, subprocess
from pathlib import Path
from datetime import timedelta

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
MODEL = cfg["MODEL_NAME"]
TOTAL = cfg["TOTAL_EPOCHS"]
LOG_DIR = Path(f"/workspace/Applio/logs/{MODEL}")
TRAIN_LOG = Path("/workspace/_applio_train.log")
PID_FILE = Path("/workspace/_applio_train.pid")

pid_alive = False; pid = None
if PID_FILE.exists():
    try:
        pid = int(PID_FILE.read_text().strip()); os.kill(pid, 0); pid_alive = True
    except: pass

def parse_epoch(name):
    m = re.search(r"G_(\\d+)\\.pth$", name); return int(m.group(1)) if m else 0

ckpts = sorted(LOG_DIR.glob("G_*.pth"), key=lambda p: parse_epoch(p.name)) if LOG_DIR.exists() else []
last_ep = parse_epoch(ckpts[-1].name) if ckpts else 0
last_age = (time.time() - ckpts[-1].stat().st_mtime) / 60 if ckpts else None

try:
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).strip()
except: gpu = "?"
try:
    with open("/proc/uptime") as f: uptime = str(timedelta(seconds=int(float(f.read().split()[0]))))
except: uptime = "?"

print(f"训练进程:       {'🟢 running (PID ' + str(pid) + ')' if pid_alive else '🔴 not running'}")
print(f"最新 checkpoint: epoch {last_ep} / {TOTAL}" + (f"  ({last_age:.0f} min ago)" if last_age else ""))
print(f"进度:           {last_ep/TOTAL*100:.1f}%")
print(f"GPU:            {gpu}")
print(f"Pod uptime:     {uptime}")
if TRAIN_LOG.exists() and TRAIN_LOG.stat().st_size > 0:
    print(f"\\n最近 8 行日志:")
    !tail -n 8 {TRAIN_LOG}
'''))

# ===== Cell 10: Export =====
cells.append(md("""\
## Cell 10 · Build index + Export

Applio 训练时自带 index 构建，但稳妥起见重跑一次。最终产物到 `/workspace/myvoice/output/`。
"""))
cells.append(code('''\
import os, json, shutil, re, subprocess
from pathlib import Path

cfg = json.loads(Path("/workspace/_applio_config.json").read_text())
os.chdir("/workspace/Applio")
MODEL  = cfg["MODEL_NAME"]
OUTPUT = Path(cfg["OUTPUT_DIR"])
OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "checkpoints").mkdir(exist_ok=True)

# 1. Build/rebuild FAISS index via Applio (新版 CLI 已无 --rvc_version)
print("[1/3] Building FAISS index via Applio...")
r = subprocess.run([
    "python", "-u", "core.py", "index",
    "--model_name", MODEL,
    "--index_algorithm", "Auto",
], capture_output=True, text=True)
print(r.stdout[-800:])
if r.returncode != 0:
    print("STDERR:", r.stderr[-800:])

# 2. 收集 weight 文件 + 复制
print(f"\\n[2/3] Collecting weights...")
# Applio 把 weight 存 logs/<model>/<model>_<epoch>e_*.pth
log_dir = Path(f"/workspace/Applio/logs/{MODEL}")

def epoch_from_weight(p):
    # 文件名可能格式: myvoice_150e_..._.pth
    m = re.search(r"_(\\d+)e_", p.name)
    if m: return int(m.group(1))
    m = re.search(r"_e(\\d+)", p.name)
    if m: return int(m.group(1))
    return 0

# 搜各种可能位置
weight_candidates = []
for d in [log_dir, Path(f"/workspace/Applio/logs/{MODEL}"), Path("/workspace/Applio/logs")]:
    if d.exists():
        weight_candidates.extend(d.rglob(f"{MODEL}*.pth"))
weight_candidates = [p for p in weight_candidates if "G_" not in p.name and "D_" not in p.name]
weight_files = sorted(set(weight_candidates), key=epoch_from_weight)

if not weight_files:
    print(f"⚠️ 没找到 {MODEL}_*.pth weight 文件")
    print(f"   手动检查: !find /workspace/Applio/logs -name '{MODEL}*.pth'")
else:
    final = weight_files[-1]
    shutil.copy(final, OUTPUT / f"{MODEL}.pth")
    print(f"   ✅ 最终模型: {MODEL}.pth (来自 {final.name})")
    for w in weight_files:
        dst = OUTPUT / "checkpoints" / w.name
        if not dst.exists(): shutil.copy(w, dst)
    print(f"   ✅ {len(weight_files)} 个 checkpoint 复制到 output/checkpoints/")

# 3. 找 index 文件
print(f"\\n[3/3] Copying index file...")
index_candidates = list(log_dir.rglob("*.index")) if log_dir.exists() else []
if index_candidates:
    idx = sorted(index_candidates, key=lambda p: p.stat().st_size)[-1]  # 最大的
    shutil.copy(idx, OUTPUT / f"{MODEL}.index")
    print(f"   ✅ Index: {MODEL}.index (来自 {idx.name}, {idx.stat().st_size/1e6:.1f} MB)")
else:
    print(f"⚠️ 没找到 .index 文件")

# 训练报告
report = f"""Applio Training Report - {MODEL}
{'=' * 60}

训练配置
  Framework:       Applio (RVC v2 compatible, no fairseq)
  Sample rate:     {cfg['SAMPLE_RATE']} Hz
  Total epochs:    {cfg['TOTAL_EPOCHS']}
  Batch size:      {cfg['BATCH_SIZE']}
  Save every:      {cfg['SAVE_EVERY']}
  F0 method:       {cfg['F0_METHOD']}
  Vocoder:         HiFi-GAN
  Embedder:        {cfg['EMBEDDER']}   ⚠️ 见下方推理警告

输出文件
  最终模型:        output/{MODEL}.pth
  FAISS 索引:      output/{MODEL}.index
  Checkpoint:      output/checkpoints/

╔════════════════════════════════════════════════════════════════════╗
║  ⚠️⚠️⚠️  推理时 EMBEDDER 必须一致  ⚠️⚠️⚠️                       ║
║                                                                    ║
║  本模型训练用了 {cfg['EMBEDDER']:25s} 这个 embedder.    ║
║  推理时必须把 embedder 也设成 {cfg['EMBEDDER']:25s}             ║
║  否则会输出"胡言乱语" (完全听不懂的音节).                        ║
║                                                                    ║
║  各 WebUI 设置位置:                                               ║
║    Applio:     Inference → Embedder Model → 选 {cfg['EMBEDDER']:18s}║
║    经典 RVC:   按训练 embedder 换 assets/hubert/hubert_base.pt    ║
║    Mangio-RVC: 同 Applio                                          ║
║                                                                    ║
║  这是"一把钥匙开一把锁",训练用什么 embedder,推理就必须用什么.    ║
╚════════════════════════════════════════════════════════════════════╝

推理参数建议（纯中文朗读）
  Pitch shift:       0
  Index rate:        0.6 起步 (太机械→0.5,太飘→0.7-0.75)
  F0 method:         rmvpe
  Filter radius:     3
  Volume envelope:   0.25
  Voiceless protect: 0.33

⭐ Checkpoint 选用建议
  纯语音模型最自然的通常不是最后一个 epoch.
  推荐顺序试听: e75 → e100 → e125 → e150
  挑最自然的那个,重命名为 {MODEL}.pth 替换最终模型.

推理 WebUI（.pth + .index 都通用,但要按上面警告切 embedder）
  - Applio (推荐,跟训练同源,embedder 选项直接 chinese-hubert-base)
  - Mangio-RVC-Fork
  - RVC 原版 WebUI (需要手动换 hubert_base.pt)
"""
(OUTPUT / "training_report.txt").write_text(report)
print(f"\\n{report}")

print(f"\\n╔══════════════════════════════════════════════════════════════════════╗")
print(f"║  🎉  ALL DONE                                                         ║")
print(f"║  产物: /workspace/{MODEL}/output/                                    ║")
print(f"║  下载: 左侧文件浏览器 → 右键 myvoice.pth/myvoice.index → Download    ║")
print(f"║  下载完后 Stop pod (持久卷保留)                                       ║")
print(f"╚══════════════════════════════════════════════════════════════════════╝")
'''))

notebook = {
    "nbformat": 4, "nbformat_minor": 4,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    },
    "cells": cells,
}

out_path = Path(__file__).parent / "applio_myvoice_runpod.ipynb"
out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1))
print(f"Wrote {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")
print(f"Cells: {len(cells)}")
