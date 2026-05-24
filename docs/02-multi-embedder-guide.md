# Multi-embedder training: comparison + switch workflow

Based on:
- Applio source code (`rvc/lib/utils.py`) — actual supported embedder list
- Empirical data from this recipe (chinese-hubert-base on RTX A5000: 19 s/epoch, ~1h for 150 epochs / 30 min dataset)
- Community issues (IAHispano/Applio, w-okada/voice-changer, ddPn08/rvc-webui)
- HuggingFace model cards (rinna, TencentGameMate)

---

## TL;DR

| 维度 | chinese-hubert-base | contentvec | japanese-hubert-base |
|---|---|---|---|
| Applio CLI 名 | `chinese-hubert-base` | `contentvec` | `japanese-hubert-base` |
| 输出维度 | 768 | 256 | 768 |
| 训练数据 | WenetSpeech 10k h 中文 | 多语言（音乐+语音混合） | ReazonSpeech 19k h 日语 |
| 文件大小 | 378 MB | 190 MB | 378 MB |
| Applio 自带支持 | ✅ | ✅（默认） | ✅ |
| 中文推理质量 | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐ |
| 日语推理质量 | ⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐⭐⭐ |
| 英语推理质量 | ⭐⭐⭐ | ⭐⭐⭐⭐ | ⭐⭐⭐ |
| 已知严重坑 | 无（base 版） | 无 | 无 |
| 推荐场景 | 纯中文朗读 | 多语言混合 / 不确定 | 纯日语 |

**注意区分**：`chinese-hubert-base` 跟 `chinese-hubert-LARGE` 是两个不同的模型。**LARGE 版本有已知严重 bug**（见下文），不要用。

---

## 切换流程（在同一个 pod 上训第二、第三版）

Notebook 已经参数化，三步搞定：

1. **Cell 1** 改最顶上：
   ```python
   EMBEDDER = "contentvec"   # 或 "japanese-hubert-base"
   ```
   `MODEL_NAME` 会自动变成 `myvoice_universal` / `myvoice_jp`，跟现有 `myvoice_zh` 互不覆盖。

2. **重跑 Cell 1 → 3 → 4 → 5 → 6 → 7 → 8 → 10**：
   - Cell 1：读新 EMBEDDER，生成新 config
   - Cell 3：下当前 embedder（如果已下过会跳过）
   - Cell 4 Preflight：检查新 embedder 文件
   - Cell 5：数据集检测（共享，无需重传）
   - Cell 6：preprocess 重做（约 3 min，新 `logs/myvoice_xxx/` 目录）
   - Cell 7：F0 + 新 embedder 特征提取（约 5-10 min）
   - Cell 8：训练（A5000 约 1 小时）
   - Cell 10：导出到 `/workspace/myvoice_universal/output/`（跟 zh 版分开）

3. **下载新版的 `.pth` + `.index`**，跟 zh 版分开保管。

**dataset 共享**：Cell 1 把数据集路径固定在 `/workspace/dataset/`（不带 MODEL_NAME 前缀），并自动从老 layout `/workspace/myvoice/dataset/` symlink 过去，所以不用重传 7 个 wav 文件。

**预计每个新版总耗时**：约 1h 10min（Preprocess 3 min + Extract 7 min + Train 60 min）。

---

## 各 embedder 已知坑点

### chinese-hubert-base
已经在 `1.md` / `2.md` / `3.md` 总结过，本次训练验证过的关键点：
- ✅ Applio 自动从 `https://huggingface.co/IAHispano/Applio/resolve/main/Resources/embedders/chinese_hubert_base/` 下载，不需要手动放
- ⚠️ "一把钥匙一把锁"：推理必须切到同一 embedder，否则胡言乱语
- ⚠️ **不要混淆 `chinese-hubert-LARGE`**（不同模型）—— LARGE 版有报告：
  - 训练速度异常快（1 epoch/秒）→ FP16 + LayerNorm 不兼容
  - Applio 部分版本会每次启动都重下 LARGE 文件
  - **base 版没有这两个问题**，我们这次也没踩到

### contentvec
- ✅ 默认 embedder，最成熟、生态最广
- ✅ 输出 256 dim，跟 RVC 原生 pretrained 完全匹配（HuBERT base 768 dim 走 Applio 内部 projection 转 256）
- ⚠️ 跟当前 chinese-hubert-base 模型**不可互换**：换 embedder 必须 retrain
- ⚠️ 文件大小最小（190 MB），下载最快
- 无已知严重 bug

### japanese-hubert-base (rinna)
- ✅ Applio 原生支持（同样从 IAHispano/Applio HF repo 下载）
- ✅ rinna 公司训练，ReazonSpeech v1 19k 小时日语数据
- ✅ 跟 chinese-hubert-base 同架构（HuBERT base, 12 transformer layers, 768 dim）
- ⚠️ **TTS-Audio-Suite issue #183**：`w-okada/voice-changer` 的 RVC Engine 节点目前不支持 japanese-hubert-base 模型（应用模型时报错）。**Applio + Mangio-RVC + RVC 原版 OK**
- ⚠️ 16 kHz 输入（跟其他 embedder 一致，Applio preprocess 已经 resample 处理过）
- 没有 "base vs large" 这种坑（我们就用 base）

### korean-hubert-base
- 未训，但 Applio 同样原生支持
- 如果将来要训韩语版，把 EMBEDDER 改 `"korean-hubert-base"` 即可
- MODEL_NAME 自动变成 `myvoice_ko`

---

## 三个版本训出来怎么用？

| 场景 | 用哪个模型 | embedder 切到 |
|---|---|---|
| 念中文文章 | `myvoice_zh.pth` | chinese-hubert-base |
| 念日语 | `myvoice_jp.pth` | japanese-hubert-base |
| 念英语 / 法语 / 中英混合 | `myvoice_universal.pth` | contentvec |
| 不确定是什么 | `myvoice_universal.pth` | contentvec（最保险） |

**音色一致性**：因为三个版本用的是**同一份音频数据集**（你那 30 min 中文朗读），输出的音色身份是同一个人。HuBERT 只负责"理解输入的发音内容"，不影响输出音色。

---

## 切换前检查表（每次开新版训练前过一遍）

- [ ] Cell 1 的 `EMBEDDER` 改对了
- [ ] Cell 1 输出里 `MODEL_NAME` 是新的（不是 `myvoice_zh`）
- [ ] Cell 3 输出里能看到 `↓ downloading <new embedder>` 或 `✓ <new embedder> already at ...`
- [ ] Cell 4 Preflight 4/4 全通过，特别是 [3/4] 显示的 emb_dir 是新 embedder 的目录
- [ ] Cell 7 输出末尾 `filelist.txt` 不为 0 字节（705 行左右）
- [ ] Cell 8 启动后面板 GPU util > 70%，PID 🟢

如果上面任何一步出问题，按之前 ssh 进 pod 的方法直接看 `/workspace/_applio_train.log` 或者让 Claude 上来排查。

---

## 进一步阅读

- [Applio Embedders 官方文档](https://docs.applio.org/getting-started/embedder/)（很简略）
- [rinna/japanese-hubert-base](https://huggingface.co/rinna/japanese-hubert-base)
- [TencentGameMate/chinese-hubert-base](https://huggingface.co/TencentGameMate/chinese-hubert-base)
- [Applio Inference Settings](https://docs.aihub.gg/rvc/resources/inference-settings/)
- [Issue: japanese-hubert in RVC engine](https://github.com/diodiogod/TTS-Audio-Suite/issues/183)（说明 w-okada 节点不支持）
