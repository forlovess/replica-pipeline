# replica-pipeline

Fail-closed `/replica` 生产闸门：缺产物不能进下一步；H3 / 拼装 / 超分全部硬拦截。

**仓库：** https://github.com/forlovess/replica-pipeline  
**本机目录：** `/Volumes/greatwall/code/replica-pipeline`

## 脚本与结构复刻

流水线沿用原片的前三秒钩子、镜头顺序、景别、镜头要展示的结果、节奏、卖点顺序和 CTA 类型。静帧与 H3 使用本方商品、人和场景。1:1 逐帧画面和动作匹配已停止支持。

每片的 `qa/PIPELINE.json` 记录 `closeness`。创建新片时用 `autorun --closeness` 或 `init --closeness` 指定。

| `closeness` | 口播 | 画面与时长 |
| --- | --- | --- |
| `other`（默认） | 按本方商品事实重写，保留钩子功能、口语节奏和卖点顺序 | 保留景别和节拍意图，每拍 ±20% |
| `own` | 商品事实、合规和销售语境允许时保留原词 | 保留景别和节拍意图，每拍 ±10%，前三秒额外核对开场空间关系 |

## 七步

| 阶段 | 闸门证据 |
| --- | --- |
| `1_read_source` | 切点、带时间戳的源片 ASR、`qa/BEAT-SHEET.json` / `.md` 和原始模型响应 |
| `2_vo_adapt` | `VO-REMAKE.md`、每拍原句映射、口播时长、合规与风格复审；阻断时带反馈重写 |
| `3_beat_plan` | 每个保留节拍对应一镜，记录本方拍法和必要的商品特征替换；过闸生成 `SCRIPT-LOCK.json` |
| `4_stills` | 本方首静帧、同框对比板、商品／尺寸／人物锁、独立静帧复审和原始证据 |
| `5_h3` | 每镜解码、实际时长、口播 ASR、音频、节拍画面终审和分角色音色锁 |
| `6_assemble` | 所有镜头通过后拼装，按词级 ASR 对齐字幕并写入 `assemble-check.json` |
| `7_superres` | 用户授权后超分，验收见 `qa/SUPERRES.json` |

`beat-sheet` 按切镜拆节拍，在首拍记录文案钩子、首帧视觉钩子及声画同步，每拍记录时间、景别、主体、可观察结果、动作类别、原旁白、转场与 CTA。Markdown 包含时间｜景别｜画面内容｜旁白/字幕｜转场。拆解覆盖钩子、分镜、节奏、视觉元素、转化、合规和迁移边界。[七维拆解框架](https://github.com/alchaincyf/huashu-skills/blob/master/huashu-douyin-script/SKILL.md)

## 静帧与 H3

静帧按节拍描述新生成首帧。目标商品图用于锁款式和尺寸，第一处有本方出镜人的已生成静帧用于后续人物连续性。尺标与上身图用于验证实际体量。独立 VLM 复审景别、目标商品、人物和画面文字，闸门核对原始响应与输入哈希。

`inspect-stills` 检查竖屏和分辨率，并生成包含尺标、上身参考、基准图和各镜首帧的 `qa/still-contact-sheet.jpg` 与带哈希的清单。重画后会重新生成。

H3 默认接收本方首帧、干净商品图和已锁定的角色音色。H3 的画面指令使用英文，中文台词仅放在 `<d>…</d>`。口播门禁同时查漏读、错读和额外朗读的词句。静音镜头省略对白与音色引用，并明确要求只有环境声。服务的参考音轨开关不控制生成语音，静音镜头仍经过 ASR 与语音活动检查。

同一组提示词两次触发口播含义阻断时，后续候选改用分句、匀速和清晰收尾的提示，台词保持原稿。`other` 整片续跑时可依据重复错读证据重写口播，并从口播闸门重新验收。已有镜头通过时，只改触发阻断的台词，沿用已验收的画面计划与静帧，并重新验证已通过的镜头。

成片视觉审查使用本方素材、生成帧与节拍描述，检查景别、规定结果、动作类别、商品可见性、商品身份和尺寸、人物以及烧录文字。程序从原始字段和实际时长复算阻断项。H3 的 24 fps 帧格点超出节拍容差时，程序保留原始下载，按已知格点处理超出的时长。尽可能在节拍容差内对音画同步温和变速，保留口播和动作结尾。其余按容差裁剪。处理后的音画仍需完整复审。

`qa/MOTION-CONFIG.json` 可选 `"beat_motion_guide": true`。开启后只附带重度模糊、去色、无声的参考剪辑借用大致运动节奏，终审继续按节拍。正式影片的 H3 默认 576×1024，按影片 `h3_size`、`REPLICA_H3_SIZE`、默认值的顺序读取。试片用 480×864。尺寸格式可用 `"576x1024"` 或 `{"width":576,"height":1024}`，宽和高均为 32–2048 内的 32 倍数且宽小于高。

## 全片硬锁

1. **人物** — `PERSON-LOCK.json`：定妆后跟本条复刻人物，以本方定妆为人物基准
2. **体量** — `SIZE-LOCK.json`：`user_spec`（说了尺寸）或 `first_frame`（没说跟 S01）  
3. **音色** — 每个角色首个口播镜验收后提取音色；同角色后续镜的 `ref2v` 增带该角色 WAV。默认 `HOST`，保留 `qa/voice-lock/S01-voice.wav`。
4. **BGM** — 读原片时默认拆出原片配乐。伴奏够响才写入 `qa/bgm.wav`，装配时自动铺在新口播下并压低。`--no-extract-bgm` 可关掉；`--bgm` 可改用别的配乐。

### `user_spec` 体量证据（硬）

顶层必填：

- `forbid_source_product_scale: true`
- `physical_cm` / `phrase` / `worn_rule` / `user_spec_text` 至少一项
- 建议：`size_diagram`、`worn_scale_ref`

每镜必须是对象（不能再写 `"S01": "PASS"`）：

```json
{
  "source": "user_spec",
  "forbid_source_product_scale": true,
  "physical_cm": {"w": 26, "h": 27, "d": 13},
  "size_diagram": "_shared/product-lock/front-with-size.jpg",
  "worn_scale_ref": "_shared/product-lock/worn-scale-ref.jpg",
  "shots": {
    "S01": {
      "status": "PASS",
      "mode": "worn",
      "review_measurement": "numeric",
      "refs_used": ["front-with-size.jpg", "worn-scale-ref.jpg"],
      "note": "mini; not source travel-bag footprint"
    }
  }
}
```

| 字段 | 规则 |
| --- | --- |
| `mode` | `worn` / `handheld` / `open` / `detail` / `other` |
| `review_measurement` | `numeric`，从原始审核响应复算 |
| `refs_used` | 本次审核使用的尺标图和上身比例参考 |

CLI 写回单镜：

```bash
python -m replica_pipeline size-review FILM_DIR --shot S01 --provider auto
```

## 安装

```bash
git clone https://github.com/forlovess/replica-pipeline.git
cd replica-pipeline
pip install -e .
```

或把本仓库拷到批次旁作 `_pipeline/`（flat import 同样可用）。

## CLI

```bash
python -m replica_pipeline init --batch .
python -m replica_pipeline status FILM_DIR
python -m replica_pipeline require FILM_DIR h3_submit --shot S01
python -m replica_pipeline require FILM_DIR stills
python -m replica_pipeline preflight FILM_DIR --before stills|h3|assemble [--shot S01]
python -m replica_pipeline advance FILM_DIR
python -m replica_pipeline asr-verify FILM_DIR --shot S01 [--asr-path FILE] [--language zh]
python -m replica_pipeline accept-shot FILM_DIR --shot S01 [--asr-path FILE] [--vlm-provider auto|codex|openai]
python -m replica_pipeline extract-voice FILM_DIR [--role HOST] [--shot S01] [--force]
python -m replica_pipeline inspect-stills FILM_DIR             # 首帧宽高比/分辨率检查 + 生成带标签同框对比板（重画静帧后必须重跑）
python -m replica_pipeline product-review FILM_DIR --shot S01 # 结构化商品锁（禁裸 PASS，绑 sha256）
python -m replica_pipeline size-review FILM_DIR --shot S01
python -m replica_pipeline person-review FILM_DIR --shot S02
python -m replica_pipeline vlm-review-still FILM_DIR           # 独立 VLM 复审首帧，过审才能进 H3
python -m replica_pipeline inspect-shots FILM_DIR              # 抽 4 帧联系表 + 扫描开头杂音/长停顿
python -m replica_pipeline vlm-review-video FILM_DIR           # 独立 VLM 复审节拍意图与商品锁
python -m replica_pipeline generate FILM_DIR [--shot S01] [--seed 83]
python -m replica_pipeline recheck-candidates FILM_DIR [--shot S01 --shot S02]
python -m replica_pipeline allow-superres FILM_DIR
python -m replica_pipeline superres FILM_DIR [--base-url URL] [--resume]
python -m replica_pipeline audit-batch --batch .
python -m replica_pipeline source-prepare FILM_DIR --source src.mp4 --transcribe [--first-seconds 18]
python -m replica_pipeline beat-sheet FILM_DIR [--provider auto|codex|openai]
python -m replica_pipeline extract-bgm FILM_DIR --source src.mp4 [--engine auto|demucs|audio-separator|center-cancel] # 剥离原片人声与可用BGM
python -m replica_pipeline estimate-speech --text "词句" --pace fast   # 语速与秒数测算
python -m replica_pipeline lint-prompts FILM_DIR                    # 交 H3 前校验台词/时长/残句/禁言/锚点
python -m replica_pipeline candidate-list FILM_DIR [--shot S01]     # 查看历史重抽候选
python -m replica_pipeline candidate-archive FILM_DIR --shot S01 --clear # 归档保留旧渲染再重跑
python -m replica_pipeline candidate-select FILM_DIR --shot S01 --candidate S01-attempt001
python -m replica_pipeline assemble FILM_DIR --bgm qa/bgm.wav       # 去杂音 + 压Bgm(sidechain) + ASR抖音大字幕拼装
python -m replica_pipeline assemble FILM_DIR --matrix-seed film-01 # 可选：可复现的轻微画面差异
python -m replica_pipeline audit-matrix --batch BATCH [--batch ANOTHER_BATCH] [--policy FILE]
python -m replica_pipeline review-html --batch .                    # 生成带时间戳评论区(FEEDBACK.json)与对比板审片页
python -m replica_pipeline export-hypit FILM_DIR                    # 导出可编辑 Hypit SVML/SVRun 工程
replica-pipeline status FILM_DIR   # console script
```

## 自动复刻与单镜试片

给新影片传入原片和商品套件，`autorun` 跑到 H3 复核。加 `--assemble` 可在全部镜头通过后装配。先只跑阶段 1–4 可用 `--through-stage 4`。

```bash
python3 -m replica_pipeline autorun FILM_DIR --source src.mp4 --product-kit product-kits/my-melody.json --assemble
python3 -m replica_pipeline autorun OWN_FILM_DIR --source own.mp4 --product-kit product-kits/my-melody.json --closeness own
```

商品套件可以是素材目录或指向素材目录的 JSON。`BRIEF-RULES.json` 的 `allowed_claims` 提供可用商品事实。套件 JSON 可选配 `presenter.traits`（性别、年龄、头发、服装）及 `presenter.place`。转写可通过 `REPLICA_HYPIT_PROJECT` 指定 Hypit 工程。

审核细项和严重度在 `replica_pipeline/review_policy.json`。口播审查包括钩子与 CTA、用语口语化、节奏与时长、广告合规和 AI 味。绝对化、时间加功效承诺、违规功效、贬损、虚假紧迫按策略阻断；套话、书面词或公式化句式按策略记录。返工、原始响应、工具错误与候选均保存在影片的 `qa/` 和 `shots/candidates/`。

单镜试片固定用 `other`。按 seed 从多条源片的节拍表抽样，过滤平台尾板、纯文字卡和超出 H3 时长上限的节拍。样片阶段 1–4 可并行，阶段 5 串行。每轮从已过静帧闸门的样片中按原抽样顺序取样。

```bash
python3 -m replica_pipeline smoke --stages 1-4 --pool POOL_DIR --product-kit product-kits/my-melody.json \
  --out NEW_BATCH_DIR --shots 20 --seed 83 --jobs 3
python3 -m replica_pipeline smoke --stages 5 --out NEW_BATCH_DIR --shots 5
python3 -m replica_pipeline smoke --stages 5 --out NEW_BATCH_DIR --shots 5 --round 2
```

`SMOKE-REPORT.json` 和 `.md` 记录各阶段到达和通过数、首试与重试表现、失败排行及工具错误。阶段 1–4 和各轮 H3 的 JSON 单独保留，可用同一命令继续处理同一批次。用 `--avoid BATCH_DIR` 排除之前抽过的区间。

```bash
python3 -m replica_pipeline calibration-pack --batch SMOKE_DIR --out calibration-YYYYMMDD-script
python3 -m replica_pipeline review-calibrate --labels LABELS.json
```

标签文件为数组，例如 `[{"raw":"evidence/S01-still-first.json","usable":true}]`。可复算静帧、VO 和 H3 节拍审核的原始响应。

## 吸收自 Hypit 的工程能力

- **原片人声 / BGM 剥离与自动接管（`audio_stem`）**：`source-prepare`、`autorun` 和 `smoke` 默认拆原片配乐，可用 `--no-extract-bgm` 关掉。拆分优先走 Demucs（`htdemucs --two-stems=vocals`）或 `audio-separator`，得到 `qa/source-vocals.wav`；伴奏够响才留下 `qa/bgm.wav`，干口播不会硬留底噪。`assemble` 发现 `qa/bgm.wav` 就用 H3 新配音，并把原片 BGM 用 `sidechaincompress` 压在底下。
- **语速预测 + 单一口径 + Prompt 预检（`script_lint`）**：支持 `<display|spoken>` Dual Text、中文/混合音节秒数测算、拦截半截话残句（如「再一个就是」）、`BRIEF-RULES.json` 禁宣称拦截、以及 `<Picture 1>` / `<Audio 1>` / 时长过载预检（并在 `h3_submit` 自动门控）。
- **Run Candidates 归档与回切（`candidates`）**：重抽 H3（`--reroll` 或 `candidate-archive --clear`）自动把旧视频、任务记录、可用的诊断联系表与失败原因快照进 `shots/candidates/Sxx/attempt-NNN/`，随时 `candidate-select` 无损切回。
- **历史候选复验（`recheck-candidates`）**：按镜头从最新候选开始，含历史 576×1024 等尺寸。复用该候选的 `asr.json` 或重新转写，再做完整验收和源片对照审核。首个通过的候选恢复为当前镜头，任务记录保留历史提示词的哈希。指定的镜头没有通过的候选时，更新 `qa/CANDIDATES.json` 中的失败原因并返回非零状态。省略 `--shot` 时复查拍表中有归档的镜头。复验不提交 H3 任务。
- **声音压低与抖音大字幕拼装（`assemble`）**：语音 `-16 LUFS` 响度均衡 + `sidechaincompress` 对白避让压 BGM + 抖音去尾标点字幕 + 自动裁除开头杂音与静默。
- **交互审片台 + 时间戳评论（`review-html`）**：成片播放器联动 ASR 句点跳转、同框对比板、各锁状态徽章与 `FEEDBACK.json` 时间戳意见导出。
- **Hypit 双向桥接（`hypit_bridge`）**：`source-prepare` 使用 FFmpeg 逐帧检测切点，默认阈值 0.35，检测器版本、阈值与切点一起写入 `qa/cuts.json`。Hypit 可用于画面总览和转写。`export-hypit` 输出标准 `@hypit/markup@1` `production.svml` 与 `render.svrun`。

Exit `2` = 闸门拦截。

## 上游锁与返工

`autorun` 在每阶段完成后验证并绑定当前证据。`preflight` / `require` 重新验证所有前置阶段；改动源片、台词、参考图、静帧或视频后，旧 `PASS` 不能替代复审。改动上游证据并重新通过该阶段后，下游阶段恢复待验。旧逐帧项目可作为历史记录。要用脚本复刻重新制作，请建新片并从节拍表开始。

- `source.json` 记录源视频 `path`、正数 `duration` 和 `cuts_path` / `asr_path`（默认 `qa/cuts.json` / `qa/source-asr.json`）。切点用 `{"cuts": [{"t": 1.25}]}` 表示，须递增且在片长内。密度按 ASR 与重制稿实际口播的字母、数字、汉字计数（不计空格标点）；`ratio = remake_chars / source_chars`，明确无源语音时填 `0`。
- `VO-REMAKE.md` 可用纯口播、`S01: …` 逐镜行，或 `<d>…</d>` 段。`REBEAT-PLAN.json` 的 `spoken` 和 H3 prompt 的 `<d>…</d>` 必须一致。`generate` 从拍表生成提示词。`<99元|九十九元>` 向 H3/ASR 用右侧、向字幕用左侧。`role` 或 `<HOST>` / `<GUEST>` 指定说话人；不要给借用别镜音轨的 B-roll 写新台词。S01 钩子要在 3 秒内落地；通用开场必须写 `allow_generic_hook: true` 与 `allow_generic_hook_reason`。静音开场需 `silent: true`、视觉 `hook` 与 `hook_end_sec`。
- H3 下载后自动验收：完整解码、时长、WhisperX 文本、音频杂音及节拍视觉审核。若停在 `NEEDS_ACCEPTANCE`，修复证据后跑 `accept-shot`，不会重复 POST，也不会提前发布音色。ASR 优先复用 `qa/asr/Sxx.json`，缺失时用 `hypit transcribe`；可显式给现有 ASR 文件，字幕需要词级时间戳。
- 自动转写可用 `REPLICA_HYPIT_PROJECT=/path/to/project` 指定 Hypit 工程（`package.json` 中 `hypit.project` 为 `true`）；未设置时，从影片目录、再从当前目录向上查找。Hypit 工具错误会停止 `generate` 并保留已下载视频。修好配置后可重新运行 `generate`，或用 `accept-shot --asr-path` 提供转写结果，无需重新提交 H3。
- 口播验收按无声调拼音匹配同音字，仍校验数字值及否定词的增删。`qa/H3-MEANING.md` 同时显示原字形错误率和接受的同音替换。

## 跨镜音轨、矩阵与超分

- 拼装前等比缩放各镜头，必要时补边到统一画布。混用不同 H3 尺寸时，默认仍输出 1152×2048，字幕按 1152 宽计算。可选的 2× 超分以该拼装结果为输入，默认输出 2304×4096。
- A-roll 例：S01 `{"sec":4,"audio_source_sec":8}`，S02 `{"sec":4,"audio_owner":"S01","audio_in":4,"audio_out":8}`。前 4 秒取 S01 画面，后 4 秒取 S02 画面，8 秒音频都来自 S01，字幕由 S01 的 ASR 贯穿剪切点。也可设 S01 `sec: 8`，用紧接的 S02 `audio_in: 4` 指定视觉剪切点。导出的 Hypit 工程把同一音轨作为跨镜音频窗口，并把所需素材放进工程的 `assets/`。
- BGM 使用 180ms 前视、800ms 释放的对白压低。导出 MP4 去除输入容器元数据与 chapters；`--matrix-seed` 可复现轻微缩放和色彩差异，参数写进 `assemble-check.json`。它不替代矩阵查重。`audit-matrix` 写 `MATRIX-AUDIT.json` / `.md`，对重复 BGM、商品基准图及相近口播/开场报错；品牌共用 BGM 可用 `{"allowed_bgm_sha256":["<64 位哈希>"]}` 豁免。
- 超分前通过第 6 步并由用户执行 `allow-superres`。配置 `SUPERRES_BASE_URL` / `SUPERRES_API_KEY`（也接受 `H3_SUPERRES_URL` / `H3_SUPERRES_API_KEY`，密钥可用 macOS Keychain）。`superres --resume` 复用 `qa/superres.task.json` 的任务 ID 和服务器上传偏移；下载校验字节数、SHA-256、尺寸和完整解码后才发布成片。超分结果没有音轨时，把已验收成片的音轨拷回去。完成后用 `advance` 验收第 7 步。

## 片子里怎么交 H3

```python
from pathlib import Path
import sys
OUT = Path(__file__).resolve().parent
from replica_pipeline.h3_submit import run
raise SystemExit(run(OUT, sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10.0))
```

批次内 `_pipeline/` 副本：

```python
sys.path.insert(0, str(OUT.parent / "_pipeline"))
from h3_submit import run
raise SystemExit(run(OUT, sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10.0))
```
