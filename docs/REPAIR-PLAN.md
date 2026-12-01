# 复刻 pipeline 修复方案

目标：修复 pipeline 本身。08-户外随身便携 只是验收样片。
修好的标准：一条片子从第 1 阶段跑到出片，中途不手改任何审核文件；pipeline 自己判每一镜通过，人工逐帧核对后确认它没判错；换一条片子跑，不需要改代码里的数字。

用户已定的三条：

- 审核程序判不过的镜头，人工可以放行，但单独记为人工放行，成片报告里标出来；不能改成模型通过。
- 原片结尾的平台搜索页（抖音尾板）直接去掉，不生成，不替换。
- 一镜审核不过，自动换种子重做，最多重做 3 次；还不过就停下报告，不拼成片。

---

## 一、现在为什么会放出坏片

1. **生成后的审核从不看原片。** `vlm_review.review_video_with_vlm` 只取成片 4 帧（10/35/65/90%），对照商品图和静帧，查大小、样子、字幕、人。没有一项拿原片同一段比较，所以动作不对、开包没出来都查不出。4 帧也会漏掉中途跳变（上一版第二镜前半段是原片紫包，后半段才变粉）。
2. **生成后的审核默认是关的。** `h3_submit.accept_downloaded_shot(vlm_provider="none")`，`run()` 调它时不传参数，所以正常提交流程根本不跑模型审核。
3. **审核结论可以手填绕过。** 放行 `video_qa.validate_visual_lock_data` 只看 `reviewer` 是否以 `vlm:` 开头、几个布尔值是否为 true。08 交付版第 2–4 镜都是 `vlm:user-eye` 手写改成 PASS 的，模型原判不通过。静帧审核 `validate_vlm_still_review_data` 同样只看前缀。
4. **生成方式留不住原片动作。** 第 5 阶段是首帧（i2v）或静帧（ref2v + `referenceImageSize: match`）加文字描述，动作全靠模型编；提示词里的“不许推近”不起作用。
5. **`motion_remake.py` 在流程外面。** 它不走阶段放行，没有审核，生成完直接拼片；里面的字幕坐标、包贴多大、涂黑区域、商品图裁法都是按 08（720×1280）手调的。
6. **商品图带尺寸文字。** `front-with-size.jpg` 一类图有厘米标注，被当商品身份图送进生成，模型会把字画出来。现在靠代码里手裁规避。
7. **平台尾板没有规则。** 08 的拍表把抖音搜索尾板改成了“双肩背好收口”的新镜头，原片里没有这个动作，只能靠模型编。

---

## 二、修复项

### A. 每镜对照原片审核（最先做）

新模块 `replica_pipeline/shot_review.py`，替换 `review_video_with_vlm` 在第 5 阶段的作用（静帧审核另见 A4）。

**A1. 取帧**
- 原片路径取 `qa/source.json.path`，每镜原片区间取 `qa/REBEAT-PLAN.json` 的 `t0`/`t1`，生成时长取 `sec`。
- 每镜取 `n = max(6, ceil(sec))` 个时间点，均匀分布并含首尾附近。生成第 i 帧在 `t_i`，对应原片帧在 `t0 + (t_i / 生成时长) * (t1 - t0)`。
- 拼两张图：
  - 对照图：上行原片、下行生成，每格标时间；
  - 商品图：下行生成帧加上商品参考图和本镜静帧。
- 两张图的 sha256 都记下。

**A2. 两次模型调用，各查各的**
- 对照调用（原片 vs 生成）只回答：
  - `action_match`：做的事和手的位置是否跟原片一致，逐帧给布尔和一句说明；
  - `framing_match`：景别和镜头距离一致，没有推近、拉远或改机位；
  - `source_product_frames`：哪些帧里还能看到原片商品，列帧号；
  - `source_text_frames`：哪些帧带出原片的字幕、水印或平台字样，列帧号。
- 商品调用（生成 vs 商品参考）逐帧回答：
  - `identity_ok[]`：是目标商品，颜色、图案、贴布、配件都在；
  - `size_vs_spec[]`：取 match、too_big、too_small 之一，以 SIZE-LOCK 的实物厘米和身体比例为准；
  - `person_consistent`、`no_baked_captions`、`no_hallucinated_tags`。
- schema 里不要 verdict 字段，**通过与否由代码从各字段算出**。通过条件：
  - 动作和机位一致；
  - 原片商品帧列表、原片文字帧列表都为空；
  - 每一帧 `identity_ok` 为真、`size_vs_spec` 为 match；
  - 其余三项为真。
- 提示词不写任何片子专属的数字。例如不能写“包不能宽过背的五分之二”；尺寸权威只来自 SIZE-LOCK 的 physical_cm 和参考图。

**A3. 防手改**
- 每次调用的原始返回写到 `qa/vlm-raw/{sid}-{shot_sha[:12]}-{kind}.json`。
- `qa/H3-VISUAL-LOCK.json` 每镜记这些字段：
  - `review_version`（常量，改审核逻辑就 +1）；
  - `provider`、`shot_sha256`；
  - `pair_sheet_sha256`、`product_sheet_sha256`；
  - 两份原始返回的路径和 sha256；
  - 帧时间点；
  - 由代码算出的 `status` 和 `issues[]`。
- 放行校验 `validate_visual_lock_data` 要做三件事：
  - 读原始返回、校验 sha，**用同一个函数重算 status**，与记录不一致就不放行；
  - provider 只认 `invoke_vlm` 实际返回的值（`codex:*`、`openai:*`），其他如 `vlm:user-eye` 一律拒；
  - `review_version` 低于当前版本也拒。

**A4. 静帧审核同样收紧**
`VLM-STILL-REVIEW.json` 也保存原始返回、由代码算结论、拒绝非真实 provider，做法同 A3。

**A5. 人工放行单独记**
- 新命令 `replica-pipeline override-shot FILM --shot S02 --reason "..."`，写 `qa/HUMAN-OVERRIDE.json`，记 `{shot, shot_sha256, review_raw_sha256, reason, at, by: "human"}`。
- 放行校验：审核 FAIL 但有 sha 匹配的人工放行时，这一镜放行，PIPELINE 阶段记录里列出 `human_override: [...]`。
- 拼片报告 `qa/assemble-check.json` 和最终输出也带上这个列表。
- 人工放行不改 `H3-VISUAL-LOCK.json` 的 status。
- 旧的 `video-review` 手填命令删掉，或只允许写 FAIL。

**A6. 接进验收**
- `accept_downloaded_shot` 必须跑 A 的审核：默认 provider 改为 `auto`，`none` 只在测试里经环境变量允许。
- 审核不过，这一镜的验收就不通过。

### B. 生成：动作取原片，包取商品

第 5 阶段新增生成模式 `motion`，成为默认。原来的首帧模式保留，只在下面 B4 的“大小差距过大”时使用。

**B1. 原片参考片段（每镜）**
- 从原片 `t0`–`t1` 截出，缩放并裁成 576×1024，24fps，只取画面。长度必须在 2–15 秒；超长就报错，交给第 3 阶段重切，不要静默截断。
- 原片上的字幕、水印、平台字样一律**磨花**（boxblur），不涂黑、不盖色块。位置来自 B2 的检测结果，不写死坐标。
- 是否同时磨花原片商品，做成配置项 `source_product_blur: off | box`，默认值由第三节的实验决定。

**B2. 第 1 阶段新增原片区域检测**
- `source-prepare` 时每 0.5 秒抽一帧，调视觉模型，返回两类内容：
  - 文字区域：字幕、水印、平台字样的归一化框和出现时间段；
  - 商品框：原片商品的归一化框。
- 结果写 `qa/source-regions.json`，记原片 sha。
- 同一次调用顺便给每个切段分类 `kind: product_demo | platform_endcard | title_card | other`，写进同一文件。

**B3. 参考图与提示词**
- 图片依次为本镜静帧 `first-frames/h3/{sid}-first.jpg`，再加干净商品参考图，总数不超过 4 张。
- 干净商品参考图来自新文件 `qa/PRODUCT-REFS.json`，由人指定路径列表。第 4 阶段的商品审核要确认这些图里没有尺寸文字和价格；带厘米标注的图只能当 `size_diagram` 给审核看，不能送生成。
- 有声镜头继续带声音参考（沿用 voice_lock 规则）。
- 不发 `firstFrameBase64`，也不发 `referenceImageSize`。
- 提示词由代码模板生成，片子相关的内容只来自拍表的 `job`/`vo`、PERSON-LOCK 和 SIZE-LOCK：
  - `<Video 1>` 决定动作、手、镜头距离和节奏，它里面的商品和文字一律不要；
  - `<Picture 1>` 是这一镜的人、场景，以及商品在身上的大小；
  - 其余 Picture 只决定商品样子。
- `script_lint` 为 motion 模式增加对应规则：不要求首帧句式，必须有 `<Video 1>`。

**B4. 大小差距过大时不送原片**
- 原片商品框高度占画面的比例记为 S；本镜静帧里目标商品框的比例记为 T，由第 4 阶段静帧审核顺便返回商品框。
- `S/T` 超出 `[1/r, r]` 就判为差距过大，r 是配置项，初值 1.6，实验后定。
- 差距过大时，这一镜不送原片视频，改用静帧当像素参考：
  - 第 4 阶段为这类镜头多出一张“动作完成态”静帧 `{sid}-end.jpg`，人、场景、姿势按原片，包按 SIZE-LOCK；
  - 生成时只送静帧和商品图，**不和原片片段一起送**。
- 判定结果和比值写进拍表的 `generation_mode` 字段，可追溯。

**B5. H3 假失败恢复**
把 `motion_remake._recover_false_failure` 和 `output_video_from_history` 搬进 `h3_submit`：
- 轮询到 FAILED，且错误信息带 `reference_video_` 和 engineTaskId 时，从 ComfyUI `/history/{id}` 取输出视频；
- 只取 `type == "output"` 的 mp4；
- task 文件里记 `recovered_from_comfy: true`。

### C. 清掉补丁
- 删除 `replica_pipeline/motion_remake.py`、`pipeline.py` 里的 `motion-remake` 子命令，以及 `tests/test_motion_remake.py`。有用的部分（假失败恢复、参考片截取）并入 `h3_submit` 和新的参考片模块，并重写对应测试。
- 删除所有按 08 手调的数字：delogo 坐标、裁剪框、涂黑框、`bag_height` 比例、商品图裁剪。
- 删除线稿（pose）、贴图（composite）、实拍直接接入（live）三种做法，实测都失败了。

### D. 自动重做，最多 3 次
- 新命令 `replica-pipeline generate FILM [--shot ...]`，逐镜串行，同一时间只提交一个任务（沿用 `active_task_guard`）。
- 每镜流程：提交、下载、验收（含 A 的审核）。不过就归档候选（沿用 `archive_current_shot`，把审核 issues 记进候选），换种子重做。种子按 `base_seed + 1000 * attempt` 记录。
- 最多重做 3 次，也就是一镜最多提交 4 次。还不过，就写 `qa/SHOT-FAILURES.json`（每次尝试的种子、候选路径、issues），以非 0 退出，不进入拼片。
- 某镜已通过且 sha 未变，就跳过，不重复提交。

### E. 平台尾板
- 第 3 阶段校验：拍表里任何一镜的原片区间与 `kind == platform_endcard` 的切段重叠超过一半，就报错，要求从拍表删掉。
- 第 2 阶段校验：每句口播都要落在拍表某一镜里，尾板删掉后它那句口播也要删掉或并入前一镜，不能悬空。
- 不提供替换尾板的生成路径。

### F. 拍表时长
- 第 3 阶段校验：motion 模式下每镜 `sec` 与原片区间长度之比在 `[0.8, 1.3]` 内；超出就要求改拍表，或在拍表里显式写 `ref_speed`（参考片变速倍数，限 0.75–1.25）。
- 参考片按 `ref_speed` 变速后的长度仍须在 2–15 秒。

---

## 三、生成参数实验（代码完成后，由主代理跑）

H3 本地接口只有参考视频生成，没有姿态骨架、分割或遮罩通道。B 里两处取值只能实测定：
- 原片商品磨不磨花；
- 大小差距阈值 r 取多少。

做法：用 08 的前三镜，每镜跑下面几种组合，用 A 的审核判定，再人工逐帧核对审核有没有判错。
1. 原片磨字幕 + 静帧 + 商品图，原片商品不磨；
2. 同上，原片商品框也磨花；
3. 不送原片，只送静帧（含完成态）+ 商品图。

同时验证本地接口是否接受“视频 + 图片 + 声音”三种参考一起送；若拒绝，记录报错并调整有声镜头的组合。

选出通过率最高的组合写成默认配置，并在本文件追加实验记录。

---

## 四、不做的事
- 不改原片文件，不覆盖 08 已有的 `shots/` 和已交付成片；验收产物写到新目录或候选目录。
- 不把 `cursor/homophone-asr-and-video-scale` 分支合进来；那里 `vlm_review.py` 写死的“包宽不超过背的五分之二”与 A2 冲突，以后合并时以本方案为准。
- 不提交、不推送，除非用户要求。

---

## 五、分工与顺序
1. GPT 6.2 Sol 写代码：A、D、C、B（含 B5）、E、F，全部带单元测试，不调用真实 H3 和真实视觉模型（全部 mock）。
2. 主代理核查代码，跑全部测试。
3. 主代理跑第三节实验，把结果交回 Sol 定默认配置。
4. 08 全流程验收：从第 1 阶段重跑区域检测，经第 3 阶段删尾板、第 4 阶段补静帧，到第 5 阶段 `generate`，最后拼片。
   - 每镜由 pipeline 自己判通过；
   - 主代理逐帧核对每一镜，审核判错的算 A 的缺陷，回去修；
   - 全部通过才把成片交给用户，附每镜审核结论和人工放行列表（应为空）。
5. 再换一条片子跑到第 5 阶段，确认没有写死的数字。

## 六、验收清单
- [ ] `vlm:user-eye` 一类手写 provider 被放行校验拒绝（有测试）。
- [ ] 改了 `H3-VISUAL-LOCK.json` 的 status 但原始返回没变，放行校验会拒（有测试）。
- [ ] 人工放行只出现在 `HUMAN-OVERRIDE.json` 和报告里（有测试）。
- [ ] 审核不过的镜头不进拼片；第 4 次失败后停止并写 `SHOT-FAILURES.json`（有测试）。
- [ ] 代码里搜不到片子专属的坐标、比例和裁剪数字。
- [ ] 08 成片：动作顺序与原片一致，每镜没有原片商品、原片文字，包全程是目标商品、大小稳定；尾板已去掉。
