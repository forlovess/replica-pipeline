# 全自动复刻执行方案

执行者：`codex exec -m gpt-6.2-sol`。一次只做下面的一个任务，该任务的测试通过后再做下一个。

不要提交。不要改 `review_policy.json`、商品套件、片子目录。不要放宽 `size_tolerance`、`size_block_tolerance`、听写通过线、成片 0.8 对齐线。不要改 `VO_ATTEMPTS`、`STILL_ATTEMPTS`、`MAX_VISUAL_REPAIRS`、`MAX_I2V_VISUAL_REPAIRS`、`MAX_SUBCLIP_PARENT_REPAIRS`、`MAX_SUBCLIP_STILL_REDRAWS`。不要改父级修复提示词和已有视觉修复提示词的原句。`own` 不改台词，三次视觉修复后仍停。

每步验收：

```bash
cd /Volumes/greatwall/code/replica-pipeline
python3 -m unittest discover -s tests
```

期望最后一行是 `OK`。

## 任务 1：失败签名和熔断

新增 `replica_pipeline/recovery.py`。

```python
def failure_signature(stage: str, shot: str, plan_identity: str, categories: list[str]) -> dict:
    """返回可放进 JSON 的签名。categories 排序后去重。shot 空则用空字符串。"""

def plan_identity(frame_sha256: str, spoken: str) -> str:
    """sha256(frame_sha256 + '\\n' + speech_chars(spoken))。"""

def already_used(ledger: dict, signature: dict, action: str) -> bool:
    """ledger['uses'] 里有同一 signature 和 action 即真。"""

def record_use(ledger: dict, signature: dict, action: str, *, verdict: str) -> dict:
    """追加一条 use。verdict 只能是 pass 或 fail。"""

def circuit_open(ledger: dict, signature: dict) -> bool:
    """同一签名已有 verdict=fail，或同一签名的 uses 不少于 2，返回真。"""
```

账本文件是片子里的 `qa/RECOVERY.json`：`{"uses": [...]}`。读不到或损坏时当作 `{"uses": []}`，不要把损坏文件当成通过。

测试放在 `tests/test_recovery.py`：

- 同一签名和动作，`already_used` 在 `record_use` 之后为真。
- 换 `plan_identity` 后，旧记录不挡住新签名。
- 一条 `verdict=fail` 让 `circuit_open` 为真。
- 两条 use 即使都是 pass，`circuit_open` 也为真。
- 类别顺序不同的两个列表得到同一个签名。

## 任务 2：把签名接到现有第 5 阶段账本

改 `replica_pipeline/automation.py` 的 `_prepare_subclip_part1_i2v_fallback`。

现在口播回退用 `{"shot", "frame_sha256"}`。改成同时写入任务 1 的签名，动作名 `part1_asr_i2v`。`plan_identity` 用当前方案的 `frame_sha256` 和整镜 `spoken`。已有 `part_modes["1"]` 仍然直接拒绝。旧的只含镜头号的列表项，在当前方案没有第 1 段模式时不拒绝。同一 `frame_sha256` 仍只回退一次。

`autorun` 在子段修复链全部返回 false 时，先 `record_use(..., verdict="fail")` 再 `return failed`。不要在这里再调用模型，也不要再选一个新动作。熔断记录就是这次停机的证据。

测试：

- 换了 `frame_sha256`、没有 `part_modes` 的新方案，可以再做一次口播回退。
- 同一 `frame_sha256` 第二次不做。
- 修复链走完仍失败时，`qa/RECOVERY.json` 有这条签名且 `verdict` 是 `fail`。
- 已有的 opening-continuity 回执、PASS 输入哈希、`own` 三次视觉修复后停止，保持通过。

## 任务 3：读片按步骤续跑

`replica_pipeline/audio_stem.py` 的 `extract_source_stems` 在清单摘要一致时已经会跳过。缺的是进程死在分轨中途：没有 `qa/STEM-SPLIT.json`，但留下半成品 wav。

在 `extract_source_stems` 开头，如果清单不存在或不匹配，而 `qa/source-vocals.wav` 或 `qa/bgm.wav` 存在，先删掉这两个文件再分轨。清单和两个文件的摘要都匹配时，仍然直接返回清单，不删。

`replica_pipeline/hypit_bridge.py` 的 `prepare_source` 每完成一步就写 `qa/SOURCE-PREP.json`，步骤顺序固定为 `probe`、`cuts`、`stems`、`asr`。每步记录源文件 `source_sha256`。再次进入时，源摘要相同且该步产物还在，就跳过该步。源摘要变了，从 `probe` 重做。没有可生成镜头时仍然抛现在的 `no_eligible_cut`，不重试。

测试：

- 清单缺失但 vocals 文件还在时，分轨前这两个 wav 被删除。
- 清单和文件都匹配时，不调用分轨命令。
- `SOURCE-PREP.json` 已有 `probe` 和 `cuts`，且源摘要相同，第二次 `prepare_source` 不再写切点。
- 源摘要不同时，`cuts.json` 被重写。

## 任务 4：短暂故障不占生成次数

改 `replica_pipeline/h3_submit.py` 的 `req`。只对超时、连接错误、HTTP 429 和 5xx 重试。等待 1 秒、2 秒、4 秒，最多 4 次请求。HTTP 400 到 499（除 429）不重试，继续走现在的 `REJECTED`。

重试发生在同一次 `req` 调用里，不增加 `generation.attempt`，不新开 take 目录。4 次都失败，抛出现在的异常。

测试用假的 `urlopen`：前两次超时、第三次返回正文，`req` 返回正文，并且只看到 3 次调用。第四次仍超时则抛异常。HTTP 400 只调用 1 次。

## 任务 5：拍表内容错误只修一次

改 `replica_pipeline/automation.py` 的 `beat_plan`。`tool_error` 的那一次再试保持不动。

内容失败是现有校验抛出的 `StageFailure`，类别不是 `tool_error`。处理规则：

- 从异常文本里取出镜头号。取不到就原样抛出。
- 签名是阶段 `3_beat_plan`、这些镜头号、`plan_identity(源文件摘要, 这些镜头当前 job 串起来)`、失败类别。
- `circuit_open` 为真，或动作 `beat_content_repair` 已经用过，原样抛出。
- 否则只把这些镜头的 job 再交给现在的拍表模型和 `BEAT_SCHEMA`。提示要求只改被点名的镜头，并带上失败原文。其余镜头的 job 必须与修之前逐字相同。
- 修完用现在的 `validate_beat_plan`。通过则 `record_use(..., verdict="pass")` 并返回。不通过则 `record_use(..., verdict="fail")` 再抛出原来的失败。
- `own` 不走这一个分支。

测试：

- 一个镜头 job 校验失败时，模型被再叫一次，其他镜头 job 不变，拍表随后通过。
- 同一签名第二次不再叫模型。
- `tool_error` 仍然只再跑一次 `beat_plan`，不走内容修复。
- `own` 内容失败直接抛出。

## 任务 6：成片用已通过台词做强制对齐

改 `replica_pipeline/assemble_tools.py`。生成阶段的听写门禁不动。

`assemble_with_recovery` 现在遇到 `ASRTimingMismatch` 会整镜重听。改成：

- 重听最多一次，结果写成 `qa/asr/{shot}.assembly-{hex}.json`，不覆盖已通过的 `acceptance_asr_sha256` 文件。
- 对齐时左边是该镜已通过的 `spoken`，右边是这次听写的词时间。匹配数仍须不少于 0.8。匹配失败时，只把该镜按 6 秒再切一刀，每段仍用同一句已通过台词对齐，再把时间加回整镜偏移。
- 6 秒重切后仍不足 0.8，`record_use` 动作 `assemble_forced_align`、`verdict=fail`，然后抛出原来的 `ASRTimingMismatch`。
- 同一镜头这个动作已经失败过，不再重听，直接抛出。
- 视觉锁摘要不一致、计划损坏、输出尺寸不合法，不重试。
- ffmpeg 或文件缺失的一次重试保持现状。

测试：

- 整句匹配率 0.7、切成 6 秒后每段达到 0.8，成片通过，已通过听写文件的摘要不变。
- 6 秒重切仍不足 0.8，抛 `ASRTimingMismatch`，第二次调用不再转写。
- 视觉锁错误只进入 `assemble_film` 一次。

## 任务 7：成片通过后自动超分，失败不替换成片

`replica_pipeline/pipeline.py` 里超分许可目前要求 `qa/superres-allow.json` 的 `by == "user"`。增加接受 `by == "autorun"`。手工命令的默认要求仍是用户许可。

`automation.autorun` 在第 6 阶段通过、并且环境变量 `SUPERRES_BASE_URL` 或 `H3_SUPERRES_URL` 有值时：

- 写入 `qa/superres-allow.json`：`{"allow": true, "by": "autorun"}`。
- 调用 `superres.run_superres(film, resume=True)`。
- 工具异常再调用一次。
- 仍失败：第 6 阶段保持 pass，报告 `verdict` 仍是 `PASS`，另加 `superres: {"status": "fail", "reason": ...}`。不删除 `qa/captioned.mp4`。
- 成功：第 7 阶段记 pass，报告里 `superres.status` 为 `pass`。
- 环境变量没设：不写许可文件，不调用超分，成片结果保持现在的 `PASS`。

测试：

- 设了超分地址且第一次抛超时、第二次返回正常结果时，`by` 是 `autorun`，报告里超分通过。
- 两次都失败时，报告 verdict 是 `PASS`，`captioned.mp4` 还在，`superres.status` 是 `fail`。
- 没设地址时，不写 `superres-allow.json`。

## 做完之后

七个任务都 `OK` 之后再跑片子。不要在任务中间启动 `autorun`。
