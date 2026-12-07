# H3 口播参考音与重复错字止损方案

执行者：`codex exec -m gpt-6.2-sol`。后续实施时一次只做一个任务，该任务的测试通过后再做下一个。本次只写方案。

目标是从已通过的引导镜头取一段与当前台词分离的音色样本。同一处口播错误第二次失败就换处理方式，生成结果继续过现有口播和画面门。

后续实施的每步验收命令如下，期望最后一行是 `OK`。本次不运行。

```bash
cd /Volumes/greatwall/code/replica-pipeline
python3 -m unittest discover -s tests
```

## 现状与依据

`stress-20261202/10` 有 242 条候选，全部是 ref2v。203 条未收下，其中仅口播失败 90 条、口播和动作均失败 63 条、仅动作失败 44 条、其他 6 条。55 条画面已通过的候选仍因口播被丢掉。S22 多「都」10 次，S23 的「正」被听成「封/分/粉」，S35 的「东西」被听成「通信」5 次。S36 首次就把「样子」听成「箱子」，覆盖率 0.923、字错率 0.077，随后停跑。S06 只有「从」一个字，出现 9 次低覆盖率。

- `voice_lock.py` 的 `extract_voice_from_shot` 从各角色引导成片里跳过开头静音或杂音，截最多 12 秒。`voice_requirements` 校验引导成片和音色 WAV 的来源与摘要。`h3_submit.py` 的 `_generation_inputs` 绑定音色 WAV，`inject_audio_tag` 插入 `<Audio 1>`，节拍提示随后已经要求只匹配音色、别复述参考音。提示要求存在，串词仍发生。
- `_ref2v_payload` 唯一承载参考音的请求字段是 `referenceAudiosBase64`，节拍 ref2v 另设 `useReferenceVideoAudio=false`。i2v 分支写入 `firstFrameBase64` 后直接返回，不带参考音或参考视频音频开关。仓库没有实现 `target_audio`、`targetAudio`、`target_audio_url`。
- `_beat_retry_version` 现在按提示词摘要累计，默认从 8 起，同提示词失败满两次才进入 9，再按错误进入 15 照字读或 16 加快。现有普通重试按提示词计算候选槽位，`MAX_ATTEMPTS=4`。`automation.py` 的 `_pronunciation_feedback` 需要看见重复片段，`_repeated_added_word` 还要求 15 用尽。
- 参考音应使用与目标台词不同的语料，每段约 2–15 秒，提示明确只借音色。采用更短的连续片段并排除与目标重合的字。[Atlas Cloud 实测](https://www.atlascloud.ai/blog/tips/minimax-h3-lip-sync-and-audio)
- 按题给 Hypernatural 指南，参考音可能被重新表演，造成加字、重复、拖音，舞台说明也可能被读出。空余镜头时间可能被填上话，三次指向同一处就该改输入。本方案在第二次已有相同口播证据时处理。[口型同步指南](https://hypernatural.ai/skill/hn/guide-lipsync-video) · [H3 指南](https://hypernatural.ai/skill/rebecca/guide-lip-sync-with-h3)
- 按题给 H3 Max 指南，固定音轨可用于逐字要求。本仓库采用已有无参考音 i2v 重新生成画面和声音，再验收实际说出的台词。[固定音轨指南](https://hypernatural.ai/skill/rebecca/h3-max-dialogue-pinned-soundtrack)

## 任务 1：为当前台词裁出短音色样本

- [ ] 在 `replica_pipeline/voice_lock.py` 增加供新节拍请求显式调用的裁剪函数，输入为 `voice_requirements` 已验证的角色、引导镜头、音色库和当前 `spoken`。沿用 `extract_voice_from_shot` 产物作来源，保留旧 WAV 和 `VOICE-LOCK.json`。引导镜自己和无口播镜继续走原路径。
- [ ] 从已通过引导镜头的 `qa/H3-MEANING.json` 读取绑定的 ASR。验收任务必须为 PASS，成片、词时间文件与验收摘要一致。沿用 ASR 已有的词时间结构，将时间转到音色 WAV，以实际 ffmpeg 起切点为基准（旧记录的 `trim_start_sec <= 0.05` 按零处理）。要求词时间有效，并能覆盖已验收的引导台词。证据缺失、不一致、无法确定词边界或覆盖不完整时，视为无合格样本。
- [ ] 用 `speech_chars` 编译后的当前台词作为字符集合。按时间枚举相邻完整词组成的连续窗口，只选 2–4 秒、有实际发声、且窗口内词的规范化字符与目标字符无交集的片段。窗口须省去至少一个引导台词词段，并且不能跨入窗口外相邻词的发声。按开始时间最早、同起点时较长的顺序选第一段。用原 16 kHz 单声道 WAV 的整数采样点裁切，验证裁后时长。无合格窗口或裁后不足 2 秒时，普通新请求用无音频的 ref2v 保留视觉参考。省略音频字段和标签，不回用全段，不拼接、补静音或用新模型挑选。
- [ ] 改 `replica_pipeline/h3_submit.py` 的 `_generation_inputs`、`build_payload` 和 `_run`，使新请求的准备、提示 lint 和实际提交使用同一个音频选择。仅有样本时调用 `inject_audio_tag`，沿用「只借音色，不复用参考音里的字」。裁片以原 WAV 摘要、采样区间和裁剪规则版本命名，原子落盘。请求绑定保存裁片路径、实际摘要、角色来源和采样区间，均为本地元数据。请求字段集合沿用 `_ref2v_payload`。

测试放在 `tests/test_h3_submit.py` 和 `tests/test_workflow_hardening.py`。用本地 WAV、绑定的 ASR 和假的提交器断言：

- 同一输入得到同一采样区间及摘要，请求音频解码后等于裁片字节。与「都」重合的词段被排除，裁片只含引导台词的一部分。角色来源和旧 WAV 摘要不变。
- 只有 1.99 秒可用、缺词时间、绑定摘要不符、窗口只能覆盖整句时，普通 ref2v 无 `referenceAudiosBase64`、无 `<Audio 1>`，仍有 `useReferenceVideoAudio=false`。正好 2 秒可用时能发送。试验中不调用模型选音频。

## 任务 2：同一处口播错误两次即退出提示词阶梯

- [ ] 改 `h3_submit.py` 的 `_check_downloaded_shot`、`generate` 和 `_submission_inputs`。用本次验收结果中的口播阻断证据提取结构化失败记录。记录镜头、经编译和 `speech_chars` 规范化的目标台词、实际参考音摘要（无参考音记为空）、任务 ID、视频摘要、目标片段或插入字。绑定在新失败任务上，由 `candidates.py` 的 `archive_current_shot` 随任务归档。`_recheck_shot` 重审同一视频不增加次数。仅使用新产生、输入仍匹配、有真实视频和 `asr_meaning` 阻断的失败。历史候选和输入已变作废的候选不补记。
- [ ] 对替换取 `changed words:` 箭头左侧的目标片段，同一「正」听成不同字仍计同一处。目标里出现多个相同片段时，用现有台词比对的位置区分，位置无法确定便不合并。对 `added spoken words` 使用同一个规范化插入字。按镜头、当前台词、参考音摘要及错误类别与片段分组，按任务 ID 去重；重复出现的同一视频摘要也只算一次。同一失败同时带动作问题仍可计入口播，动作单独失败、工具错误、ASR 通过以及只发生一次的错字均不触发。
- [ ] 第二次归档后、下一个请求前检查签名，优先于 `_beat_retry_version` 的 8/9/15/16 分支。对于 `other` 且当前台词未走过改读音，将两个候选及其失败证据写入现有失败报告，返回第 5 阶段失败。改 `automation.py` 的 `_pronunciation_feedback`、`_repeated_added_word` 和 `_prepare_vo_repair`，让现有改读音入口消费这种报告，按候选任务和摘要核实证据，免等 15 用尽。反馈保留现有 `prior_line`、`repeated_misread` 或 `repeated_added_word`，只修点名镜头。保留原改词审批、通过镜头保护和现有预算。对这条新分支跳过先行的静音修复，避免同一口播失败被两种修复各耗一次。手工生成报告同样可定位到两个候选。
- [ ] `own` 或已改读音的当前台词直接进入任务 3。在 `_prepare_vo_repair` 用现有改读音历史及已批准的修订回执判定，修订前后台词均视为已用过本轮机会，防止改后的新句被当作从未修过。台词变更清零的是该句的失败计数，既有修订凭证继续有效。旧报告仍走原消费逻辑。

测试放在 `tests/test_h3_submit.py` 和 `tests/test_repair_workflow.py`：

- S22 两个不同任务均多「都」，直接交现有改读音，第三个参考音请求为零，无须版本 15 回执。S23「正→封」「正→粉」计两次，S35 两次「东西→通信」同样触发，两次可跨提示词版本。混有 `beat_intent` 仍保存两类失败。
- S36 一次「样子→箱子」仍按原口播门判失败，0.923/0.077 不算通过，也不单凭这一次触发。重复归档、重审、换镜、换句、换错误片段、换参考音、纯动作失败和工具错误均不能凑满两次。旧失败不因升级自动触发重做。

## 任务 3：需要时只重生成一次无参考音 i2v

- [ ] 改 `h3_submit.py` 的 `generate`、`_submission_inputs`、`_generation_inputs`、`build_payload` 和 `_run`。任务 2 触发后，`own` 或已改过的当前句选一次整镜 i2v。复用 `_i2v_subclip_prompt` 的首帧延续和口播写法，整镜传入当前审核过的动作及原 `spoken`，保留原镜时长与尺寸，去掉参考音、产品参考图标签、参考视频和音色标签。用现有 `_ref2v_payload` 的 i2v 分支。单字选现有单字提示，其余用现有照字读并说完即停的指令。不要为整镜制造子段回执。
- [ ] 在现有提交锁内，以镜头和当前台词绑定这次 i2v 的单槽位。将动作标记、触发候选、模式和槽位随现有任务的提交前状态写入，失败归档后仍从同一任务/候选查到用量。恢复时先接管已有任务，`SUBMITTING` 或 `UNCERTAIN_SUBMIT` 走现有处理，不能重发。更换种子、重新进入或提示词版本变化都不重开该槽位。i2v 不通过就返回原分类和失败证据，不回到参考音阶梯，也不新开动作修复。
- [ ] 改 `accepted_shot_errors` 与 `_validate_task_inputs`，仅为有明确记录且输入校验通过的裁片缺失和 i2v 路径允许无 `voice_ref`。仍验证角色和通过的引导镜头，且由 `_check_downloaded_shot` 平等执行实际视频的解码、口播、声音和视觉门。通过后走现有验收、归档和提升路径。无参考音 i2v 的声音由 H3 生成，音色可能变化。

测试放在 `tests/test_h3_submit.py` 和 `tests/test_repair_workflow.py`：

- `own` 和已有批准改读音回执各触发一次整镜 i2v。请求有 `firstFrameBase64`，无参考音、参考视频及其音频开关，台词逐字等于当前批准版本。两例均不再次调用改读音。
- i2v 正确且通过视觉门时验收成功，重新进入时复用通过结果。若听写错或视觉失败，按现有门拒绝。失败后换种子再进入不 POST，轮询中断后恢复只接着查原任务。无参考音不会改变覆盖率和字错率判定。

## 任务 4：短口播在第一条新失败后收住尾音

- [ ] 改 `h3_submit.py` 的 `_beat_dialogue_directions` 和 `_submission_inputs`。在任务 2 的两次熔断判断之后、旧阶梯之前，对第一次新低覆盖或加字失败判断时长。沿用现有单个汉字且 `sec < 1` 的条件，直接用单字路径。其他有台词的镜头，用现有 `estimate_zh_speech` 按计划语速估算。镜头至少比估算长 1 秒且达到估算的 1.5 倍，视为明显有空余。
- [ ] 对明显有空余的镜头只给一次「从首帧说一次，最后一个音节说完立即停口，余下时间只有环境声」的提示。指令放在 `<d>…</d>` 外，标签内仅有当前台词。沿用已有照字读指令，保存这次提示的本地模式并占单槽位。若第二次仍是同一加字，直接走任务 2。若没凑成同一错字但仍低覆盖或加字，结束该短句的提示重试并报告实情，不轮抽 8/9/15/16。单字连续两次只有低覆盖、无可定位错字时保留现有单字无参考音分支，无参考音提示失败也不回到逐版抽取。动作、尺寸、计划时长以及口播门原样使用。

测试放在 `tests/test_h3_submit.py`：

- S06 单字首次新低覆盖后进入单字路径，`<d>` 中只有「从」。低覆盖仍拒绝，现有单字无参考音路径仍可达。
- 估算 2 秒、镜头 4 秒的加字失败只得到一条「说完即停」重试。两次同一「都」转入任务 2，不需用尽 15。换了新增字且仍失败时停在口播失败。估算 2 秒、镜头 2.5 秒不触发长空余分支。纯动作失败不触发。

## 任务 5：按原输入重放任务和回执

- [ ] 改 `h3_submit.py` 的 `_validate_task_inputs` 和新请求构造入口。使用明确的本地绑定版本区分裁片、无样本、短口播提示和整镜 i2v。无新标记的任务继续按原提示版本、原音色库 WAV、原字段集合重建元数据，包括既有兼容分支。新任务按已保存的来源、区间、输入模式和摘要校验。读旧任务不写回标记，不用现在的裁剪结果重新算旧哈希。
- [ ] `accepted_shot_errors`、候选重审和待提交恢复先依任务原绑定运行。旧 PASS 继续被跳过，旧在途任务照常轮询；只在新任务真正失败时才登记新的重试证据。若旧任务上线后才完成并首次失败，仍按旧输入校验和归档，不回填一组历史失败来触发新规则。既有子段请求继续由 `_subclip_take_inputs`、`_part_artifacts`、`_validate_subclip_task` 用原绑定重放。本方案改的是整镜节拍重试，现有子段重试预算和后续子段 i2v 路径照旧。
- [ ] 保持新旧两路的输入变更校验。裁片、首帧、台词、原绑定回执或视频摘要被篡改时按现有错误路径拒绝，不能以启用新策略为由重绑旧 PASS。

测试放在 `tests/test_h3_submit.py` 和 `tests/test_subclip_chain.py`：

- 用原有版本 8/9/15/16、旧单字无参考音、旧开场连续性回执及已通过子段回执做重放，原任务哈希、已通过 ASR 摘要和旧回执字节不变，提交次数为零。
- 旧在途任务只轮询，旧失败即使有两次相同片段也不因重审触发新分支。新任务恢复时使用原来提交的裁片摘要；篡改绑定会拒绝。输入已经变更的候选继续作废。

## 这次明确不做的事

- 本次只写本方案。不改流水线代码、测试、`review_policy.json`、商品套件或片子目录。不提交、不跑测试、不启动 `autorun`。
- 后续实施不新增 H3 请求字段，不用 `target_audio`、`targetAudio` 或 `target_audio_url`，不在已说错的画面下铺正确录音，不为挑参考音增加模型调用。
- 不给 `beat_intent` 等动作失败新增修复，不处理那 20 次输入已变仍作废的生成，不重跑已通过镜头，不改旧回执，`own` 不改台词。
- 不放宽听写通过线、覆盖率、`size_tolerance`、`size_block_tolerance` 或成片 0.8 对齐线。不改 `MAX_ATTEMPTS`、`VO_ATTEMPTS`、`STILL_ATTEMPTS`、`MAX_VISUAL_REPAIRS`、`MAX_I2V_VISUAL_REPAIRS`、`MAX_SUBCLIP_PARENT_REPAIRS` 或 `MAX_SUBCLIP_STILL_REDRAWS`。
