# Agentic RL 学习清单｜第一次通宵训练复盘

**检索专题**　学完第 2 节的搜索轨迹后，可以接着做 [Information Retrieval 学习清单](ir-learning-list.md)。从同一道 John André 题追到 BM25、向量检索、融合和重排。

先用 60 分钟解释一个现象：为什么每次搜索只扣 0.02 分，模型最后却完全不搜了？再用 90 分钟从代码追到一次 LoRA 更新。每完成一项，先合上文档，用自己的话回答自测题。

## 第一轮 · 60 分钟，读懂实验

### 1. 读清对照组和指标 · 10 分钟

- [ ] 打开 [晨报](ten-hour-01.md) 和 [逐题结果](../runs/ten-hour/0.5B/paired.csv)，找到 Base、SFT 和三种 GRPO 策略。
- [ ] 把 9 → 21 → 25 拆成两段，分别算出 SFT 和证据奖励路线相对上一步多答对几题。
- [ ] 在 CSV 里按 SFT 和证据奖励的 reward 筛选，分别数出错变对和对变错的题目。
- [ ] 对照 [实验评分代码](../minisearch/experiment.py) 的 `grade`，解释为什么 EM 为 0 时 F1 仍可能大于 0。

**自测**　为什么不能把 9% 到 25% 的全部提升归给 RL？为什么只看净增 4 题会遗漏信息？

### 2. 跟完一道真实搜索题 · 15 分钟

- [ ] 先读 [数据预览](../peak.md)，区分问题、候选段落、支持句和答案。画出模型、搜索环境、评分器各自能读取的字段。
- [ ] 打开 [SFT](../runs/ten-hour/0.5B/sft-dev.json)、[搜索惩罚](../runs/ten-hour/0.5B/cost/final-dev.json)、[证据奖励](../runs/ten-hour/0.5B/evidence/final-dev.json) 三份记录，在每份里搜索题号 `5ab97d0a5542996be202051e`，即数组下标 6。
- [ ] 从 `calls[].text` 抄出每一步动作，从 `events[].hits` 找到返回的文档编号，圈出第二次或第三次搜索才出现的文档。
- [ ] 对照 [runtime.py](../minisearch/runtime.py) 的 `run`、`parse` 和 [experiment.py](../minisearch/experiment.py) 的 `collect`，指出观察结果在哪里进入下一轮输入。

**核对**　SFT 搜 2 次，答 Benedict Arnold。搜索惩罚模型搜 0 次，答 John C. Calhoun。证据奖励模型搜 3 次，答对 John André。仅凭这个案例，能否证明第三次搜索不可缺少？

### 3. 手算全错组为什么会更新 · 20 分钟

- [ ] 读 [overnight.py](../minisearch/overnight.py) 的 `reward` 和 [grpo.py](../minisearch/grpo.py) 的 `advantages`。区分原始答题得分 `rows[].reward`、实际训练奖励 `returns` 和组内优势 `stats.advantages`。
- [ ] 打开 [搜索惩罚第 001 组](../runs/ten-hour/0.5B/cost/group-001.json)。先遮住优势列，按下表手算。

| 尝试 | 回答 | 搜索次数 | 原始 EM | EM − 0.02 × 搜索次数 | 优势约值 |
|---|---|---:|---:|---:|---:|
| 1 | 1546 | 2 | 0 | −0.04 | 0 |
| 2 | 1916 | 1 | 0 | −0.02 | +1.414 |
| 3 | 1841 | 2 | 0 | −0.04 | 0 |
| 4 | 1841 | 3 | 0 | −0.06 | −1.414 |

- [ ] 算出均值 −0.04、总体标准差约 0.01414，再用 `(奖励 − 均值) / (总体标准差 + 1e-8)` 验算。
- [ ] 把 0.02 换成 0.002 再算一次。观察为什么全错组里优势几乎没变。再把系数改为 0，解释为什么这时会跳过更新。
- [ ] 对照 [第 002 组](../runs/ten-hour/0.5B/cost/group-002.json)。四次奖励相同，检查 `stats` 和下一组的 `version`。

**自测**　答错的 1916 为什么获得正优势？这组数据能说明“少搜受到鼓励”，还需要什么对照才能证明它导致了整个策略退化？

### 4. 判断哪种策略值得保留 · 15 分钟

- [ ] 对比 SFT 与证据奖励，算出多用的搜索次数、净增正确题数和新增重复查询次数。
- [ ] 比较 279、260、586 次参数更新。解释为什么同样 750 组采样，训练强度可能不同。
- [ ] 写一条下一轮实验假设，说明固定什么、改变什么、用哪两个指标判定结果。

**参考假设**　只有答对才扣搜索成本，可能减少全错组对少搜的偏好。固定 SFT 起点、题目、种子和采样预算，同时看 EM、零搜索比例、平均搜索次数，并记录实际更新步数。

## 第二轮 · 90 分钟，读懂训练代码

### 5. SFT 冷启动 · 15 分钟

- [ ] 跟读 [train.py](../minisearch/train.py) 的 `demonstrate → Teacher.generate → warm_start`，找到标题和标准答案在哪里参与示范构造。
- [ ] 对照 [示范记录](../runs/ten-hour/0.5B/demos.json)，解释 250 道候选题为什么只留下 207 条示范，为什么每批 8 条会更新 26 次。
- [ ] 找出 SFT 题、在线采样题和开发题的划分。解释为什么 SFT 的提升需要单独报告。

### 6. 一次模型调用如何变成训练样本 · 20 分钟

- [ ] 对照 [policy.py](../minisearch/policy.py) 的 `HF.generate` 和 [grpo.py](../minisearch/grpo.py) 的 `token_logps`，找到原始 prompt、completion、old logprob 和 mask。
- [ ] 自己画出输入 `[P0, P1, A0, A1]`。标明预测 A0、A1 的 logits 分别来自哪一行。
- [ ] 解释为什么第二轮输入里的历史搜索、工具观察可以影响预测，却不重复作为生成目标。
- [ ] 读 [测试](../tests/test_grpo.py) 的 `test_mask_shift_prefix_and_episode_weight`，指出哪些位置的直接损失为零。

### 7. 跟完一次真实 GRPO 更新 · 25 分钟

- [ ] 先看 [第一次更新导读](training_math.md)。这里用的是之前小规模实验，别和昨晚的第 001 组混淆。
- [ ] 回到昨晚 [搜索惩罚第 001 组](../runs/ten-hour/0.5B/cost/group-001.json)，沿 [grpo.py](../minisearch/grpo.py) 的 `terms → token_logps → surrogate → update` 走一遍。
- [ ] 解释为什么每个 token 权重是 `1 / (4 × 本轨迹有效 token 数)`。举例比较一条 10 token 和一条 40 token 的轨迹。
- [ ] 手算概率比为 1.5、优势为正和概率比为 0.5、优势为负时的裁剪结果。解释实际组的裁剪比例为什么可以为 0。
- [ ] 在日志里找到 135 个有效 token、梯度范数 3.493、参数变化量 0.00519。解释为什么 loss 接近 0 仍有更新。

### 8. 验证、恢复与复盘 · 30 分钟

- [ ] 在仓库根目录运行下面的测试。选一个失败时会让训练结论失效的断言，解释原因。

```powershell
.venv/Scripts/python -m pytest -q tests/test_grpo.py tests/test_training_inputs.py
```

- [ ] 对照 [overnight.py](../minisearch/overnight.py) 的 `run_arm` 和 [恢复日志](../runs/ten-hour/retry.txt)，找到 `rejected`。区分奖励相同跳过、概率超差排除和正常更新。
- [ ] 打开 [标准奖励第 305 组](../runs/ten-hour/0.5B/em/group-305.json)，查找 `excluded`，再看下一组的版本号。解释为什么不能把异常组记成答错。
- [ ] 说明恢复训练为什么需要适配器、优化器状态、下一题位置和随机种子。指出 1.5B 目前有哪些可验证的产物。
- [ ] 不看代码画完整流程，标出每一步读写的数据，并圈出唯一执行参数更新的位置。

```text
题目 → 模型调用 → 搜索 → 新上下文 → 终答
同题四条轨迹 → 奖励 → 优势 → token 概率比 → 损失
→ backward → 梯度裁剪 → optimizer.step → 保存 → 开发集复测
```

**完成标准**　能独立讲清一次正确回答如何影响参数、一次错误回答为何也可能获得正优势，以及用什么证据区分格式改善、搜索改善和准确率改善。
