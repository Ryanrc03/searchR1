# 晨间复盘｜从一条工具轨迹到一次参数更新

按 45 分钟安排。先猜下一步，再打开原始记录核对。以下题号和调用编号从 0 开始。勾选框留给学习时使用。

## 1. 同一串搜索，答案为什么变了？ · 8 分钟

- [ ] 在 [H1/C0](../runs/learn-3d/night12-01/h1.json) 和 [H1/C2](../runs/learn-3d/night12-01/c2.json) 找第 16 题，搜索 `Wild Mountain Thyme`。两次命中的 ID 是哪些？哪段文字重复了？
- [ ] 对照 [固定动作回放](../runs/learn-3d/night12-01/replay.json) 第 16 条，找出第几次输入首次不同。用 844 与 702 验算少了多少 token，解释为什么前两次调用的长度没有变化。
- [ ] 看 [runtime.py](../minisearch/runtime.py) 的 `tools_episode`。模型看到的占位符和日志保存的原始文本有什么不同？为什么重复文档数不等于重复查询数？

## 2. 模型到底读了什么？ · 10 分钟

- [ ] 回到 [IR 主线题](ir-learning-list.md) 第 6 题。比较离线原问题与 [H2](../runs/learn-3d/night12-01/h2.json) 的真实查询。解释 `unseen_id` 为什么能保护工具边界。
- [ ] 在 [H3](../runs/learn-3d/night12-01/h3.json) 找第 20 题，沿 `memory` 的调用编号回到原始片段。遮住状态展示，说明模型下一轮还能从历史看到哪些内容。
- [ ] 对照 [Top-2](../runs/learn-3d/night12-01/dense2.json) 和 [Top-5](../runs/learn-3d/night12-01/dense5.json)。候选命中、读到支持正文、关键句进入输入和最终答对，能否相互替代？

## 3. 哪些 token 在学习？ · 10 分钟

- [ ] 读 [SFT 报告](../runs/sft-warm-01/report.md) 和 [同题变化](../runs/learn-3d/night12-01/diagnostics.json)，解释第 5 轮 EM 更高时为何仍从第 3 轮启动。50 道 SFT 留出题和 30 道诊断题能直接比较吗？
- [ ] 打开 [复算记录](../runs/learn-3d/night12-01/verified.json)，在 cost 的第 0 组挑同一条轨迹的两次调用，核对 `first_logit = prompt - 1`。在 [grpo.py](../minisearch/grpo.py) 的 `token_logps` 和 `terms` 中指出哪些 token 直接进入损失。
- [ ] 为什么重建上下文后必须分别保存每次调用的输入？复算概率时能否把多次调用拼接成一个连续序列？

## 4. 相同的错题，有没有参数更新？ · 12 分钟

- [ ] 对读第 009 组的 [Cost](../runs/learn-3d/night12-01/cost/group-009.json) 和 [条件成本](../runs/learn-3d/night12-01/conditional/group-009.json)。先区分各自的原始 EM、搜索次数和训练奖励。两路策略已分别更新，不假定轨迹相同。
- [ ] 对同一份旧记录改算两种奖励，再解释为什么这种离线比较无法替代在线训练。参考 [overnight.py](../minisearch/overnight.py) 的 `reward`。
- [ ] 对照 [第 029 组](../runs/learn-3d/night12-01/cost/group-029.json) 和 [超差检查](../runs/learn-3d/night12-01/exclusions.json)。为什么它和奖励相同的组都没有更新，却必须分开统计？
- [ ] 从 [study.py](../minisearch/study.py) 找到两组试跑与恢复的边界，验算第三组首条采样种子，说明校验 LoRA、优化器和下一题位置的作用。

## 5. 决定下一次只改什么 · 5 分钟

- [ ] 从[结果表](overnight-12h-results.md)挑一个失败案例，写下一个改动、固定变量、两个指标，以及什么结果会让你放弃假设。

**完成标准**　能从一条原始记录判断问题出在检索、工具选择、证据利用，还是训练信号；如果现有证据不足，能说出缺少的对照。
