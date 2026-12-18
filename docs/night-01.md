# 2026-12-15 · 第一次端到端检查

**搜索结果已进入下一次模型输入。** Qwen2.5-0.5B-Instruct 用两个示范后贪心答对 2/6，两道两跳题均未完成。先看 [两跳题的真实轨迹](../runs/20261215-150200-842720-hf/episodes.jsonl) 第一行，再对照 [脚本轨迹](../runs/20261215-150136-169579-scripted/episodes.jsonl) 第一行。

## 同一批六道手写题

|设置|正确|合法终答|整个命令耗时（秒）|峰值分配显存 MiB|
|---|---:|---:|---:|---:|
|脚本固定动作|6/6|6/6|约 0.01|无 GPU|
|原始提示，贪心|0/6|0/6|8.88|989.0|
|双示范，贪心|2/6|4/6|8.70|982.7|
|双示范，采样一次|1/6|2/6|9.34|1008.9|

耗时由 CLI 计时，含模型加载，不含 Python 启动。显存是 PyTorch 分配峰值。脚本使用预定答案，测试同时检查支持段落是否被检索。示范是在看过本批失败后调整的，样本极小，不能据此推断泛化收益。

|题号|双示范贪心行为|观察|
|---|---|---|
|fixture_2hop|查 Silver Lantern，答 London|第一段给出 Mira Venn，模型跳过第二次检索。应查 Mira Venn 得到 Larkport|
|author|查 Copper Garden，答 Felix Orro|正确。原始提示给出含正确答案的完整句子，格式不合规|
|tower|查 Brinbay，输出无关说明|返回的第二段含 Azure Spire，模型没按格式回答|
|museum|查 Bellford Museum，答 1987|正确。采样也答对|
|river|把 Norvia 搜成 Norway|没有命中，输出无标签文本|
|unknown|查 Glass Harbor，答 Not found|没有命中。评分只接受 unknown，语义合理但严格 EM 为 0|

## 复盘顺序

1. [运行循环](../minisearch/runtime.py) 的 run 和 parse，对照 [测试](../tests/test_runtime.py) 的 test_two_hops 与 test_budget。17 项通过，包括非法动作、检索文本转义、超时和溢出分支。
2. [推理](../minisearch/policy.py) 的 HF.generate，检查停止标签、原始 token 与 logits。Transformers 加载时发出 sliding window 警告，当前使用 eager 注意力，仅验证短上下文。
3. [回放](../minisearch/inspect_trace.py) 的 Replay.generate。两组双示范轨迹重建成功。采样 6 题共 122 个生成 token，FP16 完整前向复算最大绝对对数概率误差 0.02077，低于本次粗检阈值 0.1。仍需做精度对照、概率比和梯度测试。
4. [README](../README.md) 有实际命令。先定位一个错误样例，再看为什么完整句子被判为非法动作。

下一步建议固定双示范提示，先做独立开发集上的直接回答、单次检索、H1、Oracle 对照，再判断要不要格式 SFT。未跑 HotpotQA、LoRA、GRPO。未设真实进程超时器，仅模拟策略抛出 TimeoutError。
