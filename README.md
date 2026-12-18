# MiniSearchHarness

## 单独研究 SFT Warm Start

见 [实验计划、耗时估算与运行命令](docs/sft-warm-start.md)。入口 `python -m minisearch.sft` 只训练 SFT，按验证损失早停并选择 LoRA，逐轮评估四采样冷启动质量。下方 `minisearch.train` 和 `minisearch.overnight` 保留原有单轮示范和在线训练流程。

## Agentic RL

见 [训练报告](docs/night-03.md) 和 [一次更新的数学与代码](docs/training_math.md)。在下方的本地环境完成 HotpotQA 抽样及基线后，使用以下命令。首次训练前补装 PEFT 依赖，本机已有 CUDA PyTorch 和其余依赖。

```powershell
uv pip install "peft==0.15.2" "accelerate==1.6.0" --no-deps
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -u -m minisearch.train --out runs/agent-rl-01
.venv/Scripts/python -u -m minisearch.train --out runs/agent-rl-control --no-sft
.venv/Scripts/python -m minisearch.compare runs/agent-rl-01
.venv/Scripts/python -m minisearch.compare runs/agent-rl-control
```

训练目录已存在时会拒绝覆盖。复跑请将训练和比较命令里的目录名一起换成新名字。默认先用训练题 30–99 的支持标题和答案做示范，再在线采样训练题 00–29，每题四次。可用 `--groups 5` 缩短探测。纯 RL 跳过示范阶段。没有混合奖励组时不会生成 final 目录。比较命令读取 runs/night2 的固定基线并生成 paired.csv。

加载本地训练后的 LoRA 运行一个手写样例。

```powershell
.venv/Scripts/python -m minisearch --policy hf --adapter runs/agent-rl-01/final --task fixture_2hop
```

适配器依赖原版 Qwen 权重和 tokenizer。检查点包含 LoRA 参数和配置，未保存 AdamW 动量。每组采样前的策略版本、原始调用、奖励及更新统计保存在 group-XX.json，版本号是已经完成的 RL 步数。

## HotpotQA 实验

见 [第二次实验报告](docs/night-02.md)。在本机已有虚拟环境和模型缓存下运行以下命令。

```powershell
uv pip install "pyarrow==19.0.1"
.venv/Scripts/python -m minisearch.hotpot
.venv/Scripts/python -m minisearch.experiment --dev 3 --groups 2
.venv/Scripts/python -m minisearch.experiment
.venv/Scripts/python -m minisearch.audit --score
```

数据下载到 runs/hotpot。每题四条记录组成一个 JSON 文件，保存在 runs/night2 的 validation 或 train 下。完整实验自动跳过已有组。改配置或从头重跑时使用新的空输出目录，避免复用旧结果。最后一条命令需要完整 60 个文件，复算训练采样概率并导出两个 CSV。

第一晚的本地搜索原型。入口见 [实验报告](docs/night-01.md)、[四晚计划](MiniSearchHarness_4N_PLAN.md) 和 [设计文档](PLAN.md)。

## 本机运行

Windows PowerShell，在仓库根目录执行。已建好的 .venv 继承本机 dl 环境的 CUDA PyTorch。脚本策略使用固定动作验证状态机，真实模型从本地 Hugging Face 缓存读取，不会自动下载。

```powershell
.venv/Scripts/python -m pytest -q
.venv/Scripts/python -m minisearch
.venv/Scripts/python -m minisearch --policy hf --prompt original
.venv/Scripts/python -m minisearch --policy hf
.venv/Scripts/python -m minisearch --policy sample
```

加 `--task fixture_2hop` 可单跑两跳题。默认 guided 提示包含两个独立示范。hf 用贪心解码，sample 按原始分布采样。每次生成新的 runs 目录。检查轨迹时使用实际输出路径，例如

```powershell
.venv/Scripts/python -m minisearch.inspect_trace runs/20261215-150028-590078-hf/episodes.jsonl
.venv/Scripts/python -m minisearch.inspect_trace runs/20261215-150038-134249-sample/episodes.jsonl --score
```

## 环境与代码

本机使用 Python 3.9.23、torch 2.5.1+cu121、transformers 4.51.3、rank-bm25 0.2.2、pytest 8.4.2。重建时先准备可用的 CUDA PyTorch 2.5.1 和 policy.py 指定版本的 Qwen 缓存。本机创建环境使用过以下命令。

```powershell
uv venv --python D:/code/miniconda3/envs/dl/python.exe --system-site-packages
uv pip install "transformers==4.51.3" pytest rank-bm25
```

- [fixtures.py](minisearch/fixtures.py) 提供 10 条短文、6 个虚构任务、脚本动作及评分器。只把 PublicTask 交给运行循环。
- [runtime.py](minisearch/runtime.py) 解析动作、查询 BM25、插入观察，最多执行三次检索再留一次回答机会。
- [policy.py](minisearch/policy.py) 保存模型实际输入与生成 ID。损失掩码仅覆盖本轮生成部分。贪心轨迹记录原始模型对数概率，仅供诊断。
- [inspect_trace.py](minisearch/inspect_trace.py) 用固定语料重新检索，检查事件与输入，支持逐次前向复算。依赖当前代码与语料，尚不支持脱离环境回放。
