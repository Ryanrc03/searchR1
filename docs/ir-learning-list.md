# Information Retrieval 学习清单｜追踪一篇证据的排名

**主线问题**　John André 那道题里，支持文档 63 在向量检索中排第 2，融合后掉到第 3，重排后又回到第 2。哪一步改变了它的分数，哪一步只改变了名次？

分两次学，每次 60 分钟。每节先动手预测，再展开核对。题号按数组下标从 0 开始，名次从 1 开始。练习读取已保存的结果，无需启动 GPU 或重跑训练。

| 学习路线 | 主要材料 | 完成后能做什么 |
|---|---|---|
| 第一轮 · 60 分钟 | [BM25 实验](learn-day-01.md) · [逐题表](../runs/learn-3d/ir-01/paired.csv) | 区分词权重变化、候选竞争和查询变化 |
| 第二轮 · 60 分钟 | [万篇库实验](ir-advanced-results.md) · [四路排名](../runs/learn-3d/ir-advanced-01/hybrid.json) | 手算融合、诊断重排，并为 H2 设计一次对照 |

## 第一轮 · 从关键词到证据召回

### 1. 第 6 题里，6、66 和 63 分别是什么？ · 10 分钟

- [ ] 在 [SFT 轨迹](../runs/ten-hour/0.5B/sft-dev.json) 搜索题号 `5ab97d0a5542996be202051e`。抄下问题、第一条查询和两次搜索返回的局部 ID。
- [ ] 沿 [corpus](../minisearch/ir.py#L12) → [inputs](../minisearch/ir_advanced.py#L22) 追踪全文去重与编号。把下列命令复制到仓库根目录的 PowerShell，核对两篇文档标题。

```powershell
@'
import json
from pathlib import Path
p = Path("runs/learn-3d/ir-advanced-01")
c = json.loads((p / "corpus.json").read_bytes())
ids = c["mapping"]["5ab97d0a5542996be202051e"]
for local in (6, 3):
    gid = ids[local]
    print(local, gid, c["docs"][gid].split(": ", 1)[0])
'@ | .venv/Scripts/python -
```

- [ ] 找到 [report](../minisearch/ir_advanced.py#L225) 读取支持标注的位置。解释为什么给单题库和共享库打分前，必须先统一文档 ID。

**自测**　两个不同问题各自的文档 6 一定是同一篇吗？标题相同、正文不同的两段会合并吗？

### 2. 手算 BM25 里一个词的贡献 · 20 分钟

- [x] 看 [words 和 Search](../minisearch/runtime.py#L62)。写出 `British Army` 的分词、默认返回数、正分过滤条件和同分排序规则。
- [x] 在 [ranking.json](../runs/learn-3d/ir-01/ranking.json) 找 `index = 0`，对照 `local.terms.sergei` 和 `shared.terms.sergei`。区分 TF（词在一篇中的次数）和 DF（含词的文档数）。
- [x] 用下式手算总文档数 N 为 300、DF 为 11 时的原始 IDF。再换成 N 为 10、DF 为 9。阅读本地 `BM25Okapi._calc_idf`，解释为什么日志里的第二个值仍为正。

$$
\mathrm{IDF}_{\rm raw}=\ln\frac{N-\mathrm{DF}+0.5}{\mathrm{DF}+0.5}
$$

```powershell
.venv/Scripts/python -c "import inspect, rank_bm25 as b; print(inspect.getsource(b.BM25Okapi._calc_idf)); print(inspect.getsource(b.BM25Okapi.get_scores))"
```

- [ ] 在 `get_scores` 中找出词频、文档长度、平均长度、`k1` 和 `b`。假设文档等于平均长度，取 IDF≈3.23、k1=1.5，分别代入 TF=1、2，比较这个词对得分的贡献。

<details>
<summary>核对手算与排名</summary>

原始 IDF 约为 3.23 和 −1.85。本项目安装的 BM25Okapi 把负值替换为 epsilon 乘以平均 IDF，单题库中实际约为 0.38。等长示例里单词贡献为 IDF × TF × (k1+1) / (TF+k1)，约为 3.23 和 4.61。词频翻倍时贡献没有翻倍。真实第 0 题里文档 9 从第 3 升到第 2，文档 0 掉出前二。单个词只能解释部分变化。

</details>

### 3. 候选变多，还是词权重变了？ · 15 分钟

- [ ] 给 [retrieve](../minisearch/ir.py#L43) 的 A/B/C 各写两列，分别填「谁参与统计」和「谁可以返回」。解释 B 为什么要先限制候选再截取前两名。
- [ ] 看 [first 和 bm](../minisearch/ir_advanced.py#L112)，区分原问题、SFT 首次查询、Evidence 首次查询。解释 `hits=[]` 和没有执行搜索的区别。
- [ ] 在 [bm.json](../runs/learn-3d/ir-advanced-01/bm.json) 筛选 `n=10000`、`mode=sft`、`i=8`。记录 `South East England` 在 B、C 的前两名，再与第 6 题的 `defector` 比较。

**自测**　为什么同一份共享分数下 C 的支持文档召回不会高于 B？外来文档进入前二是否一定会降低召回？

<details>
<summary>核对两种失败</summary>

第 8 题的 [81, 85] 被 [462, 104] 取代，少找回两篇。第 6 题的 `defector` 从零结果变成四个结果，仍未命中。B 已经包含全部标注支持文档，C 只增加竞争者；固定分数和同分规则时，原支持文档的排名只能保持或下降。

</details>

### 4. 读懂 Top-K 指标 · 15 分钟

- [ ] 假设支持集合为 {63, 66}，排名为 [66, 60, 63]。分别对 K=1、2、3 手算 Hit、Precision、Recall、全部命中标记，再算 RR@10。
- [ ] 对照 [metric](../minisearch/ir_advanced.py#L211) 和 [指标文件](../runs/learn-3d/ir-advanced-01/metrics.json) 中的 `mean_columns`。解释 `results.dense.2` 的每个位置。比较 RR 与跨题平均 MRR。
- [ ] 用 30 题、60 篇标注、44 篇命中，验算 Dense 的 Precision@2 和 Recall@2。改用 K=5、54 篇命中再算。

**自测**　为什么首篇排名始终为 1，第二篇仍可能被漏掉？为什么第 6 题只看 MRR 无法评价融合前后的差异？

<details>
<summary>核对指标</summary>

| K | Hit | Precision | Recall | 全部命中 | RR@10 |
|---|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 1/2 | 0 | 1 |
| 2 | 1 | 1/2 | 1/2 | 0 | 1 |
| 3 | 1 | 2/3 | 1 | 1 | 1 |

每题恰好两篇标注，K=2 时两个分母都为 60，所以两项均为 73.3%。K=5 时分别为 54/150=36% 和 54/60=90%。本实现的 RR 固定看前十名，不随传入的 K 变化。

</details>

## 第二轮 · 从向量到最终排序

### 5. 跟踪一个 1,024 维向量 · 20 分钟

- [ ] 读 [embed](../minisearch/ir_advanced.py#L34)。从 tokenizer、左侧补齐、最后一个位置取向量，一路追到 L2 归一化。画出一批 32 篇文档经过各步后的张量形状。指出 512 是长度上限，1,024 是向量维度。
- [ ] 找出只加在查询前的指令。给 `vectors @ query` 标出输入和输出形状，说明两个单位向量的点积为什么等于余弦相似度。
- [ ] 用下面的只读命令检查 [dense.json](../runs/learn-3d/ir-advanced-01/dense.json) 指向的缓存。用行数、列数和每元素字节数验算文件中向量数据的大小。

```powershell
@'
import json, numpy as np
from pathlib import Path
d = json.loads(Path("runs/learn-3d/ir-advanced-01/dense.json").read_bytes())
v = np.load(d["cache"], mmap_mode="r")
print(v.shape, v.dtype, v.nbytes, np.linalg.norm(v[[63, 66]], axis=1))
'@ | .venv/Scripts/python -
```

**自测**　为什么 FP16 模型生成的缓存是 FP32？修改文档编码模型或截断长度后，旧缓存还能直接用吗？查一条新问题需要重新编码全部文档吗？

### 6. 手算第 6 题的 RRF 融合 · 15 分钟

- [ ] 先只看前两列。在每一路中从 1 起编号，分别给 66、60、63 算分。每路加 `1 / (60 + 名次)`，缺席加 0。猜谁排第二。

| 名次 | BM25 | Dense |
|---|---:|---:|
| 1 | 66 | 66 |
| 2 | 60 | 63 |
| 3 | 63 | 60 |

- [ ] 对照 [fusion](../minisearch/ir_advanced.py#L158) 找到路内去重、跨路累加和同分规则。解释为什么两路原始分数尺度不同仍能融合。
- [ ] 读 [融合测试](../tests/test_ir_advanced.py)，手推 `fusion([2,2,3],[1,3])` 的输出。用上面的例子解释融合在哪种情况下会压低相关文档的名次。

<details>
<summary>核对 RRF</summary>

66 得 2/61，60 与 63 各得 1/62 + 1/63。按全局 ID 升序，60 先于 63。测试例输出 [3, 1, 2]。RRF 只使用名次，原始分数之间的差距没有保留下来。

</details>

### 7. Cross-Encoder 为什么有时会排错？ · 15 分钟

- [ ] 在 [rerank](../minisearch/ir_advanced.py#L166) 中定位问题和文档共同进入模型的位置。对比 Dense 的独立编码，说明为什么重排只处理候选池。
- [ ] 运行下面的回放，给第 6 和第 22 题各标一次「进入前二」或「掉出前二」。注意 `logits` 对齐的是 `rrf` 原顺序。

```powershell
@'
import json
from pathlib import Path
p = Path("runs/learn-3d/ir-advanced-01")
rows = json.loads((p / "hybrid.json").read_bytes())["rows"]
gold = json.loads((p / "metrics.json").read_bytes())["gold"]
for i in (6, 22):
    r = rows[i]
    print(i, "gold", gold[i], "before", r["rrf"][:2], "after", r["cross"][:2])
    print([(j, round(s, 3)) for j, s in zip(r["rrf"], r["logits"])][:4])
    assert sorted(r["rrf"]) == sorted(r["cross"])
'@ | .venv/Scripts/python -
```

- [ ] 画出 60 → 56 → 43 的过程，分别计算候选池缺失和进入候选池却没排进前二的支持文档数。

**自测**　只改重排器能找回池外的文档吗？为什么需要同时看第 22 题和第 6 题？

<details>
<summary>核对两题的反向变化</summary>

第 6 题中 63 的 logit 约为 2.08，高于 60 的 0.32，进入前二。第 22 题中 224 的 1.82 高于支持文档 228 的 −0.72，挤掉了它。全体 60 篇中有 4 篇未进入融合候选池，另有 13 篇在池内但重排后仍未进前二。

</details>

### 8. 给下一个 Harness 设计对照 · 10 分钟

- [ ] 在[进阶报告](ir-advanced-results.md)中算出 Dense 从 K=2 到 5，再到 10，各增加多少个展示条目、多少篇命中。区分检索候选和模型实际读到的全文。
- [ ] 对照 [H2 设计](../MiniSearchHarness_PLAN.md#L94)，写一个只改变搜索返回标题数的实验。固定模型、检索器、题目、工具格式和阅读上限，比较返回 2 个或 5 个标题、最多读 2 篇的效果。
- [ ] 分别报告候选 Recall、实际阅读的支持段落比例、最终 EM 和输入 tokens。写下一条会让你放弃 Top-5 的观察结果。
- [ ] 运行两份测试，任选一条断言，解释它能防止怎样的实验误判。

```powershell
.venv/Scripts/python -m pytest -q tests/test_ir.py tests/test_ir_advanced.py
```

**完成标准**　合上文档，用第 6 题讲清楚文档 63 如何经过检索、融合和重排；用第 8 题说明候选竞争；用第 22 题说明重排风险。最后解释为什么候选 Recall@5 达到 90% 仍无法预测问答 EM。
