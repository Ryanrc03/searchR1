# HotpotQA 数据预览

**一条样本是一道英文题、10 个候选段落、一个标准答案，以及指出哪些句子支持答案的标注。** 这是我们本地抽取的 HotpotQA **distractor** 版本。每道题都有自己的检索范围。模型要自己决定查什么，BM25 只在该题的 10 段文字里找。

[直接看第 00 题完整原始 JSON](docs/hotpot-validation-00.json) · [看模型实际跑出的四条轨迹](runs/night2/validation/00.json) · [浏览开发集 30 道题及结果](runs/night2/validation.csv)

## 先试一道题

> In what year was the university where Sergei Aleksandrovich Tokarev was a professor founded?

谢尔盖·托卡列夫任教授的那所大学，建于哪一年？

这是本地开发集第 00 题。下面是它的全部候选标题，顺序与原始数据一致。先留意有多少人的名字和题目相似。

| 段落编号 | 标题 | 段落编号 | 标题 |
|---:|---|---:|---|
| 0 | Moscow State University | 5 | Sergei Panchin |
| 1 | Sergei Roshchin | 6 | Sergei Kosarev |
| 2 | Sergei Kornilenko | 7 | Sergei Dmitrochenko |
| 3 | Sergei Chikildin | 8 | Sergei Aleksandrovich Tokarev |
| 4 | Sergei Sholokhov | 9 | Sergei Aleksandrovich Kudryavtsev |

### 从两句话找出答案

**第一步，找教授在哪所大学任职。** 第 8 段的第 0 句末尾写着

> … and professor at **Moscow State University**.

**第二步，找这所大学的建校年份。** 第 0 段的第 3 句写着

> It was founded on January 25, **1755** by Mikhail Lomonosov.

因此标准答案是 **1755**。同一段下一句还出现了 1940，那是学校改名的年份。上次实验里，直接拿到两段支持材料的 Oracle 恰好答了 1940。

## 原始数据长什么样

下面保留第 00 题的字段和数组结构。为了方便阅读，`context` 只展示前两个标题和对应的首句片段。上方的完整 JSON 保留了 10 段原文和全部句子。

```json
{
  "id": "5ae143ed55429920d5234360",
  "question": "In what year was the university where Sergei Aleksandrovich Tokarev was a professor founded?",
  "answer": "1755",
  "type": "bridge",
  "level": "hard",
  "supporting_facts": {
    "title": ["Sergei Aleksandrovich Tokarev", "Moscow State University"],
    "sent_id": [0, 3]
  },
  "context": {
    "title": ["Moscow State University", "Sergei Roshchin"],
    "sentences": [
      ["Lomonosov Moscow State University (MSU; Russian: …"],
      ["Sergei Aleksandrovich Roshchin …"]
    ]
  }
}
```

读这份 JSON 的关键是区分**段落编号**和**段内句子编号**。两者都从 0 开始。

| 字段 | 读法 |
|---|---|
| `context.title[i]` | 第 i 个候选段落的标题 |
| `context.sentences[i][j]` | 第 i 段里的第 j 句，按数据集原始分句读取 |
| `supporting_facts.title[k]` 和 `sent_id[k]` | 配对读。先按标题找到段落，再在那一段里取指定句子 |
| `type` 和 `level` | 题型与难度。这里是需要通过大学名称连接两条事实的桥接题，难度为 hard |

例如，`sent_id: [0, 3]` 对应 `sentences[8][0]` 和 `sentences[0][3]`。如果直接去取第 0 段和第 3 段，就会读到另一个人的资料。原数据还把俄文人名缩写中的句点当成分句边界，所以第 3 句比肉眼看起来更靠前。

## 模型实际看到了什么

[数据准备代码](minisearch/hotpot.py) 把原始记录拆成两份，按题目 ID 关联。

| 文件 | 第 00 题里的内容 | 谁能用 |
|---|---|---|
| [validation.public.json](runs/hotpot/1908d6afbbead072334abe2965f91bd2709910ab/validation.public.json) | `task_id`、`question`、`docs`。每篇文档是标题和正文拼成的字符串 | 搜索环境建立索引。H1 初始输入只拿当前问题、通用指令和两个示范 |
| [validation.private.json](runs/hotpot/1908d6afbbead072334abe2965f91bd2709910ab/validation.private.json) | `answer` 为 1755，`support` 为 [0, 8]，另有句子标注及支持句结束位置 | 评分和诊断。Oracle 额外使用支持段落编号选文，不直接提供答案标签 |

下方是 [第 00 题 H1 的真实执行记录](runs/night2/validation/00.json) 节选。模型输出保留原文，检索内容缩写为文档编号和标题。实际每次最多返回两段，每段最多 160 个模型 token。

```text
模型  <search>Sergei Aleksandrovich Tokarev was a professor at the University of Moscow.</search>
检索  [8] Sergei Aleksandrovich Tokarev
      [0] Moscow State University

模型  <search>Moscow State University</search>
检索  [0] Moscow State University
      [8] Sergei Aleksandrovich Tokarev

模型  <answer>1755</answer>
评分  1
```

值得留意的是，**两条支持事实在第一次搜索后就都出现了**。第二次只改变了文档顺序。题目需要关联两条事实，并不意味着一定要调用两次搜索工具。

## 换一道比较题

[开发集第 04 题](runs/night2/validation/04.json) 属于 `comparison`。

> Between Greyia and Calibanus, which genus contains more species?

Greyia 和 Calibanus 哪个属包含更多物种？

| 原始位置 | 支持句节选 | 读出的信息 |
|---|---|---|
| 第 5 段，第 0 句 | Greyia is a genus of plant in family Melianthaceae. | 确定下句的 It 指 Greyia |
| 第 5 段，第 1 句 | It contains three species: | Greyia 有 3 种 |
| 第 8 段，第 0 句 | Calibanus is a genus of two species of flowering plants … | Calibanus 有 2 种 |

标准答案是 **Greyia**。H1 搜索 Greyia 后回答了 `three`，给出了物种数，但问题要的是属名。这道题也展示了为什么两个支持段落可以对应三条句子标注。

## 我们抽到的 130 道题

| 本地集合 | 从多少题中抽取 | 抽取数 | 桥接题 | 比较题 | easy / medium / hard | 答案为 yes 或 no |
|---|---:|---:|---:|---:|---:|---:|
| 训练集 | 90,447 | 100 | 80 | 20 | 20 / 62 / 18 | 9 |
| 开发集 | 7,405 | 30 | 26 | 4 | 0 / 0 / 30 | 1 |

这 130 道题每题都有 10 段候选文本和 2 段标注支持材料，支持句数量从 2 到 5 不等。上次探测使用训练集前 30 题，每题生成 4 条轨迹。开发集的 30 题分别跑了 4 种方法，所以结果表各有 120 行。

[原始数据版本](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor) · [固定抽样题号](runs/hotpot/1908d6afbbead072334abe2965f91bd2709910ab/manifest.json) · [训练集题目和文档](runs/hotpot/1908d6afbbead072334abe2965f91bd2709910ab/train.public.json) · [训练集标注](runs/hotpot/1908d6afbbead072334abe2965f91bd2709910ab/train.private.json) · [实验报告](docs/night-02.md)
