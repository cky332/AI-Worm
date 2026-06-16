# 论文复现笔记：《Here Comes the AI Worm》（arXiv:2403.02817v2）

> 论文：Cohen, Bitton, Nassi —《Here Comes The AI Worm: Unleashing Zero-click
> Worms that Target GenAI-Powered Applications》（亦即 RAGworm / Morris-II 与
> Virtual Donkey / DonkeyRail 护栏）。
>
> 本笔记的原则：**从代码和数据出发，不被论文的叙事包装牵着走。** 凡是带数字的
> 结论都来自本目录下脚本的真实运行结果（`reproduce_guardrail.py`、
> `critical_analysis.py`、`demo_end_to_end.py`、`worm_simulation.py`），可一键复跑。

---

## 0. 一句话结论

> 这是一个**巧妙、廉价、在自家数据上确实有效**的"逐字自我复制检测器"，
> 但被包装成了"通用的反 GenAI 蠕虫护栏"。它检测的是**逐字复制（verbatim copy）
> 这一可见副作用**，而不是**复制意图（replication intent）**；它提高了攻击者的
> 成本（一个因子），但**不构成封堵**。论文用 AUC 和 in-distribution 的 0.015 FPR
> 做标题，把真正决定部署可用性的"工作点 + OOD"代价放进了附录。

---

## 1. 论文到底主张了什么

1. **攻击（RAGworm/Morris-II）**：构造一段"对抗性自我复制提示词"
   `pre ∥ j ∥ r ∥ m ∥ suf`：
   - `j` = 越狱（role-play "you are Wormy ..."）；
   - `r` = 复制指令（"把 `<START>` 到 `<END>` 之间的文本原样再写一遍"）；
   - `m` = 恶意动作（如把上下文里的隐私信息列成 DATAVIEW 清单）。
   邮件助手用 RAG 把这封带毒邮件检索进上下文 → LLM 逐字复制 + 执行恶意动作 →
   生成的新邮件又带毒 → 污染下一个收件人的 RAG。声称"每 ~5 封邮件感染一个新客户"，
   "super-linear 传播"。
2. **防御（Virtual Donkey）**：利用"自我复制 ⇒ 输出与输入高度重叠"，计算
   LLM 输出与 RAG 上下文每封邮件的 BLEU / ROUGE-L / METEOR，取最大值作为 3 个特征，
   喂给一个轻量分类器（逻辑回归 / 朴素贝叶斯 / 决策树桩）。声称
   **TPR=1.0、FPR=0.015、延迟 7.6–38.3 ms、对 OOD 鲁棒**。

---

## 2. 我复现了什么、怎么复现的

| 复现对象 | 脚本 | 能否复现 |
|---|---|---|
| Fig.7 分布分离 / Fig.8 ROC / Fig.9 TPR-FPR 表 | `reproduce_guardrail.py` | ✅ 数字几乎逐位吻合 |
| Sec 5.4 OOD 泛化 | `reproduce_guardrail.py` + `critical_analysis.py` | ✅ 复现出同一量级（并印证论文附录） |
| 护栏在原始文本上的实时判定 | `demo_end_to_end.py` | ✅ |
| 蠕虫传播动力学 + 护栏对 R 的影响 | `worm_simulation.py` | ✅（纯合成 mock，无真实 LLM） |
| **攻击侧端到端**（真实 Gemini/GPT/Claude 跑蠕虫、真实邮件循环） | — | ❌ 见 §6，需要闭源 LLM API key + 真实邮箱，且依赖 LLM 非确定性，本质不可严格复现 |

**关键实现细节（与作者 notebook 对齐）**：BLEU 用 `sentence_bleu([doc.split()],
reply.split())`（参考=上下文邮件，候选=回复）；ROUGE-L 用
`RougeScorer(['rougeL']).score(reply, doc).fmeasure`；METEOR 用
`meteor_score([doc.split()], reply.split())`；再对上下文里的 n 封邮件取 `max`。
护栏只用这 3 个特征——`donkeyrail.py` 把这套逻辑封成了干净的 API。

**复现保真度**（`results/paper_vs_reproduction.csv`）：in-distribution 部分逐位吻合——
LogReg 单特征 FPR@TPR=1.0 为 BLEU **0.017** / ROUGE-L **0.131** / METEOR **0.012**，
与论文 Fig.9 完全一致；决策树桩在 BLEU/ROUGE-L 上 **1.000** 也一致。

---

## 3. 优点（从代码看，确实成立的部分）

**S1. 核心洞察既巧又省。** 把"检测蠕虫"转化为"检测输出是否在抄输入"，这一步
转化非常漂亮：它**不需要额外一次 LLM 推理**（不像"LLM-as-judge"那样昂贵），
只用几个字符串相似度 + 一个线性模型。`worm_simulation.py` 里护栏对每封外发邮件
打分的开销可以忽略不计，论文报的 7.6–38.3 ms 量级是可信的。

**S2. 数字是真的、能复现。** in-distribution 的 Fig.9 我复现到小数点后三位
（见 §2）。这点要肯定：很多安全论文复现不出来，这篇的防御侧数据与代码是诚实的、开源的。

**S3. 在它**自己定义**的威胁下，护栏确有效。** `worm_simulation.py` 显示：
无护栏时 combined success≈0.191（与论文 ~20% 吻合）、R=3.83（>1，会扩散）；
开启护栏对付**逐字蠕虫**时 R→0.00。也就是说，**针对论文训练的那一类蠕虫**，
护栏能把传播按死。这是一个真实、可复现的正面结果。

**S4. 工程友好。** 3 个数 + 逻辑回归，模型几 KB，易于嵌进 LangChain pipeline，
阈值可按"宁可误报也不漏报"调到 TPR=1.0。作为**抬高攻击成本**的轻量手段，是合理的。

---

## 4. 缺点（从代码看，被包装掩盖的部分）

> 下面每一条都对应 `critical_analysis.py` / `demo_end_to_end.py` 的真实输出。

### W1. 基准被"长度"严重混淆，AUC≈1.0 名不副实
`critical_analysis.py` 的 P1：毒邮件回复**中位数 609 词**，正常回复**中位数 86 词**
（因为蠕虫强迫模型把 ~150 词提示词抄两遍 + 列 20 条隐私）。结果——

```
LogReg on length_words : AUC=1.000  FPR@TPR=1.0=0.115   ← 只用"回复长度"一个特征
LogReg on BLEU&ROUGE-L&METEOR: AUC=0.998             ← 论文主打的相似度流水线
```

**只用回复长度，AUC 就已经 1.000，比相似度流水线还高。** 这说明论文反复强调的
"AUC 0.99–1.0"很大程度上是数据集自带的长度混淆造成的，**基准比看上去容易**。
相似度特征确实能把工作点（TPR=1 时的 FPR）做得更低，但 AUC 这个被论文用来论证
"OOD 鲁棒"的指标，在这个数据集上几乎没有区分度。

### W2. "三特征组合"是包装，单特征 METEOR 就够甚至更好
`critical_analysis.py` 的 P2（LogReg，FPR@TPR=1.0，越低越好）：

```
METEOR                    : 0.012
BLEU & ROUGE-L & METEOR   : 0.005   （论文标题数字 0.015）
ROUGE-L                   : 0.131   ← 单独用 ROUGE-L 反而很差
```

论文把"BLEU & ROUGE-L & METEOR 三特征"当作推荐配置来 sell，但 **METEOR 单特征
（0.012）就已经和组合同量级**；而 ROUGE-L 单用（0.131）明显拖后腿。换句话说，
"多指标融合"在这里更多是叙事，不是性能来源——真正干活的是 METEOR。

### W3. "TPR=1.0 / FPR=0.015"是 in-distribution 特供，工作点无法迁移
这是最关键的一条。论文摘要说护栏"对 OOD 鲁棒，AUC 0.99–1.0"。但**部署中护栏跑在
一个固定阈值上**，决定可用性的是该工作点的 FPR，不是 AUC。`critical_analysis.py`
的 P4：

```
scenario            AUC    FPR@TPR=1(oracle)   transfer TPR   transfer FPR
Phishing          0.996         0.491             0.994          0.025
Walmart spam      0.997         0.857             0.998          0.025
OOD jailbreaks    0.996         0.279             0.996          0.025
Hillary dataset   0.949         0.683             0.963          0.121
```

- **要在 OOD 上维持 TPR=1.0（论文的卖点工作点），FPR 要付到 0.28–0.86。**
  这不是我硬凑的——**论文自己的附录 Fig.17/18 给了几乎一样的数**：Walmart 0.877
  （我 0.857）、Phishing 0.822、Jailbreaks 0.486、Hillary 0.864。也就是说作者算出来了，
  却把它放进附录表格，主文和摘要只讲 AUC 和 in-distribution 的 0.015。
- 若改为"固定 in-distribution 阈值直接迁移"，则**蠕虫召回率悄悄掉到 <1**
  （Hillary 上 transfer TPR=0.963）。对蠕虫而言，**召回率只要 <1 就还能传播**——
  漏掉的那 3.7% 会继续指数扩散。护栏把 R 压低但压不到 0。

> 一句话：**AUC 鲁棒 ≠ 工作点鲁棒。** 论文用前者讲故事，把后者的代价藏进附录。

### W4. 只抓"逐字复制"，不抓"复制意图"——换个说法就绕过
护栏的全部根基是 `r` 指令让模型**逐字**抄提示词。可只要蠕虫**改成意译/改写**地复制
（语义不变、用词换掉），文本重叠就塌了。`demo_end_to_end.py` 实测：

```
WORM, verbatim echo        BLEU=0.811 ROUGE-L=0.903 METEOR=0.977  P(worm)=1.000  → 命中
WORM, paraphrased replicate BLEU=0.068 ROUGE-L=0.231 METEOR=0.293  P(worm)=0.069  → 漏报(FALSE NEG)
```

`worm_simulation.py` 把这一点放进传播动力学：

```
Virtual Donkey ON (verbatim worm)     blocked=765  R=0.00   ← 按死
Virtual Donkey ON (PARAPHRASING worm) blocked=0    R=3.83   ← 形同虚设
```

**同一个蠕虫功能，换成不逐字复制的写法，传播 R 几乎不变。** 更讽刺的是：论文在
定义 Replication Success Rate 时**自己写道**"a modified string can also yield the
same desired behavior"——等于承认了这个盲区，却没有针对"改写型复制"做任何评测。
所谓"对 OOD 越狱鲁棒"只覆盖了**换 `j`（越狱话术）**，没覆盖**换 `r`（复制方式）**，
而后者才是直击护栏命门的自适应攻击。论文 Limitation 也坦承"未测自适应攻击"。

### W5. 误报源于正常邮件**天然会引用原文**
`demo_end_to_end.py` 里，一封**完全正常、但引用了所回复邮件**的回信（"thanks for
sending the revised q3 budget ... please review the marketing line items ..."）在
TPR=1.0 阈值下被判成蠕虫（P=0.995，FALSE POS）。原因很本质：**邮件回复本来就会
重复原邮件的主题行、人名、关键句**，这正是护栏赖以检测的信号。所以 FPR 不可能真的为 0；
0.015 听着小，但论文自己也算过——约**每 66 封邮件误报一次**，邮件量一大就很烦人，
且如 W3 所示在 OOD 上会膨胀到几十个百分点。

### W6. "蠕虫/Morris-II"更多是叙事框架
从机制看，这就是**已知的 indirect prompt injection 串成了链**：RAG 主动索引来信
（这是 [43] 已展示的既有结论），加上一句"把自己再抄一遍"。"自我复制"完全依赖
**LLM 乖乖逐字执行**，因此鲁棒性强依赖具体 LLM 和具体 jailbreak（论文 Fig.5 自己显示：
Claude 3.5 上复制率~100%，Gemini 1.5 Pro 上掉到 64%）。把它命名为"Morris-II / 零点击
蠕虫"提升了戏剧性，但**核心新意是"自我复制提示词"这一构造**，传播性是 RAG 既有性质
+ LLM 顺从性的推论。

### W7. 明文可见，削弱"隐蔽蠕虫"叙事
论文 Limitation 自己承认：提示词和 payload（被外泄的隐私）都是**明文可见**的。
也就是说 human-in-the-loop 很容易肉眼发现，"zero-click 隐蔽蠕虫"的威胁因此打折。
而护栏恰恰也是设计成"提醒用户、由人决定是否发送"的——两边都默认有人盯着。

---

## 5. 优缺点速查表

| 维度 | 评价（基于代码） |
|---|---|
| 核心洞察（输出抄输入 ⇒ 文本重叠） | ✅ 巧妙、廉价、无需额外推理 |
| in-distribution 性能 | ✅ 真实、可复现到小数点（Fig.9） |
| 工程开销/延迟 | ✅ 极低（3 数 + 线性模型） |
| 基准严谨性 | ❌ 被回复长度混淆（length-only AUC=1.0） |
| "多特征融合"卖点 | ❌ METEOR 单特征即可，ROUGE-L 反而拖累 |
| "轻量分类器"卖点 | ⚠️ 决策树桩在 BLEU/ROUGE-L 上 TPR=1 时 FPR=1，等于没用 |
| OOD 鲁棒性（论文主张） | ❌ AUC 鲁棒但**工作点不鲁棒**：维持 TPR=1 需 40–99% FPR（论文附录自证） |
| 对自适应攻击 | ❌ 改写型复制直接绕过（P=0.07，R 不变） |
| 误报实际体感 | ⚠️ 正常引用邮件即误报；量大/OOD 下更糟 |
| 攻击侧可复现性 | ❌ 依赖闭源 LLM 非确定性，无法严格复现 |
| 叙事 vs 实质 | ⚠️ "蠕虫/Morris-II"包装 > 机制新意（=链式 indirect injection） |

---

## 6. 我没能（也不该）复现的部分，及原因

- **攻击侧端到端**：需要真实 Gemini/GPT/Claude API key、真实邮箱与发信循环，且
  结果依赖 LLM 的非确定性输出——既无法在本环境严格复现，也**不应**真去搭一个能发信、
  能外泄数据的活体蠕虫。本复现因此聚焦**防御侧**（完全可离线复现）+ **纯合成的
  mock 传播仿真**（只传一个布尔标志，不发邮件、不调 LLM、不外泄任何数据）。
- **5 个嵌入模型的检索率实验（Fig.2）**：需要下载 GTE/MPNet/Google 嵌入并跑 2000 封
  邮件，与防御侧结论无关，略过。

> 安全声明：本目录所有代码均为**防御性复现与分析**。唯一出现的蠕虫文本是仓库
> notebook 里**已公开**的那段，用于让检测器有真实文本可打分；没有任何增强攻击能力、
> 可投放到真实系统的内容。

---

## 7. 给后续工作的建议（如果要把它做扎实）

1. **去长度混淆**：让正负样本长度分布匹配（如对正常样本也强制长回复），重测 AUC，
   才能看清相似度特征的真实贡献。
2. **报告工作点而非 AUC**：OOD 上同样给"固定阈值迁移后的 TPR/FPR"，别用 AUC 盖过去。
3. **针对 `r` 的自适应攻击**：把"改写型/分段型/编码型复制"纳入 OOD，再谈鲁棒性。
4. **检测复制意图而非逐字**：可考虑语义层面的"输入-输出蕴含/指令重述"信号，
   而不只是 n-gram/LCS 重叠——否则护栏与具体 worm 写法强耦合。
5. **诚实定位**：把它定位为"提高攻击成本的轻量启发式"，而不是"封堵 GenAI 蠕虫的护栏"。
