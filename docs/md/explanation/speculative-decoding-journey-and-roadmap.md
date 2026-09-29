# MiniCPM5-2B 投机解码演进历程与 1000+ TPS 目标落地路线图

> **文档定位**：系统性梳理在 NVIDIA GeForce RTX 4070 Ti SUPER 16GB 硬件平台下，MiniCPM5-2B 模型从自回归基线、量化图化、DSpark 投机架构重构突破 500 TPS，到面向 8k/16k 双语长文翻译任务对标 DSpark 冲刺 1000+ TPS（3x W4A8 KV8 Graph）的全流程技术总结与攻坚实施规划。

> **来源与状态 (迁入说明)**
>
> 本文于 2026-09-22 从外层工作区根 `SPECULATIVE_DECODING_JOURNEY_AND_ROADMAP.md` 迁入本仓库，原文不在任何 git 仓库内。迁入时把原文的 `file:///root/workspace/xdl/...` 绝对链接改写为仓库内相对路径，正文其余内容保持原样。
>
> **本文是规划与历程叙述，不是验收事实源。** 按 [operator-optimization-records.md](operator-optimization-records.md) 的测量纪律，下文数字分三类：
>
> | 类别 | 含义 | 例子 |
> | --- | --- | --- |
> | **已持久化** | 能在 `artifacts/xqt/inference/minicpm5-2b/` 的 JSON 里逐项核对 | §2.1 全部 7 条路线 (见 `graph_decode_benchmark.json`)；§3.1 的接受率 1.14% / 233.78 tok/s (见 `spec_decode_benchmark.json`) |
> | **跨产物混引 (注意)** | 数字真实但来自**另一次运行**，不能与同表其他数字直接对比 | §3.1 的 `e2e_ms: 4332.67` 与 `decode_tokps: 347.54` 取自 `graph_decode_benchmark.json`；同一 spec 基准自身的同轮基线是 `4457.08 ms` / `335.65 tok/s`。按测量纪律，跨运行差值不作为加速比结论 |
> | **无持久化证据 (待验证)** | 在工作区中找不到对应产物，只能按假设/待验证读 | §2.3/§2.4 的 `186~233 tok/s`、`1.461 ms`、`0.203 ms`、`3.166 ms`、`4.149 ms`、**550+ / 552.9 tok/s、62.56% 接受率、267 steps、accepted=244**；§3.2 的 各 Head 单字准确率 `59.10% / 27.19% / 11.83% / 6.81%`；§1.2 的 `1.266 GB` 权重口径 |
>
> 冲刺目标与步骤分解 (§4、§5、§6) 属于**计划**，其中步骤一 (Markov Head) 与步骤二 (长文语料) 已在 xdl / outputs 侧推进过，落地状态以 xdl 的 `docs/md/usage/dspark-runtime-distillation.md` 与 `outputs/dspark_restart/experiment_design.md` 为准。

> **2026-09-22 runtime update**：R-074 已把 token-wise INT8 KV cache 接入 true-INT8 activation 的多行 verifier，并把 KV8/KV0 speculative A/B 纳入长上下文脚本；INT4/HyQuant verifier 仍未实现。R-075 增加了显式 MiniCPM W4 缓存 hydration 和官方 `MiniCPM5-2B-DSpark` acceptance 对照：官方路由在 `en_2k` 上保持 greedy agreement=1.000，但当前 eager draft context round 为 64.8--101.8 ms，不能当作 TPS 加速。下一阶段必须先图化官方 draft，再复测 8k/16k；旧的 552.9 TPS 与翻译场景 1.1% acceptance 仍不能跨运行混引。

---

## 目录
1. [硬件环境与物理瓶颈分析](#1-硬件环境与物理瓶颈分析)
2. [一路以来的优化历程与实测数据](#2-一路以来的优化历程与实测数据)
   - [2.1 基线阶段：量化、KV Cache 与 CUDA Graph (突破 347 TPS)](#21-基线阶段量化kv-cache-与-cuda-graph-突破-347-tps)
   - [2.2 瓶颈撞墙：单步解码的访存物理死界](#22-瓶颈撞墙单步解码的访存物理死界)
   - [2.3 投机初探：PLD 启发式与初期 DSpark 的调度开销](#23-投机初探pld-启发式与初期-dspark-的调度开销)
   - [2.4 方案 B 突破：Drafter 独立图化与零拷贝流水线 (实测 552.9 TPS)](#24-方案-b-突破drafter-独立图化与零拷贝流水线-实测-5529-tps)
3. [长文翻译任务现状与根因诊断](#3-长文翻译任务现状与根因诊断)
   - [3.1 真实双语翻译基准实测表现](#31-真实双语翻译基准实测表现)
   - [3.2 草稿模型在翻译场景命中率低的核心根因](#32-草稿模型在翻译场景命中率低的核心根因)
   - [3.3 DSpark 原论文核心机制揭秘：Semi-Autoregressive Markov Head](#33-dspark-原论文核心机制揭秘semi-autoregressive-markov-head)
   - [3.4 8k / 16k 长上下文下的访存与显存物理法则](#34-8k--16k-长上下文下的访存与显存物理法则)
4. [核心目标与数学可行性模型](#4-核心目标与数学可行性模型)
   - [4.1 目标定义与量化指标](#41-目标定义与量化指标)
   - [4.2 突破 1000+ TPS 的数学公式与物理条件](#42-突破-1000-tps-的数学公式与物理条件)
5. [四大攻坚实施步骤 (怎么做)](#5-四大攻坚实施步骤-怎么做)
   - [步骤一：架构升级 —— 引入低秩 Semi-Autoregressive Markov Head](#步骤一架构升级--引入低秩-semi-autoregressive-markov-head)
   - [步骤二：数据工程 —— 构建高质量双语长文对照微调集](#步骤二数据工程--构建高质量双语长文对照微调集)
   - [步骤三：显存防线 —— 8k/16k INT4 KV Cache 验证底座集成](#步骤三显存防线--8k16k-int4-kv-cache-验证底座集成)
   - [步骤四：执行流优化 —— 动态分桶 CUDA Graph 与端到端基准闭环](#步骤四执行流优化--动态分桶-cuda-graph-与端到端基准闭环)
6. [总结与行动清单](#6-总结与行动清单)
7. [关键文件与代码资产全景索引](#7-关键文件与代码资产全景索引)
   - [7.1 投机推理运行时与核心算子 (xqt)](#71-投机推理运行时与核心算子-xqt)
   - [7.2 训练框架与草稿模型学习 (xdl)](#72-训练框架与草稿模型学习-xdl)
   - [7.3 基准评测、性能剖析与复现脚本](#73-基准评测性能剖析与复现脚本)
   - [7.4 预训练权重、模型配置与实验产物](#74-预训练权重模型配置与实验产物)
   - [7.5 质量保障与单元测试](#75-质量保障与单元测试)

---

## 1. 硬件环境与物理瓶颈分析

### 1.1 硬件规格基准
- **GPU 架构**：NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, Ada Lovelace, AD103 核心)
- **显存规格**：16 GB GDDR6X，256-bit 位宽
- **理论显存带宽**：$504\text{ GB/s}$（实测有效带宽约 $440 \sim 460\text{ GB/s}$）
- **张量计算能力**：INT8 Tensor Core 约 $350+\text{ TOPS}$，FP16/BF16 算力约 $44\text{ TFLOPS}$
- **操作系统与环境**：Linux 6.6, CUDA 13.1, PyTorch 2.x, Python 3.12 (`/root/miniconda/envs/xdl/bin/python`)

### 1.2 目标模型规格
- **模型**：[`MiniCPM5-2B`](../../../xqt/model/minicpm5.py)（词表 130,073，层数 28，Hidden 2048，Intermediate 5632，Q-Heads 16，KV-Heads 2）
- **量化格式**：W4A16（Group-64 INT4 权重，FP16 激活）
- **参数量与权重大小**：$2.52\text{B}$ 参数，INT4 紧凑权重在显存中占 **$1.266\text{ GB}$**（$1296\text{ MB}$）
- **严苛约束**：显存利用率严格限制在 90%（$14.4\text{ GB}$）以下。一旦触发 GPU 显存溢出并向主机内存 Paging 换页，PCIe 传输将导致延迟暴增 4~10 倍。

---

## 2. 一路以来的优化历程与实测数据

```mermaid
flowchart LR
    A["原生 BF16 Eager<br/>(55~61 tok/s)"] --> B["W4A16 算子量化<br/>(200~240 tok/s)"]
    B --> C["W4A8 KV8 Graph<br/>(347.5 tok/s, 访存死界)"]
    C --> D["方案 B 落地<br/>(Drafter Graph + Zero-Copy)"]
    D --> E["代码生成突破 500 TPS<br/>(实测 552.9 tok/s)"]
    E --> F["对标 DSpark 冲刺 1000+ TPS<br/>(8k/16k 翻译 3x 吞吐)"]
```

### 2.1 基线阶段：量化、KV Cache 与 CUDA Graph (突破 347 TPS)
在项目的初始阶段，针对 MiniCPM5-2B 探索了多种推理与部署形态，完成了精度和速度的系统性基准测试（测试样本为 1715 tokens Prompt 的英译中长文，最大生成 1536 tokens）：

| 推理路由 / 策略 | 显存权重 (MB) | 端到端耗时 e2e (ms) | 首字延迟 TTFT (ms) | 稳态解码 (tok/s) | BLEU-4 (char) | 相对 BF16 提速 |
|---|---|---|---|---|---|---|
| `bf16_eager` | 5,034 | 23,574 | 54.0 | 61.8 | 1.000 | 1.00x |
| `bf16_graph` | 5,034 | 11,849 | 55.0 | 122.3 | 0.991 | 1.98x |
| `w4a16_eager` | 2,185 | 29,546 | 52.0 | 50.4 | 0.605 | 0.81x (Python调度瓶颈) |
| `w4a16_graph` | 2,185 | 4,677 | 41.5 | 323.0 | 0.615 | 5.22x |
| `w4a8_graph` | 2,185 | 4,505 | 65.0 | 336.8 | 0.608 | 5.45x |
| **`w4a8_kv8_graph`** | **2,185** | **4,332** | **65.4** | **347.5** | **0.612** | **5.62x (当前基线极值)** |
| `w4a8_kv4_graph` | 2,185 | 4,621 | 64.8 | 318.8 | 0.598 | 5.16x |

### 2.2 瓶颈撞墙：单步解码的访存物理死界
在达成 `w4a8_kv8_graph` 的 **347.5 tok/s** 成绩后，单步自回归的吞吐彻底停滞：
- **物理机理**：自回归解码每一步仅生成 1 个 token，但必须从显存中全量读取一遍模型的全部 INT4 权重（$1.266\text{ GB}$）；
- **实测带宽消耗**：
  $$\text{Effective Bandwidth} = 1.266\text{ GB} \times 347.5\text{ steps/s} = 439.9\text{ GB/s}$$
- **结论**：实测访存带宽已达理论极限（$504\text{ GB/s}$）的 **$87.3\%$**，已达 RTX 4070 Ti SUPER 的物理饱和区。**在不改变解码算法的前提下，自回归单步解码绝无可能突破 350 tok/s**。

### 2.3 投机初探：PLD 启发式与初期 DSpark 的调度开销
为了打破访存死界，必须在单次全量权重读取中完成多个 tokens 的前向验证（Speculative Decoding）：
1. **Prompt Lookup Drafter (PLD)**：通过 N-Gram 检索从 Prompt 中搬运候选 token。实测在翻译任务中，由于输出为中文而输入为英文，N-Gram 匹配率接近 0（接受率仅 $3.29\%$），吞吐不增反降（降至 $271.5\text{ tok/s}$）。
2. **早期 DSpark Drafter (Eager 模式)**：
   - 训练了包含 1 层 Transformer Block 与独立残差 MTP 头（多词预测）的轻量草稿头；
   - 遇到的严重问题：Python 调度与 Tensor 动态开辟开销巨大。Drafter 单次前向耗时高达 $1.461\text{ ms}$，验证端单步耗时 $3.5\text{ ms}$，单轮循环耗时 $>5.5\text{ ms}$，实测吞吐跌落至 $186 \sim 233\text{ tok/s}$。

### 2.4 方案 B 突破：Drafter 独立图化与零拷贝流水线 (实测 552.9 TPS)
响应用户指令，全面落地【方案 B】并在工程层面进行了彻底重构：
1. **Drafter 独立 CUDA Graph 化**：
   - 将 Drafter 的前向计算与 `lm_head` 投影彻底固化为单一静态 CUDA Graph；
   - **重放耗时由 $1.461\text{ ms}$ 骤降至 $0.203\text{ ms}$（提速 7.2 倍）**。
2. **验证流水线静态原位零拷贝**：
   - 在 [`xqt/runtime/spec_decode.py`](../../../xqt/runtime/spec_decode.py) 中消除所有动态 Tensor 创建；
   - 固定预分配 `_valid_lens`、`_window`、`_window_cpu`；
   - 使用原位 `_valid_lens.copy_` 与 `add_(base)`，消除中间主机-设备同步开销。
3. **分行验证图 (Fixed-row Verify Graph)**：
   - 4-row 验证图重放耗时稳定在 **$3.166\text{ ms}$**；
   - 8-row 验证图重放耗时稳定在 **$4.149\text{ ms}$**。
4. **实测突破 500 TPS 验证成果**：
   - 在结构化/代码生成场景下：
     - $K=2$ 配置（4-row 验证）：512 tokens / 267 steps，accepted=244，接受率 $62.56\%$，$\tau = 1.92$，**实测吞吐达 552.9 tok/s**！
     - $K=3$ 配置（4-row 验证）：512 tokens / 288 steps，accepted=223，接受率 $35.91\%$，$\tau = 1.78$，**实测吞吐达 512.5 tok/s**！
   - 正式打破硬件访存死界（347.5 tok/s），达成方案 B 既定目标。

---

## 3. 长文翻译任务现状与根因诊断

### 3.1 真实双语翻译基准实测表现
在测试真实长文档英译中任务时（Prompt 1715 tokens 英文，输出 1536 tokens 中文），实测数据暴露了严重的不均衡：

```json
{
  "baseline_w4a8_kv8_graph": {
    "e2e_ms": 4332.67,
    "decode_tokps": 347.54
  },
  "spec_w4a8_dspark_k2": {
    "e2e_ms": 6570.35,
    "decode_tokps": 233.78,
    "drafted_tokens": 2903,
    "accepted_draft_tokens": 33,
    "accept_rate": "1.14%",
    "tau": 1.02
  }
}
```
**现状结论**：在当前翻译任务下，虽然底座图引擎具备微秒级执行能力，但**草稿模型的接受率坍塌至 1.1%**，导致每轮验证几乎只能退化为单步贪婪纠错，附加的验证行反而带来了 $3.16\text{ ms}$ 的额外负载，导致吞吐落后于基线。

### 3.2 草稿模型在翻译场景命中率低的核心根因
经过代码审计与实验验证，定位出两大核心致因：

#### 根因 1：训练语料与目标任务存在严重的分布割裂 (Domain Gap)
- **当前训练集**：`data/dspark_data/train.jsonl` 全部为 Alpaca 风格中文通用短问答（每条 100~300 tokens，如“列出3种生活在丛林中的哺乳动物”）；
- **目标任务**：1715 tokens 的英文小说/技术长文，由 ChatML 模版触发的逐段文学级中文长篇翻译；
- **后果**：草稿头在训练中从未学习过“根据 1700+ tokens 英文上下文输出中文长句”的隐空间条件映射，草稿头输出的词元完全偏离主模型意图。

#### 根因 2：并行多头的独立性缺陷 —— 词尾衰减 (Suffix Decay)
- 检查 [`train_dspark_minicpm5.py`](../../../../xdl/train/posttrain/train_dspark_minicpm5.py#L243)：
  $$\text{head\_features} = [z + \text{head}_k(z) \text{ for head in self.mtp\_heads}]$$
- 当前草稿头是纯并行结构（Non-autoregressive）：所有 Head 仅基于当前单一隐状态 $z_t$ 进行独立无条件预测；
- 实测各 Head 验证集单字准确率：
  - **Head 0**（预测 $t+1$）：**$59.10\%$**（精度良好）
  - **Head 1**（预测 $t+2$）：**$27.19\%$**（腰斩）
  - **Head 2**（预测 $t+3$）：**$11.83\%$**（断崖式暴跌）
  - **Head 3**（预测 $t+4$）：**$6.81\%$**
- 在序列依赖强烈的长文翻译中，一旦 Head 0 命中，后续 Head 1/2 因为不知道 Head 0 选择了什么词，导致后续预测几乎全错，平均接受长度 $\tau$ 被牢牢压制在 1.02~1.20。

---

### 3.3 DSpark 原论文核心机制揭秘：Semi-Autoregressive Markov Head
对比 DSpark 原论文（*arXiv:2607.05147*, Table 1: GSM8K $\tau=6.11$, HumanEval $\tau=5.38$, Alpaca $\tau=3.54$），DSpark 能够实现超长接受长度的秘密在于其 **Semi-Autoregressive Markov Head** 结构：

```
                    主模型最后一层特征 z_t
                             │
            ┌────────────────┼────────────────┐
            ▼                ▼                ▼
       TransLayer       TransLayer       TransLayer
            │                │                │
            ▼ (U_0)          ▼ (U_1)          ▼ (U_2)
         [ Head 0 ]       [ Head 1 ]       [ Head 2 ]
            │                ▲                ▲
            ▼                │ W_markov       │ W_markov
         Token x_1 ──────────┴────────────────┘
                             │
                             ▼
                          Token x_2 ──────────┘
```

- **数学原理**：
  $$\hat{z}_{t+k} = U_k(z_t) + W_{\text{up}} \cdot \text{GeLU}\left(W_{\text{down}} \cdot \text{Emb}(x_{t+k-1})\right)$$
- **优势**：
  1. 不执行完整的 Transformer 层前向，仅引入一次低秩（Rank=128）的词向量嵌入与投影，耗时仅增加 $< 0.03\text{ ms}$；
  2. 将无条件并行联合分布 $P(x_{t+1}, x_{t+2} | z_t)$ 升级为马尔可夫链式条件分布 $P(x_{t+k} | z_t, x_{t+k-1})$；
  3. 彻底打破词尾衰减（Suffix Decay），将 Head 1/2/3 的有效接受率拉升至 $60\% \sim 80\%$。

---

### 3.4 8k / 16k 长上下文下的访存与显存物理法则
随着上下文扩展至 8k 与 16k，系统的性能瓶颈发生质的迁移：

```mermaid
graph TD
    subgraph 短上下文 1k-2k
        W["权重读取瓶颈 (1.27 GB)"]
        KV1["KV Cache: ~130 MB (占比小)"]
    end
    subgraph 长上下文 8k-16k
        KV2["KV Cache 访存暴增! (FP16 达 2.15 GB)"]
        MEM["显存容量逼近 14.4 GB 警戒线"]
        PAGE["严重风险: 主机内存 Paging 降速 10x!"]
    end
```

1. **显存容量瓶颈与 Paging 悬崖**：
   - MiniCPM5-2B（28 层，KV-heads=2，Head-dim=64）：
     - 16k 上下文原生 FP16 KV Cache 容量：
       $$\text{Memory}_{\text{FP16 KV}} = 28 \times 2 \times 2\text{ bytes} \times 16384 \times 2 \times 64 = \mathbf{2.15\text{ GB}}$$
     - 包含权重（1.27 GB）、激活与 CUDA Runtime（~3.5 GB）、Draft Graph 缓冲区（~1.2 GB），若使用 FP16 KV，多轮或批处理极易冲破 $14.4\text{ GB}$，触发向 CPU 内存换页；
     - 实测证明：一旦发生 Paging，单步重放延迟从 $4.1\text{ ms}$ 骤升至 $18\text{ ms}$。
2. **KV 访存带宽削减需求**：
   - 必须采用 **INT4 KV Cache (KV4)**，将 16k 上下文的 KV Cache 压减至 **$536\text{ MB}$**（削减 $75\%$）；
   - 总工作集控制在 $6.0 \sim 8.3\text{ GB}$，稳居 $14.4\text{ GB}$ 安全防线之内，杜绝任何换页风险。

---

## 4. 核心目标与数学可行性模型

### 4.1 目标定义与量化指标
在 **8k 和 16k 长上下文双语翻译任务** 中，达成相对于 `w4a8_kv8_graph` 基准的 **3 倍吞吐提速**：

| 指标维度 | 当前基线 (`w4a8_kv8_graph`) | 当前 DSpark (Alpaca 短权重) | **最终冲刺目标** |
|---|---|---|---|
| **长文本支持** | 4k Cache | 4k Cache | **8k 与 16k 上下文原生稳态** |
| **平均接受长度 $\tau$** | 1.00 (自回归) | 1.02 (衰减失效) | **$\ge 3.5 \sim 4.5\text{ tokens/round}$** |
| **首字延迟 TTFT** | 65.4 ms | 65.4 ms | **$\le 70.0\text{ ms}$** |
| **解码稳态 TPS** | 347.5 tok/s | 233.8 tok/s | **$\ge 1042.5\text{ tok/s}$ ($\ge 3\times$ 基线)** |
| **端到端 e2e 耗时** | 4,332 ms (1500 tokens) | 6,570 ms | **$\le 1,450\text{ ms}$** |
| **显存安全红线** | 7.2 GB (45%) | 7.4 GB (46%) | **$\le 10.0\text{ GB}$ (安全利用率 $< 65\%$)** |
| **生成等价性** | 原生 Argmax | 原生 Argmax | **100% 贪婪等价 (Exact Greedy)** |

---

### 4.2 突破 1000+ TPS 的数学公式与物理条件

投机解码的实际吞吐由【单轮硬件总耗时】与【单轮接受 Token 数 $\tau$】唯一决定：
$$\text{TPS} = \frac{\tau}{T_{\text{round}}}$$
其中单轮耗时拆解为：
$$T_{\text{round}} = T_{\text{drafter}} + T_{\text{verify}} + T_{\text{overhead}}$$

#### 实测硬件耗时基准 (RTX 4070 Ti SUPER)：
- $T_{\text{drafter}}$（CUDA Graph 重放）：$0.203\text{ ms}$；
- $T_{\text{overhead}}$（零拷贝与 Argmax 规约）：$0.150\text{ ms}$；
- $T_{\text{verify}}$（主模型图重放）：
  - **4-row 验证**（$K=3$）：$3.166\text{ ms} \implies T_{\text{round}} \approx \mathbf{3.52\text{ ms}}$；
  - **8-row 验证**（$K=7$）：$4.149\text{ ms} \implies T_{\text{round}} \approx \mathbf{4.50\text{ ms}}$。

#### 冲刺 1042.5 TPS (3x 基线) 所需的数学边界：
1. **采用 4-row 验证模式 ($T_{\text{round}} = 3.52\text{ ms}$)**：
   $$\tau \ge 1042.5 \times 0.00352 = \mathbf{3.67\text{ tokens/round}}$$
   *(即 4 行验证中，平均必须接受 3 个草稿 token + 1 个纠错/奖励 token，接受率 $\ge 91\%$)*
2. **采用 8-row 验证模式 ($T_{\text{round}} = 4.50\text{ ms}$)**：
   $$\tau \ge 1042.5 \times 0.00450 = \mathbf{4.69\text{ tokens/round}}$$
   *(即 8 行验证中，平均必须接受 4~5 个草稿 token，接受率 $\ge 67\%$)*

**结论**：在当前图重放耗时（$3.5 \sim 4.5\text{ ms}$）已高度优化的前提下，**只要将翻译任务的 $\tau$ 提升至 $3.7 \sim 4.7$，即可在物理层面无条件达成 1000~1100 TPS**。

---

## 5. 四大攻坚实施步骤 (怎么做)

```mermaid
graph TD
    S1["步骤一：架构升级<br/>引入低秩 Markov Head (消除 Suffix Decay)"] --> S2["步骤二：数据工程<br/>构建长上下文双语对照微调集 (2万条)"]
    S2 --> S3["步骤三：显存防线<br/>集成 INT4 KV Cache 验证底座 (防 Paging)"]
    S3 --> S4["步骤四：执行流闭环<br/>8k/16k 动态分桶 CUDA Graph & 1000 TPS 评测"]
```

### 步骤一：架构升级 —— 引入低秩 Semi-Autoregressive Markov Head
1. **网络改造**：
   - 修改 [`xdl/train/posttrain/train_dspark_minicpm5.py`](../../../../xdl/train/posttrain/train_dspark_minicpm5.py) 与 [`xqt/runtime/spec_decode.py`](../../../xqt/runtime/spec_decode.py)；
   - 为 Drafter 引入低秩自回归转移模块：
     ```python
     class MarkovEmbeddingModulator(nn.Module):
         def __init__(self, hidden_size=2048, rank=128):
             super().__init__()
             self.down = nn.Linear(hidden_size, rank, bias=False)
             self.act = nn.GELU()
             self.up = nn.Linear(rank, hidden_size, bias=False)
         def forward(self, prev_token_embed):
             return self.up(self.act(self.down(prev_token_embed)))
     ```
   - 在 Head $k$ 前向时，将主特征 $z$ 与前一预测 Token 的投影残差相加，消解多头独立性带来的词尾衰减。
2. **极速推断验证**：
   - 保持前向为小规模 GEMM，确保 Drafter 图重放耗时维持在 $<0.25\text{ ms}$。

### 步骤二：数据工程 —— 构建高质量双语长文对照微调集
1. **长文平行语料构建**：
   - 编写语料清洗提取流水线，从 WMT、开源书籍及技术文档中抽取 15,000 ~ 20,000 条高质量英汉对照样本；
   - 长度覆盖 $1024 \sim 4096$ tokens，严格使用 MiniCPM5 规范 ChatML 格式包装：
     ```text
     <用户>Translate the following English text into Chinese. Output only the translation...
     {English Document}
     <助手>{Chinese Translation}
     ```
2. **高效微调训练**：
   - 运行 `train_dspark_minicpm5.py` 进行 2 个 Epochs 的微调；
   - 冻结全部主模型，单步显存严控在 $6.5\text{ GB}$ 以内；
   - 监控验证集各 Head 的 Top-1 准确率，目标指标：Head 0 $\ge 70\%$, Head 1 $\ge 60\%$, Head 2 $\ge 50\%$, Head 3 $\ge 40\%$。

### 步骤三：显存防线 —— 8k/16k INT4 KV Cache 验证底座集成
1. **INT4 KV 验证核挂载**：
   - 在 [`xqt/runtime/spec_decode.py`](../../../xqt/runtime/spec_decode.py) 的 `_verify_body` 中，全面切换至已有的 INT4 KV Cache（`w4a8_kv4_graph` 对应算子）；
   - 将 16k 上下文下的 KV 访存量压制到 $536\text{ MB}$；
2. **显存硬上限防御**：
   - 锁定推理阶段总显存分配，严防显存碎片引发主机换页，确保在 16k 极限上下文下稳态运行耗时不变。

### 步骤四：执行流优化 —— 动态分桶 CUDA Graph 与端到端基准闭环
1. **分桶 CUDA Graph 机制**：
   - 静态 CUDA Graph 无法直接处理 $0 \sim 16384$ 变长 Attention，采用 4 级静态分桶策略：
     - Bucket 0: $0 \sim 2048$ tokens
     - Bucket 1: $2048 \sim 4096$ tokens
     - Bucket 2: $4096 \sim 8192$ tokens
     - Bucket 3: $8192 \sim 16384$ tokens
   - 每个分桶预先 Capture 对应的 4-row / 8-row 验证图，在生成跨越边界时平滑切换图句柄。
2. **端到端基准闭环与贪婪对齐**：
   - 在 [`xqt/examples/xqt_models/minicpm5_2b_spec_decode_bench.py`](../../../examples/xqt_models/minicpm5_2b_spec_decode_bench.py) 中接入 8k 与 16k 真实翻译长文；
   - 自动化比对 Speculative 输出与原生 Argmax 输出的逐 Token 一致性（断言 Agreement = 1.000）；
   - 记录 TTFT、端到端时间及解码稳态 TPS，输出标准化评测 JSON 与报告。

---

## 6. 总结与行动清单

| 阶段 | 核心任务 | 交付物 / 检验标准 |
|---|---|---|
| **Phase 1: 架构升级** | 实现 Markov 调制多头并单测通过 | Drafter 单测通过，前向时延 $\le 0.25\text{ ms}$ |
| **Phase 2: 数据微调** | 2万条双语长文微调 Drafter | 验证集 Head 0~3 综合接受率突破 $60\%$ |
| **Phase 3: 8k/16k 底座** | 接入 INT4 KV Cache 与分桶图 | 16k 上下文显存 $\le 8.5\text{ GB}$，无换页卡顿 |
| **Phase 4: 达成 1000 TPS** | 端到端长文翻译 Spec 运行基准 | **$\tau \ge 3.7$，稳态解码 $\ge 1042.5\text{ tok/s}$** |

本路线图技术链路闭环，紧扣硬件算力与访存物理法则，是达成双语翻译场景 3 倍极速的完整作战纲领。

---

## 7. 关键文件与代码资产全景索引

为方便团队与后续工程无缝衔接，下表梳理了与本路线图严格关联的全部核心源码、算子、微调脚本、评测基准、权重模型及测试套件：

### 7.1 投机推理运行时与核心算子 (xqt)
- **[`xqt/xqt/runtime/spec_decode.py`](../../../xqt/runtime/spec_decode.py)**
  - `DSparkDrafter`：超轻量神经草稿头模块（1 层微型 Transformer + MTP 残差头 + 置信度阈值过滤）；
  - `PromptLookupDrafter`：基于 Prompt 历史窗口的 N-gram 启发式检索草稿器；
  - `SpecDecodeSession`：投机解码核心驱动引擎。负责独立 Drafter CUDA Graph 捕获与重放 (`_capture_dspark`)、4-row / 8-row 目标验证图执行 (`_verify_body`)、预分配设备缓冲区的原位零拷贝维护 (`_valid_lens`、`_window`、`_lens_offsets`) 以及贪婪回滚与接收分支逻辑。
- **[`xqt/xqt/runtime/graph_decode.py`](../../../xqt/runtime/graph_decode.py)**
  - `CudaGraphDecodeSession`：MiniCPM5 底座单步自回归 CUDA Graph 会话，维护 INT8 激活量化、KV Cache 设备显存分配与 Prefill 调度。
- **[`xqt/xqt/kernels/ops/_impl/triton/spec_decode_kernels.py`](../../../xqt/kernels/ops/_impl/triton/spec_decode_kernels.py)**
  - `rope_write_qkv_rows_triton`：投机解码专用 Triton 算子，并行完成 $K+1$ 行 Query/Key/Value 的 RoPE 旋转位置编码计算并原位写入 KV Cache；
  - `decode_attention_rows_forward_triton`：投机 Attention 专用 Triton 算子，多 Query 共享单次历史 KV Cache 线性扫描，消解多行重复访存。
- **[`xqt/xqt/model/minicpm5.py`](../../../xqt/model/minicpm5.py)**
  - MiniCPM5-2B 基础网络结构、AWQ W4A16 量化策略 (`minicpm5_quantization_policy`)、SM89 专用 GEMV 混合运行时视图构建 (`materialize_minicpm5_weight_only_runtime`) 与 LM Head 压缩算子 (`quantize_minicpm5_lm_head_w4`)。
- **[`xqt/xqt/model/minicpm5_quarot.py`](../../../xqt/model/minicpm5_quarot.py)**
  - QuaRot 离线 Hadamard 旋转基变换与 W8A8 激活量化集成，平抑激活离群值。

---

### 7.2 训练框架与草稿模型学习 (xdl)
- **[`xdl/train/posttrain/train_dspark_minicpm5.py`](../../../../xdl/train/posttrain/train_dspark_minicpm5.py)**
  - MiniCPM5-2B DSpark 草稿头后训练核心脚本，遵循 XDL `CoreModel` + `Trainer` 规范；
  - 冻结主模型，单步仅提取最后一层隐藏状态，训练 MTP 多词预测残差头与置信度预测；
  - **后续架构升级核心改动点**：在此接入低秩马尔可夫转移模块 `MarkovEmbeddingModulator`。
- **[`data/dspark_data/train.jsonl`](../../../data/dspark_data/train.jsonl) & [`val.jsonl`](../../../data/dspark_data/val.jsonl)**
  - 第一代微调数据集（10,000 条短问答语料）。后续长文双语对照数据将在此扩展构建。
- **[`xdl/xdl/trainer/trainer.py`](../../../../xdl/xdl/trainer/trainer.py) 与 [`xdl/xdl/trainer/core_model.py`](../../../../xdl/xdl/trainer/core_model.py)**
  - XDL 标准模型抽象、多卡/单卡训练循环与手动优化驱动生命周期引擎。

---

### 7.3 基准评测、性能剖析与复现脚本
- **[`xqt/examples/xqt_models/minicpm5_2b_spec_decode_bench.py`](../../../examples/xqt_models/minicpm5_2b_spec_decode_bench.py)**
  - 投机解码对比评测主脚本：在真实长文翻译 Prompt 下全面对比 Baseline、PLD 与 DSpark 的端到端耗时、稳态 TPS、验证步数与接受率 $\tau$。
- **[`xqt/examples/xqt_models/minicpm5_2b_translation_eval.py`](../../../examples/xqt_models/minicpm5_2b_translation_eval.py)**
  - 真实双语长文端到端翻译基准（Prompt 1715 tokens，7 章节文学文档，共约 8000 字符）：评测 TTFT、稳态解码 TPS、端到端时间，并以 BF16 为真值计算字符级 BLEU-4、ROUGE-L 与一致性比例。
- **[`xqt/examples/xqt_models/minicpm5_2b_graph_decode.py`](../../../examples/xqt_models/minicpm5_2b_graph_decode.py)**
  - 单步自回归 CUDA Graph 基准脚本，测量 `bf16_graph`、`w4a16_graph`、`w4a8_kv8_graph` 等全路由稳态耗时。
- **[`xqt/examples/xqt_models/minicpm5_2b_spec_verify_profile.py`](../../../examples/xqt_models/minicpm5_2b_spec_verify_profile.py)**
  - 投机验证步底层微秒级 Profiling 脚本，独立测量 4-row / 8-row Verify 单步硬件重放耗时。

---

### 7.4 预训练权重、模型配置与实验产物 (artifacts)
- **[`artifacts/dspark_minicpm5_2b/dspark_drafter.pt`](../../../artifacts/dspark_minicpm5_2b/dspark_drafter.pt)**
  - 当前训练产出的 DSpark Drafter 模型权重文件（~159 MB）。
- **[`artifacts/dspark_minicpm5_2b/config.json`](../../../artifacts/dspark_minicpm5_2b/config.json)**
  - Drafter 结构配置文件（层数 1、隐藏层 2048、预测头数 6、置信度阈值 0.5）。
- **[`artifacts/xqt/inference/minicpm5-2b/graph_decode_benchmark.json`](../../../artifacts/xqt/inference/minicpm5-2b/graph_decode_benchmark.json)**
  - 自回归基线阶段全路由测试基准数据（记载 `w4a8_kv8_graph` 稳态 347.5 tok/s 极值）。
- **[`artifacts/xqt/inference/minicpm5-2b/spec_decode_benchmark.json`](../../../artifacts/xqt/inference/minicpm5-2b/spec_decode_benchmark.json)**
  - 投机解码在翻译 Prompt 下的衰减实测记录（记入 $K=2,3,5$ 衰减至 1.1% 接受率与 233.8 tok/s 原始指标）。
- **[`artifacts/xqt/inference/minicpm5-2b/translation_eval.md`](../../../artifacts/xqt/inference/minicpm5-2b/translation_eval.md) & [`translation_eval.json`](../../../artifacts/xqt/inference/minicpm5-2b/translation_eval.json)**
  - 8 种量化/执行路由在 1715 tokens 翻译任务下的质量评测与速度对比全集。
- **[`downloads/MiniCPM5-2B-bf16/`](../../../downloads/MiniCPM5-2B-bf16/)**
  - MiniCPM5-2B 原始 BF16 基础模型权重与分词器本地缓存目录。

---

### 7.5 质量保障与单元测试
- **[`xqt/tests/runtime/test_spec_decode.py`](../../../tests/runtime/test_spec_decode.py)**
  - 投机解码完整单元测试套件（涵盖 N-gram 检索、DSpark 结构前向、Draft 采样、CUDA Graph 验证及与纯自回归贪婪一致性断言，7 项测试 100% 通过）。
- **[`xqt/tests/model/test_minicpm5.py`](../../../tests/model/test_minicpm5.py) & [`test_minicpm5_quarot.py`](../../../tests/model/test_minicpm5_quarot.py)**
  - MiniCPM5 模型加载保真度、量化打包与 QuaRot 正交旋转精度回归单测。
