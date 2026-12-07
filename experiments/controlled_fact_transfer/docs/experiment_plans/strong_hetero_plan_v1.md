# 强异构实验方案（第一版 / MVP）

## 目录

- [1. 实验目标](https://www.doubao.cn)

- [2. 总体设定](https://www.doubao.cn)

    - [2.1 发送端与接收端模型](https://www.doubao.cn)

    - [2.2 任务与数据集](https://www.doubao.cn)

    - [2.3 本次实验采用的消息定义](https://www.doubao.cn)

- [3. 数据预处理方案](https://www.doubao.cn)

    - [3.1 原始字段到训练样本字段](https://www.doubao.cn)

    - [3.2 文本拼接规则](https://www.doubao.cn)

    - [3.3 样本过滤规则](https://www.doubao.cn)

    - [3.4 答案统一格式](https://www.doubao.cn)

    - [3.5 长度控制](https://www.doubao.cn)

- [4. Teacher / Student 路径定义](https://www.doubao.cn)

    - [4.1 Teacher 路径](https://www.doubao.cn)

    - [4.2 Student 路径](https://www.doubao.cn)

- [5. 发送端算法流程（固定版）](https://www.doubao.cn)

    - [5.1 输入模板](https://www.doubao.cn)

    - [5.2 标准前向与 cache 提取](https://www.doubao.cn)

    - [5.3 固定选层](https://www.doubao.cn)

    - [5.4 只取 context 对应 token 的 V-cache](https://www.doubao.cn)

    - [5.5 Packet Encoder 结构](https://www.doubao.cn)

- [6. 接收端算法流程（固定版）](https://www.doubao.cn)

    - [6.1 接收端输入](https://www.doubao.cn)

    - [6.2 固定注入层](https://www.doubao.cn)

    - [6.3 Memory Adapter 结构](https://www.doubao.cn)

- [7. 训练目标与损失函数](https://www.doubao.cn)

    - [7.1 可训练参数](https://www.doubao.cn)

    - [7.2 损失函数设计](https://www.doubao.cn)

- [8. 训练流程](https://www.doubao.cn)

- [9. 固定超参数](https://www.doubao.cn)

- [10. 评测方案](https://www.doubao.cn)

    - [10.1 对比对象](https://www.doubao.cn)

    - [10.2 指标](https://www.doubao.cn)

- [11. 成功标准](https://www.doubao.cn)

- [12. 本次实验明确不做的内容](https://www.doubao.cn)

- [13. 本次实验的预期产出](https://www.doubao.cn)

- [14. 附：固定参数总表](https://www.doubao.cn)

---

# 1. 实验目标

本次强异构实验第一版的目标不是追求最终最好结果，而是验证以下核心命题是否成立：

> 在 sender 和 receiver 的模型家族、内部结构风格和位置机制差异更大的情况下，发送端通过内部 V-cache 压缩得到固定预算 packet，再由接收端通过中间层 memory bus 读取，是否仍然能够在不直接传递全文文本的前提下，保留足够的答题能力。
> 
> 

因此，本次实验优先追求的是：

1. 跑通强异构条件下的完整训练链路；

2. 验证 packet 通信是否明显优于“不通信”；

3. 验证 packet 通信是否能够逼近“直接文本通信 teacher”；

4. 为后续更强分析（预算扫描、长度扩展、更多任务）打基础。

---

# 2. 总体设定

## 2.1 发送端与接收端模型

### 发送端模型 A

- **模型：Meta Llama 3.1 8B**

- 用途：处理 `question + context`，提取若干层的 V-cache，并经过发送端轻量模块压缩为 packet。

- 角色：**发送端 / sender**

### 接收端模型 B

- **模型：MPT-7B**

- 用途：只接收 `question` 作为 token 输入，并在中间层通过 memory adapter 读取 packet，输出最终答案。

- 角色：**接收端 / receiver**

### 选择这组模型的原因

1. 两者差异显著，能体现强异构设置；

2. sender 仍采用主流 Llama 系列，工程生态更成熟；

3. receiver 采用 MPT-7B，适合作为强异构接收端验证 packet 通信是否成立。

---

## 2.2 任务与数据集

### 数据集

- **Qasper**

- 任务类型：长文档问答（scientific paper QA）

### 选择 Qasper 的原因

1. 天然提供长消息；

2. 非常适合 sender 先处理长文档、再向 receiver 通信的设定；

3. 可直接作为第一次强异构实验的主任务；

4. 使用标准 benchmark，便于后续继续扩展。

---

## 2.3 本次实验采用的消息定义

本次实验采用 **方案 B**：

- **`m = context`**

- 即要传递的消息不是 sender 额外生成的一段 explanation，而是数据集中原本就存在的论文全文（更准确地说，是经过文本化和长度控制后的 long context）。

对于每条问答样本：

- `question`：问题

- `context`：论文全文（预处理后）

- `answer`：标准答案

则：

- 发送端输入：`question + context`

- 接收端原始输入：`question`

- 待通信消息：`m = context`

---

# 3. 数据预处理方案

## 3.1 原始字段到训练样本字段

每条样本最终统一为如下格式：

```json
{
  "id": "...",
  "question": "...",
  "context": "...",
  "answer": "..."
}
```

---

## 3.2 文本拼接规则

Qasper 原始 `full_text` 是结构化字段，因此需要先将其转换为可直接输入模型的长文本。

### 拼接顺序

1. `Title: {title}`

2. `Abstract: {abstract}`

3. 对每个 section：
        

    - `Section: {section_name}`

    - 依次拼接该 section 下的 paragraphs

### 拼接后文本示例

```text
Title: ...
Abstract: ...
Section: Introduction
...
Section: Method
...
Section: Experiment
...
```

---

## 3.3 样本过滤规则

删除以下样本：

1. `full_text` 为空；

2. 拼接后的 `context` 为空或异常短；

3. `answer` 为空；

4. 明显损坏或字段缺失严重的样本。

### 第一轮可选额外过滤

如果 evidence 明显依赖 figure/table，可先跳过该样本，避免第一次强异构实验被非文本信息干扰。

---

## 3.4 答案统一格式

将所有答案统一转成文本形式：

- yes → `"yes"`

- no → `"no"`

- unanswerable → `"unanswerable"`

- free-form answer → 原始答案字符串

这样可以将本次实验统一建模为**生成式 QA**。

---

## 3.5 长度控制

为了适配第一次强异构实验的算力和训练稳定性，固定最大长度如下：

- **sender 最大输入长度：4096 token**

- **teacher 路径接收端最大输入长度：4096 token**

### 裁剪规则

1. 优先保留 `title + abstract`

2. 再按 section 原顺序拼接正文

3. 超过最大长度后截断

> 本次实验不引入复杂的 paragraph 检索或 evidence 重排，先采用简单规则式裁剪。
> 
> 

---

# 4. Teacher / Student 路径定义

## 4.1 Teacher 路径

Teacher 表示“如果接收端直接得到全文文本消息，它能做到什么效果”。

### 输入

接收端 B 输入：

- `question + context`

### 输出

- teacher logits

- 或 teacher 在 gold answer 位置上的目标分布

### 说明

Teacher 路径中：

- **不需要 sender A 参与**

- 它只是文本通信的上界路径

---

## 4.2 Student 路径

Student 表示“接收端不再直接看到长文本，而只看到 question + packet”。

### 流程

1. sender A 读取 `question + context`

2. 正常走一遍 decoder-only transformer 前向

3. 从指定层提取与 `context` 对应 token 的 V-cache

4. 发送端轻量模块将这些 V-cache 压缩为固定预算 packet `Z`

5. receiver B 仅输入 `question`

6. receiver B 在中间层通过 memory adapter 读取 `Z`

7. 输出最终答案分布 / 文本

---

# 5. 发送端算法流程（固定版）

## 5.1 输入模板

本次实验统一使用如下模板：

```text
Read the following scientific paper and answer the question.

Question:
{question}

Document:
{context}
```

---

## 5.2 标准前向与 cache 提取

这一步不是额外的 encoder，也不是特殊前处理，而是：

> 让 Llama 3.1 8B 像普通处理 prompt 一样，完整走一遍 decoder-only transformer 前向。
> 
> 

即：

1. tokenize `question + context`

2. embedding

3. 逐层 transformer block 前向

4. 在指定层获得 V-cache

---

## 5.3 固定选层

本次实验中，发送端初始默认取 **4 个中后层** 的 V-cache：

- **第 18 层**

- **第 22 层**

- **第 26 层**

- **第 30 层**

### 选层理由

1. 避免太早层的词法/局部特征；

2. 避免最后层过度贴近输出头；

3. 中后层更适合作为内容语义载体。

> 如果工程实现中发现显存或效果不稳，可在这组层附近做小范围调整，但本次实验主线先固定为这一组。
> 
> 

---

## 5.4 只取 context 对应 token 的 V-cache

虽然 sender 输入是 `question + context`，但本次实验只提取：

> **`context`** ** 对应 token 的 V-cache**
> 
> 

也就是说：

- `question` 负责条件化 sender 对文档的理解；

- 真正进入 packet encoder 的，是消息 `m = context` 对应 token 的表示。

---

## 5.5 Packet Encoder 结构

### 固定设定

- 只使用 **V-cache**

- 不使用 K

- 不使用 hidden states

- 不做 token importance 筛选

- 不做 K 辅助筛选

- 直接对 `context` 的 V-cache 做 pooling

### 补充说明

本次实验不引入 token importance 和 K 辅助筛选，是为了优先验证“V-cache → packet → receiver memory bus”这条主链路本身是否成立，避免因额外筛选模块引入不必要变量。

### Step 1：reshape

对每层的 V-cache：

 $V_A^{(l)} \in \mathbb{R}^{n \times h_l \times d_{head,l}}$ 

reshape 成：

 $X^{(l)} \in \mathbb{R}^{n \times d_l}$ 

其中：

 $d_l = h_l \cdot d_{head,l}$ 

### Step 2：投影到统一维度

固定：

- **`d_p = 1024`**

即：

 $X'^{(l)} = X^{(l)} W_x^{(l)} \in \mathbb{R}^{n \times 1024}$ 

### Step 3：learnable query pooling

固定 packet 长度：

- **`M = 32`**

使用：

 $Q \in \mathbb{R}^{32 \times 1024}$ 

作为 32 个 learnable queries，对每层 `X'^{(l)}` 做 cross-attention pooling，得到：

 $Z^{(l)} \in \mathbb{R}^{32 \times d_Z}$ 

### Step 4：packet 输出维度

固定：

- **`d_Z = d_B`**

也就是与接收端 hidden size 对齐。

### Step 5：跨层融合

固定使用：

- **可学习标量门控加权和**

即：

 $Z = \sum_{l \in \mathcal{L}_A} \alpha_l Z^{(l)}$ 

其中：

- `alpha_l` 为 4 个层权重；

- 使用 softmax 归一化。

最终得到：

 $Z \in \mathbb{R}^{32 \times d_B}$ 

---

# 6. 接收端算法流程（固定版）

## 6.1 接收端输入

接收端本次实验只输入：

```text
Question:
{question}
```

即：

- **不再输入 context**

- 只保留 `question` 作为 token 流输入

---

## 6.2 固定注入层

本次实验默认在 MPT-7B 的 **4 个中间层** 注入 packet，初始设定为：

- **第 8 层**

- **第 12 层**

- **第 16 层**

- **第 20 层**

### 选层理由

1. 太早层容易扰动底层表示；

2. 太晚层影响后续推理空间不足；

3. 中间层更适合作为 external memory 的读取位置。

---

## 6.3 Memory Adapter 结构

对每个注入层  $l$ ：

### 生成 memory K/V

 $K_Z^{(l)} = ZW_K^{(l)}, \quad V_Z^{(l)} = ZW_V^{(l)}$ 

### 当前层 query 读取 packet

 $\Delta H_{mem}^{(l)} = \text{CrossAttn}(Q_B^{(l)}, K_Z^{(l)}, V_Z^{(l)})$ 

### 残差注入

 $H_B^{(l+1)} = H_B^{(l)} + \Delta H_{self}^{(l)} + g^{(l)} \Delta H_{mem}^{(l)}$ 

其中：

- `g^{(l)}` 是本次实验中每层一个**可学习标量门控**

---

# 7. 训练目标与损失函数

## 7.1 可训练参数

### 冻结参数

- sender A 主体参数

- receiver B 主体参数

### 只训练以下轻量模块参数

#### 发送端

- `W_x^{(l)}`

- learnable queries `Q`

- `W_z^{(l)}`

- 跨层融合权重 `alpha_l`

#### 接收端

- `W_K^{(l)}`

- `W_V^{(l)}`

- `g^{(l)}`

---

## 7.2 损失函数设计

本次实验初始采用：

 $\mathcal{L} = \mathcal{L}_{KD} + 0.5 \mathcal{L}_{CE}$ 

若训练不稳定，再在 dev 上对 KD / CE 权重做小范围微调。

### KD loss

teacher 路径：

- receiver 直接看 `question + context`

student 路径：

- receiver 看`question + packet`

在 gold answer 输出位置，对 student 和 teacher 的分布做 KL 蒸馏：

 $\mathcal{L}_{KD} = \frac{1}{L}\sum_{t=1}^{L} KL(p_T^{(t)} \parallel p_S^{(t)})$ 

### CE loss

同时对 student 输出答案使用标准 token-level cross entropy：

 $\mathcal{L}_{CE}$ 

### 固定超参数

- temperature `T = 2.0`

- 初始权重比例 `KD : CE = 1.0 : 0.5`

---

# 8. 训练流程

## Step 0：准备数据

- 下载并预处理 Qasper

- 构造 `(question, context, answer)` 三元组

- 划分 train / dev / test

## Step 1：缓存 teacher 输出

对 train / dev 样本，让接收端 MPT-7B 直接看：

- `question + context`

缓存：

- 第一次实验中，默认缓存 teacher 在 gold answer 位置上的 top-k logits；

- teacher 最终答案文本可选缓存用于调试和分析。

> 本次实验不缓存完整 vocabulary logits，以节省磁盘。
> 
> 

## Step 2：student 前向

对每个 batch：

1. sender A 读取 `question + context`

2. 提取第 18 / 22 / 26 / 30 层中 `context` token 的 V-cache

3. sender packet encoder 压缩得到 `Z`

4. receiver B 只读取 `question`

5. 在第 8 / 12 / 16 / 20 层通过 memory adapter 读取 `Z`

6. 输出答案分布

## Step 3：反向传播

- 计算 `KD + CE`

- 更新轻量模块参数

---

# 9. 固定超参数

## 优化器

- **AdamW**

## 学习率

- **1e-4**

## Weight Decay

- **0.01**

## Batch Size

- 先用 **1 或 2**

- 再通过 gradient accumulation 等效扩到 **8**

## Epoch

- 第一次正式训练先跑**3 epoch**，主要观察 loss 下降趋势和 dev 表现；如果训练尚未收敛，再决定是否增加 epoch。

## Warmup Ratio

- **0.05**

## Mixed Precision

- **bf16 / fp16**

## Checkpoint

- 每隔固定 steps 保存

- 只保留最近 3 个 checkpoint

---

# 10. 评测方案

## 10.1 对比对象

本次实验只比较 3 条路径：

### Baseline 1：No Communication

- receiver 只看 `question`

- 不接收任何额外信息

### Baseline 2：Text Communication Teacher

- receiver 看 `question + context`

### Ours：Packet Communication Student

- sender 读 `question + context`

- receiver 看 `question + packet`

---

## 10.2 指标

### 主指标

- **Token-level F1**（按 Qasper 标准）

### 辅助指标

- teacher 与 student 的性能差距

- packet 长度 `M = 32`

- 文本通信长度 vs packet 长度

> 本次实验主要验证任务有效性与固定预算通信是否可行，因此暂不把 wall-clock latency 作为主结论，只记录通信长度与基础运行时间作为辅助观察。
> 
> 

---

# 11. 成功标准

如果本次实验满足以下条件，则视为成功跑通第一轮：

1. 训练 loss 能稳定下降；

2. student 明显优于 no-communication baseline；

3. student 能逼近 text teacher 的一部分效果；

4. packet 长度固定为 32 时，仍能保留较明显的任务信息；

5. 整条 teacher-student 链路可以稳定训练和复现。

---

# 12. 本次实验明确不做的内容

为了聚焦最小闭环，本次实验暂时不做：

- 不做新的 sender 替换；

- 不换任务，仍然使用 Qasper；

- 不做 GSM8K；

- 不做 ALFWorld；

- 不做 token importance 筛选；

- 不做 K 辅助筛选；

- 不做 hidden-state 对比；

- 不做回退机制；

- 不做多发送端拓扑；

- 不做与 C2C / shared-space alignment 的严格复现比较。

---

# 13. 本次实验的预期产出

本次实验最终希望得到的不是“最终论文结论”，而是一个明确的中间结论：

> 在强异构长文档问答任务上，使用 Llama 3.1 8B 作为发送端、MPT-7B 作为接收端，通过发送端 V-cache 压缩和接收端 memory bus 注入，确实可以在不直接传递全文文本的前提下，将长消息压缩成固定预算 packet，并让强异构接收端保留一定的任务能力。
> 
> 

如果这一点成立，就说明后续扩展到：

- 更多强异构组合；

- 更复杂任务（如 GSM8K / 多跳 QA）；

- 更完整分析（预算扫描、长度扩展、载体消融）

都是有意义的。

---

# 14. 附：固定参数总表

|模块|固定设定（初始默认）|
|---|---|
|Sender 模型|Llama 3.1 8B|
|Receiver 模型|MPT-7B|
|数据集|Qasper|
|消息定义|方案 B：`m = context`|
|Sender 输入|`question + context`|
|Receiver 输入|`question`|
|Sender 取层|初始 18 / 22 / 26 / 30|
|Receiver 注入层|初始 8 / 12 / 16 / 20|
|使用表示|只用 V-cache|
|Packet 长度 M|32|
|中间投影维度 d_p|1024|
|Packet 输出维度 d_Z|`d_B`|
|跨层融合|softmax 标量加权和|
|注入方式|memory adapter + cross-attention|
|门控|每层一个可学习标量|
|损失函数||
> （注：文档部分内容可能由 AI 生成）