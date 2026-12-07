# 强异构最终版方案（低秩轻量化版）


## —— 基于 V\-cache 主源、K 辅助选择与低秩跨层融合的固定预算通信框架

---

# 1\. 方法目标与核心思想

## 1\.1 问题设定

考虑一个由发送端模型 \(A\) 与接收端模型 \(B\) 组成的异构双智能体系统。

给定问题 \(q\) 与长上下文 \(c\)，发送端 \(A\) 需要先读取 \(\(q,c\)\)，从内部表示中提取一组固定预算的通信消息，并发送给接收端 \(B\)。

接收端 \(B\) 不再重新读取完整长文本上下文，而是仅基于：

- 问题 \(q\)

- 发送端传来的固定预算消息 \(M\)

进行后续推理与作答。

目标是同时满足：

1. **支持强异构通信**：发送端与接收端可来自不同模型家族、不同 hidden size、不同 RoPE/attention 机制

2. **固定预算通信**：通信成本不随原始上下文长度线性增长

3. **尽量保留任务性能**：在远低于文本通信成本下尽可能接近文本通信 teacher 的效果

---

## 1\.2 总体思想

本方案采用如下基本原则：

### （1）V\-cache 作为主消息源

发送端不直接传文本，不以 hidden state 为主，而以多层 **V\-cache** 作为主要消息载体。

原因在于：

- V 更接近“内容载体”

- 相比直接复用同构 KV，V 作为内容源更适合在强异构场景下进行映射与重组

### （2）K\-cache 只作为辅助信号

K 不直接作为发送的主内容，而主要用于：

- **辅助选 Token**：判断哪些 V 更值得保留

- **辅助层重估**：判断哪些层的 V 更适合作为通信源

- **功能去冗余**：删除在“可寻址功能”上重复的 token

### （3）先融合层，再压成 packet

本方案不采用“每层先各自压 packet 再融合”的初级做法，而采用：

> **先做 token 选择 → 再做层重估 → 再在 token 级别融合多层 V → 最后压成固定预算 packet**
> 
> 

这样做的原因是：

- 融合发生在更细粒度信息层面

- 避免不同层 packet slot 的隐式对齐假设

- 更适合强异构场景

### （4）低秩分解实现轻量化

为避免完整投影矩阵带来过多参数，本方案将多处线性映射写成**低秩形式**，以在小数据规模下提高训练稳定性、降低过拟合风险。

---

# 2\. 总体流程

给定发送端层集合总深度为 $L_A$，接收端层深度为 $L_B$。

方法整体分为如下五步：

---

## Step 1\. 粗候选层约束

在发送端中只保留中层到中高层作为候选发送层集合：

$\mathcal L_{\text{cand}} = \{\ell \mid \lfloor 0.35L_A \rfloor \le \ell \le \lfloor 0.8L_A \rfloor\}$

若该区间层数过多，则可均匀采样得到 \(K\) 个候选层：

$\mathcal L_{\text{cand}}=\{\ell_1,\ell_2,\dots,\ell_K\}$

---

## Step 2\. 跨候选层联合 Token 选择

在候选层上对每个 context token 计算：

- V 内容强度

- K 的 query relevance

- V 的局部冗余惩罚

然后跨层聚合，配合：

- 分段覆盖式预选

- 全局补齐

- K\-based 去冗余

最终得到保留 token 集合：

$\mathcal T^\star = \{t_1,\dots,t_{T_{\text{sel}}}\}$

---

## Step 3\. 基于已选 Token 的层权重重估

只在 \($\mathcal T^\star$\) 上，对每个候选层重新评估：

- V 强度

- K 强度

- K dispersion

得到层权重：

$\beta_{\ell},\qquad \ell\in\mathcal L_{\text{cand}}$

---

## Step 4\. 低秩跨层融合

对每个保留 token，在所有候选层上取对应 V，先用低秩投影映射到统一空间，再按 \($\beta_\ell$\) 融合：

$z_t = \sum_{\ell\in\mathcal L_{\text{cand}}} \beta_\ell \phi_\ell(v_t^{(\ell)})$

得到融合后的 token 表示集合：

$Z_{\text{tok}}\in\mathbb R^{T_{\text{sel}}\times d_z}$

---

## Step 5\. 低秩 Packet 压缩

将融合后的 token 表示压缩为固定预算消息矩阵：

$M \in \mathbb R^{M_s \times d_z}$

其中 $M_s$ 为 packet slot 数。

---

# 3\. 记号定义

发送端第 \($\ell$\) 层的 key/value 表示记为：

$K_A^{(\ell)}\in\mathbb R^{T\times d_k^{A,\ell}},\qquad V_A^{(\ell)}\in\mathbb R^{T\times d_v^{A,\ell}}$

其中：

- $T$：输入序列总 token 数

- $T_c$：context token 数

- $d_k^{A,\ell}$、$d_v^{A,\ell}$：发送端第 $\ell$ 层的 key/value 维度

记第 \($\ell$\) 层第 \(t\) 个 context token 的表示为：

$k_t^{(\ell)}\in\mathbb R^{d_k^{A,\ell}},\qquad v_t^{(\ell)}\in\mathbb R^{d_v^{A,\ell}}$

问题 token 索引集合记为 $\mathcal I_q$，

context token 索引集合记为 $\mathcal I_c$。

---

# 4\. Step 1：粗候选层约束

## 4\.1 设计原则

不是所有层的 V 都适合作为异构通信源。

通常：

- 过浅层：偏局部词法/位置模式，迁移性差

- 过顶层：强绑定发送端自身输出头，异构可转移性不稳定

- 中层到中高层：更可能同时兼具语义性与可迁移性

因此，候选层不在全层中搜索，而限定为：

$\mathcal L_{\text{cand}}=\{\ell_1,\dots,\ell_K\}$

推荐从 $[0.35L_A,0.8L_A]$ 区间中等距采样 $K=4~6$ 个层。

---

## 4\.2 说明

这一步只是**候选层池约束**，不是最终硬选层。

真正的层重要性将在 Step 3 中基于已选 Token 再重估。

---

# 5\. Step 2：跨候选层联合 Token 选择

---

## 5\.1 目标

在候选层池上，选出一组既：

- **内容强**

- **与问题相关**

- **在长上下文中覆盖合理**

- **功能不冗余**

的 context token，作为后续通信内容的核心来源。

---

## 5\.2 单层评分：V 内容强度

对候选层 \($\ell$\) 与 token \(t\)，定义：

$s_{V,t}^{(\ell)} = ||v_t^{(\ell)}||_2$

并在层内做标准化：

$\hat s_{V,t}^{(\ell)} = \frac{s_{V,t}^{(\ell)}-\mu_V^{(\ell)}}{\sigma_V^{(\ell)}+\epsilon}$

其中 $\mu_V^{(\ell)}$、$\sigma_V^{(\ell)}$ 分别为该层所有 context token 的均值和标准差。

---

## 5\.3 单层评分：K 的 query relevance

首先计算问题在第 \($\ell$\) 层的平均 key 表示：

$\bar k_q^{(\ell)} = \frac{1}{|\mathcal I_q|} \sum_{j\in\mathcal I_q} k_j^{(\ell)}$

然后定义 token \(t\) 的 query relevance：

$s_{Q,t}^{(\ell)} = \cos(k_t^{(\ell)}, \bar k_q^{(\ell)})$

并层内标准化：

$\hat s_{Q,t}^{(\ell)} = \frac{s_{Q,t}^{(\ell)}-\mu_Q^{(\ell)}}{\sigma_Q^{(\ell)}+\epsilon}$

解释：

- K 不作为发送主体

- K 只用来判断“这个 token 是否更可能对当前问题有用”

---

## 5\.4 单层评分：V 的局部冗余惩罚

定义 token \(t\) 的局部邻域为：

$\mathcal N(t)=\{t-r,\dots,t-1,t+1,\dots,t+r\}\cap \mathcal I_c$

则局部冗余为：

$s_{R,t}^{(\ell)} = \frac{1}{|\mathcal N(t)|} \sum_{t'\in\mathcal N(t)} \cos(v_t^{(\ell)}, v_{t'}^{(\ell)})$

标准化后：

$\hat s_{R,t}^{(\ell)} = \frac{s_{R,t}^{(\ell)}-\mu_R^{(\ell)}}{\sigma_R^{(\ell)}+\epsilon}$

冗余越高，说明附近已有相似内容，应被适度惩罚。

---

## 5\.5 单层综合得分

对第 \($\ell$\) 层第 \(t\) 个 token：

$s_t^{(\ell)} = \lambda_V \hat s_{V,t}^{(\ell)} + \lambda_Q \hat s_{Q,t}^{(\ell)} - \lambda_R \hat s_{R,t}^{(\ell)}$

其中：

$\lambda_V+\lambda_Q+\lambda_R=1$

推荐初值：

$\lambda_V=0.55,\qquad \lambda_Q=0.30,\qquad \lambda_R=0.15$

---

## 5\.6 跨层聚合

采用均匀层聚合：

$s_t = \sum_{\ell\in\mathcal L_{\text{cand}}} \rho_\ell s_t^{(\ell)},\qquad \rho_\ell=\frac{1}{K}$

得到 token 的跨层总分 \(s\_t\)。

注意：这里暂不训练 $\rho_\ell$，因为真正层重要性将在 Step 3 中重估。

---

## 5\.7 分段覆盖式预选

若直接做全局 Top\-\(T\)，容易导致所有 token 挤在局部高分区域。

因此先将 context token 划分为 \(B\) 个窗口：

$W_b = \{bw,\dots,(b+1)w-1\}\cap \mathcal I_c$

其中 $w$ 为窗口长度，$b=0,…,B-1$。

在每个窗口中预选 \(k\_b\) 个高分 token：

$\mathcal S_b = \mathrm{TopK}\left(\{s_t:t\in W_b\},k_b\right)$

得到覆盖式候选集：

$\mathcal S_{\text{cover}}=\bigcup_{b=0}^{B-1}\mathcal S_b$

---

## 5\.8 全局补齐

若 $|\mathcal S_{\text{cover}}| < T_{\text{cand}}$，

则在剩余 token 中按分数全局补齐：

$\mathcal S_{\text{cand}} = \mathcal S_{\text{cover}} \cup \mathrm{TopK}\Big( \{s_t:t\notin \mathcal S_{\text{cover}}\}, T_{\text{cand}}-|\mathcal S_{\text{cover}}| \Big)$

其中 $T_{\text{cand}}>T_{\text{sel}}$，用于后续去冗余。

---

## 5\.9 K\-based 功能去冗余

对两个候选 token $i,j\in\mathcal S_{\text{cand}}$，定义跨层平均 key 相似度：

$r_{ij} = \frac{1}{K} \sum_{\ell\in\mathcal L_{\text{cand}}} \cos(k_i^{(\ell)},k_j^{(\ell)})$

若：

$r_{ij}>\tau_{\text{red}}$

则认为两者在“可寻址功能”上过于接近。

采用贪心去冗余：

1. 将候选 token 按 \(s\_t\) 从高到低排序

2. 初始化 $\mathcal T^\star=\emptyset$

3. 依次检查 token \(t\)

4. 若 $t$ 与当前 $\mathcal T^\star$ 中所有 token 的相似度均不超过阈值，则加入

5. 直到 $|\mathcal T^\star|=T_{\text{sel}}$

最终得到：

$\mathcal T^\star=\{t_1,\dots,t_{T_{\text{sel}}}\}$

---

# 6\. Step 3：基于已选 Token 的层权重重估

---

## 6\.1 目标

Step 2 回答的是：“发哪些 token”。

Step 3 回答的是：

> **对于这些已经被认为值得发送的 token，哪些层最适合作为发送层？**
> 
> 

因此这一步不是重新全局搜层，而是在 $\mathcal L_{\text{cand}}$ 中对各层做**软重估**。

---

## 6\.2 层内容强度

定义第 \($\ell$\) 层在保留 token 上的 V 强度：

$u_V^{(\ell)} = \frac{1}{T_{\text{sel}}} \sum_{t\in\mathcal T^\star} ||v_t^{(\ell)}||_2$

---

## 6\.3 层可寻址性强度

定义第 \($\ell$\) 层在保留 token 上的 K 强度：

$u_K^{(\ell)} = \frac{1}{T_{\text{sel}}} \sum_{t\in\mathcal T^\star} ||k_t^{(\ell)}||_2$

---

## 6\.4 层内 Key dispersion

先定义保留 token 的平均 key：

$\mu_K^{(\ell)} = \frac{1}{T_{\text{sel}}} \sum_{t\in\mathcal T^\star} k_t^{(\ell)}$

再定义 dispersion：

$u_D^{(\ell)} = \frac{1}{T_{\text{sel}}} \sum_{t\in\mathcal T^\star} ||k_t^{(\ell)}-\mu_K^{(\ell)}||_2^2$

解释：

- 若 dispersion 太低：说明 retained token 在该层的 key 过于塌缩，区分性差

- 若 dispersion 合理：说明这一层在寻址空间中更有结构性

- 本方案不再额外用 MLP 调整，而直接将其纳入层打分

---

## 6\.5 层级综合得分

定义：

$g^{(\ell)} = \eta_V u_V^{(\ell)} + \eta_K u_K^{(\ell)} + \eta_D u_D^{(\ell)}$

其中：

$\eta_V+\eta_K+\eta_D=1$

推荐初值：

$\eta_V=0.45,\qquad \eta_K=0.25,\qquad \eta_D=0.30$

---

## 6\.6 层权重 softmax

最终层权重为：

$\beta_\ell = \frac{\exp(g^{(\ell)})}{\sum_{\ell'\in\mathcal L_{\text{cand}}}\exp(g^{(\ell')})}$

满足：

$\sum_{\ell\in\mathcal L_{\text{cand}}}\beta_\ell=1$

这一步输出的不是硬选层，而是**层重要性分布**。

---

# 7\. Step 4：低秩跨层融合

---

## 7\.1 目标

对于每个保留 token $t\in\mathcal T^\star$，

我们从多个候选层取其 V 表示，并融合为统一表示。

注意这里的融合发生在 **token 级别**，而不是 packet 级别。

---

## 7\.2 原始全矩阵形式

如果不用低秩分解，则每层需一个完整投影矩阵：

$W_{\text{proj}}^{(\ell)} \in \mathbb R^{d_v^{A,\ell}\times d_z}$

并有：

$z_t^{(\ell)} = W_{\text{proj}}^{(\ell)\top}v_t^{(\ell)} \in\mathbb R^{d_z}$

但该形式参数量较大。

---

## 7\.3 低秩分解形式

为轻量化，采用 rank\-\(r\_f\) 低秩分解：

$W_{\text{proj}}^{(\ell)} \approx U_\ell V_\ell$

其中：

$U_\ell \in \mathbb R^{d_v^{A,\ell}\times r_f},\qquad V_\ell \in \mathbb R^{r_f\times d_z}$

于是：

$z_t^{(\ell)} = V_\ell^\top U_\ell^\top v_t^{(\ell)}$

或等价写成两步：

$h_t^{(\ell)} = U_\ell^\top v_t^{(\ell)} \in \mathbb R^{r_f}$

$z_t^{(\ell)} = V_\ell^\top h_t^{(\ell)} \in \mathbb R^{d_z}$

其中 $r_f \ll d_v^{A,\ell}, d_z$。

---

## 7\.4 按层权重进行 token 级别融合

融合后的 token 表示定义为：

$z_t = \sum_{\ell\in\mathcal L_{\text{cand}}} \beta_\ell z_t^{(\ell)} = \sum_{\ell\in\mathcal L_{\text{cand}}} \beta_\ell V_\ell^\top U_\ell^\top v_t^{(\ell)}$

所有保留 token 构成：

$Z_{\text{tok}} = [z_{t_1},\dots,z_{t_{T_{\text{sel}}}}]^\top \in \mathbb R^{T_{\text{sel}}\times d_z}$

---

## 7\.5 为什么不用“先每层压 packet 再融合”

因为“每层先压 packet 再融合”存在两个问题：

1. 每层压缩后已丢失部分 token 细粒度信息

2. 默认不同层 packet slot 天然对齐，这一假设未必成立

而本方案：

- 先在 token 级别融合

- 再在统一表示空间中压缩成 packet

更符合强异构设定下的信息流程。

---

# 8\. Step 5：低秩 Packet 压缩

---

## 8\.1 目标

将融合后的 token 表示 $Z_{\text{tok}}$ 压缩为固定预算通信消息矩阵：

$M\in\mathbb R^{M_s\times d_z}$

其中 \(M\_s\) 为 packet slot 数。

---

## 8\.2 基本 attention pooling

引入可训练 packet query：

$Q_P \in \mathbb R^{M_s\times d_z}$

则基本压缩可写为：

$A_P = \mathrm{softmax} \left( \frac{Q_P Z_{\text{tok}}^\top}{\sqrt{d_z}} \right) \in \mathbb R^{M_s\times T_{\text{sel}}}$

$M = A_P Z_{\text{tok}} \in \mathbb R^{M_s\times d_z}$

---

## 8\.3 低秩 packet pooling 增强（推荐）

若希望 packet query 的交互更灵活，但仍保持轻量化，可在 query 与 token 表示前加入共享低秩映射：

$R_1\in\mathbb R^{d_z\times r_p},\qquad R_2\in\mathbb R^{r_p\times d_z}$

定义：

$\widetilde Q_P = Q_P R_1 R_2,\qquad \widetilde Z_{\text{tok}} = Z_{\text{tok}} R_1 R_2$

然后做：

$A_P = \mathrm{softmax} \left( \frac{\widetilde Q_P \widetilde Z_{\text{tok}}^\top}{\sqrt{d_z}} \right)$

$M = A_P Z_{\text{tok}}$

工程上，如果你想保持最简版本，也可以先不加这一低秩增强，仅保留基础 \(Q\_P\)。

---

# 9\. 接收端注入模块（完整系统所需）

虽然你这次重点问的是 sender 侧方案，但为了让这份工程指导书完整，我把 receiver 侧也一并规范化写上。

---

## 9\.1 接收端注入目标

接收端 \(B\) 接收 packet：

$M\in\mathbb R^{M_s\times d_z}$

并在若干中层注入，让 receiver 在不重新读取原始长上下文的情况下，从 \(M\) 中恢复有用信息。

设接收端注入层集合为：

$\mathcal L_B = \{\ell'_1,\dots,\ell'_{K_B}\}$

---

## 9\.2 Packet 到接收端读入空间的低秩映射

对每个注入层 \($\ell'$\)，定义低秩映射：

$W_{K,Z}^{(\ell')} \approx A_{K,\ell'}B_{K,\ell'},\qquad A_{K,\ell'}\in\mathbb R^{d_z\times r_r},\quad B_{K,\ell'}\in\mathbb R^{r_r\times d_k^{B,\ell'}}$

$W_{V,Z}^{(\ell')} \approx A_{V,\ell'}B_{V,\ell'},\qquad A_{V,\ell'}\in\mathbb R^{d_z\times r_r},\quad B_{V,\ell'}\in\mathbb R^{r_r\times d_v^{B,\ell'}}$

则：

$K_Z^{(\ell')} = M W_{K,Z}^{(\ell')}$

$V_Z^{(\ell')} = M W_{V,Z}^{(\ell')}$

---

## 9\.3 跨注意力读取

设接收端第 \($\ell'$\) 层当前 token hidden state 为：

$h_i^{(\ell')} \in\mathbb R^{d_h^{B,\ell'}}$

则其读 packet 的 query 投影为：

$q_i^{(\ell')} = h_i^{(\ell')}W_Q^{(\ell')} \in\mathbb R^{d_k^{B,\ell'}}$

随后读取 packet：

$o_i^{(\ell')} = \mathrm{softmax} \left( \frac{q_i^{(\ell')}K_Z^{(\ell')\top}}{\sqrt{d_k^{B,\ell'}}} \right) V_Z^{(\ell')}$

---

## 9\.4 门控注入

为避免 packet 信息过强扰动原模型表示，引入门控：

$g_i^{(\ell')} = \sigma\left( h_i^{(\ell')}W_g^{(\ell')} + o_i^{(\ell')}U_g^{(\ell')} + b_g^{(\ell')} \right)$

最终更新：

$\widetilde h_i^{(\ell')} = h_i^{(\ell')} + g_i^{(\ell')}\odot o_i^{(\ell')}$

---

# 10\. 训练目标

---

## 10\.1 Teacher–Student 框架

采用 teacher–student 蒸馏：

- **Teacher**：标准文本通信，即接收端读取完整文本通信内容

- **Student**：本方案，接收端只读取固定预算 packet

目标是让 student 在更低通信成本下尽量逼近 teacher。

---

## 10\.2 任务损失

若任务为自回归生成，采用标准语言模型损失：

$\mathcal L_{\text{task}} = -\sum_{i=1}^{T_y} \log p_\theta(y_i\mid y_{<i}, q, M)$

---

## 10\.3 蒸馏损失

设 teacher logits 为 \(z$^T_i$\)，student logits 为 \(z$^S_i$\)，温度为 \($\tau$\)，则：

$p_i^T = \mathrm{softmax}(z_i^T/\tau),\qquad p_i^S = \mathrm{softmax}(z_i^S/\tau)$

蒸馏损失定义为：

$\mathcal L_{\text{KD}} = \tau^2 \sum_{i} \mathrm{KL}(p_i^T \parallel p_i^S)$

---

## 10\.4 预算正则（可选）

若希望约束 packet 能量或防止少量 slot 塌缩，可加入轻量 budget regularization，例如约束 pooling 权重熵：

$\mathcal L_{\text{budget}} = -\frac{1}{M_s} \sum_{m=1}^{M_s} \sum_{t=1}^{T_{\text{sel}}} A_{P,m,t}\log A_{P,m,t}$

该项仅作轻量正则，不宜过强。

---

## 10\.5 总损失

最终：

$\mathcal L = \mathcal L_{\text{task}} + \lambda_{\text{KD}}\mathcal L_{\text{KD}} + \lambda_{\text{budget}}\mathcal L_{\text{budget}}$

推荐起始设置：

$\lambda_{\text{KD}}=0.5,\qquad \lambda_{\text{budget}}=0.01$

若 early stage 训练不稳，可先设：

$\lambda_{\text{KD}}=0.2$

待 task loss 稳定后再提高。

---

# 11\. 训练参数与冻结策略

---

## 11\.1 默认冻结的大模块

为适应小数据规模，默认冻结：

- sender backbone 全参数

- receiver backbone 主体参数

---

## 11\.2 Sender 侧训练参数

### （1）低秩跨层投影

$U_\ell, V_\ell,\qquad \ell\in\mathcal L_{\text{cand}}$

### （2）packet query

$Q_P$

### （3）可选 low\-rank packet pooling 增强

$R_1, R_2$

---

## 11\.3 Receiver 侧训练参数

### （1）packet 到 receiver 的低秩映射

$A_{K,\ell'},B_{K,\ell'},A_{V,\ell'},B_{V,\ell'}$

### （2）读入 query 投影

$W_Q^{(\ell')}$

### （3）门控参数

$W_g^{(\ell')}, U_g^{(\ell')}, b_g^{(\ell')}$

---

## 11\.4 默认不训练的规则模块

以下模块默认作为**显式规则**，不训练：

- Step 1 粗候选层范围

- Step 2 token scoring 中的 $\lambda_V,\lambda_Q,\lambda_R$

- Step 2 跨层平均权重 $\rho_\ell$

- Step 3 层重估中的 $\eta_V,\eta_K,\eta_D$

这样做的目的是：

- 降低参数量

- 提高可解释性

- 在小数据下避免 sender 前端过拟合

---


# 超参数、数据与训练策略等相关内容整理

## 12\. 推荐超参数

### 12\.1 候选层

候选层数：$K$=4∼6

范围：\[0\.35$L_a$, 0\.8$L_a$\]

### 12\.2 Token 选择

$T_{sel}$=128 或 192

$T_{cand}$=1\.25∼1\.5×$T_{sel}$

分段窗口 w=128（2k context）或 256（4k context）

每段保底 $k_b$=1

局部冗余窗口半径 $r$=4∼8

K\-based 去冗余阈值 $\tau_{red}$=0\.90

### 12\.3 融合与低秩

融合空间维度：$d_z$=256 或 512

sender 低秩 rank：$r_f$=64 起步，备选 32/128

receiver 低秩 rank：$r_r$=64 起步，备选 32/128

### 12\.4 packet

packet slot 数：$M_s$=16,32,64 做 budget ablation

初始主实验建议：$M_s$=32

### 12\.5 损失

$\lambda_{KD}$=0\.2→0\.5 逐步提高

$\lambda_{budget}$=0\.01

## 13\. 数据与训练策略

### 13\.1 第一阶段

先用 Qasper 打通：

train 2590

val 1000

test 1000

目标：

跑通整条 sender→packet→receiver 链路

先验证机制，不追求最终泛化上限

### 13\.2 第二阶段

再加入：

HotpotQA

MuSiQue

GSM8K

MMLU\-Redux 等

形成更全面任务分布，用于检验：

多跳推理

组合推理

通信泛化能力

### 13\.3 训练阶段建议

阶段 A：仅 task loss

先只开：

$L_{task}$

让 packet 通路先学会基本可用。

阶段 B：加入蒸馏

再加入：

$L_{KD}$

让 student 向 text\-communication teacher 靠近。

阶段 C：做 budget 与 rank ablation

分别比较：

$M_s$=16/32/64

$r_f$, $r_r$=32/64/128

看：

性能

训练稳定性

通信预算曲线

## 14\. 实验对比建议

主对比对象建议包括：

No\-communication

receiver 只看问题，不接收任何消息

Text communication

发送端转成文本/摘要文本发给 receiver

Old packet fusion baseline

每层先压 packet，再做后融合（你的旧版）

Final low\-rank CPMB version

本文最终版：先选 token → 层重估 → token 级融合 → packet 压缩

这样可以清楚证明：

固定预算 packet 的有效性

token 级先融合优于 packet 级后融合

低秩设计能在小数据下保持性能与稳定性

## 15\. 方法总结

本方案的最终逻辑可以概括为：

先在中层到中高层范围内构建候选发送层池；

再使用“V 主导、K 辅助”的跨层联合评分从长上下文中选择固定数目的关键 token；

接着基于这些真正被保留的 token 重新评估各候选层的通信质量；

随后利用低秩投影在 token 级别将多层 V 融合到统一表示空间；

最后再将融合后的 token 表示压缩为固定预算 packet，并通过低秩映射注入异构接收端。

整个过程兼顾了任务相关性、覆盖性、功能去冗余、层级适配性以及小数据条件下的轻量训练需求。

> （注：文档部分内容可能由 AI 生成）
