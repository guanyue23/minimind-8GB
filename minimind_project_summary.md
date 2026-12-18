# MiniMind 项目复盘

> 按项目构建顺序，从零到能对话，完整走一遍。

---

## 目录

- [零、项目全景](#零项目全景)
- [一、环境](#一环境)
- [二、数据](#二数据)
- [三、模型定义（从底到顶）](#三模型定义从底到顶)
  - [3.1 Config](#31-config)
  - [3.2 RMSNorm](#32-rmsnorm)
  - [3.3 RoPE](#33-rope)
  - [3.4 Attention（GQA）](#34-attentiongqa)
  - [3.5 FeedForward（SwiGLU）](#35-feedforwardswiglu)
  - [3.6 MoE](#36-moe)
  - [3.7 Block](#37-block)
  - [3.8 Model](#38-model)
  - [3.9 ForCausalLM](#39-forcausallm)
- [四、预训练](#四预训练)
- [五、SFT](#五sft)
- [六、RL（对齐）](#六rl对齐)
- [七、推理](#七推理)
- [八、LoRA](#八lora)
- [九、踩坑清单](#九踩坑清单)
- [十、面试要点](#十面试要点)
- [十一、术语表](#十一术语表)
- [十二、一句话总结](#十二一句话总结)

---

## 零、项目全景

### 一句话

**从零训练一个 64M 参数的小语言模型，走完“预训练 → SFT → 对齐 → 推理”全流程。**

### 五个阶段

```text
① 环境    → 装 torch、依赖
② 数据    → 下载 + 预处理成三元组
③ 模型    → 定义架构（16 个模块）
④ 训练    → 预训练 → SFT →（可选）RL
⑤ 推理    → 加载权重，生成对话
```

### 技术栈

| 组件 | 用什么 |
|---|---|
| 框架 | PyTorch |
| 模型 | 自研 MiniMind（LLaMA 架构） |
| 数据 | HuggingFace datasets / jsonl |
| 训练 | 自研训练循环 |
| 推理 | 自研 generate |

---

## 一、环境

### 做什么

```text
① 创建 conda 环境
② 装 PyTorch（cu128）
③ 装依赖
④ VS Code 选解释器
```

### 关键命令

```bash
conda create -n minimind python=3.10 -y
conda activate minimind
pip install torch torchvision --index-url https://mirrors.aliyun.com/pytorch-wheels/cu128
pip install -r requirements.txt
```

### 验证

```python
import torch
print(torch.cuda.is_available())   # True
```

### 常见坑

| 坑 | 解决 |
|---|---|
| `conda` 找不到（PowerShell） | 用完整路径 python.exe |
| 下载慢/DNS 失败 | 换阿里云/交大镜像，或手动下载 wheel |
| 装成 CPU 版 | 必须用 `pytorch-wheels` 镜像的 cu128 |

---

## 二、数据

### 三种数据

| 阶段 | 格式 | 例子 |
|---|---|---|
| 预训练 | `{"text": "..."}` | 纯文本 |
| SFT | `{"conversations": [...]}` | 多轮对话 |
| DPO | `{"chosen": [...], "rejected": [...]}` | 偏好对 |

### 三个 Dataset

#### PretrainDataset

```text
输入：一段文本
输出：(input_ids, labels, attention_mask)
特点：labels 稠密，除 PAD 外全部有效
```

#### SFTDataset

```text
输入：多轮对话
输出：(input_ids, labels, attention_mask)
特点：labels 稀疏，只有 assistant 回复有效
关键：generate_labels 滑动扫描
```

#### DPODataset

```text
输入：chosen + rejected
输出：x_chosen, y_chosen, x_rejected, y_rejected, mask
```

### 核心概念

| 概念 | 一句话 |
|---|---|
| tokenizer | 文本 ↔ token id |
| `apply_chat_template` | 对话列表 → 模型格式字符串 |
| 稀疏标签 | 只有 assistant 部分算 loss |
| `-100` | CrossEntropy 忽略的标签 |

### 常见坑

| 坑 | 解决 |
|---|---|
| schema 不一致 | 逐行 `json.loads`，不用 `load_dataset` |
| `Undefined is not JSON serializable` | `tools`/`tool_calls` 是字符串，`json.loads` 解析 |
| 数据文件太大打不开 | 正常，VS Code 打不开 GB 级 jsonl |

---

## 三、模型定义（从底到顶）

### 模块总览

```text
Config
  ↓
RMSNorm
  ↓
RoPE（precompute_freqs + apply_rotary_pos_emb）
  ↓
Attention（GQA + KV Cache + SDPA）
  ↓
FeedForward（SwiGLU）/ MoE
  ↓
Block（Attention + FFN + 残差）
  ↓
Model（Embedding + 8 层 Block + norm）
  ↓
ForCausalLM（Model + lm_head + loss）
```

---

### 3.1 Config

**一句话**：模型的“出厂参数单”。

| 参数 | 值 |
|---|---|
| `vocab_size` | 6400 |
| `hidden_size` | 512 |
| `num_hidden_layers` | 8 |
| `num_attention_heads` | 8 |
| `num_key_value_heads` | 2 |
| `head_dim` | 64 |
| `intermediate_size` | 1408 |
| `max_position_embeddings` | 32768 |

---

### 3.2 RMSNorm

**一句话**：只除均方根，不减均值，比 LayerNorm 快。

```python
def forward(self, x):
    return self.weight * self._norm(x.float()).type_as(x)
```

| 细节 | 原因 |
|---|---|
| `keepdim=True` | mean 会删维，保留才能广播 |
| `x.float()` | 防 bfloat16 溢出 |
| `.type_as(x)` | 转回原 dtype |

**和 LayerNorm**：少减均值，少一个 beta，LLaMA 系标配。

---

### 3.3 RoPE

**一句话**：用旋转注入位置，点积只依赖相对位置。

#### 核心公式

\[
\theta_{m,i} = m \cdot \text{rope\_base}^{-2i/d}
\]

#### 为什么二维旋转

一个角度天然作用于两个维度：

\[
\begin{bmatrix} x' \\ y' \end{bmatrix} =
\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}
\begin{bmatrix} x \\ y \end{bmatrix}
\]

#### 相对位置性质

\[
R(\theta_a)^T R(\theta_b) = R(\theta_b - \theta_a)
\]

#### 实现

```python
def rotate_half(x):
    return torch.cat((-x[..., x.shape[-1]//2:], x[..., :x.shape[-1]//2]), dim=-1)

q_embed = q * cos + rotate_half(q) * sin
```

#### YaRN

- 高频不插值，低频插值
- 把超长位置压缩回训练范围
- 解决“训练 2048，推理 4096”的问题

---

### 3.4 Attention（GQA）

**一句话**：Q 多头，K/V 少头，多个 Q 共享一组 K/V。

#### 四个投影

| 层 | 形状 |
|---|---|
| `q_proj` | 512 → 512 |
| `k_proj` | 512 → 128 |
| `v_proj` | 512 → 128 |
| `o_proj` | 512 → 512 |

#### 流程

```text
x (b,s,512)
  ↓ q/k/v_proj
Q(1,4,512) K(1,4,128) V(1,4,128)
  ↓ view 拆头
Q(1,4,8,64) K(1,4,2,64) V(1,4,2,64)
  ↓ RoPE
  ↓ repeat_kv
Q(1,4,8,64) K(1,4,8,64) V(1,4,8,64)
  ↓ transpose
Q(1,8,4,64) ...
  ↓ SDPA
  ↓ 拼头 + o_proj
(1,4,512)
```

#### 为什么 Q 也要 transpose

矩阵乘法只作用最后两维：

```text
Q: (b, h, s_q, d)
K: (b, h, s_k, d)
K^T: (b, h, d, s_k)
Q @ K^T = (b, h, s_q, s_k)
```

heads 必须在前面，每个头独立算。

#### KV Cache

```python
if past_key_value is not None:
    xk = torch.cat([past_key_value[0], xk], dim=1)
    xv = torch.cat([past_key_value[1], xv], dim=1)
```

- 训练：不缓存
- 推理：缓存历史 K/V，避免重算

#### Prefill vs Decode

| 阶段 | 输入 | 是否用 Cache |
|---|---|---|
| Prefill | 整句 prompt | 建立缓存 |
| Decode | 新 token | 读缓存，追加 |

#### SDPA 分支

```python
if self.flash and seq_len > 1 and past_key_value is None and mask 全 1:
    F.scaled_dot_product_attention(...)
else:
    # 手动实现
```

---

### 3.5 FeedForward（SwiGLU）

**一句话**：`down(SiLU(gate(x)) * up(x))`，比传统 FFN 效果好。

#### 结构

```text
512 → 1408（gate）
512 → 1408（up）
相乘 → 1408
1408 → 512（down）
```

#### 为什么 8/3

| 版本 | 矩阵数 | 总参数 |
|---|---|---|
| 传统 FFN | 2 | 8d² |
| SwiGLU | 3 | 8d² |

多一个矩阵，但更窄，总参数持平。

#### 为什么取 64 倍数

GPU 矩阵乘法对齐，效率高。

---

### 3.6 MoE

**一句话**：多个专家 + 路由，每个 token 只走 top-k 个。

#### MoEGate

```python
scores = gate(x)              # 每个 token 对所有专家打分
topk_weight, topk_idx = topk(scores)
aux_loss = 负载均衡损失
```

#### MoEFeedForward

```text
token → 选 top-2 专家 → 各自计算 → 加权求和
     → 加共享专家
```

#### aux_loss

\[
\text{aux\_loss} = \alpha \cdot N \cdot \sum_i f_i P_i
\]

防止所有 token 挤到同一个专家。

---

### 3.7 Block

**一句话**：Pre-Norm + 两个残差。

```text
x → norm → Attention → + x
  → norm → FFN       → + x
```

**8 层 → 16 个残差。**

---

### 3.8 Model

**一句话**：Embedding + 8 层 Block + norm。

```python
hidden = embed(input_ids)
for layer in layers:
    hidden, present = layer(hidden, ...)
hidden = norm(hidden)
```

#### register_buffer

把 `freqs_cos/sin` 注册成“不训练但跟模型走”的常量。

---

### 3.9 ForCausalLM

**一句话**：Model + lm_head，算 loss / 出 logits。

```python
hidden = model(input_ids)
logits = lm_head(hidden)     # (b, s, 6400)
loss = cross_entropy(logits[:-1], labels[1:])
```

#### 权重共享

```python
self.model.embed_tokens.weight = self.lm_head.weight
```

省参数，效果更好。

#### logits vs hidden

| | hidden | logits |
|---|---|---|
| 形状 | (b,s,512) | (b,s,6400) |
| 含义 | 内部表示 | 词表打分 |

---

## 四、预训练

### 目标

**学会“文字接龙”，吸收语言和知识。**

### 流程

```text
① 读文本 → tokenize → 加 BOS/EOS → 补 PAD
② labels = input_ids，PAD 位置 -100
③ 前向 → logits
④ 错位算 loss：logits[:-1] vs labels[1:]
⑤ 反向传播
```

### 关键参数

| 参数 | 值 |
|---|---|
| `learning_rate` | 5e-4 |
| `batch_size` | 16（8GB） |
| `accumulation_steps` | 8 |
| `max_seq_len` | 512 |

### 实际效果

```text
100 步: 7.33
39900 步: 2.0~2.4
```

---

## 五、SFT

### 目标

**学会“你问我答”，只学 assistant 的回复。**

### 和预训练的区别

| | 预训练 | SFT |
|---|---|---|
| 数据 | 纯文本 | 对话 |
| labels | 稠密 | **稀疏** |
| 学什么 | 接龙 | 问答 |
| 数据量 | 大 | 小 |

### 稀疏标签怎么来

```text
扫描 input_ids
  → 找到 bos_id（assistant 开始）
  → 扫到 eos_id（结束）
  → 这段设有效 label
  → 其余 -100
```

### 关键参数

| 参数 | 值 |
|---|---|
| `learning_rate` | 1e-5 |
| `batch_size` | 16 |
| `max_seq_len` | 512 |

### 实际效果

```text
100 步: 2.57
6100 步: 2.09
```

---

## 六、RL（对齐）

> 状态：这一节的训练代码已逐行读过并做了机制笔记。2026-12-18 在 8GB 卡上补了**小样本 smoke**（LoRA 200 条 / 50 步；PPO、GRPO 12 条 / 12 步），命令与问题见 `posttraining_notes.md`；**只证明链路跑通，不代表效果**。

### 为什么需要

SFT 会说话，但不知道“什么回答更好”。

### 三种算法对比

| | PPO | DPO | GRPO |
|---|---|---|---|
| 模型数 | 5 | 2 | 3 |
| 需要 Reward | ✅ | ❌ | ✅ |
| 需要 Critic | ✅ | ❌ | ❌ |
| 数据 | prompt | 偏好对 | prompt |
| baseline | Critic | 隐含 | 组内均值 |

### PPO 核心

```text
Actor 生成 → Reward 打分 → Critic 估值
advantage = reward - value
loss = -min(ratio*A, clip(ratio)*A) + 0.5*MSE(V,R) + 0.02*KL
```

### DPO 核心

```text
Policy 觉得 chosen 比 rejected 好多少
- Reference 觉得好多少
= 多进步了多少
loss = -log(sigmoid(beta * 进步))
```

### GRPO 核心

```text
一个 prompt 生成 8 个回答
组内平均当 baseline
advantage = (reward - mean) / std
loss = -A + beta*KL
```

---

## 七、推理

### 流程

```text
① 加载权重
② tokenize prompt
③ Prefill：整句输入，建立 KV Cache
④ Decode：逐 token 生成
⑤ tokenizer.decode → 文本
```

### eval.py

```bash
python eval.py --weight full_sft
```

菜单：

```text
[0] 自动测试
[1] 手动输入
```

### 注意

- `eval.py` 里有 `model_lora` 的 import，不用 LoRA 时注释掉
- 输出里 `</think>` 是 CoT 标记，模型还没学会区分
- 推理时 GPU 占满，桌面会卡，正常

---

## 八、LoRA

### 原理

\[
W' = W + BA
\]

- W 冻结
- A: (r, k)，B: (d, r)，r=8
- 参数量减少 96%

### 应用

```python
apply_lora(model)        # 挂 LoRA
冻结 W，只训练 A/B
save_lora(model, path)   # 只存 A/B（几 MB）
```

### 用途

- 领域适配（医疗、法律）
- 人设（自我认知）
- 多任务（一基座多 LoRA）

---

## 九、踩坑清单

### 代码错误

| 错误 | 正确 |
|---|---|
| `nn.module` | `nn.Module` |
| `torch.Parameter` | `nn.Parameter` |
| `self.samples` 未初始化 | 先 `= []` |

### 文件缺失

| 文件 | 症状 |
|---|---|
| `lm_dataset.py` 空 | `AttributeError: no attribute 'samples'` |
| `tokenizer_config.json` 空/HTML | `JSONDecodeError` |
| `train_full_sft.py` 不存在 | `can't open file` |
| `model_lora.py` 不存在 | 注释掉 import |

### 数据问题

| 问题 | 解决 |
|---|---|
| schema 不一致 | 逐行 `json.loads` |
| `Undefined is not JSON serializable` | `tools`/`tool_calls` 解析成列表 |

### 训练问题

| 问题 | 解决 |
|---|---|
| OOM | 降 batch_size（32→16→8） |
| 训练没输出就退出 | 检查 lm_dataset.py 是否为空 |
| loss 波动 | 正常，看趋势 |
| epoch_time 很长 | 正常，看后期收敛值 |

### 路径问题

| 问题 | 解决 |
|---|---|
| `../dataset` 找不到 | 必须在 `trainer/` 目录运行 |

---

## 十、面试要点

### 高频问题

| 问题 | 答案要点 |
|---|---|
| 为什么除以 √d_k | 保持方差≈1，防 softmax 饱和 |
| MHA vs GQA | GQA 省 KV Cache |
| RMSNorm vs LayerNorm | 不减均值，更快，无 beta |
| Pre-LN vs Post-LN | Pre-LN 训练更稳 |
| KV Cache 原理 | 缓存历史 K/V，O(n²)→O(n) |
| RoPE 相对位置 | 旋转矩阵性质 |
| YaRN 高频/低频 | 高频保护局部，低频插值 |
| 残差缓解梯度消失 | 梯度直通 |
| 梯度累积 | 小显存模拟大 batch |
| 混合精度 | 前向 bf16，scaler 防下溢 |
| LoRA 原理 | 低秩分解 W+BA |
| PPO/DPO/GRPO 区别 | 模型数、是否需要 Reward/Critic |

### 项目怎么讲

```text
"从零跑通 64M 参数 LLM 的预训练和 SFT，理解 RoPE、GQA、
KV Cache、SwiGLU 等核心机制，在 8GB 显存上完成训练，
解决数据 schema、显存溢出等问题。"
```

---

## 十一、术语表

| 术语 | 一句话 |
|---|---|
| token | 文本切分的最小单位 |
| tokenizer | 文本 ↔ token id |
| embedding | token id → 向量 |
| logits | 未归一化分数 |
| softmax | 分数 → 概率 |
| cross entropy | 分类损失 |
| 残差 | x + sublayer(x) |
| Pre-Norm | 先归一化再进子层 |
| GQA | 分组查询注意力 |
| KV Cache | 推理缓存历史 K/V |
| RoPE | 旋转位置编码 |
| YaRN | RoPE 外推 |
| SwiGLU | 一种 FFN 结构 |
| MoE | 混合专家 |
| LoRA | 低秩适配 |
| PPO | 近端策略优化 |
| DPO | 直接偏好优化 |
| GRPO | 组相对策略优化 |
| RLHF | 基于人类反馈的强化学习 |

---

## 十二、一句话总结

> **环境 → 数据 → 模型 → 预训练 → SFT → 对齐 → 推理。每一步都有它的“为什么”，能讲清为什么，比能背代码更重要。**
