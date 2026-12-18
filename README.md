# MiniMind · 8GB 单卡复现（Pre-train + SFT + 后训练 smoke）

> 学习性复现，不是原创项目。模型结构来自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）及 MokioMind 教程版本；本仓库记录我在 RTX 5060 Laptop 8GB 上跑通预训练 → SFT 的改法、踩坑和结果，以及 LoRA / PPO / GRPO 三段后训练的小样本 smoke 和两次 PPO 长跑（reward 无显著提升）。

## 结果

| 阶段 | 步数 | loss | 耗时 |
|---|---|---|---|
| 预训练 | 40,500 / 79,390 | 7.33 → 2.0–2.4 | ~3 h |
| 全量 SFT | 7,000 | 2.09（最低 1.93） | ~40 min |

- 模型：约 26M 参数 Decoder-only（hidden 512 / 8 层 / 8 Q 头 / 2 KV 头 / head_dim 64 / vocab 6400 / 上下文 32768），RMSNorm、RoPE+YaRN、GQA、KV Cache、SwiGLU。
- 硬件：RTX 5060 Laptop 8GB；全程无 OOM。
- 配置：batch 16、梯度累积、bf16 混合精度、grad_clip 1.0、max_seq_len 512。

### 后训练 smoke（2026-12-18，只证明链路能跑通）

| 阶段 | 数据 | 步数 | 结果 |
|---|---|---|---|
| LoRA (r=8) | sft_t2t_mini 前 200 条 | 50 | loss 1.754 → 2.102；LoRA 参数 0.131 M（0.50%） |
| PPO | rlaif-smoke 12 条 | 12 | Actor Loss 2.099 → 2.515；Reward −2.65 → −3.00 |
| GRPO (num_gen=4) | rlaif-smoke 12 条 | 12 | Reward −2.68 → −2.41；修 ratio 后 Actor Loss −0.0023 → −0.000078（不再恒 0） |

- 命令、问题和完整数字见 [`posttraining_notes.md`](posttraining_notes.md)。
- **GRPO 的 ratio bug 已修（2026-12-18 晚）**：原 `train_grpo.py:200` 的 ratio 写成 `exp(per_token_logps − per_token_logps.detach())` 恒等于 1（issue #563，clip 永不触发），`:185` 还把 advantages 做了全 batch 再归一化。改法：以采样时 logp 作 old（detach）、同一 batch 内层循环 `--num_iterations 4` 次更新（`--clip_epsilon 0.2`，clip 才可能生效），并去掉全 batch 归一化；复跑 12 步 Actor Loss −0.002285 → −0.000078（不再恒 0），Ratio 0.9999–1.0001（lr 8e-8 太小，ClipFrac 仍 0）。
- 所有 Avg Response Len 都是 max_gen_len=64 → 输出被截断、没生成 EOS。**smoke 不代表模型效果。**

### PPO 长跑（2026-12-18）

| 实验 | 步数 | 数据 | 耗时 | 留出 50 题 reward（base → PPO） |
|---|---|---|---|---|
| ppo_2h | 2700 | rlaif 1–2700 | 53 min | −2.541 → −2.478（+0.064, t=1.27，不显著） |
| ppo_k3（修 KL 后接续） | 2500 | rlaif 2751–5250 | 82 min | 旧留出 −2.541 → −2.492；新留出 −2.203 → −2.219（均不显著） |

- 修了 `train_ppo.py` 的 KL 项：原来是 `(actor_logp − ref_logp).mean()`（可为负，−0.097 漂到 −0.880）；换成 k3 非负估计器 `exp(r) − r − 1`（r = ref_logp − actor_logp，逐 token，按 final_mask 平均），修后全程 0.0000–0.0062。
- 新增 `--resume_weights_from ppo_2h`：只载 actor/old/critic 权重，optimizer/scheduler/step 重置（否则 lr 会被恢复到余弦谷底）。
- 结论：KL 修好、训练过程正常，但 reward 没有显著提升（50 题留出 SE≈0.06，所有 |t|<1.3）。**不作为效果证据。** 完整数字见 `posttraining_notes.md`。

## 我改了什么

1. **8GB 显存适配**——重写 `trainer/train_pretrain.py` 的训练循环与 `trainer/trainer_utils.py`（学习率调度、日志、checkpoint 保存/续训）；把按 24GB 卡写的默认配置（batch 32 / 累积 8）改为 batch 16 + 梯度累积 + bf16 + 裁剪 1.0 + max_seq_len 512。
2. **SFT 数据读取修复**——SFT 数据是带 tools / tool_calls / reasoning_content 的嵌套 JSONL，直接 `datasets.load_dataset` 会报 schema cast 错；改为逐行 `json.loads`，并补齐 chat template 字段（字符串型 tool_calls 反序列化、functions→tools、补默认值）。
3. **loss mask**——SFT 只对 assistant 回复计算 loss（其余 label 置 -100），避免模型学习复述 user prompt。
4. **笔记**——`minimind_project_summary.md`：模型逐模块解释、训练流程、踩坑记录；`posttraining_notes.md`：后训练 smoke 的命令与问题。
5. **补 RLAIFDataset**——本地 `dataset/lm_dataset.py` 只有 PretrainDataset / SFTDataset，从上游搬来 `RLAIFDataset` 追加在文件末尾（RL 训练要用）。
6. **后训练数据与 Reward Model**——HF 上只有 `rlaif.jsonl`（19,502 行）没有 `rlaif-mini`：取前 200 行做 `rlaif-mini.jsonl`，再取 12 条最短 prompt 做 `rlaif-smoke.jsonl`。Reward Model 用 `internlm2-1_8b-reward`（3.4 GB，hf-mirror）。
7. **后训练实跑**——LoRA / PPO / GRPO 各跑了一个小样本 smoke，记录见 `posttraining_notes.md`。
8. **修 GRPO 的 ratio bug**——改为以采样时 logp 为参照、同一 batch 内层更新 num_iterations 次（clip ε=0.2），去掉 advantages 的全 batch 再归一化；复跑 12 步 Actor Loss 非 0。

## 目录

| 路径 | 说明 |
|---|---|
| `trainer/train_pretrain.py` | 预训练（改写） |
| `trainer/trainer_utils.py` | 学习率、日志、checkpoint（改写） |
| `dataset/lm_dataset.py` | PretrainDataset / SFTDataset（含上面的数据修复） |
| `trainer/train_full_sft.py` … | 其余训练脚本（含 train_lora.py / train_ppo.py / train_grpo.py）来自 MiniMind 原仓库 |
| `posttraining_notes.md` | 后训练 smoke 的命令、数字、问题（含已修的 GRPO ratio） |
| `dataset/rlaif-mini.jsonl`、`dataset/rlaif-smoke.jsonl` | 后训练用的小样本（rlaif.jsonl 的前 200 行 / 12 条最短 prompt） |
| `out/lora/lora_smoke_200_512.pth`、`out/ppo_smoke_512.pth`、`out/grpo_smoke_512.pth` | 三段 smoke 的产物（不入库） |
| `model/MokioModel.py`、`model/model_lora.py` | 模型结构来自 MokioMind 教程版本，非本人原创 |
| `eval.py` | 推理入口 |
| `minimind_project_summary.md` | 学习笔记 |

## 复现（参考）

```bash
# 数据：从 MiniMind 原仓库下载 pretrain_t2t_mini.jsonl、sft_t2t_mini.jsonl 放到 dataset/
# 后训练 smoke：rlaif.jsonl 前 200 行 → rlaif-mini.jsonl，最短 12 条 → rlaif-smoke.jsonl
# 详细命令与数字见 posttraining_notes.md
python trainer/train_pretrain.py --data_path dataset/pretrain_t2t_mini.jsonl \
  --save_dir ../out --batch_size 16 --accumulation_steps 8 --max_seq_len 512 \
  --learning_rate 5e-4 --dtype bfloat16 --hidden_size 512 --num_hidden_layers 8

python trainer/train_full_sft.py --data_path dataset/sft_t2t_mini.jsonl \
  --from_weight pretrain_512 --save_dir ../out --epochs 1 --batch_size 16 \
  --learning_rate 1e-5 --max_seq_len 512 --hidden_size 512 --num_hidden_layers 8
```

## 没有做的

- 后训练：LoRA 200 条 / 50 步 smoke；PPO 跑了 2700 步 + 修 KL 后 2500 步（留出 50 题 reward 无显著提升）；GRPO 12 步（修 ratio 后复跑 12 步）。**只证明链路跑通，不说明效果**；没有做 DPO，没有做规模评测。
- 没有做规模评测与推理速度基准。

## 许可

Apache-2.0，见 `LICENSE`（来自原仓库）。本仓库的改动同样按 Apache-2.0 发布，并保留原版权声明。
