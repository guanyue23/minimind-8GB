# MiniMind 后训练 smoke 实跑记录（2026-12-18）

> 之前 LoRA / PPO / GRPO 只有逐行读代码和机制笔记，没有执行过。今天在 8GB 卡上各跑通一个小规模 smoke，并把过程里卡住的问题记下来。**smoke 只说明代码链路能跑通，不作为效果证据**。

## 环境

- RTX 5060 Laptop 8GB；Python：`D:\anaconda\envs\minimind\python.exe`
- 起点权重：`out/full_sft_512.pth`（预训练 → SFT 之后的 26M 模型）
- Reward Model：`internlm2-1_8b-reward`（fp16，显存约 3.4 GB），放在 `D:\daima\python project\internlm2-1_8b-reward`
- 数据：`dataset/rlaif-mini.jsonl`（rlaif.jsonl 前 200 行）、`dataset/rlaif-smoke.jsonl`（其中 12 条最短的 prompt）

## 1. LoRA（200 条 SFT 子集，1 epoch，50 步）

```bash
cd trainer
python train_lora.py --data_path ../dataset/sft_t2t_mini_200.jsonl \
  --from_weight full_sft --epochs 1 --batch_size 4 --learning_rate 1e-4 \
  --max_seq_len 512 --log_interval 5 --save_interval 25 \
  --lora_name lora_smoke_200 --save_dir ../out/lora
```

- 可训练参数 25.830 M（冻结）+ LoRA 参数 0.131 M（占 0.50%）
- loss（每 5 步）：1.754 → 1.697 → 1.810 → 1.849 → 1.635 → 1.624 → 1.797 → 1.677 → 1.727 → 2.102
- 产物：`out/lora/lora_smoke_200_512.pth`（536,165 字节）

## 2. PPO（12 条 smoke，12 步）

```bash
cd trainer
python train_ppo.py --reasoning 0 --data_path ../dataset/rlaif-smoke.jsonl \
  --reward_model_path "D:/daima/python project/internlm2-1_8b-reward" \
  --epochs 1 --batch_size 1 --max_seq_len 128 --max_gen_len 64 \
  --save_dir ../out --save_weight ppo_smoke --save_interval 6 --log_interval 1 \
  --num_workers 0 --update_old_actor_freq 4
```

- 12/12 步走完：Actor Loss 2.099 → 2.146 → … → 2.515；Critic Loss 4.407 → … → 6.331；Reward −2.65 → … → −3.00；KL 约 0
- Avg Response Len 每步都是 64.00（= max_gen_len，被截断，没生成 EOS）
- 产物：`out/ppo_smoke_512.pth`（58.2 MB）、`checkpoints/ppo_smoke_512_resume.pth`（620.1 MB，含优化器状态）

## 3. GRPO（12 条 smoke × num_generations=4，12 步）

```bash
cd trainer
python train_grpo.py --reasoning 0 --data_path ../dataset/rlaif-smoke.jsonl \
  --reward_model_path "D:/daima/python project/internlm2-1_8b-reward" \
  --epochs 1 --batch_size 1 --num_generations 4 --max_seq_len 128 --max_gen_len 64 \
  --save_dir ../out --save_weight grpo_smoke --save_interval 6 --log_interval 1 --num_workers 0
```

- 12/12 步走完：Reward −2.676 → … → −2.411；**Actor Loss 每一步都打印 0.000000**
- 产物：`out/grpo_smoke_512.pth`（58.2 MB）、`checkpoints/grpo_smoke_512_resume.pth`
- 为什么 loss 是 0：`train_grpo.py:200` 的 ratio 写成 `torch.exp(per_token_logps - per_token_logps.detach())`，恒等于 1（clip 永远不会触发，即 issue #563）；同时 `:185` 把 advantages 做了全 batch 零均值归一化，KL≈0 时 loss 的标量就约等于 0。**不要把 0.000000 当成“训练成功”**。

### 修复后复跑（2026-12-18 晚，num_iterations=4，12 步）

```bash
cd trainer
python train_grpo.py --reasoning 0 --data_path ../dataset/rlaif-smoke.jsonl \
  --reward_model_path "D:/daima/python project/internlm2-1_8b-reward" \
  --epochs 1 --batch_size 1 --num_generations 4 --max_seq_len 128 --max_gen_len 64 \
  --save_dir ../out --save_weight grpo_ratiofix --save_interval 6 --log_interval 1 --num_workers 0 \
  --num_iterations 4 --clip_epsilon 0.2
```

- 改法：old_per_token_logps = 采样时 `per_token_logps.detach()`；同一个 batch 内层循环 `num_iterations` 次（每次重算 `per_token_logps`），`ratio = exp(new − old)`，`loss = −min(ratio·A, clip(ratio, 1±ε)·A) + β·k3`；删掉 advantages 的全 batch 再归一化（只保留组内标准化）。scheduler 的 T_max 也乘以 num_iterations。
- 12/12 步：Actor Loss −0.002285 → 0.000000 → −0.001104 → −0.000743 → −0.000648 → 0.000000 → −0.000416 → −0.000311 → −0.000235 → −0.000154 → −0.000111 → −0.000078（不再恒 0）；Reward −2.676 → −2.411（同数据同 seed，与修复前一致）
- Ratio 0.9999–1.0001；ClipFrac 0.0000（lr 8e-8、ε=0.2 → 4 次内层更新后 ratio 只动了 1e-4，clip 分支还在但没被触发；要触发需更大 lr）
- 第 2、6 步 Reward=−3.0（4 条生成全是同一分）→ advantage 全 0 → loss 0：这是组内无差异的正常结果，不是 bug
- 产物：`out/grpo_ratiofix_512.pth`、`checkpoints/grpo_ratiofix_512_resume.pth`；日志 `_grpo_ratiofix.log`

## 问题记录（只留与训练本身有关的 2 条）

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | 默认 `max_gen_len=1536`、`max_seq_len=66` 对 8GB 太大 | 是给大显存/长文本的默认值 | smoke 用 `--max_seq_len 128 --max_gen_len 64`；**Avg Response Len 恒 64 → 被 max_gen_len 截断，没生成 EOS** |
| 2 | GRPO 每步 Actor Loss 0.000000 | `train_grpo.py:200` 的 ratio 写成 `exp(per_token_logps - per_token_logps.detach())` 恒等于 1（clip 永不触发，issue #563）；`:185` 又把 advantages 做了全 batch 零均值归一化，KL≈0 时标量 loss 就是 0 | **已修（2026-12-18 晚）**：old=采样时 logp、同 batch 内层更新 num_iterations=4 次（clip ε=0.2）、删全 batch 归一化；复跑 12 步 Actor Loss 非 0，见上 |

## 复现（smoke）

数据下载（HF 数据集名 `jingyaogong/minimind_dataset`，走 hf-mirror）：
`rlaif.jsonl`（23.75 MB）→ `dataset/rlaif.jsonl`；前 200 行 → `dataset/rlaif-mini.jsonl`；短 prompt 12 条 → `dataset/rlaif-smoke.jsonl`。

备注：`RLAIFDataset` 的 `__getitem__` 返回 `{'prompt': ..., 'answer': ''}`（只有 prompt，答案由模型现场生成）——这是它和 SFTDataset 的区别。


## PPO 两次长跑记录（2026-12-18）

> smoke 只证明代码链路能跑通；下面两次是在 rlaif 数据上把 PPO 真正跑了一段。**结论：reward 没有显著提升，不能作为效果证据。**

### 第 1 次：ppo_2h — 2700 步 / 53 min
- 数据：`dataset/rlaif-2h.jsonl` = rlaif 第 1–2700 条；留出 = 第 2701–2750 条（50）
- 参数：max_seq_len 192, max_gen_len 128, batch 1, lr 8e-8（cosine 到 8e-9）, clip 0.1, vf_coef 0.5, kl_coef 0.02, update_old_actor_freq 4
- 权重：`out/ppo_2h_512.pth`
- 训练 reward 窗口均值 −2.42 → −2.18，震荡无趋势；Avg Response Len 101.7（108 条日志里 72 条 = 128，仍顶到 cap）
- 留出 50：full_sft −2.541 vs ppo_2h −2.478，diff +0.064，SE 0.050，t=1.27（不显著），win 25 / lose 16 / tie 9
- 问题：`kl_ref = (actor_logp - ref_logp).mean()` 从 −0.097 漂到 −0.880（可为负，不是 KL），还被 0.02×kl_ref 直接加进 loss

### 第 2 次：ppo_k3 — 2500 步 / 82 min（修 KL 后，从 ppo_2h 权重继续）
- 代码改动 `trainer/train_ppo.py`：KL 换成 k3 非负估计器 `exp(r) − r − 1`，r = ref_logp − actor_logp（逐 token，按 final_mask 平均）；新增 `--resume_weights_from ppo_2h`（只载 actor/old/critic 权重，optimizer/scheduler/step 重置；ref 仍是 full_sft）
- 数据：rlaif 第 2751–5250 条（2500）；新留出 = 第 5251–5300 条（50）
- 权重：`out/ppo_k3_512.pth`
- KL_ref 全程 0.0000–0.0062（均值 0.0022），不再漂 → 修复生效
- reward 300-step 窗口：−2.64, −2.28, −2.49, −2.57, −2.42, −2.20, −2.05, −2.29, −2.00；整体 −2.353，无趋势；len 116.7
- 留出 50（旧）：base −2.541, ppo_2h −2.478, ppo_k3 −2.492
- 留出 50（新）：base −2.203, ppo_2h −2.242, ppo_k3 −2.219
- 所有 diff |t| < 1.3 → 不显著；ppo_2h 在旧留出的 +0.064 在新留出变成 −0.039 → 大概率是噪声
- 结论：KL 修好、训练过程正常，但 reward 没有可见提升；50 题留出的 SE≈0.06，要看出 +0.1 的差异需要几百题


### 长跑复现命令

```bash
# 数据切片（rlaif.jsonl 共 19502 行，0-based）
#   [0:2700]  -> rlaif-2h.jsonl          （第 1 次训练）
#   [2700:2750] -> 旧留出 50
#   [2750:5250] -> rlaif-cont-train.jsonl（第 2 次训练）
#   [5250:5300] -> rlaif-cont-holdout.jsonl（新留出 50）
cd trainer
# 第 1 次：ppo_2h，2700 步
python train_ppo.py --data_path ..\dataset\rlaif-2h.jsonl --reasoning 0 \
  --batch_size 1 --epochs 1 --num_workers 0 --max_seq_len 192 --max_gen_len 128 \
  --save_weight ppo_2h --save_interval 300 --log_interval 25 --update_old_actor_freq 4

# 第 2 次：ppo_k3，2500 步（修 KL 后，从 ppo_2h 权重续；optimizer/scheduler 重置）
python train_ppo.py --data_path ..\dataset\rlaif-cont-train.jsonl --reasoning 0 \
  --batch_size 1 --epochs 1 --num_workers 0 --max_seq_len 192 --max_gen_len 128 \
  --save_weight ppo_k3 --save_interval 300 --log_interval 25 --update_old_actor_freq 4 \
  --resume_weights_from ppo_2h
```
