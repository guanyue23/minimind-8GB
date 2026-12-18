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

## 问题记录（只留与训练本身有关的 2 条）

| # | 现象 | 原因 | 处理 |
|---|---|---|---|
| 1 | 默认 `max_gen_len=1536`、`max_seq_len=66` 对 8GB 太大 | 是给大显存/长文本的默认值 | smoke 用 `--max_seq_len 128 --max_gen_len 64`；**Avg Response Len 恒 64 → 被 max_gen_len 截断，没生成 EOS** |
| 2 | GRPO 每步 Actor Loss 0.000000 | `train_grpo.py:200` 的 ratio 写成 `exp(per_token_logps - per_token_logps.detach())` 恒等于 1（clip 永不触发，issue #563）；`:185` 又把 advantages 做了全 batch 零均值归一化，KL≈0 时标量 loss 就是 0 | 记录，不改；补跑时要修 |

## 复现（smoke）

数据下载（HF 数据集名 `jingyaogong/minimind_dataset`，走 hf-mirror）：
`rlaif.jsonl`（23.75 MB）→ `dataset/rlaif.jsonl`；前 200 行 → `dataset/rlaif-mini.jsonl`；短 prompt 12 条 → `dataset/rlaif-smoke.jsonl`。

备注：`RLAIFDataset` 的 `__getitem__` 返回 `{'prompt': ..., 'answer': ''}`（只有 prompt，答案由模型现场生成）——这是它和 SFTDataset 的区别。
