# MiniMind · 8GB 单卡复现（Pre-train + SFT）

> 学习性复现，不是原创项目。模型结构来自 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)（Apache-2.0）及 MokioMind 教程版本；本仓库记录我在 RTX 5060 Laptop 8GB 上跑通预训练 → SFT 的改法、踩坑和结果。

## 结果

| 阶段 | 步数 | loss | 耗时 |
|---|---|---|---|
| 预训练 | 39,900 / 79,390 | 7.33 → 2.0–2.4 | ~3 h |
| 全量 SFT | 6,100 | 2.09（最低 1.93） | ~40 min |

- 模型：约 26M 参数 Decoder-only（hidden 512 / 8 层 / 8 Q 头 / 2 KV 头 / head_dim 64 / vocab 6400 / 上下文 32768），RMSNorm、RoPE+YaRN、GQA、KV Cache、SwiGLU。
- 硬件：RTX 5060 Laptop 8GB；全程无 OOM。
- 配置：batch 16、梯度累积、bf16 混合精度、grad_clip 1.0、max_seq_len 512。

## 我改了什么

1. **8GB 显存适配**——重写 `trainer/train_pretrain.py` 的训练循环与 `trainer/trainer_utils.py`（学习率调度、日志、checkpoint 保存/续训）；把按 24GB 卡写的默认配置（batch 32 / 累积 8）改为 batch 16 + 梯度累积 + bf16 + 裁剪 1.0 + max_seq_len 512。
2. **SFT 数据读取修复**——SFT 数据是带 tools / tool_calls / reasoning_content 的嵌套 JSONL，直接 `datasets.load_dataset` 会报 schema cast 错；改为逐行 `json.loads`，并补齐 chat template 字段（字符串型 tool_calls 反序列化、functions→tools、补默认值）。
3. **loss mask**——SFT 只对 assistant 回复计算 loss（其余 label 置 -100），避免模型学习复述 user prompt。
4. **笔记**——`minimind_project_summary.md`：模型逐模块解释、训练流程、踩坑记录。

## 目录

| 路径 | 说明 |
|---|---|
| `trainer/train_pretrain.py` | 预训练（改写） |
| `trainer/trainer_utils.py` | 学习率、日志、checkpoint（改写） |
| `dataset/lm_dataset.py` | PretrainDataset / SFTDataset（含上面的数据修复） |
| `trainer/train_full_sft.py` … | 其余训练脚本来自 MiniMind 原仓库 |
| `model/MokioModel.py`、`model/model_lora.py` | 模型结构来自 MokioMind 教程版本，非本人原创 |
| `eval.py` | 推理入口 |
| `minimind_project_summary.md` | 学习笔记 |

## 复现（参考）

```bash
# 数据：从 MiniMind 原仓库下载 pretrain_t2t_mini.jsonl、sft_t2t_mini.jsonl 放到 dataset/
python trainer/train_pretrain.py --data_path dataset/pretrain_t2t_mini.jsonl \
  --save_dir ../out --batch_size 16 --accumulation_steps 8 --max_seq_len 512 \
  --learning_rate 5e-4 --dtype bfloat16 --hidden_size 512 --num_hidden_layers 8

python trainer/train_full_sft.py --data_path dataset/sft_t2t_mini.jsonl \
  --from_weight pretrain_512 --save_dir ../out --epochs 1 --batch_size 16 \
  --learning_rate 1e-5 --max_seq_len 512 --hidden_size 512 --num_hidden_layers 8
```

## 没有做的

- LoRA / PPO / DPO / GRPO 只读了训练代码并写机制笔记，**未实跑 RL**（8GB 显存与时间限制）。
- 没有做规模评测与推理速度基准。

## 许可

Apache-2.0，见 `LICENSE`（来自原仓库）。本仓库的改动同样按 Apache-2.0 发布，并保留原版权声明。
