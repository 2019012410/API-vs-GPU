# 基于Qwen3 14B量化模型的评论区红蓝攻防模拟

**2026.09 - 2026.12**

## 背景/Gap

针对自动 Agent 发起的评论区有害评论攻击，防御方用两块 16G 显卡搭建教师-学生防御队列，以本地算力对抗大规模 API 调用的 Agent 攻击，目标是蓝队防御成本远低于红队攻击成本。

## 技术栈

TRL、PEFT、bitsandbytes、Unsloth；Qwen3-14B QLoRA NF4、Qwen3-0.6B NF4+LoRA；OPD；EMA；AIOS FIFO；llama.cpp/GGUF。

## 方法

教师 Qwen3-14B 以 Unsloth QLoRA NF4 部署在 GPU0，攻击来临时对复杂攻击样本做测试时训练（TTT）；学生 Qwen3-0.6B 部署在 GPU1，由 AIOS FIFO 快速切换；教师学到攻击样本后，以 on-policy OPD 向学生蒸馏。

## 效果

- 2×T4（2×16GB）教师/学生评分峰值显存约 12.7 / 1.5 GB。
- AIOS FIFO 离线适配器 36.2 rows/s、直连 43.9 rows/s。
- 教师部分样本候选池 AUC 0.8702 → 0.9214，P2_diagnostic 0.9399。
- 学生 AUC 0.8671 → 0.8808；学生部分样本候选池 AUC 0.8960 → 0.9036。

## Rust 平台页面

![评论区红蓝攻防 Rust 本地平台页面（评论正文可见）](rust_replay/preview/final.png)
