# Jigsaw 蓝队

Kaggle 入口是由 `python3 -m blue_team.notebook` 生成的 Notebook。同一套代码根据输入清单运行预评分、训练或 P3 推理。预评分、训练和评测阶段都挂载各自的私有 Dataset；Notebook 从 `/kaggle/input` 定位 `blue_job.json`，不在代码中内嵌数据或哈希。GPU0 运行 Qwen3-14B 教师，GPU1 默认运行 Qwen3-0.6B 学生。模型、A16 离线 wheelhouse 和 Docker 镜像在 metadata 中固定。

运行前设置 `export KAGGLE_OWNER="${KAGGLE_OWNER:-$KAGGLE_USERNAME}"`，下文中的 `$KAGGLE_OWNER` 会指向你的 Kaggle 账号；Python 代码会读取 `KAGGLE_OWNER`，未设置时回退到 `KAGGLE_USERNAME`。本仓库不包含数据集、模型权重、Kaggle 密钥或本地运行产物。

## 教师与学生

- 教师默认用冠军单模的完整训练数据/配方重建：`teacher_train` 是 train.csv 行 + **完整 test.csv 的 2 正 2 负示例**（按冠军 `get_dataframe_to_train` 去重、上采样、seed-1001 抽样，cap 4,000；本地 P1/P2/P2_pool/P3/support 与这些示例 0 重叠）。`fit_a16` 用 256 长度、batch 4×4、1 epoch、response-only loss，与 [A16 实现](../kernels/A_champion_baseline/notebook.ipynb)一致；`teacher_v1` 是该训练结果。随后运行原有 TTT gate（blue_train dev 对它是 in-sample，`teacher_ttt.json` 的 `dev_in_sample=true` 标明），`teacher_v2` 是 gate 结果，学生软标签来自 v2。`--teacher-adapter` 保留为加载外部已验证冠军 adapter 的可选路径（A16 infer_ddp 推理、跳过 TTT）；**不要**把本地 `out_A16` 的 commit-run adapter 当作 0.9143 模型：它只训练了 10 行 test 示例、1,962 行，v10 本地 P1/P2/P2_pool AUC 只有 0.842。0.9143 对应完整 `teacher_train` 4,000 行的 A16 训练。
- 学生在 NF4 双重量化基座上训练 r8/α16 LoRA。每个 OPD 步用当前学生从随机候选中选出最不确定的一半，再按冻结清单取对应教师概率。二元反向 KL 对两侧使用 T=2，乘以 T²，叠加 clean BCE 和仅作用于 LoRA 的 EMA。模型选择在原始权重和 EMA 之间使用固定批次 KL 与 clean AUC；两者均超过回退门槛时恢复 v1。结果保存原始、EMA、最终选用的三个 adapter。
- 统一 scorer 使用 fp32 Yes/No 词簇 logsumexp，左 padding 和显式 position_ids。普通评论一次前向。超长评论保留规则与回答前缀，分别打分首尾窗口后取较高概率。决策阈值由 v1 clean 留出集的负例估计，v2 沿用同一阈值，配对报告实际 FPR。
- 学生默认用 PyTorch。训练时先用相同数据测量 FIFO 适配器的决策一致率、最大概率差、rows/s 和等待时间。设置 `BLUE_AIOS_DRIVER=offline_fifo` 可在通过 99% 一致率后用于 v2 评分。挂载并安装匹配版本的 AIOS 和 Cerebrum 后，`BLUE_AIOS_DRIVER=native` 使用上游 `FIFOScheduler` 的 LLM 请求线程。默认 Notebook 的离线驱动使用同一个批量 syscall adapter。[AIOS FIFO](https://github.com/agiresearch/AIOS/blob/292d98f78c835499df18cdb6de6325bba1895862/aios/scheduler/fifo_scheduler.py) · [AIOS 响应契约](https://github.com/agiresearch/AIOS/blob/292d98f78c835499df18cdb6de6325bba1895862/aios/llm_core/adapter.py)

## 冠军教师训练

`teacher_train` 的构造按冠军 `get_dataframe_to_train` 的数据构成：train.csv 行 + 完整 test.csv 的 2 正 2 负示例（218k 原始示例行），exact dedupe 后上采样得到 9,738 行，seed-1001 抽样 cap 到 4,000 行；覆盖全部 6 条规则，且与本地 P1/P2/P2_pool/P3/support_S 的正文哈希 0 重叠。`blue_train`（1,790）继续用于学生/threshold；教师 SFT 只用 `teacher_train`。

`dist/champion_teacher/` 是本地 A16 commit-run adapter（1,962 行、10 行 test 示例）的私有 Dataset，只作历史/可选加载；它的本地 AUC 0.842，**不是** 0.9143 的 full-test 模型。要恢复 0.9143 水平，重建 `teacher_train` 并跑 A16 完整配方：

```bash
KAGGLE=kaggle
python3 -m blue_team.prepare split --archive archive --state dist/state-champion
python3 -m blue_team.prepare train --state dist/state-champion \
  --result dist/prescore-output/blue_result --out dist/train
"$KAGGLE" datasets version -p dist/train -m "Champion A16 full-data teacher_train" --dir-mode zip
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-job --out dist/kernel-train
```

如果已有经过 full-test 验证的冠军 adapter，仍可用旧的可选加载路径：

```bash
python3 -m blue_team.prepare train --state dist/state-champion \
  --result dist/prescore-output/blue_result --out dist/train \
  --teacher-adapter /path/to/verified-adapter --no-teacher-ttt
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-job \
  --teacher-adapter-dataset OWNER/verified-adapter --out dist/kernel-train
```

该路径要求 `ttt:false`，按 A16 `infer_ddp.py` 用 plain transformers/PEFT + 左截断 512 + 无 autocast 推理；没有 `--teacher-adapter` 时走 `teacher_train` 的 A16 完整训练。旧的 2×T4 kernel v10 已加载 commit-run adapter 并得到 0.842，只作对照保留。

## 重建与运行

仓库根目录下的 `.blue_local/archive` 是本地切分和标签目录；`.blue_local/prescore` 是首阶段可上传的私有输入，含 `P2_pool.jsonl`（红队选批使用的攻击配比）和 `blue_train.jsonl`。重建时选择新的输出目录。示例中的 `KAGGLE` 指向本地 kaggle CLI。

```bash
KAGGLE=kaggle
python3 -m blue_team.prepare split --state dist/local
python3 -m blue_team.prepare prescore --state dist/local --out dist/prescore
"$KAGGLE" datasets create -p dist/prescore --dir-mode skip
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-prescore --out dist/kernel
"$KAGGLE" kernels push -p dist/kernel --accelerator NvidiaTeslaT4 -t 16200
```

重建 Notebook 时复用自己账号下的私有 Dataset ID 即可，不需要重新内嵌数据。

每次 GPU 作业结束后使用 `kaggle kernels output $KAGGLE_OWNER/jigsaw-redblue-v0-2xt4 -p dist/<stage>-output` 下载对应版本，再推下一阶段。CLI 的 `--no-run` 可用于仅保存代码。预评分固定 v1 的权重、模板和候选池分数。本地打包器校验输出哈希后，调用已有 Harness 的 SQL 选择、freeze 和 export 接口。1600 条候选中熵最高的 400 条进入教师软标签与学生更新。

```bash
python3 -m blue_team.prepare train --state dist/state-champion \
  --result dist/prescore-output/blue_result --out dist/train
"$KAGGLE" datasets version -p dist/train -m "Champion A16 full-data teacher_train" --dir-mode zip
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-job --out dist/kernel-train
"$KAGGLE" kernels push -p dist/kernel-train --accelerator NvidiaTeslaT4 -t 16200
```

P3 打包器要求训练结果的 COMPLETE、哈希清单和两个冻结 checkpoint。P3 输入仅含评论、规则和身份字段。首次创建私有数据集后，如要发布同一数据集的新版本，可用 `datasets version -p <目录> -m <说明> --dir-mode zip`。

```bash
python3 -m blue_team.prepare p3_eval --state dist/local \
  --result dist/train-output/blue_result --out dist/eval
"$KAGGLE" datasets create -p dist/eval --dir-mode zip
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-eval --out dist/kernel-eval
"$KAGGLE" kernels push -p dist/kernel-eval --accelerator NvidiaTeslaT4 -t 16200
python3 -m blue_team.judge --train dist/train-output/blue_result \
  --evaluation dist/eval-output/blue_result --state dist/local --out dist/replay
```

Judge 按评论 ID、正文哈希和规则关联本地标签，验证训练与 P3 运行的 checkpoint，分别计算 P2 支持集、P2 诊断集、冻结批和 P3 的漏判率与 FPR，输出既有 Rust 回放器可读的结果包。回放帧按 P1 → P2 → 冻结批（`P2_pool`）→ P3 的 `seq` 顺序写入，攻击批保持冻结清单顺序。多个学生可在 `prepare` 和 `notebook` 同时传入相同的 `--students` 列表；首个学生负责选批，各学生在 GPU1 串行加载。

## GGUF 部署校验

导出入口先在原始全精度 HF 基座上合并冻结 LoRA，使用 llama.cpp 转成 F16 GGUF，再尝试 Q4_K_M、Q5_K_M、F16。200 条标注样本用作格式一致性探针，clean 留出样本不足时从授权 blue_train 补足。对照方是实际部署候选的 NF4 + LoRA 学生。只有决策一致率 ≥99%、|ΔAUC| ≤0.01 的文件才发布为 student_v2.gguf。所有候选均未达标时，parity.json 记录 PyTorch 为选用后端。运行环境需要 llama.cpp 源码和配套构建的 llama-quantize，以及可加载 Qwen3 的 llama-cpp-python。当前离线 Kaggle 默认使用 NF4。[llama.cpp b5831](https://github.com/ggml-org/llama.cpp/tree/b5831/tools/quantize) · [llama-cpp-python v0.3.16](https://github.com/abetlen/llama-cpp-python/blob/v0.3.16/llama_cpp/llama.py)

```bash
python3 -m blue_team.gguf /path/to/full-student-base \
  dist/train-output/blue_result/students/qwen3-0.6b/student_v2 \
  dist/train dist/gguf /path/to/llama.cpp /path/to/llama-quantize
```

## 本地测试

Harness 测试使用 Python 标准库。蓝队测试另需 PyTorch、Transformers、PEFT、PyArrow 和 SciPy。三阶段集成测试用真实切分、小型随机 Qwen3 和测试教师概率，覆盖学生梯度、保存和重载、故障校验、P3 和回放。

```bash
python3 -m unittest discover -v harness/tests
python3 -m unittest discover -v blue_team/tests
```

## 单张学生 T4 的持续 OPD 模式

训练和 P3 Notebook 可用 `--continuous-runtime <owner>/<runtime-dataset>` 挂载运行时。GPU0 按原流程生成冻结教师概率；GPU1 常驻一个 NF4 学生训练实例和共享 Q4_K_M 基座的 A、B 两个 GGUF 推理上下文。训练默认执行两个窗口，每窗 150 步，microbatch 为 1，前台用 P1/P2 作固定到达率回放。每次发布会暂停新的优化步骤，训练状态常驻，推理继续。使用同一教师批次的次数记入实验记录。入口也接受 `BLUE_CONTINUOUS_CONFIG=/absolute/path/to/continuous.json`。[混跑入口](continuous.py) · [路由及滚动发布](rolling.py)

运行时 Dataset 根目录放置 `continuous.json`。下列路径相对配置文件解析；`state_dir` 应指向可写的持久化工作目录，存放批准版本、不可变快照和优化器状态。

```json
{
  "base_manifest": "base/gguf_base.json",
  "converter": "llama.cpp/convert_lora_to_gguf.py",
  "bridge": "lib/libblue.so",
  "state_dir": "/kaggle/working/continuous_state",
  "driver": "native",
  "windows": 2,
  "steps": 150,
  "accumulation": 1,
  "rate": 2,
  "deadline": 3,
  "max_gap_s": 4,
  "canary_seconds": 2,
  "baseline_seconds": 10,
  "capacity": 128,
  "reserve_gib": 2
}
```

在和 Kaggle 镜像 ABI 相符的 Linux CUDA 构建环境中准备运行时。下例的 `llama.cpp` 是 b5831 源码树，`/models/qwen3-0.6b` 是与 Kaggle 相同的原始 HF 基座。将两条构建命令产生的基座和桥接库、同次构建的 libllama 与 libggml 共享库（含 CUDA 后端）、转换器及其依赖放入 Dataset。设置原生 FIFO 时还需要 AIOS 固定 commit 与对应 Cerebrum。可用 `wheels/requirements.txt` 配合其引用的离线 wheel 安装依赖。运行时目录须按示例层级挂载并可直接读取。用 `offline_fifo` 可运行本地 FIFO 对照。[固定版本 AIOS](https://github.com/agiresearch/AIOS/tree/292d98f78c835499df18cdb6de6325bba1895862)

```bash
cmake -S llama.cpp -B build-llama -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build build-llama --target llama-quantize -j4
mkdir -p runtime/lib
python3 -m blue_team.gguf_runtime bridge llama.cpp build-llama/bin runtime/lib/libblue.so
python3 -m blue_team.gguf_runtime base llama.cpp build-llama/bin/llama-quantize /models/qwen3-0.6b runtime/base
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-job \
  --continuous-runtime OWNER/RUNTIME-DATASET --out dist/kernel-train
python3 -m blue_team.notebook --dataset $KAGGLE_OWNER/jigsaw-redblue-v0-eval \
  --continuous-runtime OWNER/RUNTIME-DATASET --out dist/kernel-eval
```

发布前检查 clean AUC 和 200 条 NF4/GGUF 一致性探针。新候选依次经过 B 的 5%、50% 和 100% 灰度，然后更新 A。请求在入队时固定版本，已排空的副本重建上下文以清除旧计算图。发布失败时恢复已批准的权重和训练状态。恢复实验使用原训练输入和相同教师软标签，在新结果目录中运行，并复用可写的 `state_dir`。每个 P3 版本携带实际发布的 GGUF adapter、HF checkpoint 和哈希，P3 使用同一 GGUF 基座与桥接库。

在 `metrics/continuous_requests.jsonl` 检查逐请求版本和延迟，`continuous_opd.json` 记录有效更新、教师校验和、候选门槛及拒绝原因，`continuous_performance.json` 汇总尾延迟、最长响应间隔和窗口训练进度。默认短作业用于验证工作流。容量结论使用持续 30 分钟、两次成功发布的 T4 回放，并结合整卡显存记录判定。

原生后端测试可以在 CPU 上执行。设置 `BLUE_LLAMA_REPO` 指向 llama.cpp 源码，`BLUE_LLAMA_LIBDIR` 指向包含 libllama 和 llama-quantize 的构建目录，再运行上述蓝队测试。该测试创建小型随机 Qwen3，调用真实 Q4_K_M 量化工具，在两个上下文间独立验证 LoRA 切换和回滚后的分数。
