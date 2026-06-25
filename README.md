# EMS — Efficient Memory / KV-Cache for LLM Inference

整理后的研究代码库，包含若干 KV cache 压缩 / 淘汰算法在 LLaMA 与 Mistral 上的实现，以及在 LongBench、lm-eval-harness、HELM、Streaming、Needle-in-a-Haystack、PPL 等 benchmark 上的评测脚本。

> 原始代码来自 [H2O](https://github.com/FMInference/H2O) 工程衍生，本仓库是个人研究分支，包含一个内部命名为 **MyAlg** 的方法以及对照算法（H2O / CAM / SnapKV / StreamingLLM-Sink）。

## 1. 目录结构

```
EMS_organized/
├── README.md                  本说明（新）
├── docs/
│   └── README_original.md     工程原始 README（H2O 教程，可作背景资料）
│
├── configs/                   JSON 配置：模型路径、数据集 prompt 模板、最大长度
│   ├── model2path.json
│   ├── model2maxlen.json
│   ├── dataset2prompt.json
│   └── dataset2maxlen.json
│
├── runners/                   Python 入口脚本（对应不同 benchmark）
│   ├── longbench/             LongBench 推理脚本（含多个变体：ablate / debug / obs / ori / time / tk）
│   ├── lm_eval_harness/       run_lm_eval_harness.py + generate_task_data.py
│   ├── helm/                  run_helm.py
│   ├── streaming/             run_streaming.py
│   ├── summarization/         run_summarization.py
│   ├── text_generation/       run_text_generation.py
│   ├── needle/                run_needle_in_haystack.py
│   └── ppl/                   run_ppl_eval.py
│
├── models/                    KV-cache 算法在 LLaMA / Mistral 上的具体实现
│   ├── streaming_llm/         StreamingLLM 官方实现（attention sink + rolling window）
│   ├── utils_hh/              H2O Heavy-Hitter 在 LLaMA / GPT-NeoX / OPT 上的早期实现
│   ├── utils_real_drop/       真正物理丢弃 KV（非 mask）的版本
│   ├── utils_lm_eval/         核心：所有方法的 fixBudget / ratioBudget 变体（见 §3）
│   └── utils_longbench/       LongBench metrics
│
├── kernel/                    自定义 CUDA / Triton flash-attention 内核
│   ├── block_sparse_flash_attention.py
│   ├── flash_attn_score.py
│   ├── flash_attn_triton.py
│   ├── pit_sparse_flash_attention_v2.py
│   ├── streaming_kernel.py
│   ├── torch_attention.py
│   └── test_correctness.py / test_kernel.py / test_time.py
│
├── shell_scripts/             所有 .sh 启动脚本，按 benchmark 与模型分组
│   ├── root/                  原仓库根目录的 run.sh / run_alloc.sh / run_longbench*.sh / run_thrd.sh / run_ppl_*.sh / run_myalg_card{1,2,3}.sh
│   ├── longbench/             LongBench (LLaMA-2) 启动脚本与日志
│   ├── longbench_llama3/      LongBench (LLaMA-3)
│   ├── longbench_longchat/    LongBench (LongChat)
│   ├── longbench_mistral/     LongBench (Mistral)
│   ├── lm_eval/  lm_eval2/    lm-eval-harness
│   ├── helm/                  HELM
│   ├── streaming/             StreamingLLM eval
│   ├── summarization/         CNN/DailyMail、XSUM
│   ├── ppl_eval/              PG-19 / WikiText 上的 PPL 评测
│   ├── perf_time/             时延 / 吞吐 micro-benchmark
│   ├── efficiency/            efficiency 测试（A100 等）
│   ├── needle/                Needle-in-a-Haystack
│   └── generation/            text generation 例子
│
├── evaluation/                LongBench / lm-eval 结果评分脚本
│   ├── evaluate_task_result.py
│   ├── run_longbench_eval.py
│   ├── run_longbench_eval_ablate.py
│   ├── run_longbench_eval_de.py
│   └── run_longbench_eval_norepeat.py
│
├── analysis/                  实验结果统计与画图
│   ├── perf_analysis.py / perf_analysis_tk.py
│   ├── sta.py
│   └── my_utils/              de_repeat / draw_ablation / draw_bar(_h) / eval_dict / test
│
├── tasks/                     lm-eval-harness 任务工具
├── tests/                     test_*.py / test_*.sh / test_sample.md
│
├── third_party/               第三方 benchmark 框架（已嵌入仓库）
│   ├── helm/                  CRFM HELM 框架副本（含 docs/scripts/src）
│   ├── lost_in_the_middle/    "Lost in the Middle" benchmark（prompts/metrics）
│   └── deepmind-pg19/         PG-19 数据集辅助
│
├── data/                      ⚠ 仅小样本数据
│   ├── mt_bench.jsonl
│   └── PaulGrahamEssays/      流式生成用文本
│
└── stats/                     小型统计输出
    ├── df_ori.csv / pivot_table_ori.csv
    ├── output.xlsx
    └── lb_log.txt
```

## 2. 实现的算法

| 方法 | 说明 | 关键文件 |
|------|------|---------|
| **Full** | 不做任何裁剪的基线 | 直接调用 HF transformers |
| **Local / Sliding** | 仅保留最近 N 个 token | `recent_ratio` 参数 |
| **Sink (StreamingLLM)** | attention sink + 滑窗 | `models/streaming_llm/`、`models/utils_lm_eval/modify_*_sink_*` |
| **H2O** | Heavy-Hitter Oracle，按累计 attention 分数保留 token | `models/utils_lm_eval/modify_*_h2o_*`、`models/utils_hh/` |
| **CAM** | Cache Merging | `models/utils_lm_eval/modify_*_cam_*` |
| **SnapKV** | 基于观察窗口的 KV 选择 | `models/utils_lm_eval/modify_*_snapkv_*` |
| **MyAlg** | 自研方法（含 simplify / abssim / glo / loc / ksim / vsim / tk_simplify / merge 等多种消融变体） | `models/utils_lm_eval/modify_*_myalg_*` |

文件名后缀约定：

- `_fixBudget` ：固定预算（绝对 token 数）
- `_ratioBudget` ：按比例预算（占 prompt 长度比例）
- `_fa` ：基于 FlashAttention 的实现
- `_ppl` ：用于 PPL 评测的版本（生成阶段不裁剪）
- `_obs` ：observation window 变体
- `_ablate` / `_simplify` / `_simplify2` / `_noexpand` ：消融实验
- `_glo` / `_loc` / `_ksim` / `_vsim` / `_abssim` ：相似度与窗口策略消融
- `_tk_simplify` / `_tk_simplify_merge` ：top-k 简化与合并版本
- `_backup` ：旧版备份，不参与正式实验

入口脚本（如 `runners/longbench/run_longbench_pred.py`）的开头通过 `from utils_lm_eval.modify_*_fa_simplify import ...` 切换具体使用哪个变体——多余的实现以注释形式保留。

## 3. 快速开始

### 3.1 环境

```bash
# 严格依赖 transformers==4.37.0（运行时会 assert 检查）
pip install torch>=1.12 transformers==4.37.0 accelerate datasets tqdm
pip install lm-eval crfm-helm   # 若运行 lm-eval-harness / HELM
```

### 3.2 LongBench 推理（最常用）

```bash
# 1) 准备数据：把 LongBench jsonl 放到 data/LongBench/（见 §1 提示）
# 2) 配置：编辑 configs/model2path.json，指向本地模型路径
# 3) 运行：选用 shell_scripts/longbench{,_llama3,_longchat,_mistral}/run_*_1.sh
bash shell_scripts/longbench/run_myalg_1.sh        # MyAlg
bash shell_scripts/longbench/run_h2o_1.sh          # H2O
bash shell_scripts/longbench/run_cam_1.sh          # CAM
bash shell_scripts/longbench/run_full_1.sh         # Full baseline
# 4) 评测
python evaluation/run_longbench_eval.py
```

> 注意脚本里的 `python -u run_longbench_pred.py` 假设入口脚本在工作目录，本目录中入口已迁移到 `runners/longbench/`，运行前请将脚本中的路径改为 `python -u runners/longbench/run_longbench_pred.py`

### 3.3 PPL 评测

```bash
bash shell_scripts/ppl_eval/run_ppl_full.sh
bash shell_scripts/ppl_eval/run_ppl_h2o.sh
bash shell_scripts/ppl_eval/run_ppl_myalg_2p.sh    # MyAlg 2% budget
bash shell_scripts/ppl_eval/run_ppl_myalg_5p.sh
bash shell_scripts/ppl_eval/run_ppl_myalg_10p.sh
bash shell_scripts/ppl_eval/run_ppl_sink.sh
```

### 3.4 lm-eval-harness / HELM / Streaming / Summarization

详见 `docs/README_original.md`，本目录的 `runners/lm_eval_harness/`、`runners/helm/`、`runners/streaming/`、`runners/summarization/` 与 `shell_scripts/` 下对应子目录。

### 3.5 Needle-in-a-Haystack

```bash
bash shell_scripts/needle/eval_full.sh
# 子目录 llama2/ llama3/ longchat/ mistral/ 中按模型分别提供脚本
```

### 3.6 性能 / 时延 micro-benchmark

```bash
bash shell_scripts/perf_time/test_group1.sh        # 普通 GPU
bash shell_scripts/perf_time/test_group1_a100.sh   # A100
# kernel 单元测试
python kernel/test_kernel.py
python kernel/test_time.py
```

## 4. 主要参数（共通）

| 参数 | 含义 |
|------|------|
| `--model_arch` / `--model_name` | `llama` / `mistral` 等 |
| `--enable_small_cache` | 启用 KV 裁剪（否则 Full） |
| `--heavy_ratio` / `--recent_ratio` | H2O 的 heavy-hitter / 最近窗 比例 |
| `--heavy_budget` / `--recent_budget` | 固定预算版本对应的 token 数 |
| `--method` | 在新版入口脚本中切换 myalg/h2o/cam/snapkv/sink |
