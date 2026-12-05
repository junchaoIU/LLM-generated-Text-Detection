# OpenDetectRL

[![OpenDetectRL License: Apache-2.0](https://img.shields.io/badge/OpenDetectRL-Apache--2.0-blue.svg)](LICENSE)

An open-source toolkit for **LLM-generated text detection**, built around the [DetectRL](https://github.com/junchaoIU/DetectRL) benchmark (NeurIPS 2024 Datasets & Benchmarks Track).

**定位**：文本检测、数据构建、攻击、训练、校准、评估与报告的统一实验框架。
原生核心与可选外部适配器结合，吸收 DetectZoo、MGTEVAL、IMGTB、MGTBench 2.0、TextAttack、MarkLLM 和 RAID 的已有能力；不把统一接口或攻击评估宣称为独有创新。框架仍处于研究开发阶段，实现状态与真实模型验收状态分开记录。

> 开发路线图见 [plan.md](plan.md)。检测器仅在 DetectRL-X 实验结果出来且确认无误后勾选；代码实现或单元测试通过不代表实验验证完成。其他条目仍记录实现进度。

---

## Installation

### Prerequisites

- Python >= 3.9
- 核心依赖：NumPy、scikit-learn（安装时自动解析）
- 可选模型检测／训练：PyTorch >= 2.0、Transformers >= 4.30

### Quick Install

```bash
git clone -b dev/opendetectrl https://github.com/junchaoIU/LLM-generated-Text-Detection.git
cd LLM-generated-Text-Detection/OpenDetectRL
python -m pip install -e ".[dev]"  # 先安装核心与测试工具，不下载模型
# 模型检测、训练、报告与本地 Web 所需的可选依赖：
# python -m pip install -e ".[detectors,attacks,experiments,training,report,server,dev]"
```

依赖分组：`detectors`、`attacks`、`experiments`（YAML）、`training`（HF Trainer）、`report`（绘图）、`server`（本地 Web）、`api`（HF 数据）、`textattack`、`markllm`、`dev`。`all` 安装这些分组的依赖；MarkLLM 原始后端及依赖冲突的外部工具仍需在独立环境安装固定上游版本，不在运行时自动安装。

### Verify

```bash
# 核心测试：可选依赖缺失的用例会明确跳过
python -m pytest tests/test_core.py tests/test_datasets.py tests/test_robustness.py tests/test_integrations.py tests/test_workflows.py tests/test_deep_acceptance.py tests/test_individual_acceptance.py -q
python -m ruff check opendetectrl tests examples scripts --select E9,F
# 安装模型／训练等可选依赖后运行全量回归：
# python -m pytest tests/ -q
```

### GitHub 更新范围

当前版本为研究开发版 `0.0.1`，本次整理不表示全部功能或科学效果已验收，也不表示已发布到 PyPI。GitHub 更新包含源码、配置、测试、文档、示例与 CI；根目录及子包的 `.gitignore` 排除模型权重、数据缓存、日志、实验输出和隔离依赖。`runs/` 中的矩阵与报告是本地验收证据，不随普通 GitHub 更新上传；下文状态是该证据的摘要，完整第三方后端运行需另行准备资源。

### 许可证

OpenDetectRL 子包中本项目拥有授权的原创代码、配置、示例与文档采用 [Apache License 2.0](LICENSE)。包元数据使用 SPDX 标识 `Apache-2.0`；wheel 与源码发行包包含 LICENSE 和[第三方通知](opendetectrl/integrations/THIRD_PARTY_NOTICES.txt)。构建工具要求 `setuptools>=77.0.0`，运行时 Python 要求仍为 3.9 及以上。

顶层论文列表保留原有 MIT 声明，不代表 OpenDetectRL 子包采用 MIT；此 LICENSE 不变更子包之外内容的授权。第三方源代码、依赖、模型权重与数据遵循各自条款，已有版权与许可通知保留。外部工具仅通过适配器调用；未确认的第三方许可状态仍未确认，不因本项目采用 Apache-2.0 而获得重新分发授权。

---

## Usage

### 统一实验平台

```bash
# 在 OpenDetectRL 目录内，先运行不下载模型的流程示例
python -m opendetectrl.cli evaluate examples/pipeline_demo.json
python -m opendetectrl.cli doctor examples/pipeline_demo.json
# 安装后的等价入口：opendetectrl evaluate examples/pipeline_demo.json
# 可选本地界面：opendetectrl serve --root runs --port 8000
```

`diagnostic_length` 仅用于验证流程，不是科学检测基线。示例产生严格 JSON、逐 batch 分数、SQLite 状态／断点和 HTML 报告；默认不保存原文。新增接口位于 `opendetectrl.experiments`，原有入口和已提交 Slurm 实验保持不变。已修复无 Torch 的核心导入和旧评估入口基线运行信息的序列化错误；历史真实实验不因代码修复自动补跑。

外部方法使用 `detectzoo:method`、`mgteval:method`、`mgtbench2:method` 命名空间，不覆盖原生方法。来源与版本见 `opendetectrl/integrations/catalog.py`，许可证通知见 `opendetectrl/integrations/THIRD_PARTY_NOTICES.txt`。`needs_setup`／`unverified` 不代表方法已验收；缺依赖、权重或拟合产物时不使用伪算法代替。

本轮深化与验收清单（功能通过不等于方法效果验收）：

| 能力 | 已验收范围 | 仍未验收的边界 |
|---|---|---|
| TextAttack | 真实 0.3.10 的 DeepWordBug、TextFooler、TextBugger、BAE；真实语义约束、改词约束、查询预算、检查点导出 | CUDA 并行未运行；搜索恢复入口未实现；wheel 与冻结 commit 等价性未确认 |
| MarkLLM | 25 算法逐项检查：17 项 CPU 运行通过，PF／ITSEdit 核心通过但上游无 token 可视化 | 6 项待专用资源／配置；真实质量与检出率尚未评估 |
| 对抗训练 | train／fewshot 小测通过；真实 TextAttack＋tiny HF warmup—反馈—训练—独立评估通过 | 正式训练效果；归因／增量／特征模型的对抗训练组合尚未实现 |
| 持久任务历史 | 跨重启历史、事件、报告，显式恢复与终态保护，重复 Web 服务拒绝 | 公网多用户部署、任意任务的自动阶段恢复 |
| 资源管理 | PyTorch 线程恢复、真实进程间文件锁、观测预算和模型生命周期回归 | 真实 GPU 资源行为；不是硬显存／系统 CPU 配额 |
| 外部检测器 | 89 名称逐项检查：29 项打分与冻结上游一致，AdaDetectGPT 修复路径与作者核心公式小测一致，2 项正确拒绝非标量特征 | 57 项未完成打分验收；AdaDetectGPT 冻结上游原始默认配置仍失败，修复小测不代表论文效果验收 |

最新逐项证据见 `runs/individual_acceptance/matrix.json` 与 `matrix.html`；每项记录通过层级、源码版本、缺失条件或失败原因。本次整理后的全量回归 **496 passed、6 skipped**；屏蔽可选依赖的 core 模拟 **283 passed、42 skipped**，跳过项不计为功能验收。AdaDetectGPT 新证据位于 `runs/individual_acceptance/ada_repair/`，历史失败记录保留。本轮没有效果排名或新增 GPU 作业；尚未实测的检测器保持未勾选。完整边界见 [使用指南](docs/usage.md#统一实验平台)。

### Detection

```python
from opendetectrl import load_detector, list_detectors

detector = load_detector("roberta_openai")          # or any registered detector
results = detector.predict(["Hello world!", "This is AI-generated text."])
for r in results:
    print(f"score={r.score:.4f}  label={r.label}")  # higher score = more AI
```

### Balanced Sampling

Every dataset sample carries `domain` / `generator` (model) / `language`
metadata. Use balanced sampling to draw an equal number of samples from
each **domain × model × language** combination (labels balanced too):

```python
from opendetectrl.datasets import load_dataset, sample_balanced

ds = load_dataset("detectrl_x")

# Load a split with balanced sampling in one call
# 自定义示例：每个 domain × model × language × label 组各取 20 条
samples = ds.load_balanced(split="test", n_per_group=20)

# Or balance-sample an existing sample list
balanced = sample_balanced(ds.load(split="test"))   # n_per_group=None -> min group size
```

### Attacks

22 adversarial attacks (paraphrase, back-translation, character / word /
sentence-level perturbation, hybrid) transform AI texts to dodge detectors:

```python
from opendetectrl import load_attack, list_attackers

print(list_attackers())                         # 22 registered attacks
attacker = load_attack("char_typo")
attacked = attacker.attack(["This text was generated by GPT-4."])
```

### Detector × Attack Robustness Matrix

对配置的检测器与攻击器生成 AUROC（含下降量 `Δ`）、ASR 等指标矩阵。旧接口跨检测器共享不依赖目标反馈的攻击变体；新实验运行器中的目标反馈攻击按目标隔离缓存：

```python
from opendetectrl import evaluate_robustness

matrix = evaluate_robustness(
    detectors=["roberta_openai", "fast_detect_gpt"],
    attackers=["char_typo", "dipper_paraphrase"],
    test_texts=test_texts, test_labels=test_labels,
    train_texts=tr_texts, train_labels=tr_labels,  # optional: calibrate threshold
)
print(matrix.render_markdown())
matrix.save("robustness.json")
for det in matrix.detectors:
    print(det, "->", matrix.most_effective_attack(det))
```

### Evaluate All Detectors

End-to-end evaluation of every registered detector on DetectRL-X
(language-filtered + balanced sampling), with per-detector status,
metrics and multi-dimensional slices recorded under `examples/results/`:

正式评估统一使用 DetectRL-X 英文子集，按领域 × 生成模型 × 标签分成 48 组，每组 50 条、seed=0；train/test 各 2,400 条，human/AI 各 1,200 条。各检测器共享相同采样数据，train 校准阈值、test 比较指标。默认值集中在 `opendetectrl/core/config.py`；小规模 smoke 测试需显式覆盖采样数，不与正式结果混用。

```bash
# 本地／已配置计算节点：下载需单独执行，可能占用较大磁盘空间
python examples/download_models.py
# 统一正式评估：先准备真实模型，英文每组 50 条，train/test 各 2400 条
python examples/evaluate_detectrl_x.py

# 集群示例：在 OpenDetectRL 目录提交，先按自己的集群调整分区与资源
# export OPENDTRL_MODEL_CACHE=/path/to/large-model-cache
# export CONDA_SH=/path/to/conda/etc/profile.d/conda.sh
# mkdir -p examples/results
# sbatch examples/run_download_models.slurm
# sbatch examples/run_en_balanced.slurm
```

More examples in the [usage guide](docs/usage.md).

---

## Roadmap Checklist

### Core Framework
- [x] Registry pattern (`load_detector` / `load_attack` factory)
- [x] `DetectionResult` unified output (score / label / confidence / metadata)
- [x] `BaseDetector` interface (`score(texts) -> ndarray`)
- [x] `SourceModel` abstraction (HF models / OpenAI API)
- [x] `HFSourceModel` implementation (tokenizer / logits / log-likelihood)
- [x] 本地模型预检、缓存解析与生命周期管理（不自动下载缺失权重）
- [x] `BaseAttacker` interface (`attack(text) -> text`)
- [x] `Evaluator` (AUROC / AUPRC / Accuracy / F1 / FPR@X calibration)
- [x] Detector × Attack matrix evaluation（与同类工具共享的能力，不宣称独有）
- [x] 批处理、进程隔离与 CPU 资源管理
- [ ] 真实 GPU 显存与 CUDA 并行验收

### Detectors — Zero-shot / Statistical
- [ ] Perplexity / Log-Likelihood / Entropy / Log-Rank
- [ ] DetectGPT
- [ ] Fast-DetectGPT
- [ ] NPR / LRR
- [ ] Binoculars
- [ ] DNA-GPT
- [ ] Ghostbuster
- [ ] GECScore
- [ ] BiScope
- [ ] RepreGuard
- [ ] POGER
- [ ] AdaDetectGPT
- [ ] SeqXGPT
- [ ] GPT-who
- [ ] LLMDet
- [ ] GLTR
- [ ] Stylometric
- [ ] Sniffer
- [ ] Polish Ratio
- [ ] Text Fluoroscopy

### Detectors — Supervised / Neural
- [ ] RoBERTa-base / RoBERTa-large (OpenAI detector)
- [ ] DeBERTa classifier
- [ ] Grover
- [ ] RADAR
- [ ] ReMoDetect
- [ ] DeTeCtive
- [ ] DAMAGE
- [ ] Generic HF classifier (`hf_classifier`)
- [ ] MPU
- [ ] Deepfake Text in the Wild
- [ ] OOD Detection
- [ ] OUTFOX
- [ ] Raidar
- [ ] CoCo
- [ ] ConDA
- [ ] TweepFake
- [ ] GPT Paternity Test
- [ ] Ship of Theseus
- [ ] CheckGPT
- [ ] DRGD
- [ ] NOTAI.AI

### Detectors — Watermark
- [ ] KGW watermark detection
- [ ] Unigram watermark detection
- [ ] SynthID-Text detection
- [ ] Private Watermark
- [ ] CATER
- [ ] DRW

### Detectors — Black-box / LLM-as-Judge
- [ ] ChatGPT as Detector (Fighting Fire with Fire)
- [ ] Beat LLMs at Their Own Game

### Attackers
- [x] Paraphrase: DIPPER / LLM / Recursive
- [x] Back-translation: seq2seq / decoder / API
- [x] Character-level: typo / homoglyph / insertion / deletion / swap
- [x] Word-level: synonym / deletion / shuffle / insertion / punctuation
- [x] Sentence-level: shuffle / simple paraphrase / compression
- [x] Hybrid: TextBugger / Adaptive / Recursive
- [ ] Prompt attack (jailbreak-style)
- [ ] Style humanization (MASH)
- [ ] Watermark removal (DE-MARK / Vaporizer)

### Benchmarks / Datasets
- [ ] HC3
- [x] CHEAT
- [ ] M4
- [x] DetectRL-X
- [ ] DetectRL (standalone)
- [ ] RAID
- [ ] M4GT-Bench
- [ ] MGTBench
- [ ] TuringBench
- [ ] MULTITuDE
- [ ] GPABenchmark

---

## MVP Path

Recommended order to reach a working "adversarial evaluation" demo:

1. [x] Core Framework (registry + `BaseDetector` + `DetectionResult`)
2. [ ] A few high-value zero-shot detectors (DetectGPT, Fast-DetectGPT, Binoculars)
3. [x] `BaseAttacker` + paraphrase & perturbation attacks
4. [x] Detector × Attack matrix `Evaluator` (`evaluate_robustness`)

## Related

- Paper list & taxonomy: [Awesome LLM-generated Text Detection](../README.md) (parent repo)
- Benchmark: [DetectRL](https://github.com/junchaoIU/DetectRL)
