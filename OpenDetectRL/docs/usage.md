# OpenDetectRL Usage Guide

## Table of Contents

- [Installation](#installation)
- [Quick Start](#quick-start)
- [统一实验平台](#统一实验平台)
- [Core API](#core-api)
- [Attacks](#attacks)
- [Datasets](#datasets)
  - [CHEAT Dataset](#cheat-dataset)
  - [Balanced Sampling](#balanced-sampling)
- [Evaluation](#evaluation)
  - [Three Evaluation Modes](#evaluator--three-evaluation-modes)
- [Robustness Evaluation (Detector × Attack Matrix)](#robustness-evaluation-detector--attack-matrix)
- [Detector Paper-Default Models](#detector-paper-default-models)
- [Detector Reference](#detector-reference)
  - [Statistical / Zero-shot Detectors](#statistical--zero-shot-detectors)
  - [Supervised / Neural Detectors](#supervised--neural-detectors)
  - [Watermark Detectors](#watermark-detectors)
  - [Black-box / LLM-as-Judge Detectors](#black-box--llm-as-judge-detectors)
- [End-to-End Example: DetectGPT on CHEAT](#end-to-end-example-detectgpt-on-cheat)

---

## Installation

### Prerequisites

- Python >= 3.9
- 核心依赖：NumPy、scikit-learn
- 可选模型检测／训练：PyTorch >= 2.0、Transformers >= 4.30

### Quick Install

```bash
git clone -b dev/opendetectrl https://github.com/junchaoIU/LLM-generated-Text-Detection.git
cd LLM-generated-Text-Detection/OpenDetectRL
python -m pip install -e ".[dev]"  # 核心、pytest 与 Ruff；不下载模型
# 按需安装模型检测、训练、报告及本地 Web：
# python -m pip install -e ".[detectors,attacks,experiments,training,report,server,dev]"
```

以上为 editable 安装，代码修改即时生效。核心只依赖 NumPy 与 scikit-learn；其他功能按 `detectors`、`attacks`、`experiments`、`training`、`report`、`server`、`api`、`textattack`、`markllm`、`dev` 分组安装。`all` 请求所有分组依赖，可能涉及较大的依赖树与冲突；固定第三方源码和模型仍须在隔离环境单独准备，不自动安装或下载。

共享 Conda 环境不升级包。额外测试依赖使用工作区内的 `pip --target` 隔离目录，运行时通过 `PYTHONPATH` 注入；不要为测试改动正在被集群作业共用的解释器。

### Verify

```bash
python -m ruff check opendetectrl tests examples scripts --select E9,F
# 不安装模型／训练依赖时，与 core CI 相同的测试范围：
python -m pytest tests/test_core.py tests/test_datasets.py tests/test_robustness.py tests/test_integrations.py tests/test_workflows.py tests/test_deep_acceptance.py tests/test_individual_acceptance.py -q
# 模型／训练等可选依赖齐全后：
# python -m pytest tests/ -q
# 已有 setuptools>=77.0.0 与 wheel 时，只构建 wheel，不安装到当前解释器：
python -m pip wheel . --no-deps --no-build-isolation --wheel-dir dist
```

---

## 统一实验平台

新增模块采用原生核心与可选适配器组合；旧 `score/predict` 与均衡采样入口保持兼容。Slurm 示例仅将本地绝对路径改为可配置环境变量，未改变实验算法、采样或资源参数，也未重新提交作业。当前正式检测器评估仍使用 DetectRL-X；下文其他数据接口示意不表示本轮已执行额外基准实验。

### 最小离线闭环

在 `OpenDetectRL` 目录执行：

```bash
python -m opendetectrl.cli doctor examples/pipeline_demo.json
python -m opendetectrl.cli evaluate examples/pipeline_demo.json
# 从输出目录中的 report.json 生成报告；路径按实际 run_id 替换
python -m opendetectrl.cli report runs/pipeline_demo/<run_id>/report.json --output runs/report.html
# 安装 report extra 后可额外生成图表
python -m opendetectrl.cli report runs/pipeline_demo/<run_id>/report.json --plots
```

安装后等价命令为 `opendetectrl ...`。`diagnostic_length` 只验证工作流，不是科学检测基线；8 条示例数据不是 DetectRL-X，也不能作为检测器效果。

```python
from opendetectrl.experiments import ExperimentRunner, ExperimentSpec, load_config
spec = load_config("examples/pipeline_demo.json")
report = ExperimentRunner(spec).run()
```

### 配置与数据

JSON 始终可用，YAML 需要 `experiments` extra，采用安全加载并拒绝未知顶层／结构字段。`kwargs` 保留方法参数，凭据不得出现在配置中。

```yaml
schema_version: 1
task: evaluate
output_dir: runs/academic
seed: 0
batch_size: 1
max_attempts: 10
data:
  name: detectrl_x
  languages: [en]
  domains: [academic]
  full_dataset: true
  n_per_group: null
detectors:
  - name: log_likelihood
    model:
      name: /path/to/cached/causal-model
      local_files_only: true
      device: cpu
evaluation:
  target_fprs: [0.01, 0.05]
  bootstrap_iterations: 500
  bootstrap_mode: group
  save_text: false
```

上述模型路径是占位符；真实大模型运行、下载及新增 GPU 作业需另行安排。全量模式必须显式 `n_per_group: null`；默认依然是英文每组 50 条。数据路径相对配置文件解析，支持 JSON/JSONL/CSV、目录和内存记录；HF 数据源是可选功能，不自动进入当前正式评估。

自定义列映射可设 `data.columns: {text: body, label: kind, split: partition, generator: model}`、`data.labels: {human: 0, machine: 1}`。评估数据须有标签与明确 split；推理可通过 `detect config.json --text "待检测文本"` 或无标签文件执行，不将无标签输入冒充 human。

### 运行、恢复与诊断

- 默认每个评分／训练等任务使用独立 worker；超时和取消只结束本框架启动的进程组，不操作 Slurm 作业。
- 同一输出目录、输入及运行配置可复用原始分数；阈值、概率校准和报告独立保存。模型快照、文件元数据、实现源码、输入和 `save_text` 变化会使缓存失效，避免混用原文保存策略。
- 已取消的评分任务不会自动重启；Python 接口须显式 `score_component(..., resume=True)` 恢复，完整实验重新执行 `run(resume=True)` 才恢复取消任务。数据接入失败时运行状态会标为 fail，不会停留在 running。
- 读取或追加评分检查点均验证内容摘要，损坏产物拒绝续写。模型预检拒绝空权重及空索引，并允许 HuggingFace snapshot 指向 blobs 的合法符号链接。
- 分数按 batch 事务提交，保存 Python/NumPy/Torch RNG。自有 RNG 可恢复；其他自有状态应提供 JSON `checkpoint_state()` 和 `restore_checkpoint_state(state)` 钩子。
- 只对相同环境的确定性路径验证恢复等价，不保证跨硬件、非确定性算子或外部 API 位级相同。
- 制品包含 `manifest.json`、`report.json/html`、`tasks.sqlite`、评分目录中的 `scores.jsonl/runtime.json`。非法分数保存为 null 并保留类型；可观测时记录短输入、填充失败与阶段，未知上游原因不会被猜测。
- 默认只保存摘要和必要元数据，不保存用户原文；攻击变体的跨运行文本复用及原文浏览需要 `save_text: true`。

### 本轮验收边界

本次 GitHub 整理后的全量回归为 **496 passed、6 skipped**，其中三个集群用例未启用，三个真实可选后端用例默认单独启用。AdaDetectGPT 的 24 项回归验证样条维度、独立 SciPy 对照、dtype、实例隔离、系数与源码身份校验。真实后端小测与真实 TextAttack 反馈训练另有逐项证据，不能与单元测试数量相加统计功能覆盖。本次屏蔽可选依赖的 core 模拟为 **283 passed、42 skipped**，明确跳过真实后端和重依赖用例。本次清理无用导入、无用变量与多余 f-string，修复 DRGD 内部模块构造缺少 `torch` 导入，并增加合成张量回归；源码、测试、示例及脚本全部通过 Ruff `E9,F`。GitHub Actions、真实 GPU 与正式科学效果不据此宣称通过。最新矩阵见 `runs/individual_acceptance/matrix.json`／`matrix.html`；旧 `runs/backend_acceptance/` 保留上一轮历史。`runs/` 与 `.integration-test-deps/` 仅保存在本地，不随 GitHub 更新上传；本次回归与包检查记录位于 `runs/github_preparation/`。

新增工具链的回归测试覆盖：配置类型／split 隔离、取消与恢复、确定性状态恢复、缓存原文策略、损坏检查点、Fast-DetectGPT 实际模型角色、本地模型预检、外部响应校验、Web 路径／来源限制，以及 tiny HF 检查点训练—校准—推理。四个统计基线在新运行器中的记录可序列化，且 tiny 模型分数与直接调用一致。

30027/30030 终止后，旧 `examples/evaluate_detectrl_x.py` 已修复基线 `criterion` 方法对象的 JSON 序列化错误；四个基线在旧／新入口的 tiny 模型评分与直接调用一致。核心导入已允许缺少 Torch，HFSourceModel 仅在实际构造时要求 PyTorch。此前失败的真实基线实验没有因代码修复自动补跑，历史结果保持原样。

攻击缓存现在核验输入、输出、变体摘要及质量记录，截断或损坏产物不能复用；校准器加载核验参数形状、有限值、来源划分和样本计数，新产物还包含完整性摘要。TextAttack/MarkLLM 外部工具返回必须与输入等长、按序对齐；协议标识不能被载荷覆盖。

TextAttack 0.3.10 的 DeepWordBugGao2018、TextFoolerJin2019、TextBuggerLi2018、BAEGarg2019 四个真实 recipes 已逐项跑通，包括真实 USE 语义模型、原始改词约束和查询预算。DeepWordBug 的短输入预算为 7；其余方法使用 40 次预算的较长输入，确保真正触发语义约束。上游搜索检查点导出通过，但适配器没有搜索恢复入口。资源由隔离环境显式准备，验收执行时禁止网络连接，不用替代模型移除原始约束。

MarkLLM 的 25 算法逐项记录：17 项生成／检测／攻击／质量／token 报告通过；PF、ITSEdit 的核心运行通过，但上游可视化为空实现，明确记为部分通过。Adaptive、E2E、IE、KSEMSTAMP、SEMSTAMP、TS 六项尚未完成完整资源配置和运行。EXPEdit／ITSEdit 小测显式使用 `n_runs=3、sequence_length=32、pseudo_length=64`，保留算法公式；SIR／XSIR 使用官方训练变换和原作者指定的嵌入模型，生成词表映射由上游代码为当前小模型重新建立。UPV 的官方 CUDA 保存权重只做保持所有张量值一致的 CPU 映射；network 模式本来没有连续 score，null 原样保留，不补伪分数。

外部后端 89 名称逐项检查：29 项小规模打分与冻结上游一致，MGT-Eval GLTR／MGTBench rank_GLTR 两项返回特征向量，适配器正确拒绝将其冒充标量；DetectZoo adadetectgpt 的修复路径完成离线 CPU 小测，冻结上游默认配置的历史失败仍保留；另外 57 项尚未完成打分验收。部分上游自身使用代理特征（如 DetectZoo Ghostbuster 的词频特征），接口一致不代表原论文复现。

本轮修复了 ITSEdit 旧构造接口、MGT-Eval 必须先 `load()` 的生命周期，以及外部后端模型／tokenizer 别名和嵌套专家依赖的缓存遗漏；未实现的可视化不能被空结果冒充通过。矩阵逐项列出源码路径、版本、实际运行范围及未满足条件。TextAttack 使用固定 wheel 0.3.10，仍不宣称与清单 commit 相同。所有小测均不作为 DetectRL-X 效果验收，检测器条目保持未勾选。

AdaDetectGPT 修复证据位于 `runs/individual_acceptance/ada_repair/`。已拉取作者 `Mamba413/AdaDetectGPT@ff83b52efd0d2f81afac1692d4ea0765658bb6e0` 源码，直接运行其样条与核心统计量定义；四种基数／阶数组合的 float32 样条输出最大差为 0，两个 tiny GPT2 输入的分数最大差约 `1.25e-6`，真实 JSONL 子进程评分一致。该证据只覆盖预训练 beta、同一评分／采样模型、零 shift 的非退化输入，不覆盖见证函数训练、双模型、GPU 或 DetectRL-X 效果；DetectZoo 原有方差下界仍保留。

### GitHub 更新与集群示例

本次上传范围为源码、配置、测试、示例、文档和 `.github/workflows/opendetectrl.yml`；模型权重、数据缓存、结果、日志与凭据文件由共享 `.gitignore` 排除。CI 保留 core／extras 两类任务，增加 Ruff 与 wheel 构建检查，并在测试阶段关闭在线模型访问；GitHub Actions 尚需推送后实际运行确认，Python 3.9 语法检查不代表全部依赖在该版本实测通过。

集群脚本须在 `OpenDetectRL` 目录提交。`CONDA_SH` 可覆盖 Conda 初始化脚本，`OPENDTRL_CONDA_ENV` 可覆盖环境名，`OPENDTRL_MODEL_CACHE` 可指向容量足够的缓存目录；`OPENDTRL_PROJECT_DIR` 可覆盖工作目录（默认使用 Slurm 提交目录）。请按自己的集群修改分区、GPU、内存与时限，提交前创建对应的 `examples/results/` 或 `examples/results_smoke/`；本轮只做 shell 语法检查，不宣称集群运行通过。

OpenDetectRL 子包中本项目拥有授权的原创代码、配置、示例与文档采用 [Apache License 2.0](../LICENSE)，包元数据使用 SPDX 标识 `Apache-2.0`。构建需 `setuptools>=77.0.0`；LICENSE 及第三方通知随 wheel／源码发行包提供。顶层论文列表的原有 MIT 声明不适用于本子包，也不因新增子包 LICENSE 而变更。第三方代码、依赖、模型与数据仍按各自许可使用；[第三方通知](../opendetectrl/integrations/THIRD_PARTY_NOTICES.txt) 中的版权与未确认许可状态保留，不宣称已完成全部第三方授权审查。

### 校准与统计

`calibrate` 保存固定阈值产物；`detect` 可通过 `evaluation.threshold_artifact` 使用它，或显式 `fixed_threshold`。校准产物必须匹配当前方法和模型。

统计评估沿用 train 校准、test 固定阈值；新增概率校准与原始分数分离。`probability_calibration: logistic/isotonic` 产生 `p_ai`，旧 `confidence` 不被当作校准概率。报告区分 AP 和梯形 PR-AUC，支持多 FPR、实际 FPR、混淆矩阵、ROC/PR、ECE/Brier、risk-coverage、配对／来源组 bootstrap CI 及分组覆盖率。计算失败与低置信度拒判不是同一概念。

### 攻击、外部检测器和水印

原有 22 攻击保持兼容；Runner 新增 `format_noise`、`span_mask_fill`、`humanize` 和 `textattack` 接入。`textattack` 明确配置 recipe、查询预算、最大修改比例、parallel 和检查点导出；它依赖目标反馈，不能跨目标共享攻击缓存。四个串行 recipes 已有真实小测；CUDA 并行未运行，搜索检查点恢复入口尚未实现，不加载不受信任的 pickle。随机 `hybrid_adaptive` 不被宣称为目标搜索算法。

外部检测器使用命名空间，例如：

```yaml
detectors:
  - name: detectzoo:lastde
    kwargs:
      worker_python: /path/to/external-env/bin/python
      model_name: /path/to/local/model
```

先在独立环境安装与 `integrations/catalog.py` 冻结版本相符的外部工具，并准备其本地依赖／权重；worker 不自动安装或下载模型。DetectZoo、MGTEVAL、MGTBench 2.0 的返回值须为等长标量分数，非标量特征不被静默转换为代理分数。外部后端与官方算法等价性仍为 `unverified`，相同名字也不代表同论文。可在 `kwargs.expected_revision` 指定要求的 commit；worker 会核验实际源码仓库、被加载文件、HEAD 和工作树，版本不匹配时拒绝执行。该核验只确认源码身份，不代表方法效果或官方等价性已验收。

`detectzoo:adadetectgpt` 默认使用 `kwargs.adadetectgpt_spline: author`：仅在 DetectZoo 冻结 commit 与干净工作树核验通过后，为当前实例绑定作者节点／基数／下界截断定义，不修改外部源码、默认 beta 或其他评分公式。`runtime.compatibility_patch` 记录修复身份与来源。自定义 beta 必须含 `n_bases + 1` 个有限系数，不自动补齐或截断；非冻结源码明确拒绝修复。显式设为 `upstream` 可调用未修复的原始实现并重现历史错误，不将兼容修复冒充冻结上游原样通过。

TextAttack/MarkLLM 可通过 `worker_python` 在独立环境调用。`markllm` extra 只安装本项目适配所需基础依赖；MarkLLM 原始模块必须由用户从固定上游版本准备，不能假定同名 PyPI 包就是该实现。源码通知见 `opendetectrl/integrations/THIRD_PARTY_NOTICES.txt`。

水印任务使用 `task: watermark` 与 `options.watermark`（algorithm、algorithm_config、本地 ModelSpec、generation_parameters）。仅对明确生成的带水印／无水印文本执行生成—检测—攻击—质量闭环；普通 DetectRL-X 不构成水印检出率测试。token 可视化与原文导出需要明确开启原文保存。`options.watermark.quality_parameters: {perplexity: true, bleu: true}` 显式开启质量计算；PPL 使用生成模型，报告同时记录带／无水印成对差值和攻击前后差值。BLEU 与词面相似度不冒充语义保证，未配置的语义指标保留 null。生成对照使用同 prompt 和相同初始 RNG。HTML／Web 报告展示质量表与 token 标记（含攻击变体），动态内容进行转义；未开启 `save_text` 时不保存 token 或原文。

### 训练与扩展任务

`training` extra 提供 HF Trainer、保存／恢复检查点及 `TrainedClassifier`。明确 `training.model`、`label2id` 和 `ai_class_index`；缺少训练好的分类头不能当成有效 AI 检测器。

仅提供 train/test 时，在原 train 内按来源组、seed=0 划分 80% train、10% validation、10% calibration，原 test 不动。提供部分 validation/calibration 时拒绝执行，不能静默丢弃显式划分。发现来源泄漏、空划分、类别缺失或来源组不足时拒绝训练。模型选择用 train/validation，阈值／概率校准用 calibration，test 仅评估。

原生二分类数据仍是 0=human/1=AI；HF 训练标签会按显式 label2id 映射到模型类别，ai_class_index 必须匹配 ai。增量任务每个阶段单独校准、测试并输出指标，保留所有 human 参考文本；阶段检查点继承前阶段权重，而不复用不匹配的旧训练断点。

`fewshot` 使用 `options.shots`；`incremental` 使用 `options.stages: [[generator...], ...]`；`attribution` 要求显式 human/生成器类别映射。多特征和 S5 通过 `train` 的 `options.feature_kind` 与特征配置生成 JSON 分类器产物，然后由 `multifeature/s5` 加载；S5 保留五维特征，不冒充单一原始分数。`language_moe` 从 `kwargs.experts` 的显式语言专家配置路由，不为缺失语言生成伪零分。

#### 对抗训练闭环

在 `train` 或二分类 `fewshot` 配置中显式启用：

```yaml
training:
  model: {name: /path/to/local/classifier, device: cpu}
  adversarial: {enabled: true, rounds: 2, include_clean: true}
attackers:
  - name: format_noise
    kwargs: {ratio: 0.2}
```

每轮只攻击原始 train 中的 AI 文本，按配置保留 clean train，再用变体训练下一检查点。目标依赖攻击先进行 clean warmup，再用上一检查点反馈搜索；其搜索阈值只在 train 拟合，不使用 test 标签。validation、calibration、test 保持原样，最终用 clean calibration 的固定阈值分别报告 clean／attacked test。`adversarial_training.json` 保存各轮检查点、攻击身份、train 摘要与受保护划分摘要。尚不支持归因、增量或特征模型的对抗训练组合，启用时明确拒绝，不能静默忽略。

以上闭环已由真正的 tiny HF CPU train／fewshot 训练、重载和独立攻击评估验证；另有真实 TextAttack＋tiny HF 的 warmup、目标反馈、对抗训练和 clean／attacked 评估通过记录。普通 train、fewshot、attribution、incremental，以及 multifeature、S5、IRM、语言专家都按条目增加了小测。不表示真实方法论文复现。正式训练、带水印数据验证和新增检测器 GPU 评估需单独安排。

### 本地 Web UI 与依赖边界

```bash
pip install -e ".[server,experiments]"
opendetectrl serve --root runs --port 8000
```

仅绑定 `127.0.0.1`，使用原生 Runner、SSE 事件、任务取消／恢复和报告浏览；不提供任意 shell，不在 Web 请求中配置外部 Python 或调用付费 API。文件访问限定项目、运行目录及配置的模型／数据缓存。本服务不是公网多用户安全沙箱，不应直接暴露到公网。

Web 运行索引持久保存在根目录 SQLite 的 `web_runs` 表，包含配置、状态、时间和报告，读取时核验内容摘要。服务重启后仍能浏览历史、事件和报告；旧 pending/running 变为 interrupted，不自动重放。恢复必须显式操作，成功任务不能重启或改写成取消，代码／配置变更不能续写旧任务。同一运行目录只允许一个 Web 服务持有锁，避免重复 worker；评分按已有事务断点恢复，训练仍须通过明确的 `resume_checkpoint` 控制 HF 训练断点，其他任务的恢复表示显式重新执行并复用已有安全缓存。

#### 资源边界

```yaml
resources:
  cpu_threads: 4
  exclusive_gpu: true
  lease_directory: /path/to/shared/runs/.resource-leases
  lease_timeout_seconds: 30
  gpu_memory_limit_mb: 40000
```

`cpu_threads` 只控制并恢复 PyTorch 线程数，不是整个系统的 CPU 配额。GPU 租约按设备身份、固定顺序申请共享目录中的进程间文件锁；本框架的并发作业须使用同一 `lease_directory` 才能协调，不能约束其他工具或替代 Slurm。`gpu_memory_limit_mb` 是每设备已观测 allocated 峰值的边界检查（包含加载阶段），在评分 batch、训练 step 或任务边界检测超限并失败，不是硬分配上限，也不限制其他进程或 reserved 显存。制品中记录 `resources.json`；任务结束释放拥有的模型与租约，不卸载用户注入的共享对象，不自动量化、截断或改变算法。CPU 线程恢复和真实进程间文件锁已离线验证，真实 GPU 资源行为仍需集群验收。

依赖按 `experiments/training/textattack/markllm/report/server/api` 分组，核心依赖声明仍为 numpy/sklearn。已通过屏蔽 Torch／Transformers／YAML／Web／绘图依赖的隔离导入与 core 测试流程；不表示 GitHub Actions 已实际执行。已有 Slurm 结果未更改，也没有自动新增 GPU 实验。

## Quick Start

### Statistical / Zero-shot Detector

```python
from opendetectrl import load_detector, list_detectors

# List all registered detectors
print(list_detectors())

# Load a statistical detector by name
# threshold defaults to 0.5; customize it to adjust the decision boundary
detector = load_detector("log_likelihood", model_name="Qwen/Qwen3-4B", threshold=-2.0)

# Score texts (higher = more likely AI-generated)
scores = detector.score(["Hello world!", "This is AI-generated text."])

# Predict with threshold (score > threshold -> "ai", else "human")
results = detector.predict(["Hello world!", "This is AI-generated text."])
for r in results:
    print(f"score={r.score:.4f}  label={r.label}")
```

### Supervised / Neural Detector

Supervised detectors load a pre-trained classifier from HuggingFace Hub
automatically — no source model is required.

```python
from opendetectrl import load_detector

# Load OpenAI's RoBERTa detector (auto-downloads from HF Hub)
detector = load_detector("roberta_openai")

# Or load any HF sequence-classification model
detector = load_detector("hf_classifier", model_name="Hello-SimpleAI/chatgpt-detector-roberta")

results = detector.predict(["Hello world!", "This is AI-generated text."])
for r in results:
    print(f"score={r.score:.4f}  label={r.label}")
```

## Core API

### `load_detector(name, **kwargs) -> BaseDetector`

Instantiate a registered detector by its registry name.

### `list_detectors() -> list[str]`

Return all registered detector names.

### `BaseDetector`

| Method | Description |
|---|---|
| `score(texts) -> np.ndarray` | Return a 1-D array of scores (higher = more likely AI). |
| `predict(texts) -> list[DetectionResult]` | Threshold scores into per-text results. |
| `__call__(texts)` | Alias for `predict()`. |

### `DetectionResult`

| Field | Type | Description |
|---|---|---|
| `score` | `float` | Detection score (higher = more AI). |
| `label` | `str` | `"ai"` or `"human"`. |
| `confidence` | `float` | Confidence in [0, 1] (default 0.0). |
| `metadata` | `dict` | Detector-specific extra info. |

All constructors accept a shared `threshold` and `device` parameter:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `threshold` | `float` | `0.5` | Decision boundary; `score > threshold` → AI. |
| `device` | `str \| None` | `None` | Torch device (`"cuda"`, `"cpu"`, or auto). |

---

## Datasets

### `load_dataset(name, **kwargs) -> BaseDataset`

Instantiate a registered dataset by name.

### `list_datasets() -> list[str]`

Return all registered dataset names.

### CHEAT Dataset

**CHEAT** (Yu et al., IEEE TBD 2025) is a large-scale dataset for detecting ChatGPT-written academic abstracts. It pairs human-written IEEE abstracts with ChatGPT-generated, polished, and hybrid-fusion versions.

**Official repo**: <https://github.com/botianzhe/CHEAT>

**Files**:

| File | Label | Description |
|---|---|---|
| `ieee-init.jsonl` | 0 (human) | Human-written IEEE abstracts |
| `ieee-chatgpt-generation.jsonl` | 1 (AI) | ChatGPT-generated abstracts |
| `ieee-chatgpt-polish.jsonl` | 1 (AI) | ChatGPT-polished abstracts |
| `ieee-chatgpt-fusion.jsonl` | 1 (AI) | Human/ChatGPT hybrid abstracts |

**Constructor parameters**:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `cache_dir` | `str \| None` | `~/.cache/opendetectrl/cheat` | Directory for caching downloaded files. |
| `subsets` | `list[str] \| None` | `["generation", "polish", "fusion"]` | Which AI subsets to include. |
| `download` | `bool` | `True` | Whether to auto-download missing files. |

**`load()` parameters**:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `split` | `str` | `"all"` | CHEAT has no official split; `"train"`/`"test"` return the full dataset. |
| `max_samples` | `int \| None` | `None` | If given, randomly subsample to at most this many (balanced human/AI). |

**Usage**:

```python
from opendetectrl import load_dataset

# Load CHEAT (auto-downloads to ~/.cache/opendetectrl/cheat)
ds = load_dataset("cheat")

# Load only the "generation" subset, subsample to 200 samples
ds = load_dataset("cheat", subsets=["generation"], download=False)
samples = ds.load(max_samples=200)

texts, labels = ds.load_texts_labels(max_samples=200)
# texts:  list[str]   — the abstract text
# labels: list[int]   — 0 = human, 1 = AI
```

**Using local files (no download)**:

```python
ds = load_dataset(
    "cheat",
    cache_dir="/path/to/cheat/data",
    subsets=["generation"],
    download=False,  # raise FileNotFoundError if files are missing
)
samples = ds.load(max_samples=100)
```

### Balanced Sampling

Every `DatasetSample` carries structured metadata fields — `domain`,
`generator` (source model), and `language` are always populated. When the
raw distribution is skewed (e.g. far more samples for some
language/domain/model combinations than others), use **balanced sampling**
to draw an equal number of samples from every dimension combination.

The default balance dimensions are fixed to **`domain × model × language`**
(`BALANCE_DIMS = ("domain", "generator", "language")`; `"model"` is
accepted as an alias for the `generator` field).

Two entry points are provided:

| API | Description |
|---|---|
| `ds.load_balanced(split, ...)` | Load a split and balance-sample it in one call (works for all datasets). |
| `sample_balanced(samples, ...)` | Balance-sample an existing list of `DatasetSample`. |

**`sample_balanced` / `load_balanced` parameters**:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `dims` | `tuple[str, ...] \| None` | `BALANCE_DIMS` | Grouping dimensions; defaults to `("domain", "generator", "language")`. `"model"` is an alias for `"generator"`. |
| `n_per_group` | `int \| None` | `None` | Samples drawn per group. `None` uses the smallest group size so all groups are strictly equal; groups with fewer samples are kept as-is. |
| `include_label` | `bool` | `True` | 标签也加入分组键，每个标签组独立取 `n_per_group` 条。 |
| `seed` | `int` | `0` | 统一随机种子，固定数据顺序与参数时可复现。 |

**Usage**:

```python
from opendetectrl.datasets import load_dataset, sample_balanced

ds = load_dataset("detectrl_x")

# Option 1 (recommended): load a split with balanced sampling in one call.
# 自定义采样：每个 domain × model × language × label 组各取 20 条。
samples = ds.load_balanced(split="test", n_per_group=20)

# Option 2: balance-sample an already-loaded sample list.
all_samples = ds.load(split="test")
balanced = sample_balanced(all_samples, n_per_group=20)

# n_per_group=None -> use the smallest group size (strictly equal groups)
balanced = sample_balanced(all_samples)

# Custom dimensions ("model" is an alias for "generator"); skip label balancing
balanced = sample_balanced(
    all_samples,
    dims=("domain", "model", "language"),
    include_label=False,
)

# Inspect the result
from collections import Counter
print(Counter((s.domain, s.generator, s.language) for s in balanced))
print(Counter(s.label for s in balanced))  # {0: N/2, 1: N/2}
```

### Full Evaluation Example (all detectors)

`examples/evaluate_detectrl_x.py` evaluates **every registered detector**
on DetectRL-X with language filtering and balanced sampling, then records
per-detector status (PASS / FAIL / SKIP + reason), overall metrics and
multi-dimensional AUROC slices under `examples/results/`:

正式检测器评估的默认口径统一为 DetectRL-X 英文、`n_per_group=50`、`seed=0`。6 个领域 × 4 个生成模型 × 2 个标签共 48 组，train/test 各 2,400 条，human/AI 各 1,200 条。检测器示例、统计类批量入口、通用评估与鲁棒性评估使用同一采样算法和默认值；train 校准阈值、test 比较指标。

`DEFAULT_EVAL_LANGUAGES` 和 `DEFAULT_EVAL_N_PER_GROUP` 集中定义在 `opendetectrl/core/config.py`。通用采样 API 的 `n_per_group=None` 仍表示取最小组大小，不等于正式评估默认配置。显式 `--n-per-group` 可用于小规模 smoke 或规模对照；显式 `--max-train/--max-test` 保留旧总量采样模式（未指定的一端回退为 100/300，分组采样优先）。其他语言需显式指定 `--languages`，空列表表示全部语言。自定义采样结果不与默认正式结果混用。

```bash
# 1) prefetch all required models to the shared cache (run once, on a compute node)
sbatch examples/run_download_models.slurm

# 2) 统一正式评估：英文，每个标签组 50 条，train/test 各 2400 条
sbatch examples/run_en_balanced.slurm
# or directly:
python examples/evaluate_detectrl_x.py

# 显式小样本 smoke，与正式评估输出分开
sbatch examples/run_smoke_en.slurm
# 显式自定义语言/规模对照
python examples/evaluate_detectrl_x.py --languages en zh --n-per-group 10
python examples/evaluate_detectrl_x.py --detectors fast_detect_gpt roberta_openai
```

Detectors that need unavailable checkpoints / fitting / external APIs are
recorded as `SKIP` (with reason) or `FAIL` (with error message) instead of
aborting the run.

---

## Attacks

22 adversarial attacks are registered under the global attacker registry.
They transform (typically AI-generated) texts so that detectors misclassify
them as human-written.

### Attack families

| Family | Registered attacks | Notes |
| --- | --- | --- |
| Paraphrase | `dipper_paraphrase`, `llm_paraphrase`, `recursive_paraphrase` | LLM paraphrase needs the `openai` package + API key |
| Back-translation | `backtranslation_seq2seq`, `backtranslation_decoder`, `backtranslation_api` | seq2seq/decoder use HF Marian models; API mode needs a translation endpoint |
| Character-level | `char_typo`, `char_homoglyph`, `char_insertion`, `char_deletion`, `char_swap` | no model required |
| Word-level | `word_synonym`, `word_deletion`, `word_shuffle`, `word_insertion`, `word_punctuation` | `word_synonym` needs nltk + the wordnet corpus |
| Sentence-level | `sent_shuffle`, `sent_paraphrase_simple`, `sent_compression` | structural rewrites |
| Hybrid | `hybrid_textbugger`, `hybrid_adaptive`, `hybrid_recursive` | combine word + char perturbations |

### Basic usage

```python
from opendetectrl import load_attack, list_attackers

print(list_attackers())                          # all 22 registered names

attacker = load_attack("char_typo")              # typo injection
texts = ["This paragraph was generated by GPT-4."]
attacked = attacker.attack(texts)
print(attacked[0])                               # typo-perturbed version

synonym = load_attack("word_synonym", p=0.3)     # per-attack kwargs when supported
print(synonym.attack(texts)[0])
```

Attacks are **perturbation-based by default**: preprocessing (word / sentence
segmentation) follows each attack's own idiom. Attackers must return exactly
one output text per input text.

---

## Evaluation

### `compute_metrics(labels, scores, threshold=0.5, target_fpr=0.01, fpr_threshold=None) -> dict`

Compute standard binary-classification metrics.

| Metric | Description |
|---|---|
| `accuracy` | Classification accuracy at the given threshold. |
| `precision` | Precision (AI class). |
| `recall` | Recall / TPR at the given threshold. |
| `f1` | F1 score at the given threshold. |
| `roc_auc` | Area under the ROC curve (threshold-independent). |
| `avg_precision` | Average precision / AUPRC (threshold-independent). |
| `tpr_at_fpr_{target_fpr}` | TPR at a fixed FPR level (default `tpr_at_fpr_0.01`). Critical for low-FPR operating points. |
| `f1_at_fpr_{target_fpr}` | F1 at the threshold where FPR ≈ `target_fpr` (default `f1_at_fpr_0.01`). |

`fpr_threshold` 必须来自 train 校准；仅传入它时才报告 `tpr_at_fpr_*` /
`f1_at_fpr_*`，并报告 test 的 `actual_fpr_at_target_*`（不保证等于 train 目标）。
`compute_metrics` 不会在 test 上另选阈值。`Evaluator` 的 train+test 模式自动完成该流程。

`calibrate_threshold` 和 `compute_metrics` 同步过滤 NaN/±Inf 分数及其标签。
指标包含 `n_input`、`n_valid`、`n_nan`、`n_inf`、`n_filtered`；没有有效样本则报错。
过滤后的 train 必须同时包含 human 和 AI，否则校准报错，不用中位数代替阈值。
过滤后的 test 若只剩单类，AUROC/AUPRC 无定义，返回 NaN；汇总报告显示 N/A。
有效的常数分数仍参与评估，并标记 `constant_scores`，不作为失败或无效样本过滤。
鲁棒性评估的 ASR 和 ΔAUROC 使用 baseline/attack 均有限的配对样本；
没有可计算的 ASR 或配对双类别 AUROC 时，报告显示 N/A。
阈值统一用于 `score > threshold`，ROC 阈值会转换以保持边界判定一致。

### `calibrate_threshold(scores, labels, method="youden") -> float`

Find the optimal decision threshold on a calibration set.

| Method | Description |
|---|---|
| `"youden"` | Maximize Youden's J = TPR − FPR (default). Best for balanced datasets. |
| `"f1"` | Maximize F1 score. Best when the positive (AI) class is the minority. |
| `"eer"` | Equal Error Rate — threshold where FPR ≈ FNR. Best when you want symmetric error rates. |

### `split_texts_labels(texts, labels, test_size=0.5) -> (train, test)`

Split any dataset into train/test halves with stratification. Use it when
the dataset has no official train/test split (CHEAT, HC3, M4, etc.).

### `Evaluator(threshold=0.5, target_fpr=0.01)` — Three Evaluation Modes

```python
from opendetectrl.evaluation import Evaluator

# Default: target_fpr=0.01 (report TPR@FPR=1%)
ev = Evaluator()

# Custom FPR level (report TPR@FPR=0.1%)
ev = Evaluator(target_fpr=0.001)
```

`Evaluator.evaluate(detector, ...)` supports **three modes** depending on
which parameters you pass:

| Mode | Pass | Returns | Use case |
|---|---|---|---|
| **1. Train-only** | `train_texts`, `train_labels`, `method` | `(threshold, metrics)` | Calibrate threshold, inspect train performance |
| **2. Test-only** | `test_texts`, `test_labels`, `threshold` | `metrics` | Evaluate with a known/fixed threshold |
| **3. Train + Test** | both train & test data, `method` | `(threshold, metrics)` | Calibrate on train, evaluate on test (recommended for statistical detectors) |

> **DetectRL-X 统一比较协议**：与该数据兼容的二分类检测器均在 train
> 上取阈值、在 test 上比较，即 Mode 3。水印检测需要匹配的带水印生成数据，
> 不能将普通 DetectRL-X 当作水印检出率基准。Mode 1 仅作诊断，Mode 2 用于固定阈值推理。

> **When to use which mode?**
>
> - **Statistical / zero-shot detectors** (DetectGPT, Binoculars, LRR, …):
>   scores are continuous and the optimal boundary is data-dependent →
>   use **Mode 3** (calibrate on train, evaluate on test).
> - **Supervised detectors** (RADAR, RoBERTa, …): already trained to output
>   probabilities around 0.5 → **Mode 2** with `threshold=0.5` is usually fine.
> - **Watermark detectors** (KGW, SynthID): fixed z-score thresholds from
>   the paper → **Mode 2** with the paper's threshold.
> - **Quick sanity check** on a single split → **Mode 1** to see both the
>   calibrated threshold and train metrics.

#### Mode 1: Train-only (calibrate)

```python
from opendetectrl import load_detector, load_dataset
from opendetectrl.evaluation import Evaluator

ds = load_dataset("cheat", subsets=["generation"])
texts, labels = ds.load_texts_labels(max_samples=500)

detector = load_detector("detect_gpt", model_name="Qwen/Qwen3-4B", device="cuda")
evaluator = Evaluator()

# Calibrate threshold on the full dataset, inspect train performance
threshold, train_metrics = evaluator.evaluate(
    detector,
    train_texts=texts, train_labels=labels,
    method="youden",  # or "f1", "eer"
)
print(f"Calibrated threshold: {threshold:.4f}")
print(f"Train metrics: {train_metrics}")
```

#### Mode 2: Test-only (fixed threshold)

```python
# Evaluate with a pre-determined threshold (e.g. from a paper or prior run)
test_metrics = evaluator.evaluate(
    detector,
    test_texts=test_texts, test_labels=test_labels,
    threshold=threshold,  # use the threshold from Mode 1 or a paper default
)
print(f"Test metrics: {test_metrics}")
```

#### Mode 3: Train + Test (calibrate then evaluate) — recommended

```python
from opendetectrl.evaluation import Evaluator, split_texts_labels

# 1. Load CHEAT and split into train/test (CHEAT has no official split)
ds = load_dataset("cheat", subsets=["generation"])
texts, labels = ds.load_texts_labels(max_samples=500)
(train_texts, train_labels), (test_texts, test_labels) = split_texts_labels(
    texts, labels, test_size=0.5
)

# 2. Load a statistical detector
detector = load_detector("detect_gpt", model_name="Qwen/Qwen3-4B", device="cuda")

# 3. Calibrate on train, evaluate on test — one call
evaluator = Evaluator()
threshold, test_metrics = evaluator.evaluate(
    detector,
    train_texts=train_texts, train_labels=train_labels,
    test_texts=test_texts, test_labels=test_labels,
    method="youden",  # or "f1", "eer", "fpr_X.X" (fixed FPR, e.g. "fpr_0.1")
)
print(f"Calibrated threshold: {threshold:.4f}")
print(f"Test metrics: {test_metrics}")
# {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.88, 'f1': 0.85,
#  'roc_auc': 0.91, 'avg_precision': 0.90}
```

---

## Robustness Evaluation (Detector × Attack Matrix)

The headline use case: measure how well **each detector withstands each
attack**, reported as a detector × attack matrix.

### `evaluate_robustness(detectors, attackers, test_texts, test_labels, ...) -> RobustnessMatrix`

```python
from opendetectrl import evaluate_robustness

matrix = evaluate_robustness(
    detectors=["roberta_openai", "fast_detect_gpt"],   # names, instances, or {name: instance}
    attackers=["char_typo", "dipper_paraphrase"],
    test_texts=test_texts,
    test_labels=test_labels,            # 1 = AI, 0 = human
    train_texts=tr_texts, train_labels=tr_labels,     # optional: calibrate thresholds
    detector_kwargs={"fast_detect_gpt": {"scoring_model_name": ..., "sampling_model_name": ...}},
    calibrate_method="youden",          # "youden" / "f1" / "eer" / "fpr_X.X"
    target_fpr=0.01,                    # FPR level of the tpr_at_fpr metric
    attack_human_too=False,             # default: attack AI texts only (standard protocol)
    on_error="continue",                # "continue" records failed cells; "raise" aborts
    verbose=True,
)
```

Key design points:

- **Attacks are applied once and shared** across detectors: an
  `N detectors × M attacks` matrix costs `M` attack passes and
  `N × (M + 1)` scoring passes (the `+1` is the unattacked `"none"`
  baseline column).
- Per cell (detector × attack): `roc_auc`, `avg_precision`, `accuracy`,
  `f1`, `tpr_at_fpr_{target_fpr}`, threshold and — for attack columns —
  **`auroc_drop`** (baseline AUROC minus attacked AUROC) and **`asr`**
  (attack success rate: fraction of AI texts correctly flagged as AI
  before the attack that flip to "human" after it).
- With `train_*` data each detector's threshold is calibrated once via
  `calibrate_method`; without it a single fixed `threshold` is used.
- `on_error="continue"` never aborts the whole run: a detector that
  fails to load gets a fail row (including the initializer error), a
  failing attack gets fail columns across detectors.

### Inspect and export the result

```python
matrix.baseline("roberta_openai")                    # the unattacked cell
matrix.most_effective_attack("roberta_openai")       # (attack, auroc_drop) hurting it most
matrix.mean_auroc_drop("roberta_openai")             # mean drop across attacks

print(matrix.render_markdown())                      # AUROC matrix (with Δ) + ASR matrix
matrix.save("robustness.json")                       # full machine-readable dump
```

Markdown output looks like:

```
## AUROC (higher = better detection)

| Detector | none | char_typo | dipper_paraphrase |
|---| --- | --- | --- |
| roberta_openai | 0.943 | 0.901 (Δ-0.042) | 0.812 (Δ-0.131) |
```

### Full end-to-end script

```bash
# 统一正式采样：英文，每组 50 条，seed=0，train/test 各 2400 条
python examples/evaluate_robustness.py --detectors roberta_openai fast_detect_gpt \
    --attackers char_typo word_synonym
```

---

## Detector Paper-Default Models

Each detector documents the source / mask / rewrite model used by its original
paper. Locally, **every detector that needs a causal LM defaults to the
Qwen3-4B proxy model** (`opendetectrl.core.config.DEFAULT_PROXY_MODEL`,
overridable via the `OPENDTRL_PROXY_MODEL` environment variable); all
examples, evaluation scripts and cluster tests use it as well. Multi-model
detectors complement it with other Qwen3 family members (same tokenizer):

| Constant | Model | Used by |
|---|---|---|
| `DEFAULT_PROXY_MODEL` | `Qwen/Qwen3-4B` | all single-LM detectors / attackers; Binoculars performer |
| `DEFAULT_OBSERVER_MODEL` | `Qwen/Qwen3-4B-Base` | Binoculars observer |
| `DEFAULT_AUX_MODELS` | `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-0.6B` | Sniffer (1.7B) / Ghostbuster / LLMDet |

CI unit tests never download models and keep using a tiny in-memory GPT-2.

### Statistical / Zero-shot Detectors

| Detector | Paper | Paper default model | Local default |
|---|---|---|---|
| `log_likelihood` | Solaiman et al. 2019 | GPT-2 | Qwen3-4B |
| `rank` | Gehrmann et al. 2019 | GPT-2 | Qwen3-4B |
| `log_rank` | GLTR (Gehrmann et al. 2019) | GPT-2 117M | Qwen3-4B |
| `entropy` | DetectGPT baselines | GPT-2 | Qwen3-4B |
| `gltr` | GLTR | GPT-2 117M | Qwen3-4B |
| `gpt_who` | GPT-who | GPT-2-xl | Qwen3-4B |
| `lrr` | DetectLLM | GPT-2 | Qwen3-4B |
| `npr` | DetectLLM | GPT-2 + T5 mask | Qwen3-4B + `t5-small` |
| `detect_gpt` | DetectGPT | GPT-2 family + T5-3B mask | Qwen3-4B + `t5-large` |
| `fast_detect_gpt` | Fast-DetectGPT | GPT-Neo-2.7B (default) / GPT-J-6B (recommended) | Qwen3-4B (scoring = sampling) |
| `dna_gpt` | DNA-GPT | GPT-3.5/4 (black-box) / GPT-NeoX-20B (white-box) | Qwen3-4B |
| `gecscore` | GECScore | GPT-3 (davinci) GEC | Qwen3-4B |
| `binoculars` | Binoculars | falcon-7b + falcon-7b-instruct | Qwen3-4B-Base + Qwen3-4B |
| `ghostbuster` | Ghostbuster | gpt2 + gpt2-medium + gpt2-large | Qwen3-4B + 1.7B + 0.6B |
| `sniffer` | Sniffer | GPT-2 family (multiple) | Qwen3-4B + Qwen3-1.7B |
| `llmdet` | LLMDet | GPT-2 family (multiple) | Qwen3-4B + 1.7B + 0.6B |
| `text_fluoroscopy` | Text Fluoroscopy | Qwen1.5-7B (official) | Qwen3-4B |
| `seqxgpt` | SeqXGPT | GPT-2 | Qwen3-4B |
| `biscope` | BiScope | Llama family | Qwen3-4B |
| `polish_ratio` | Polish Ratio | ChatGPT + GPT-2 | Qwen3-4B |
| `stylometric` | Stylometric | no LM needed | — |

> Binoculars' official thresholds were calibrated on the Falcon pair; with
> the Qwen3 pair use calibrated thresholds (the examples calibrate on the
> train split).

### Watermark Detectors

| Detector | Paper default model | Local default |
|---|---|---|
| `kgw_watermark` | OPT-1.3B (KGW, ICML 2023) | Qwen3-4B（仅需 tokenizer） |
| `unigram_watermark` | OPT-1.3B (Unigram) | Qwen3-4B（仅需 tokenizer） |
| `synthid_text` | Gemma-2B (SynthID-Text, Nature 2024) | `gemma-2b` |

### Black-box / LLM-as-Judge Detectors

| Detector | Paper default model | Local default |
|---|---|---|
| `beat_llms` | ChatGPT | Qwen3-4B（本地替代） |
| `chatgpt_as_detector` | ChatGPT | Qwen3-4B（本地替代） |
| `checkgpt` | ChatGPT | Qwen3-4B（本地替代） |
| `outfox` | ChatGPT | Qwen3-4B（本地替代） |
| `raidar` | ChatGPT | Qwen3-4B（本地替代） |
| `ship_of_theseus` | rewrite LLM | Qwen3-4B（本地替代） |

> **Note**: black-box / rewrite detectors rely on a closed-source API
> (ChatGPT / GPT-3) in their papers; the local implementation falls back to
> the Qwen3-4B proxy. Each detector's standalone example script
> (`examples/detectors/*.py`) also documents its default model in its
> docstring. To prefetch all default models (Qwen3 family, T5 mask models,
> supervised checkpoints) before evaluation, run
> `sbatch examples/run_download_models.slurm`.

---

## Detector Reference

### 所有检测器的通用运行参数

| 参数 | 默认值 | 行为 |
|---|---|---|
| `batch_size` | `32` | BaseDetector 自动分批，所有检测器均接受；显存不足可统一调小。 |
| `seed` | `0` | 构造及每次完整 score 调用设置 Python / NumPy / PyTorch 种子；内部批次不重置。 |
| `max_attempts` | `10` | T5 填充失败时按 `attempts > max_attempts` 退出；其他检测器保留该通用配置。 |

配置常量位于 `opendetectrl/core/config.py`。核心模型、扰动次数等算法参数仍可不同。
`score` 保留每条输入的位置，不可打分项为 NaN；`predict` 将非有限分数标为
`unknown`（confidence=0），评估阶段再同步过滤对应分数和标签并记录数量。
相同 seed、输入顺序、batch_size 和运行环境下可复现；固定种子不保证跨硬件位级一致，
外部 API 的随机性也不由本地种子控制。

本轮官方对照来源：
- [Fast-DetectGPT](https://github.com/baoguangsheng/fast-detect-gpt)：`scripts/baselines.py`、`scripts/fast_detect_gpt.py`。
- [DetectGPT](https://github.com/eric-mitchell/detect-gpt)：`run.py`（d/z、std 回退、T5 扰动）。
- [DetectLLM](https://github.com/mbzuai-nlp/DetectLLM)：`baselines/all_baselines.py`、`detectGPT.py`、`rank.py`、`loss.py`（LRR/NPR、NaN 过滤、重试上限）。
- [Binoculars](https://github.com/ahans30/Binoculars)：`binoculars/detector.py`、`metrics.py`（PPL / cross-entropy 比值）。

正式 DetectGPT/NPR 预设及示例使用 T5 填充（分别默认 `t5-large` / `t5-small`），
`ceil_pct=False`。`random_fills_tokens=True` 仅作显式调试 / 离线 smoke 测试，
不能将随机填充的结果当作 T5 扰动方法的复现结果。DetectGPT 原仓库无重试上限；
这里统一采用 DetectLLM 的 `attempts > 10` 保护，即首次生成加最多 10 次重试。
原文无效或全部扰动失败时分数为 NaN。
以上对照范围为基线及 DetectGPT / Fast-DetectGPT / NPR / LRR / Binoculars，
不表示其他检测器的核心实现已全部完成官方对照。LLMDet 的 max-log-likelihood 和
Text Fluoroscopy 的负熵目前仍是替代实现，并非官方 LightGBM / MLP 分类器。

### Statistical / Zero-shot Detectors

#### `log_likelihood` — Log-Likelihood

Mean token log-likelihood of the text under a source LM. Higher likelihood
(lower perplexity) → more AI. Perplexity is not registered separately since
`PPL = exp(-score)` gives identical ranking metrics.

这些基线少于两个 token 时返回 `EMPTY_TEXT_SCORE = NaN`，由评估端同步过滤；
不再用 0.0 替代不可打分的文本。

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str \| None` | `"Qwen/Qwen3-4B"` | HF model name (ignored if `model` is given). |

#### `rank` — Rank

Negative mean token rank (1-indexed) under a source LM. Lower rank → more AI.

Same parameters as `log_likelihood`.

#### `log_rank` — Log-Rank

Negative mean log-rank of tokens under a source LM. Lower log-rank → more AI.

Same parameters as `log_likelihood`.

#### `entropy` — Entropy

Negative mean entropy of the next-token distribution. Lower entropy → more AI.
官方 `get_entropy` 核心函数仍返回正熵；包装层取负值以统一框架方向，
不使用 test 标签选择方向。

Same parameters as `log_likelihood`.

#### `fast_detect_gpt` — Fast-DetectGPT

Sampling-based discrepancy between the scoring model and a perturbation model, computed analytically (no T5 needed).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `scoring_model` | `HFSourceModel \| None` | `None` | Pre-loaded scoring model. |
| `scoring_model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name for scoring. |
| `sampling_model` | `HFSourceModel \| None` | `None` | Pre-loaded sampling model. |
| `sampling_model_name` | `str \| None` | `None` | Defaults to `scoring_model_name`. |
| `discrepancy_analytic` | `bool` | `True` | Use the analytic discrepancy (no sampling). |
| `model` | alias | — | Alias for `scoring_model`. |

#### `detect_gpt` — DetectGPT

Perturbation-based detection using T5 mask-filling. Measures curvature of log-probability around the original text.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name (official: `gpt2-medium`). |
| `mask_filling_model_name` | `str` | `"t5-large"` | T5 model for mask filling. |
| `n_perturbations` | `int` | `10` | Number of perturbed copies per text. |
| `n_perturbation_rounds` | `int` | `1` | Number of perturbation rounds. |
| `span_length` | `int` | `2` | Length of each masked span (in words). |
| `pct_words_masked` | `float` | `0.3` | Fraction of words to mask. |
| `buffer_size` | `int` | `1` | Buffer tokens between masked spans. |
| `mask_top_p` | `float` | `1.0` | Top-p for T5 fill sampling. |
| `chunk_size` | `int` | `20` | Chunk size for batch processing. |
| `criterion` | `str` | `"z"` | `"d"` = raw discrepancy, `"z"` = normalized. |
| `random_fills` | `bool` | `False` | Use random word fills (skip T5). |
| `random_fills_tokens` | `bool` | `False` | Use random token fills (skip T5). |
| `perturber` | `MaskFillPerturber \| None` | `None` | Pre-loaded perturber. |
| `cache_dir` | `str \| None` | `None` | Cache dir for T5 download. |

#### `ada_detect_gpt` — AdaDetectGPT

Extends DetectGPT with conformal prediction. Requires calibration scores for p-value computation.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `alpha` | `float` | `0.1` | Significance level for conformal p-value. |
| `calibration_scores` | `np.ndarray \| None` | `None` | Pre-computed calibration scores. |
| *(plus all `detect_gpt` parameters)* | | | |

#### `lrr` — LRR (Log-Rank Ratio)

官方 LRR 分数为 `-ll(x) / mean_logrank(x)`，无需扰动。零分母产生的非有限值
由评估端过滤，不添加 epsilon 改变比值。

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |

#### `npr` — NPR (Normalized Perturbation Rank)

Mean perturbed log-rank divided by original log-rank.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `mask_filling_model_name` | `str` | `"t5-small"` | T5 model for mask filling. |
| `n_perturbations` | `int` | `5` | Number of perturbed copies. |
| `span_length` | `int` | `2` | Mask span length (words). |
| `pct_words_masked` | `float` | `0.3` | Fraction of words masked. |
| `buffer_size` | `int` | `1` | Buffer tokens between spans. |
| `mask_top_p` | `float` | `1.0` | Top-p for T5 fill sampling. |
| `chunk_size` | `int` | `20` | Chunk size for batching. |
| `perturber` | `MaskFillPerturber \| None` | `None` | Pre-loaded perturber. |
| `random_fills` | `bool` | `False` | Use random word fills (skip T5). |
| `random_fills_tokens` | `bool` | `False` | Use random token fills (skip T5). |
| `cache_dir` | `str \| None` | `None` | Cache dir for T5 download. |

#### `binoculars` — Binoculars

Dual-model (observer + performer) perplexity + cross-entropy. Score is negated so higher = more AI.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `observer_name_or_path` | `str` | `"Qwen/Qwen3-4B-Base"` | Observer model name (official: `tiiuae/falcon-7b`). |
| `performer_name_or_path` | `str` | `"Qwen/Qwen3-4B"` | Performer model name (official: `tiiuae/falcon-7b-instruct`). |
| `observer_model` | `AutoModelForCausalLM \| None` | `None` | Pre-loaded observer model. |
| `performer_model` | `AutoModelForCausalLM \| None` | `None` | Pre-loaded performer model. |
| `use_bfloat16` | `bool` | `True` | Use bfloat16 precision. |
| `max_token_observed` | `int` | `512` | Max tokens per text. |
| `mode` | `str` | `"low-fpr"` | 阈值模式：`"low-fpr"` 或 `"accuracy"`。 |

`predict` 使用当前 `self.threshold`（框架的负 raw 分数尺度）；Qwen3 组合需在
train 上重新校准，Falcon 的官方阈值不可直接作为 Qwen3 的有效阈值。

#### `dna_gpt` — DNA-GPT

N-gram overlap analysis: truncate → regenerate → compare with source model.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name for regeneration. |
| `truncate_ratio` | `float` | `0.5` | Fraction of text to keep before regenerating. |
| `max_new_tokens` | `int` | `300` | Max new tokens to generate. |
| `n_perturbations` | `int` | `1` | Number of regenerations. |
| `temperature` | `float` | `0.7` | Sampling temperature. |

#### `ghostbuster` — Ghostbuster

Spectral features from multi-model log-probability standard deviation.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `models` | `list[HFSourceModel] \| None` | `None` | Pre-loaded source models. |
| `model_names` | `list[str] \| None` | `None` | Defaults to `["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"]`. |

#### `gecscore` — GECScore

Grammatical-error-correction via LLM + ROUGE-2 F-score. Score is negated (higher = more AI).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded GEC model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name for GEC. |
| `gec_prompt` | `str \| None` | `None` | Custom GEC prompt template. |
| `use_openai` | `bool` | `False` | Use OpenAI API instead of HF. |
| `openai_model` | `str` | `"gpt-4o-mini"` | OpenAI model name. |
| `openai_api_key` | `str \| None` | `None` | OpenAI API key. |

#### `biscope` — BiScope

Forward/backward cross-entropy loss features across 9 text segments.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `sample_clip` | `int` | `2000` | Max tokens per text. |
| `use_summary` | `bool` | `False` | Use summary model for long texts. |
| `summary_model` | `* \| None` | `None` | Pre-loaded summary model. |
| `summary_tokenizer` | `* \| None` | `None` | Tokenizer for summary model. |

#### `repreguard` — RepreGuard

PCA-based representation reading on hidden states.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `rep_token` | `int` | `-1` | Token position for representation extraction. |
| `n_difference` | `int` | `1` | Number of difference layers. |
| `direction_method` | `str` | `"pca"` | Direction extraction method. |
| `n_train` | `int` | `128` | Number of training samples for PCA. |
| `train_data` | `list \| None` | `None` | Pre-loaded training texts. |
| `ai_weight` | `float` | `1.0` | Weight for AI direction. |
| `human_weight` | `float` | `1.0` | Weight for human direction. |

#### `seqxgpt` — SeqXGPT

Log-probability features (entropy, top-k) from source model.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `model_path` | `str \| None` | `None` | Local model path (overrides `model_name`). |
| `max_length` | `int` | `512` | Max token length. |

#### `gpt_who` — GPT-who

Uniform Information Density (UID) variance. Score = negated UID variance (lower variance = more uniform = more AI).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name (official: `gpt2-xl`). |

#### `llmdet` — LLMDet

Max mean log-likelihood across multiple reference LLMs. Higher = more AI.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `reference_models` | `list[HFSourceModel] \| None` | `None` | Pre-loaded reference models. |
| `reference_model_names` | `list[str] \| None` | `["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"]` | HF model names. |
| `model` | `HFSourceModel \| None` | `None` | Single pre-loaded model (alias). |
| `model_name` | `str \| None` | `None` | Single HF model name (alias). |

#### `gltr` — GLTR

Token-rank based detection. Score = fraction of tokens in the top-k (higher = more AI).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `topk` | `int` | `40` | Number of top predictions considered "expected". |

#### `stylometric` — Stylometric

Pure feature-based detector (no LM). Character/word/sentence/punctuation/function-word statistics → sigmoid score in `[0, 1]`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `baseline` | `dict \| None` | `None` | Override human baseline (mean/std/sign) per feature. |
| `weights` | `dict \| None` | `None` | Override per-feature weights. |
| `temperature` | `float` | `2.0` | Sigmoid sharpness. |

#### `sniffer` — Sniffer

Contrastive multi-model discrepancy features (Pearson/Spearman per model pair). Trained MLP or zero-shot correlation.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `models` | `list[HFSourceModel] \| None` | `None` | Pre-loaded models (>= 2). |
| `model_names` | `list[str] \| None` | `["Qwen/Qwen3-4B", "Qwen/Qwen3-1.7B"]` | HF model names. |
| `checkpoint_path` | `str \| None` | `None` | Trained Sniffer MLP state dict. |
| `class_num` | `int \| None` | `None` | Classes in checkpoint (required with `checkpoint_path`). |
| `max_length` | `int` | `1024` | Token truncation length. |

#### `polish_ratio` — Polish Ratio

Perplexity-based (ChatGPT-polished text has lower perplexity). Score = negated perplexity.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded scoring model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |

#### `text_fluoroscopy` — Text Fluoroscopy

Layer-wise KL divergence to find the "max-KL layer"; score = negated mean entropy at that layer.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `HFSourceModel \| None` | `None` | Pre-loaded source model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name (official: `gte-Qwen1.5-7B-instruct`). |
| `max_length` | `int` | `512` | Max token length. |
| `layer_selection` | `str \| int` | `"max_kl"` | `"max_kl"` or a fixed hidden-state layer index. |

---

### Supervised / Neural Detectors

All supervised detectors share these common parameters from their base classes:

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str \| None` | class default | HF model name (each detector has a `DEFAULT_MODEL_NAME`). |
| `max_length` | `int` | `512` | Max token length. |
| `batch_size` | `int` | `16` | Batch size for inference. |

#### `roberta_openai` — RoBERTa-base OpenAI Detector

| Default model | `roberta-base-openai-detector` |
|---|---|
| AI class index | 0 |

#### `roberta_large_openai` — RoBERTa-large OpenAI Detector

| Default model | `roberta-large-openai-detector` |
|---|---|
| AI class index | 0 |

#### `deberta_classifier` — DeBERTa Classifier

| Default model | `microsoft/deberta-v3-base` |
|---|---|

#### `hf_classifier` — Generic HF Classifier

| Default model | `roberta-base` |
|---|---|

Accepts an `ai_class_index` parameter to specify which output class is "AI".

#### `grover` — GROVER

| Default model | `rowanz/grover-base` |
|---|---|
| AI class index | 0 |

#### `damage` — DAMAGE

| Default model | `facebook/xlm-roberta-base` |
|---|---|
| AI class index | 1 |

#### `radar` — RADAR

| Default model | `TrustSafeAI/RADAR-Vicuna-7B` |
|---|---|
| AI class index | 0 |

#### `radar_mix` — RADAR-Mix

| Default model | `TrustSafeAI/RADAR-Mix` |
|---|---|
| AI class index | 0 |

#### `detective` — DeTeCtive

SimCSE-RoBERTa embedding + KNN index.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"princeton-nlp/unsup-simcse-roberta-base"` | Embedding model. |
| `model_path` | `str \| None` | `None` | Local checkpoint path. |
| `database_path` | `str \| None` | `None` | Path to KNN database. |
| `embedding_dim` | `int` | `768` | Embedding dimension. |
| `K` | `int` | `5` | Number of nearest neighbors. |
| `max_length` | `int` | `512` | Max token length. |

#### `remodetect` — ReMoDetect

Retrieval-augmented RoBERTa detector.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `retrieval_index` | `* \| None` | `None` | Pre-built retrieval index. |
| `use_retrieval` | `bool` | `False` | Enable retrieval augmentation. |
| *(plus common supervised params)* | | | |
| Default model | `roberta-base` |
| AI class index | 1 |

#### `poger` — POGER

Loss features + HF classifier.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `detect_model` | `HFSourceModel \| None` | `None` | Pre-loaded detection model. |
| `detect_model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name for loss features. |
| `n_feat` | `int` | `7` | Number of loss features. |
| `k` | `int` | `10` | Top-k for feature extraction. |
| `sample_clip` | `int` | `2000` | Max tokens per text. |
| *(plus common supervised params)* | | | |
| Default model | `roberta-base` |
| AI class index | 1 |

#### `mpu` — MPU (Multiscale Positive-Unlabeled)

| Default model | `yuchuantian/AIGC_detector_env1` |
|---|---|
| AI class index | 1 |

#### `deepfake_wild` — Deepfake Text in the Wild

| Default model | `nealcly/detection-longformer` |
|---|---|
| AI class index | 0 |

| Parameter | Type | Default | Description |
|---|---|---|---|
| `preprocess` | `bool` | `True` | Apply official text normalization before scoring. |

#### `ood_detection` — OOD Detection

SimCSE-RoBERTa encoder + distance to a human centroid. Requires `fit(reference_texts)`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"princeton-nlp/unsup-simcse-roberta-base"` | Encoder model. |

#### `outfox` — OUTFOX

In-context learning few-shot LLM-as-judge. Score = P("ai")/(P("ai")+P("human")).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF causal LM (HF path). |
| `use_openai` | `bool` | `False` | Use OpenAI API instead of HF. |
| `openai_model` | `str` | `"gpt-4o-mini"` | OpenAI model name. |
| `examples` | `list \| None` | `None` | Few-shot human/AI examples. |

#### `raidar` — Raidar

Rewrite + word-level edit distance. Score = `-edit_ratio`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF causal LM (HF path). |
| `use_openai` | `bool` | `False` | Use OpenAI API instead of HF. |
| `max_new_tokens` | `int` | `200` | Max rewrite tokens. |

#### `coco` — CoCo

| Default model | `YichenZW/Coh-MGT-Detection` |
|---|---|
| AI class index | 1 |

#### `conda` — ConDA

| Default model | `AmritaBh/ConDA-RoBERTa-large-AI_Human-Detection` |
|---|---|
| AI class index | 1 |

#### `tweepfake` — TweepFake

| Default model | `tizfa/tweepfake_bert` (or a fine-tuned checkpoint via `model_name`) |
|---|---|
| AI class index | 1 |

#### `gpt_paternity_test` — GPT Paternity Test

KNN-embedding detector. Requires `fit(reference_texts, reference_is_ai)` first.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | Reference embedding model. |
| `layer` | `int` | `-1` | Hidden-state layer index. |
| `k` | `int` | `5` | Number of nearest neighbours. |

#### `ship_of_theseus` — Ship of Theseus

Paraphrase + word-level edit distance. Score = `-edit_ratio`.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF causal LM for paraphrasing. |
| `max_new_tokens` | `int` | `200` | Max paraphrase tokens. |

#### `checkgpt` — CheckGPT

Self-consistency proxy (negative mean log-likelihood under a reference LM).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | Reference scoring LM. |

#### `drgd` — DRGD

Disentangled-representation detector (BERT + information bottleneck + content/domain disentanglement). Loads a trained checkpoint.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_path` | `str` | *(required)* | Trained DRGD state dict (`.pth`). |
| `pretrained_model` | `str` | `"bert-base-uncased"` | BERT backbone. |
| `ai_class_index` | `int` | `0` | AI class index (official: `0`). |

#### `notai` — NOTAI.AI

17-feature meta-classifier (curvature + stylometric + readability). Uses a trained classifier if `model_path` is given, else a zero-shot combination.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `scoring_model` | `HFSourceModel \| None` | `None` | Reference model for curvature features. |
| `scoring_model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name for curvature. |
| `model_path` | `str \| None` | `None` | Optional trained meta-classifier (e.g. XGBoost). |

---

### Watermark Detectors

#### `kgw_watermark` — KGW Watermark Detection

Z-score detection over green-list token counts (Kirchenbauer et al.).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `AutoModelForCausalLM \| None` | `None` | Pre-loaded model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `gamma` | `float` | `0.5` | Green-list fraction. |
| `delta` | `float` | `2.0` | Green-list bias. |
| `hash_key` | `int` | `15485863` | Hash key for seeding. |
| `seeding_scheme` | `str` | `"simple_1"` | Watermark seeding scheme. |
| `z_threshold` | `float` | `4.0` | Detection z-score threshold. |
| `ignore_repeated_bigrams` | `bool` | `True` | Ignore repeated bigrams. |

#### `unigram_watermark` — Unigram Watermark Detection

Fixed-partition z-score detection (single-token watermark).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `AutoModelForCausalLM \| None` | `None` | Pre-loaded model. |
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF model name. |
| `gamma` | `float` | `0.5` | Green-list fraction. |
| `hash_key` | `int` | `15485863` | Hash key. |
| `z_threshold` | `float` | `4.0` | Detection threshold. |

#### `synthid_text` — SynthID-Text Detection

Bayesian detection using HF transformers >= 4.46 built-in SynthID.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model` | `AutoModelForCausalLM \| None` | `None` | Pre-loaded model. |
| `model_name` | `str` | `"gemma-2b"` | HF model name. |
| `watermark_config` | `* \| None` | `None` | Pre-built watermark config. |
| `key` | `int` | `0` | Watermark key (in `**kwargs`). |
| `ngram_len` | `int` | `5` | N-gram length (in `**kwargs`). |

#### `private_watermark` — Private Watermark

Verification step of the private watermarking scheme (Wu et al., ICLR 2024).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `checkpoint_path` | `str` | *(required)* | Pre-trained watermark detector checkpoint. |
| `ai_class_index` | `int` | `1` | Index of the watermarked class. |

#### `cater` — CATER

Conditional watermark detector. Checks whether the secret trigger phrase appears.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `trigger_phrase` | `str` | *(required)* | Secret trigger phrase used at generation time. |

#### `drw` — DRW

Distillation-resistant watermark detector. Checks for secret trigger phrases.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `trigger_set` | `list[str]` | *(required)* | Secret trigger phrases used at watermarking time. |

---

### Black-box / LLM-as-Judge Detectors

#### `chatgpt_as_detector` — ChatGPT as Detector

Prompt an LLM to judge whether a text is human or AI. Score = P("ai")/(P("ai")+P("human")).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF causal LM (HF path). |
| `use_openai` | `bool` | `False` | Use OpenAI API instead of HF. |
| `openai_model` | `str` | `"gpt-4o-mini"` | OpenAI model name. |

#### `beat_llms` — Beat LLMs at Their Own Game

Query the LLM multiple times and measure the divergence of continuations. Score = `-divergence` (lower variance = more AI).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `model_name` | `str` | `"Qwen/Qwen3-4B"` | HF causal LM (HF path). |
| `num_queries` | `int` | `5` | Number of sampled continuations. |
| `temperature` | `float` | `1.0` | Sampling temperature. |
| `max_new_tokens` | `int` | `50` | Max continuation tokens. |
| `use_openai` | `bool` | `False` | Use OpenAI API instead of HF. |
| `openai_model` | `str` | `"gpt-4o-mini"` | OpenAI model name. |

---

## End-to-End Example: DetectGPT on CHEAT

```python
from opendetectrl import load_detector, load_dataset
from opendetectrl.evaluation import Evaluator, split_texts_labels

# 1. Load CHEAT dataset and split into train/test (CHEAT has no official split)
ds = load_dataset("cheat", subsets=["generation"])
texts, labels = ds.load_texts_labels(max_samples=200)
(train_texts, train_labels), (test_texts, test_labels) = split_texts_labels(
    texts, labels, test_size=0.5
)
print(f"Train: {len(train_texts)}  Test: {len(test_texts)}")

# 2. Load a statistical detector
detector = load_detector(
    "detect_gpt",
    model_name="Qwen/Qwen3-4B",     # source (proxy) LM
    mask_filling_model_name="t5-large",  # T5 for perturbation
    n_perturbations=10,
    criterion="z",
    device="cuda",
)

# 3. Mode 3: calibrate threshold on train, evaluate on test
evaluator = Evaluator()
threshold, metrics = evaluator.evaluate(
    detector,
    train_texts=train_texts, train_labels=train_labels,
    test_texts=test_texts, test_labels=test_labels,
    method="youden",
)
print(f"Calibrated threshold: {threshold:.4f}")
print(f"Test metrics: {metrics}")
# {'accuracy': 0.85, 'precision': 0.83, 'recall': 0.88, 'f1': 0.85,
#  'roc_auc': 0.91, 'avg_precision': 0.90}

# 4. Or get per-text predictions
results = detector.predict(test_texts[:5])
for text, result in zip(test_texts[:5], results):
    print(f"label={result.label}  score={result.score:.4f}  text={text[:60]}...")
```

### Example: Multiple Detectors Comparison

```python
from opendetectrl import load_detector, load_dataset
from opendetectrl.evaluation import Evaluator, split_texts_labels

# 1. Load CHEAT and split
ds = load_dataset("cheat", subsets=["generation"])
texts, labels = ds.load_texts_labels(max_samples=500)
(train_texts, train_labels), (test_texts, test_labels) = split_texts_labels(
    texts, labels, test_size=0.5
)

# 2. Compare statistical detectors (Mode 3: calibrate on train, evaluate on test)
evaluator = Evaluator()
stat_detectors = {
    "log_likelihood": {"model_name": "Qwen/Qwen3-4B"},
    "log_rank":       {"model_name": "Qwen/Qwen3-4B"},
    "entropy":        {"model_name": "Qwen/Qwen3-4B"},
    "fast_detect_gpt": {"scoring_model_name": "Qwen/Qwen3-4B"},
    "detect_gpt":     {"model_name": "Qwen/Qwen3-4B", "mask_filling_model_name": "t5-large"},
}

print("=== Statistical detectors (Mode 3: train→calibrate, test→evaluate) ===")
for name, kwargs in stat_detectors.items():
    detector = load_detector(name, **kwargs)
    threshold, metrics = evaluator.evaluate(
        detector,
        train_texts=train_texts, train_labels=train_labels,
        test_texts=test_texts, test_labels=test_labels,
        method="youden",
    )
    print(f"{name:20s}  threshold={threshold:.4f}  "
          f"AUROC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}")

# 3. 监督类同样在 train 校准阈值、test 比较，不使用固定 0.5 作为正式比较阈值。
supervised_detectors = {
    "roberta_openai":      {},
    "roberta_large_openai": {},
    "radar":               {},
}

print("\n=== Supervised detectors (Mode 3: train→calibrate, test→evaluate) ===")
for name, kwargs in supervised_detectors.items():
    detector = load_detector(name, **kwargs)
    threshold, metrics = evaluator.evaluate(
        detector,
        train_texts=train_texts, train_labels=train_labels,
        test_texts=test_texts, test_labels=test_labels,
        method="youden",
    )
    print(f"{name:20s}  threshold={threshold:.4f}  "
          f"AUROC={metrics['roc_auc']:.4f}  F1={metrics['f1']:.4f}")
```
