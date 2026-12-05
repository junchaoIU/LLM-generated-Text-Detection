# LLM 生成文本检测库 · 开发计划

> **定位**：检测、数据构建、攻击、训练、校准、评估与报告的统一研究工具链，尚非生产级系统。
> **建设方式**：原生核心与可选外部适配器组合，复用同类工具的已有能力，不把统一接口或攻击评估宣称为独有创新。
> **状态口径**：除 M2 检测器采用 DetectRL-X 效果验收标准外，勾选表示实现／功能测试完成；局部小测、真实资源验收和正式科学效果分别记录。

---

## 里程碑总览

- [x] **M0** 项目初始化与工程脚手架
- [x] **M1** 核心抽象层（Detector / SourceModel / Result）
- [ ] **M2** 检测器实现（统计类 + 监督类）
- [x] **M3** 原生攻击器抽象与基础攻击套件（扩展搜索能力另列）
- [x] **M4** 对抗评估框架（检测器 × 攻击 矩阵）
- [ ] **M5** 数据集与基准接入
- [x] **M6** HF 训练与校准管线（tiny CPU 闭环；正式训练效果待验收）
- [ ] **M7** 批处理／CLI／本地 Web 已实现，GPU 与公网部署边界待验收
- [ ] **M8** 文档、测试及子包许可证已整理，GitHub 更新与 PyPI 发布待完成

---

## M0 · 项目初始化与工程脚手架

- [x] 确定库名、包名、仓库地址
- [x] 搭建 `pyproject.toml` + 包结构骨架
- [x] 配置 CI（单元测试 workflow：core 轻量 job + extras 全量 job）
- [x] 确定依赖策略（torch / transformers / 可选 extras）
- [x] 设计注册器（Registry）模式，支持 `load("name")` 工厂加载

## M1 · 核心抽象层

- [x] `DetectionResult`：统一输出（score / label / confidence / metadata）
- [x] `BaseDetector`：统一 `score(texts) -> ndarray` 接口（输出分数而非标签）
- [x] `SourceModel`：白盒方法统一的源模型抽象（兼容 HF 模型 / OpenAI API）
- [x] `get_logprobs / get_hidden_states` 统一取数接口
- [x] `HFSourceModel`：HuggingFace 源模型实现（tokenizer / logits / log-likelihood）
- [x] 模型管理：本地缓存解析、快照预检、模型生命周期；不自动下载缺失权重
- [x] CPU 批处理、资源观察与进程隔离
- [ ] 真实 GPU 显存、混合精度与 CUDA 并行行为验收

## M2 · 检测器实现

> 原则：先实现高价值、高引用的方法，不追求数量
> 勾选标准：检测器仅在 DetectRL-X 实验结果出来且确认无误后勾选；代码实现或单元测试通过不代表实验验证完成。

### 统计类（白盒 / 零样本）
- [ ] Perplexity / Log-Likelihood / Entropy / Log-Rank
- [ ] DetectGPT
- [ ] Fast-DetectGPT
- [ ] NPR / LRR
- [ ] Binoculars（双模型）
- [ ] GECScore（黑盒零样本）
- [ ] DNA-GPT（黑盒零样本）
- [ ] Ghostbuster（多模型频谱特征）
- [ ] BiScope（前向/后向交叉熵损失）
- [ ] RepreGuard（隐藏表示模式）
- [ ] AdaDetectGPT（自适应扰动 + 统计保证）
- [ ] SeqXGPT（对数概率特征 + 分类器）
- [ ] GPT-who（信息密度）
- [ ] LLMDet（跨参考模型最大对数似然）
- [ ] GLTR（top-k 概率分布）
- [ ] Stylometric（风格特征）
- [ ] Sniffer（模型对差异特征）
- [ ] Polish Ratio（基于困惑度）
- [ ] Text Fluoroscopy（内部特征）

### 监督类
- [ ] RoBERTa-base / RoBERTa-large（OpenAI detector）
- [ ] DeBERTa 分类器
- [ ] 支持加载任意 HF 分类器（`hf_classifier`）
- [ ] RADAR（对抗训练 RoBERTa-large）
- [ ] GROVER（判别器）
- [ ] DeTeCtive（对比学习 + KNN）
- [ ] DAMAGE（多语言多领域）
- [ ] ReMoDetect（检索增强）
- [ ] POGER（代理引导高效重采样）
- [ ] MPU（多尺度正无标记学习）
- [ ] Deepfake Wild（长文本分类器）
- [ ] OOD Detection（SimCSE 距离）
- [ ] OUTFOX（上下文学习 few-shot）
- [ ] Raidar（重写 + 编辑距离）
- [ ] CoCo（连贯性增强）
- [ ] ConDA（对比领域自适应）
- [ ] TweepFake（推文检测）
- [ ] GPT Paternity Test（KNN 嵌入）
- [ ] Ship of Theseus（改写稳定性）
- [ ] CheckGPT（自一致性）
- [ ] DRGD（解耦表征，跨生成器泛化）
- [ ] NOTAI.AI（曲率 + 特征归因，XGBoost 元分类器）

### 水印类
- [ ] KGW 水印检测（z-score）
- [ ] Unigram 水印检测（固定分区 z-score）
- [ ] SynthID-Text 检测（贝叶斯显著性检验）
- [ ] Private Watermark（私有水印）
- [ ] CATER（条件水印）
- [ ] DRW（抗蒸馏水印）

### 黑盒 / LLM-as-Judge 类
- [ ] ChatGPT as Detector（Fighting Fire with Fire）
- [ ] Beat LLMs at Their Own Game（多次查询发散度）

## M3 · 攻击器抽象与攻击套件

- [x] `BaseAttacker`：统一 `attack(text) -> text` 接口
- [x] Paraphrase 攻击（DIPPER / LLM / Recursive + 回译 seq2seq / decoder / API）
- [x] 扰动攻击（字符级：typo / homoglyph / 插入 / 删除 / 交换；词级：同义替换 / 删除 / 乱序 / 插入 / 标点；句级：乱序 / 简单改写 / 压缩；混合：TextBugger / Adaptive / Recursive）
- [ ] Prompt 攻击（改变生成策略）
- [x] 通用 humanize／format_noise／span_mask_fill 接口（不代表 MASH 论文复现）
- [x] TextAttack 四个串行 recipes 的真实小测
- [ ] TextAttack 搜索检查点恢复与 CUDA 并行验收
- [x] 攻击器注册与 `load_attack("name")` 工厂加载（22 个攻击器）

## M4 · 对抗评估框架

- [x] `Evaluator`：标准指标（AUROC / AUPRC / Accuracy / F1 / FPR@X 校准）
- [x] **检测器 × 攻击 矩阵评估**（`evaluate_robustness`：clean vs. attacked 性能对比，攻击结果跨检测器共享）
- [x] 鲁棒性报告：AUROC 下降幅度（Δ）、ASR、Markdown 矩阵
- [x] 结果导出（JSON / Markdown 表格）
- [ ] 对接 DetectRL / DetectRL-X 攻击场景全量报告
- [x] 离线 HTML 报告与可选 ROC／PR 图表（正式攻防效果待验收）

## M5 · 数据集与基准接入

- [x] 统一 `BaseDataset` 抽象（自动下载 + 缓存）
- [x] 接入 CHEAT（HC3 / M4 待补）
- [x] 接入 DetectRL-X（`DetectRLXDataset`）
- [ ] 接入 DetectRL standalone / RAID（可选）
- [x] 本地目录／JSON／JSONL／CSV 与明确字段、标签及 split 映射

## M6 · 训练管线

- [x] 基于 HF Trainer 的训练、fewshot、attribution 与 incremental 入口
- [x] 来源组划分与 train／validation／calibration／test 隔离
- [x] JSON／可选安全 YAML 配置与 dataclass 校验
- [x] 训练检查点加载、阈值／概率校准与独立推理
- [x] train／fewshot 对抗训练及真实 TextAttack 反馈 tiny CPU 闭环
- [ ] attribution／incremental／特征模型的对抗训练组合
- [ ] 正式训练效果与真实 GPU 训练验收

## M7 · 生产化

- [x] 原有 `score/predict` 的批处理与 ExperimentRunner 任务接口
- [x] CLI：doctor／detect／evaluate／train／report 等入口
- [x] 可选 FastAPI 本地 Web：任务历史、报告与显式恢复
- [ ] 公网多用户部署与完整资源配额保证
- [ ] 接入商业 / API 检测器（OpenAI、GPTZero，可选）
- [ ] 检测器集成（ensemble，可选）

## M8 · 文档、测试与开源发布

- [x] README + 无模型下载的 Quick Start 与依赖分组说明
- [x] API 文档、配置示例与已验收／未验收边界
- [x] 单元测试 + 集成测试：本次回归 496 passed／6 skipped，不作为科学效果验收
- [x] Ruff `E9,F`、wheel 构建与上传候选文件检查
- [ ] CI 工作流在 GitHub 上实际运行确认（本地模拟不代替远端执行）
- [x] 子包采用 Apache-2.0，LICENSE 正文与打包声明齐全；第三方许可独立保留
- [ ] 提交并推送本次 GitHub 更新
- [ ] 复现脚本（对标已发表论文指标）
- [ ] 发布到 PyPI
- [ ] 撰写技术报告 / 论文（可选）

---

## 备注

- **下一步**：补齐剩余外部检测器的专用依赖／权重／拟合产物，先做上游输出对照，再安排统一 DetectRL-X 效果评估；GPU 作业单独授权。
- **中文 / 多语言**：可作为后续特色（现有库基本英文为主）
- **避免**：不要一开始就追求检测器数量，先跑通核心闭环
