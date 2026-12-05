#!/usr/bin/env python
"""批量生成 ``examples/detectors/<name>.py`` 示例脚本。

用法::

    cd examples/detectors
    python _generate.py

约定：**detectors 示例由本模板统一生成**（保证 51 个检测器示例的
结构与生命周期一致）；**attacks 示例则是手写脚本**（每个攻击的
构造参数差异大，不套用模板）。新增检测器时先在此文件的 ``DETECTORS``
列表登记，再重新运行本脚本。

代理模型统一为 Qwen3-4B：kwargs 中用 :class:`Ident` 引用
``opendetectrl.core.config`` 里的常量，生成的示例会自动导入它们。
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


class Ident:
    """在生成代码中原样输出的标识符 / 表达式（而非字符串字面量）。"""

    def __init__(self, expr):
        self.expr = expr

    def __repr__(self):
        return self.expr


#: ``opendetectrl.core.config`` 中可供示例引用的代理模型常量。
CONFIG_CONSTS = ("DEFAULT_AUX_MODELS", "DEFAULT_OBSERVER_MODEL", "DEFAULT_PROXY_MODEL")

PROXY = Ident("DEFAULT_PROXY_MODEL")          # Qwen/Qwen3-4B
OBSERVER = Ident("DEFAULT_OBSERVER_MODEL")    # Qwen/Qwen3-4B-Base
AUX = Ident("DEFAULT_AUX_MODELS")             # (Qwen3-1.7B, Qwen3-0.6B)


def _render(template, **kwargs):
    """用 $key 占位符替换模板，避免 .format() 与 {} 冲突。"""
    result = template
    for key, value in kwargs.items():
        result = result.replace("${" + key + "}", str(value))
    return result


# ═══════════════════════════════════════════════════════════════════════════
# 模板
# ═══════════════════════════════════════════════════════════════════════════

HEADER = '''#!/usr/bin/env python
"""${name}: ${title}

${description}

用法::

    python examples/detectors/${name}.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import evaluate_and_report, load_detectrl_x_en

# ======================================================================
# 1. 加载数据
# ======================================================================
print("=" * 60)
print("1. 加载 DetectRL-X 英文子集")
print("   (4 models x 6 domains x 2 labels, n_per_group=50, 约 2400 条)")
train_samples, test_samples = load_detectrl_x_en()

# ======================================================================
# 2. 构造检测器
# ======================================================================
print("\\n" + "=" * 60)
print("2. 构造 ${title}")

${import_block}

detector = ${class_name}(
${kwargs_block}
)
${print_params}

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\\n" + "=" * 60)
print("3. 单条文本打分演示")

demo_texts = [s.text for s in test_samples[:5]]
results = detector.predict(demo_texts)
for i, r in enumerate(results):
    true_label = "human" if test_samples[i].label == 0 else "ai"
    text_snippet = demo_texts[i][:50]
    print(f"  [true={true_label:5s}] score={r.score:.4f}  label={r.label:5s}  "
          f'"{text_snippet}..."')

# ======================================================================
# 4. 批量评估
# ======================================================================
print("\\n" + "=" * 60)
print("4. 在 DetectRL-X 英文子集上评估")
print("   (train 校准 Youden's J / F1 / FPR=0.1 → test 计算指标)")

result = evaluate_and_report("${name}", detector, train_samples, test_samples,
                             methods=["youden", "f1", "fpr_0.1"])

# 返回结果包含 thresholds / metrics / examples / elapsed_sec，可自由取用
print()
for method, m in result["metrics"].items():
    th = result["thresholds"][method]
    print(f"  {method:10s}  AUROC={m['roc_auc']:.3f}  F1={m['f1']:.3f}  "
          f"Acc={m['accuracy']:.3f}  (阈值={th:.4f})")
'''

SKIP_HEADER = '''#!/usr/bin/env python
"""${name}: ${title} — 需要额外配置。

${description}

该检测器需要额外配置才能运行，本示例展示如何构造检测器。
完整评估需在集群上提供所需配置后运行。

用法::

    python examples/detectors/${name}.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import save_skip_result

print("=" * 60)
print("${name}: ${title}")
print("=" * 60)

${import_block}

# 构造检测器（需要额外参数，此处展示构造方式）
try:
    detector = ${class_name}(
${kwargs_block}
    )
    print(f"  检测器构造成功: {detector}")

    # 尝试单条文本演示
    demo_texts = [
        "The weather today is beautiful and sunny.",
        "Artificial intelligence has revolutionized many industries.",
    ]
    try:
        results = detector.predict(demo_texts)
        for r in results:
            print(f"  score={r.score:.4f}  label={r.label}")
    except Exception as e:
        print(f"  predict() 需要额外配置: {e}")
except Exception as e:
    print(f"  构造失败（需要额外配置）: {e}")

print()
save_skip_result("${name}", "${skip_reason}")
'''


# ═══════════════════════════════════════════════════════════════════════════
# 格式化工具
# ═══════════════════════════════════════════════════════════════════════════

def _fmt_kwargs(kwargs, indent=4):
    """格式化构造函数参数。"""
    if not kwargs:
        return ""
    lines = []
    prefix = " " * indent
    for item in kwargs:
        name, val = item[0], item[1]
        comment = item[2] if len(item) > 2 else ""
        if isinstance(val, str):
            val_str = repr(val)
        elif isinstance(val, bool):
            val_str = str(val)
        elif isinstance(val, list):
            val_str = str(val)
        else:
            val_str = str(val)
        line = f"{prefix}{name}={val_str},"
        if comment:
            line += f"  # {comment}"
        lines.append(line)
    return "\n".join(lines)


def _fmt_print_params(kwargs):
    """生成打印关键参数的代码（检测器未保存该属性时回退到传入值）。"""
    if not kwargs:
        return 'print("    使用默认参数")'
    lines = []
    for item in kwargs:
        name, val = item[0], item[1]
        lines.append(f'print("    {name} =", getattr(detector, "{name}", {val!r}))')
    return "\n".join(lines)


def _with_config_import(import_block, *code_blocks):
    """若生成代码引用了 config 常量，则在 import 块前补上对应导入。"""
    code = "\n".join(code_blocks)
    used = [c for c in CONFIG_CONSTS if re.search(rf"\b{c}\b", code)]
    if not used:
        return import_block
    return f"from opendetectrl.core.config import {', '.join(used)}\n{import_block}"


# ═══════════════════════════════════════════════════════════════════════════
# 检测器配置
# ═══════════════════════════════════════════════════════════════════════════

DETECTORS = [
    # ── 统计类：Qwen3-4B 代理模型 ──
    {
        "name": "log_likelihood",
        "title": "Log-Likelihood 基线",
        "description": "**原理**：计算文本在源模型下的平均对数似然。AI 生成文本通常具有更高的似然值。",
        "import": "from opendetectrl.detectors.statistical.baselines import LogLikelihoodDetector",
        "class": "LogLikelihoodDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B（论文默认 gpt2）")],
    },
    {
        "name": "rank",
        "title": "Rank 基线",
        "description": "**原理**：计算每个 token 在模型预测排序中的排名（负均值）。AI 文本的 token 排名更靠前。",
        "import": "from opendetectrl.detectors.statistical.baselines import RankDetector",
        "class": "RankDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B（论文默认 gpt2）")],
    },
    {
        "name": "log_rank",
        "title": "Log-Rank 基线",
        "description": "**原理**：计算每个 token 的对数排名（负均值），对极端排名做平滑处理，比 Rank 更稳定。",
        "import": "from opendetectrl.detectors.statistical.baselines import LogRankDetector",
        "class": "LogRankDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B（论文默认 gpt2）")],
    },
    {
        "name": "entropy",
        "title": "Entropy 基线",
        "description": "**原理**：计算模型预测分布的熵（负值）。AI 文本熵更低，人类文本熵更高。",
        "import": "from opendetectrl.detectors.statistical.baselines import EntropyDetector",
        "class": "EntropyDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B（论文默认 gpt2）")],
    },
    {
        "name": "lrr",
        "title": "LRR（Likelihood-Rank Ratio）",
        "description": "**原理**：结合似然和排名两个信号，通过似然与对数排名的比值来检测。来自 DetectLLM 论文。",
        "import": "from opendetectrl.detectors.statistical.detect_llm import LRRDetector",
        "class": "LRRDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "npr",
        "title": "NPR（Normalized Perturbed Rank）",
        "description": "**原理**：对文本做掩码扰动后，比较原文本与扰动文本的 token 排名变化。AI 文本排名变化更大。",
        "import": "from opendetectrl.detectors.statistical.detect_llm import NPRDetector",
        "class": "NPRDetector",
        "kwargs": [
            ("model_name", PROXY, "代理模型 Qwen3-4B"),
            ("n_perturbations", 5, "官方 main.py 默认扰动次数"),
            ("mask_filling_model_name", "t5-small", "官方默认 T5 掩码填充"),
        ],
    },
    {
        "name": "dna_gpt",
        "title": "DNA-GPT",
        "description": "**原理**：截断文本前 N 个 token，让模型重新生成剩余部分，比较原文本与重生成文本的分布差异。黑盒方法。",
        "import": "from opendetectrl.detectors.statistical.dna_gpt import DNAGPTDetector",
        "class": "DNAGPTDetector",
        "kwargs": [("model_name", PROXY, "用于重生成的代理模型 Qwen3-4B")],
    },
    {
        "name": "gecscore",
        "title": "GECScore",
        "description": "**原理**：利用语法纠错（GEC）模型对文本进行纠错，AI 文本的纠错次数更少。",
        "import": "from opendetectrl.detectors.statistical.gecscore import GECScoreDetector",
        "class": "GECScoreDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "gpt_who",
        "title": "GPT-who",
        "description": "**原理**：基于信息密度（information density）特征，AI 文本信息密度更均匀。",
        "import": "from opendetectrl.detectors.statistical.gpt_who import GPTWhoDetector",
        "class": "GPTWhoDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "gltr",
        "title": "GLTR（Giant Language Model Test Room）",
        "description": "**原理**：可视化每个 token 在模型预测中的排名分布（top-10/top-100/top-1000）。AI 文本 token 集中在 top 区域。",
        "import": "from opendetectrl.detectors.statistical.gltr import GLTRDetector",
        "class": "GLTRDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "polish_ratio",
        "title": "Polish Ratio",
        "description": "**原理**：基于困惑度（perplexity）的检测方法，通过比较文本在源模型下的困惑度来判断。",
        "import": "from opendetectrl.detectors.statistical.polish_ratio import PolishRatioDetector",
        "class": "PolishRatioDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "text_fluoroscopy",
        "title": "Text Fluoroscopy",
        "description": "**原理**：利用模型内部特征（hidden states）来检测 AI 生成文本，分析文本在模型各层的表示模式。",
        "import": "from opendetectrl.detectors.statistical.text_fluoroscopy import TextFluoroscopyDetector",
        "class": "TextFluoroscopyDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "seqxgpt",
        "title": "SeqXGPT",
        "description": "**原理**：提取对数概率特征，使用分类器判断句子级别的 AI 生成概率。支持句子级检测。",
        "import": "from opendetectrl.detectors.statistical.seqxgpt import SeqXGPTDetector",
        "class": "SeqXGPTDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "biscope",
        "title": "BiScope",
        "description": "**原理**：同时使用前向（因果 LM）和后向（逆向 LM）交叉熵损失，双向检测 AI 生成文本。",
        "import": "from opendetectrl.detectors.statistical.biscope import BiScopeDetector",
        "class": "BiScopeDetector",
        "kwargs": [("model_name", PROXY, "前向代理模型 Qwen3-4B")],
    },
    {
        "name": "repreguard",
        "title": "RepreGuard",
        "description": "**原理**：利用隐藏表示（hidden representation）模式检测 AI 文本，分析表示的语义一致性。",
        "import": "from opendetectrl.detectors.statistical.repreguard import RepreGuardDetector",
        "class": "RepreGuardDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "llmdet",
        "title": "LLMDet",
        "description": "**原理**：跨多个参考模型计算最大对数似然，综合多个模型的判断来提高检测准确率。",
        "import": "from opendetectrl.detectors.statistical.llmdet import LLMDetDetector",
        "class": "LLMDetDetector",
        "kwargs": [
            # 不传 model_name：它的优先级高于 reference_model_names
            ("reference_model_names", Ident("[DEFAULT_PROXY_MODEL, *DEFAULT_AUX_MODELS]"),
             "Qwen3 4B / 1.7B / 0.6B 参考模型"),
        ],
    },

    # ── 统计类：特殊模型 ──
    {
        "name": "detect_gpt",
        "title": "DetectGPT — 掩码扰动似然曲率",
        "description": "**原理**：机器生成文本位于模型对数概率函数的「局部极大值」附近，对文本做掩码填充扰动后，原文本似然显著高于扰动文本似然。",
        "import": "from opendetectrl.detectors.statistical.detect_gpt import DetectGPTDetector",
        "class": "DetectGPTDetector",
        "kwargs": [
            ("model_name", PROXY, "代理模型 Qwen3-4B"),
            ("n_perturbations", 10, "每条文本扰动次数"),
            ("criterion", "z", '"z"(标准化) 或 "d"(原始差值)'),
            ("mask_filling_model_name", "t5-large", "官方 T5 掩码填充"),
        ],
    },
    {
        "name": "fast_detect_gpt",
        "title": "Fast-DetectGPT",
        "description": "**原理**：DetectGPT 的高效变体，使用条件概率曲率（sampling discrepancy）替代扰动方法，速度更快。",
        "import": "from opendetectrl.detectors.statistical.fast_detect_gpt import FastDetectGPTDetector",
        "class": "FastDetectGPTDetector",
        "kwargs": [
            ("scoring_model_name", PROXY, "打分模型 Qwen3-4B"),
            ("sampling_model_name", PROXY, "采样模型（与打分模型相同，即论文默认配置）"),
        ],
    },
    {
        "name": "binoculars",
        "title": "Binoculars — 双模型交叉困惑度",
        "description": "**原理**：使用两个模型（观察者 + 执行者）计算交叉困惑度比值。AI 文本在两个模型下的表现差异更小。",
        "import": "from opendetectrl.detectors.statistical.binoculars import BinocularsDetector",
        "class": "BinocularsDetector",
        "kwargs": [
            ("observer_name_or_path", OBSERVER, "观察者 Qwen3-4B-Base（论文默认 falcon-7b）"),
            ("performer_name_or_path", PROXY, "执行者 Qwen3-4B（论文默认 falcon-7b-instruct）"),
        ],
    },
    {
        "name": "ghostbuster",
        "title": "Ghostbuster — 多模型频谱特征",
        "description": "**原理**：使用 3 个不同规模的语言模型（Qwen3 4B / 1.7B / 0.6B）提取 token 似然特征，训练逻辑回归分类器。",
        "import": "from opendetectrl.detectors.statistical.ghostbuster import GhostbusterDetector",
        "class": "GhostbusterDetector",
        "kwargs": [
            ("model_names", Ident("[DEFAULT_PROXY_MODEL, *DEFAULT_AUX_MODELS]"),
             "三个不同规模的 Qwen3 LM"),
        ],
    },
    {
        "name": "sniffer",
        "title": "Sniffer — 模型对差异特征",
        "description": "**原理**：比较两个不同规模模型对同一文本的打分差异，AI 文本在不同模型间差异更小。",
        "import": "from opendetectrl.detectors.statistical.sniffer import SnifferDetector",
        "class": "SnifferDetector",
        "kwargs": [
            ("model_names", Ident("[DEFAULT_PROXY_MODEL, DEFAULT_AUX_MODELS[0]]"),
             "Qwen3-4B + Qwen3-1.7B"),
        ],
    },
    {
        "name": "stylometric",
        "title": "Stylometric — 风格特征",
        "description": "**原理**：提取文本的写作风格特征（词频、句长、标点使用等），用统计方法区分人类和 AI 写作风格。无需语言模型。",
        "import": "from opendetectrl.detectors.statistical.stylometric import StylometricDetector",
        "class": "StylometricDetector",
        "kwargs": [],
    },

    # ── 监督类 ──
    {
        "name": "roberta_openai",
        "title": "RoBERTa-base OpenAI 检测器",
        "description": "**原理**：OpenAI 发布的 RoBERTa-base 微调分类器，在 GPT-2 输出上训练，是最经典的监督检测基线。",
        "import": "from opendetectrl.detectors.supervised.roberta_openai import RoBERTaOpenAIDetector",
        "class": "RoBERTaOpenAIDetector",
        "kwargs": [],
    },
    {
        "name": "roberta_large_openai",
        "title": "RoBERTa-large OpenAI 检测器",
        "description": "**原理**：RoBERTa-base 的 large 版本，参数量更大，检测能力更强。",
        "import": "from opendetectrl.detectors.supervised.roberta_openai import RoBERTaLargeOpenAIDetector",
        "class": "RoBERTaLargeOpenAIDetector",
        "kwargs": [],
    },
    {
        "name": "hf_classifier",
        "title": "通用 HF 分类器",
        "description": "**原理**：加载任意 HuggingFace 序列分类模型作为检测器，支持自定义模型名称。",
        "import": "from opendetectrl.detectors.supervised.hf_classifier import HFClassifierDetector",
        "class": "HFClassifierDetector",
        "kwargs": [("model_name", "roberta-base", "HF 分类模型名称")],
    },
    {
        "name": "deberta_classifier",
        "title": "DeBERTa 分类器",
        "description": "**原理**：使用 DeBERTa（Decoding-enhanced BERT with Disentangled Attention）作为分类器，比 RoBERTa 有更强的语义理解能力。",
        "import": "from opendetectrl.detectors.supervised.hf_classifier import DeBERTaClassifierDetector",
        "class": "DeBERTaClassifierDetector",
        "kwargs": [],
    },
    {
        "name": "radar",
        "title": "RADAR — 对抗训练检测器",
        "description": "**原理**：通过对抗训练（adversarial training）增强 RoBERTa-large 的鲁棒性，能够抵抗改写攻击。",
        "import": "from opendetectrl.detectors.supervised.radar import RADARDetector",
        "class": "RADARDetector",
        "kwargs": [],
    },
    {
        "name": "radar_mix",
        "title": "RADAR-Mix — 多源对抗训练",
        "description": "**原理**：RADAR 的多源混合训练变体，在多个生成器和领域的数据上进行对抗训练。",
        "import": "from opendetectrl.detectors.supervised.radar import RADARMixDetector",
        "class": "RADARMixDetector",
        "kwargs": [],
    },
    {
        "name": "grover",
        "title": "GROVER — 生成器判别器",
        "description": "**原理**：使用 GROVER 模型自带的判别器头，该模型在训练时同时学习生成和检测。",
        "import": "from opendetectrl.detectors.supervised.grover import GROVERDetector",
        "class": "GROVERDetector",
        "kwargs": [],
    },
    {
        "name": "detective",
        "title": "DeTeCtive — 对比学习 + KNN",
        "description": "**原理**：使用 SimCSE 对比学习获取文本嵌入，通过 KNN 检索判断是否为 AI 生成。",
        "import": "from opendetectrl.detectors.supervised.detective import DeTeCtiveDetector",
        "class": "DeTeCtiveDetector",
        "kwargs": [],
    },
    {
        "name": "remodetect",
        "title": "ReMoDetect — 检索增强检测",
        "description": "**原理**：通过检索相关文本增强检测能力，利用外部知识库辅助判断。",
        "import": "from opendetectrl.detectors.supervised.remodetect import ReMoDetectDetector",
        "class": "ReMoDetectDetector",
        "kwargs": [],
    },
    {
        "name": "damage",
        "title": "DAMAGE — 多语言多领域检测器",
        "description": "**原理**：基于 XLM-RoBERTa 的多语言检测器，在多个语言和领域上训练。",
        "import": "from opendetectrl.detectors.supervised.damage import DAMAGEDetector",
        "class": "DAMAGEDetector",
        "kwargs": [],
    },
    {
        "name": "notai",
        "title": "NOTAI — 曲率 + 特征归因",
        "description": "**原理**：结合曲率特征和特征归因（feature attribution），使用 XGBoost 元分类器集成多种信号。",
        "import": "from opendetectrl.detectors.supervised.notai import NotAIDetector",
        "class": "NotAIDetector",
        "kwargs": [],
    },
    {
        "name": "mpu",
        "title": "MPU — 多尺度正无标记学习",
        "description": "**原理**：使用多尺度正无标记学习（Positive-Unlabeled Learning），在仅有少量标注样本的情况下训练。",
        "import": "from opendetectrl.detectors.supervised.mpu import MPUDetector",
        "class": "MPUDetector",
        "kwargs": [],
    },
    {
        "name": "tweepfake",
        "title": "TweepFake — 推文检测器",
        "description": "**原理**：专门针对社交媒体推文（Tweet）训练的 BERT 分类器，检测短文本中的 AI 生成内容。",
        "import": "from opendetectrl.detectors.supervised.tweepfake import TweepFakeDetector",
        "class": "TweepFakeDetector",
        "kwargs": [],
    },
    {
        "name": "deepfake_wild",
        "title": "Deepfake Text in the Wild — 长文本检测器",
        "description": "**原理**：使用 Longformer 处理长文本（最长 4096 token），专门针对真实场景中的长文本 AI 检测。",
        "import": "from opendetectrl.detectors.supervised.deepfake_wild import DeepfakeWildDetector",
        "class": "DeepfakeWildDetector",
        "kwargs": [],
    },
    {
        "name": "coco",
        "title": "CoCo — 连贯性增强检测器",
        "description": "**原理**：通过分析文本的连贯性（coherence）特征来增强检测能力，AI 文本在连贯性上呈现不同模式。",
        "import": "from opendetectrl.detectors.supervised.coco import CoCoDetector",
        "class": "CoCoDetector",
        "kwargs": [],
    },
    {
        "name": "conda",
        "title": "ConDA — 对比领域自适应",
        "description": "**原理**：使用对比学习进行领域自适应，使检测器能泛化到未见过的文本领域。",
        "import": "from opendetectrl.detectors.supervised.conda import ConDADetector",
        "class": "ConDADetector",
        "kwargs": [],
    },

    # ── 水印类 ──
    {
        "name": "kgw_watermark",
        "title": "KGW 水印检测",
        "description": "**原理**：Kirchenbauer et al. (ICML 2023) 提出的水印方案。生成时将词表分为绿/红名单，检测时统计绿名单 token 比例，计算 z-score。",
        "import": "from opendetectrl.detectors.watermark.kgw import KGWWatermarkDetector",
        "class": "KGWWatermarkDetector",
        "kwargs": [
            ("model_name", PROXY, "代理模型 Qwen3-4B（需要 tokenizer 词表）"),
            ("gamma", 0.5, "绿名单比例"),
            ("hash_key", 15485863, "水印密钥"),
        ],
    },
    {
        "name": "unigram_watermark",
        "title": "Unigram 水印检测",
        "description": "**原理**：Zhao et al. (2023) 提出的固定分区水印方案。绿/红名单在整个词表上固定分区（不依赖上下文），检测更简单高效。",
        "import": "from opendetectrl.detectors.watermark.kgw import UnigramWatermarkDetector",
        "class": "UnigramWatermarkDetector",
        "kwargs": [
            ("model_name", PROXY, "代理模型 Qwen3-4B（需要 tokenizer 词表）"),
            ("gamma", 0.5, "绿名单比例"),
            ("hash_key", 15485863, "水印密钥"),
        ],
    },

    # ── 黑盒 / LLM-as-Judge ──
    {
        "name": "chatgpt_as_detector",
        "title": "ChatGPT as Detector（Fighting Fire with Fire）",
        "description": "**原理**：用 ChatGPT 来判断文本是否 AI 生成。通过精心设计的 prompt 让 LLM 自我检测。",
        "import": "from opendetectrl.detectors.blackbox.chatgpt_as_detector import ChatGPTAsDetectorDetector",
        "class": "ChatGPTAsDetectorDetector",
        "kwargs": [("model_name", PROXY, "本地代理模型 Qwen3-4B（生产环境用 OpenAI API）")],
    },
    {
        "name": "beat_llms",
        "title": "Beat LLMs at Their Own Game",
        "description": "**原理**：多次查询 LLM 获取文本的「发散度」（divergence），AI 文本的多次查询结果更一致。",
        "import": "from opendetectrl.detectors.blackbox.beat_llms import BeatLLMsDetector",
        "class": "BeatLLMsDetector",
        "kwargs": [("model_name", PROXY, "本地代理模型 Qwen3-4B（生产环境用 OpenAI API）")],
    },
    {
        "name": "checkgpt",
        "title": "CheckGPT — 自一致性检测",
        "description": "**原理**：利用 LLM 的自一致性（self-consistency），多次查询比较输出差异来判断文本来源。",
        "import": "from opendetectrl.detectors.supervised.checkgpt import CheckGPTDetector",
        "class": "CheckGPTDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "outfox",
        "title": "OUTFOX — 上下文学习检测",
        "description": "**原理**：使用 few-shot 上下文学习（in-context learning）让 LLM 判断文本是否为 AI 生成。",
        "import": "from opendetectrl.detectors.supervised.outfox import OUTFOXDetector",
        "class": "OUTFOXDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "raidar",
        "title": "Raidar — 重写 + 编辑距离",
        "description": "**原理**：让 LLM 重写文本，计算原文本与重写文本的编辑距离。AI 文本重写后编辑距离更小。",
        "import": "from opendetectrl.detectors.supervised.raidar import RaidarDetector",
        "class": "RaidarDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },
    {
        "name": "ship_of_theseus",
        "title": "Ship of Theseus — 改写稳定性",
        "description": "**原理**：多次改写文本，分析改写后的稳定性。AI 文本在多次改写后保持更稳定的语义。",
        "import": "from opendetectrl.detectors.supervised.ship_of_theseus import ShipOfTheseusDetector",
        "class": "ShipOfTheseusDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
    },

    # ── 需要额外配置（SKIP）──
    {
        "name": "ada_detect_gpt",
        "title": "AdaDetectGPT — 自适应扰动检测",
        "description": "**原理**：DetectGPT 的自适应变体，根据文本特征动态调整扰动策略，并给出统计显著性保证。需要校准分数。",
        "import": "from opendetectrl.detectors.statistical.ada_detect_gpt import AdaDetectGPTDetector",
        "class": "AdaDetectGPTDetector",
        "kwargs": [("model_name", PROXY, "代理模型 Qwen3-4B")],
        "skip": "需要校准分数（calibration scores）",
    },
    {
        "name": "poger",
        "title": "POGER — 代理引导高效重采样",
        "description": "**原理**：使用代理模型引导高效重采样，在保持检测精度的同时大幅减少计算开销。需要在训练集上拟合。",
        "import": "from opendetectrl.detectors.supervised.poger import POGERDetector",
        "class": "POGERDetector",
        "kwargs": [],
        "skip": "需要在训练集上拟合（fitting on training data）",
    },
    {
        "name": "ood_detection",
        "title": "OOD Detection — SimCSE 距离",
        "description": "**原理**：使用 SimCSE 嵌入计算文本到参考集的语义距离，AI 文本与参考集的分布不同。需要参考文本/拟合。",
        "import": "from opendetectrl.detectors.supervised.ood_detection import OODDetectionDetector",
        "class": "OODDetectionDetector",
        "kwargs": [],
        "skip": "需要参考文本/拟合（reference texts / fitting）",
    },
    {
        "name": "gpt_paternity_test",
        "title": "GPT Paternity Test — KNN 嵌入检测",
        "description": "**原理**：使用 KNN 在嵌入空间中检测 AI 文本，通过最近邻分布判断文本来源。需要先在训练集上拟合。",
        "import": "from opendetectrl.detectors.supervised.gpt_paternity import GPTPaternityTestDetector",
        "class": "GPTPaternityTestDetector",
        "kwargs": [],
        "skip": "需要先在训练集上拟合（fit before scoring）",
    },
    {
        "name": "drgd",
        "title": "DRGD — 解耦表征跨生成器检测",
        "description": "**原理**：使用解耦表征学习（disentangled representation），跨生成器泛化检测 AI 文本。需要训练好的检查点。",
        "import": "from opendetectrl.detectors.supervised.drgd import DRGDDetector",
        "class": "DRGDDetector",
        "kwargs": [],
        "skip": "需要训练好的检查点（trained checkpoint / model_path）",
    },
    {
        "name": "synthid_text",
        "title": "SynthID-Text — Google DeepMind 水印",
        "description": "**原理**：Google DeepMind (Nature 2024) 的水印检测方案，使用贝叶斯显著性检验。需要 gemma-2b 检查点。",
        "import": "from opendetectrl.detectors.watermark.kgw import SynthIDTextDetector",
        "class": "SynthIDTextDetector",
        "kwargs": [],
        "skip": "需要 gemma-2b 检查点（gemma-2b checkpoint）",
    },
    {
        "name": "private_watermark",
        "title": "Private Watermark — 私有水印检测",
        "description": "**原理**：使用私有水印方案，水印密钥和检测器需要配对训练。需要水印训练检查点。",
        "import": "from opendetectrl.detectors.watermark.private_watermark import PrivateWatermarkDetector",
        "class": "PrivateWatermarkDetector",
        "kwargs": [],
        "skip": "需要水印训练检查点（watermark checkpoint）",
    },
    {
        "name": "cater",
        "title": "CATER — 条件水印检测",
        "description": "**原理**：基于条件的触发器水印，检测文本中是否包含预设的触发短语。需要配置触发短语。",
        "import": "from opendetectrl.detectors.watermark.cater import CATERDetector",
        "class": "CATERDetector",
        "kwargs": [("trigger_phrase", '"the quick brown fox"', "触发短语")],
        "skip": "需要配置触发短语（trigger_phrase）",
    },
    {
        "name": "drw",
        "title": "DRW — 抗蒸馏水印检测",
        "description": "**原理**：抗蒸馏（distillation-resistant）水印方案，检测文本中预设触发器集合的命中比例。需要触发器集合。",
        "import": "from opendetectrl.detectors.watermark.drw import DRWDetector",
        "class": "DRWDetector",
        "kwargs": [("trigger_set", '["alpha", "beta", "gamma"]', "触发器集合")],
        "skip": "需要配置触发器集合（trigger_set）",
    },
]


# ═══════════════════════════════════════════════════════════════════════════
# 生成
# ═══════════════════════════════════════════════════════════════════════════

def generate():
    for d in DETECTORS:
        name = d["name"]
        is_skip = d.get("skip")

        if is_skip:
            kwargs_block = _fmt_kwargs(d["kwargs"], indent=8)
            content = _render(
                SKIP_HEADER,
                name=name,
                title=d["title"],
                description=d["description"],
                import_block=_with_config_import(d["import"], kwargs_block),
                class_name=d["class"],
                kwargs_block=kwargs_block,
                skip_reason=is_skip,
            )
        else:
            kwargs_block = _fmt_kwargs(d["kwargs"], indent=4)
            content = _render(
                HEADER,
                name=name,
                title=d["title"],
                description=d["description"],
                import_block=_with_config_import(d["import"], kwargs_block),
                class_name=d["class"],
                kwargs_block=kwargs_block,
                print_params=_fmt_print_params(d["kwargs"]),
            )

        path = os.path.join(HERE, f"{name}.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)

    print(f"Done: {len(DETECTORS)} examples generated.")


if __name__ == "__main__":
    generate()