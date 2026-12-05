#!/usr/bin/env python
"""word_synonym: 同义词替换攻击

**原理**：用 WordNet 查找同义词，替换文本中的一部分实词（名词/动词/
形容词/副词），保持语义基本不变但改变词形分布（TextFooler,
EMNLP 2020；BERT-Attack, EMNLP 2020 的核心操作）。

依赖：nltk 及 wordnet 语料（python -m nltk.downloader wordnet）。

用法::

    python examples/attacks/word_synonym.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs, save_skip_result

# ======================================================================
# 1. 加载数据
# ======================================================================
print("=" * 60)
print("1. 加载 DetectRL-X 英文 AI 文本")
texts = load_ai_texts(n=20)

# ======================================================================
# 2. 构造攻击器
# ======================================================================
print("\n" + "=" * 60)
print("2. 构造 WordSynonymAttack — 同义词替换攻击")

from opendetectrl.attacks import WordSynonymAttack

attacker = WordSynonymAttack(
    perturb_ratio=0.2,   # 替换 20% 的可替换词
    max_candidates=5,    # 每个词最多考虑 5 个同义词候选
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"max_candidates={attacker.max_candidates}")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本攻击演示（原始 vs 攻击后）")

demo_texts = texts[:5]
try:
    attacked = attacker.attack(demo_texts)
except ImportError as e:
    # wordnet 语料未下载时优雅跳过
    save_skip_result("word_synonym", str(e))
    sys.exit(0)
print_demo_pairs(demo_texts, attacked)

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report("word_synonym", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
