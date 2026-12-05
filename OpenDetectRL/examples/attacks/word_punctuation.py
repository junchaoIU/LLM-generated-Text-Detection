#!/usr/bin/env python
"""word_punctuation: 标点符号扰动攻击

**原理**：随机增删、替换标点符号。人类写作中标点使用本就随意，
该攻击改变 tokenization 边界与句法节奏特征，对依赖标点分布的
困惑度类检测器干扰明显。

用法::

    python examples/attacks/word_punctuation.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs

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
print("2. 构造 WordPunctuationAttack — 标点符号扰动攻击")

from opendetectrl.attacks import WordPunctuationAttack

attacker = WordPunctuationAttack(
    perturb_ratio=0.3,                      # 扰动 30% 的标点
    operations=["add", "remove", "replace"],  # 随机选择增 / 删 / 换
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"operations={attacker.operations}")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本攻击演示（原始 vs 攻击后）")

demo_texts = texts[:5]
attacked = attacker.attack(demo_texts)
print_demo_pairs(demo_texts, attacked)

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report("word_punctuation", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
