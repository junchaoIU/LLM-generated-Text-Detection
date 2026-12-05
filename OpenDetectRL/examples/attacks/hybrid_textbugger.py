#!/usr/bin/env python
"""hybrid_textbugger: TextBugger 式混合攻击

**原理**：组合字符级（同形异义替换 / 拼写错误）与词级（删词、
标点扰动）攻击，每条文本随机施加 2~3 种扰动（TextBugger,
NDSS 2019）。多粒度扰动叠加，对单一特征的检测器效果更强。

用法::

    python examples/attacks/hybrid_textbugger.py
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
print("2. 构造 HybridTextBuggerAttack — TextBugger 式混合攻击")

from opendetectrl.attacks import HybridTextBuggerAttack

attacker = HybridTextBuggerAttack(
    char_attack_ratio=0.05,  # 字符级扰动比例
    word_attack_ratio=0.1,   # 词级扰动比例
    use_homoglyphs=True,     # 字符级使用同形异义替换（更隐蔽）
    seed=42,
)
print(f"    char_attack_ratio={attacker.char_attack_ratio}, "
      f"word_attack_ratio={attacker.word_attack_ratio}")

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

result = attack_and_report("hybrid_textbugger", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
