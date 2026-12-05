#!/usr/bin/env python
"""hybrid_recursive: 递归混合攻击

**原理**：对同一基础攻击递归施加多轮，每轮扰动比例按 decay_factor
衰减，逐步累积扰动又避免一次性过度破坏（递归攻击思想见
arXiv 2303.11156）。

用法::

    python examples/attacks/hybrid_recursive.py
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
print("2. 构造 HybridRecursiveAttack — 递归混合攻击")

from opendetectrl.attacks import HybridRecursiveAttack

attacker = HybridRecursiveAttack(
    base_attack="char_typo",  # 基础攻击：字符级拼写错误
    n_iterations=3,           # 递归 3 轮
    decay_factor=0.7,         # 每轮扰动比例 ×0.7（逐步衰减）
    seed=42,
)
print(f"    base_attack={attacker.base_attack}, "
      f"n_iterations={attacker.n_iterations}, "
      f"decay_factor={attacker.decay_factor}")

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

result = attack_and_report("hybrid_recursive", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
