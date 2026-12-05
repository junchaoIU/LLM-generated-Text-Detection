#!/usr/bin/env python
"""hybrid_adaptive: 自适应混合攻击

**原理**：内置全部字符级与词级攻击器，每条文本随机抽取 N 种组合
施加，且不同文本的组合不同——攻击模式不固定，更难被针对性防御。
intensity 三档（low/medium/high）控制扰动强度与组合数量。

用法::

    python examples/attacks/hybrid_adaptive.py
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
print("2. 构造 HybridAdaptiveAttack — 自适应混合攻击")

from opendetectrl.attacks import HybridAdaptiveAttack

attacker = HybridAdaptiveAttack(
    intensity="medium",  # low / medium / high
    seed=42,
)
print(f"    intensity={attacker.intensity} "
      f"(配置: {HybridAdaptiveAttack.INTENSITY_CONFIGS[attacker.intensity]})")
print(f"    可用子攻击: {sorted(attacker.attackers.keys())}")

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

result = attack_and_report("hybrid_adaptive", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
