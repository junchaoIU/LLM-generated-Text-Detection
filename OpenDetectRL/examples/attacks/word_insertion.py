#!/usr/bin/env python
"""word_insertion: 填充词插入攻击

**原理**：在随机位置插入口语化填充词（actually / basically / really
等），模拟人类写作习惯，同时稀释 AI 文本的统计特征、改变 token
序列分布。

用法::

    python examples/attacks/word_insertion.py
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
print("2. 构造 WordInsertionAttack — 填充词插入攻击")

from opendetectrl.attacks import WordInsertionAttack

attacker = WordInsertionAttack(
    insertion_ratio=0.05,  # 按原词数的 5% 插入填充词
    filler_words=None,     # None → 使用内置 16 个常见填充词
    seed=42,
)
print(f"    insertion_ratio={attacker.insertion_ratio}")
print(f"    内置填充词（前 6 个）: {attacker.filler_words[:6]}")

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

result = attack_and_report("word_insertion", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"length_ratio={result['avg_length_ratio']:.3f}")
