#!/usr/bin/env python
"""char_insertion: 不可见字符插入攻击

**原理**：在字符之间插入零宽空格（U+200B）、不换行空格（U+00A0）
等不可见字符，文本渲染后外观不变，但 tokenization 和水印哈希
被完全打乱（RAID ACL 2024 中的 zero-width space 攻击）。

用法::

    python examples/attacks/char_insertion.py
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
print("2. 构造 CharInsertionAttack — 不可见字符插入攻击")

from opendetectrl.attacks import CharInsertionAttack

attacker = CharInsertionAttack(
    perturb_ratio=0.05,   # 在 5% 的字符间隙处插入
    char_type="mixed",    # 混合使用零宽空格 / 不换行空格等
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"char_type={attacker.char_type}")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本攻击演示（原始 vs 攻击后）")

demo_texts = texts[:5]
attacked = attacker.attack(demo_texts)
print_demo_pairs(demo_texts, attacked)

# 不可见字符无法直接观察，展示插入的字符码位
print("\n  首个演示文本中插入的非 ASCII 字符码位:")
for ch in attacked[0]:
    if ord(ch) > 127:
        print(f"    {ch!r}  U+{ord(ch):04X}")

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report("char_insertion", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"length_ratio={result['avg_length_ratio']:.3f}")
