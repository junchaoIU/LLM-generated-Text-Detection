#!/usr/bin/env python
"""char_homoglyph: 同形异义字符替换攻击

**原理**：将拉丁字符替换为视觉几乎相同的西里尔/希腊字符（如
a→а(Cyrillic)、o→ο(Greek)），人眼无法区分但 Unicode 码位不同，
是破坏水印与统计检测最有效的攻击之一（NDSS 2026、RAID ACL 2024）。

用法::

    python examples/attacks/char_homoglyph.py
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
print("2. 构造 CharHomoglyphAttack — 同形异义字符替换攻击")

from opendetectrl.attacks import CharHomoglyphAttack

attacker = CharHomoglyphAttack(
    perturb_ratio=0.2,  # 替换 20% 的可替换字符
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}")

# ======================================================================
# 3. 单条文本演示
# ======================================================================
print("\n" + "=" * 60)
print("3. 单条文本攻击演示（原始 vs 攻击后）")

demo_texts = texts[:5]
attacked = attacker.attack(demo_texts)
print_demo_pairs(demo_texts, attacked)

# 同形异义字符肉眼难辨，打印被替换字符的 Unicode 码位便于观察
print("\n  首个演示文本中的非 ASCII 字符码位:")
for ch in attacked[0]:
    if ord(ch) > 127:
        print(f"    {ch!r}  U+{ord(ch):04X}")

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report("char_homoglyph", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
