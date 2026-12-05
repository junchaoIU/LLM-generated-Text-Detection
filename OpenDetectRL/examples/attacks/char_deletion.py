#!/usr/bin/env python
"""char_deletion: 字符删除攻击

**原理**：随机删除少量字符（默认保留空格以维持分词结构），
制造轻微拼写残缺，降低检测器对词形特征的依赖。

用法::

    python examples/attacks/char_deletion.py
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
print("2. 构造 CharDeletionAttack — 字符删除攻击")

from opendetectrl.attacks import CharDeletionAttack

attacker = CharDeletionAttack(
    perturb_ratio=0.05,      # 删除 5% 的字符
    preserve_spaces=True,    # 保留空格，维持分词结构
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"preserve_spaces={attacker.preserve_spaces}")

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

result = attack_and_report("char_deletion", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"length_ratio={result['avg_length_ratio']:.3f}")
