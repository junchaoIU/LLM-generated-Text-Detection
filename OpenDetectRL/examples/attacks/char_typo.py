#!/usr/bin/env python
"""char_typo: 字符级拼写错误攻击

**原理**：按 QWERTY 键盘相邻键替换字符（如 a→s、o→p），模拟人类
拼写错误，干扰基于困惑度和分词的检测器。来自 NDSS 2026 与 RAID
(ACL 2024) 基准中的拼写扰动方法。

用法::

    python examples/attacks/char_typo.py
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
print("2. 构造 CharTypoAttack — 键盘相邻键拼写错误攻击")

from opendetectrl.attacks import CharTypoAttack

attacker = CharTypoAttack(
    perturb_ratio=0.1,        # 替换 10% 的可扰动字符
    use_keyboard_layout=True, # 使用 QWERTY 相邻键（更像真实拼写错误）
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"use_keyboard_layout={attacker.use_keyboard_layout}")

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

result = attack_and_report("char_typo", attacker, texts)

# 返回结果包含 n_changed / avg_similarity / avg_length_ratio / examples
# / elapsed_sec，可自由取用
print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
