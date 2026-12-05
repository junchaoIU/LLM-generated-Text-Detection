#!/usr/bin/env python
"""word_deletion: 随机删词攻击

**原理**：随机删除一定比例的词。开启 preserve_content_words 后只删除
功能词（the/a/of/to 等），语义损失极小，但会破坏 n-gram 统计与
水印检测依赖的上下文序列（TextAttack, EMNLP 2020）。

用法::

    python examples/attacks/word_deletion.py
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
print("2. 构造 WordDeletionAttack — 随机删词攻击")

from opendetectrl.attacks import WordDeletionAttack

attacker = WordDeletionAttack(
    perturb_ratio=0.1,            # 删除 10% 的可删词
    preserve_content_words=True,  # 只删功能词，保留实词（语义损失最小）
    seed=42,
)
print(f"    perturb_ratio={attacker.perturb_ratio}, "
      f"preserve_content_words={attacker.preserve_content_words}")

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

result = attack_and_report("word_deletion", attacker, texts)

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"length_ratio={result['avg_length_ratio']:.3f}")
