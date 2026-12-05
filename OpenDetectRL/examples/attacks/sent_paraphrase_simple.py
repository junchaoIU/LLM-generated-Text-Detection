#!/usr/bin/env python
"""sent_paraphrase_simple: 规则式句子改写攻击（轻量基线）

**原理**：不依赖外部模型，用规则改写句子——交换逗号前后分句、
添加弱化语气词（It seems that...）、移动副词位置等。是高质量
释义攻击（DIPPER / LLM）的轻量基线，速度快、可离线运行。

用法::

    python examples/attacks/sent_paraphrase_simple.py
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
print("2. 构造 SentenceParaphraseSimpleAttack — 规则式句子改写")

from opendetectrl.attacks import SentenceParaphraseSimpleAttack

attacker = SentenceParaphraseSimpleAttack(
    perturb_ratio=0.5,  # 改写 50% 的句子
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

# ======================================================================
# 4. 批量攻击与统计
# ======================================================================
print("\n" + "=" * 60)
print("4. 批量攻击与扰动统计")

result = attack_and_report(
    "sent_paraphrase_simple", attacker, texts,
    note="规则式改写基线；高质量改写见 dipper_paraphrase / llm_paraphrase")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
