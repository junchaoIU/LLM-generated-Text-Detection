#!/usr/bin/env python
"""dipper_paraphrase: DIPPER 释义攻击（最强攻击之一）

**原理**：用 DIPPER（kalpeshk2011/dipper-paraphraser-xxl，T5-XXL 11B）
在保持语义的前提下重写文本，词汇/语序多样度可控。Krishna et al.
(NeurIPS 2023) 证明 DIPPER 释义可绕过当时几乎所有水印与困惑度
检测器；RAID (ACL 2024) 亦将其列为标准攻击。

需要 GPU：fp16 约需 40GB 显存（device_map="auto" 自动分片）。

用法::

    python examples/attacks/dipper_paraphrase.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs, save_skip_result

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
print("2. 构造 DipperParaphraseAttack — DIPPER 释义攻击")

from opendetectrl.attacks import DipperParaphraseAttack

try:
    attacker = DipperParaphraseAttack(
        lex_diversity=60,      # 词汇多样度（论文设置；取值自动对齐 20 的倍数）
        order_diversity=0,     # 语序多样度（0 = 保持原句序）
        device_map="auto",     # 11B 模型自动分片到可用 GPU
        cache_dir=os.environ.get("OPENDTRL_MODEL_CACHE"),
    )
except (ImportError, OSError, RuntimeError) as e:
    save_skip_result("dipper_paraphrase", f"模型加载失败: {type(e).__name__}: {e}")
    sys.exit(0)
print(f"    lex_diversity={attacker.lex_diversity}, "
      f"order_diversity={attacker.order_diversity}")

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

result = attack_and_report("dipper_paraphrase", attacker, texts,
                           note="DIPPER T5-XXL, lex=60, order=0")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
