#!/usr/bin/env python
"""backtranslation_seq2seq: Seq2Seq 回译攻击

**原理**：英 → 德 → 英 回译（Helsinki-NLP MarianMT 模型对），译文
措辞变化但语义保留，是最经典的释义式攻击（DIPPER 论文的基线
攻击之一）。Seq2Seq 专用翻译模型速度快、质量稳定。

需要 GPU（CPU 亦可但较慢）。

用法::

    python examples/attacks/backtranslation_seq2seq.py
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
print("2. 构造 BackTranslationSeq2Seq — MarianMT 回译攻击")

from opendetectrl.attacks import BackTranslationSeq2Seq

try:
    attacker = BackTranslationSeq2Seq(
        src_lang="en",       # 源语言
        pivot_lang="de",     # 中转语言（en→de→en）
        cache_dir=os.environ.get("OPENDTRL_MODEL_CACHE"),
    )
except (ImportError, OSError, RuntimeError) as e:
    save_skip_result("backtranslation_seq2seq",
                     f"模型加载失败: {type(e).__name__}: {e}")
    sys.exit(0)
print(f"    {attacker.src_lang} -> {attacker.pivot_lang} -> {attacker.src_lang}, "
      f"device={attacker.device}")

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

result = attack_and_report("backtranslation_seq2seq", attacker, texts,
                           note="MarianMT en->de->en")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
