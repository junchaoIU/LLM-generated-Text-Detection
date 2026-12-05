#!/usr/bin/env python
"""backtranslation_decoder: Decoder-only LLM 回译攻击

**原理**：用通用 decoder-only 大模型（Qwen 等）配合翻译 prompt 做
英 → 德 → 英 回译。相比 MarianMT 更灵活（可换任意指令模型），
翻译质量更高，但需要更大显存。

需要 GPU（Qwen3-4B 约需 8GB+ 显存）。

用法::

    python examples/attacks/backtranslation_decoder.py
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
print("2. 构造 BackTranslationDecoder — LLM 回译攻击")

from opendetectrl.attacks import BackTranslationDecoder
from opendetectrl.core.config import DEFAULT_PROXY_MODEL

try:
    attacker = BackTranslationDecoder(
        model_name=DEFAULT_PROXY_MODEL,  # Qwen3-4B，与检测器代理模型一致
        src_lang="English",
        pivot_lang="German",
        temperature=0.7,
        cache_dir=os.environ.get("OPENDTRL_MODEL_CACHE"),
    )
except (ImportError, OSError, RuntimeError) as e:
    save_skip_result("backtranslation_decoder",
                     f"模型加载失败: {type(e).__name__}: {e}")
    sys.exit(0)
print(f"    model={attacker.model_name}, "
      f"{attacker.src_lang} -> {attacker.pivot_lang} -> {attacker.src_lang}")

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

result = attack_and_report("backtranslation_decoder", attacker, texts,
                           note=f"model={attacker.model_name}, English->German->English")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
