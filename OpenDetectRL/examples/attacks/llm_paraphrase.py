#!/usr/bin/env python
"""llm_paraphrase: LLM API 释义攻击

**原理**：直接让 LLM 改写文本（保持语义、改变措辞与句式），无需
本地模型，是 DIPPER 的轻量替代。支持 OpenAI 及任意兼容端点
（Azure / vLLM 等，通过 OPENAI_BASE_URL 切换）。

需要环境变量 OPENAI_API_KEY（可选 OPENAI_BASE_URL）。

用法::

    OPENAI_API_KEY=sk-... python examples/attacks/llm_paraphrase.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs, save_skip_result

# API key 检查：缺失时记录 SKIP，不影响批量运行中的其他示例
if not os.environ.get("OPENAI_API_KEY"):
    save_skip_result("llm_paraphrase", "需要 OPENAI_API_KEY（或兼容端点）")
    sys.exit(0)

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
print("2. 构造 LLMParaphraseAttack — LLM API 释义攻击")

from opendetectrl.attacks import LLMParaphraseAttack

attacker = LLMParaphraseAttack(
    model="gpt-4o-mini",
    temperature=0.7,                            # 越高改写越多样
    base_url=os.environ.get("OPENAI_BASE_URL"),  # None → OpenAI 官方
)
print(f"    model={attacker.model}, temperature={attacker.temperature}")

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

result = attack_and_report("llm_paraphrase", attacker, texts,
                           note=f"model={attacker.model}")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
