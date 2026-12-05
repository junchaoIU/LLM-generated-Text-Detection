#!/usr/bin/env python
"""backtranslation_api: API 回译攻击

**原理**：调用 OpenAI 兼容 API 完成英 → 德 → 英 回译，无需本地
模型。翻译质量取决于后端模型，是成本最低的回译实现方式。

需要环境变量 OPENAI_API_KEY（可选 OPENAI_BASE_URL）。

用法::

    OPENAI_API_KEY=sk-... python examples/attacks/backtranslation_api.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs, save_skip_result

# API key 检查：缺失时记录 SKIP，不影响批量运行中的其他示例
if not os.environ.get("OPENAI_API_KEY"):
    save_skip_result("backtranslation_api", "需要 OPENAI_API_KEY（或兼容端点）")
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
print("2. 构造 BackTranslationAPI — API 回译攻击")

from opendetectrl.attacks import BackTranslationAPI

attacker = BackTranslationAPI(
    model="gpt-4o-mini",
    src_lang="English",
    pivot_lang="German",
    temperature=0.7,
    base_url=os.environ.get("OPENAI_BASE_URL"),  # None → OpenAI 官方
)
print(f"    model={attacker.model}, "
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

result = attack_and_report("backtranslation_api", attacker, texts,
                           note=f"model={attacker.model}, English->German->English")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
