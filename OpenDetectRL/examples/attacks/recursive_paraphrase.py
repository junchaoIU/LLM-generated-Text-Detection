#!/usr/bin/env python
"""recursive_paraphrase: 递归释义攻击

**原理**：对同一文本递归释义多轮。Sadasivan et al. (arXiv 2303.11156)
证明每多一轮释义，检测率进一步下降（水印检测 TPR 可从 ~97% 跌到
~80%），代价是语义漂移逐渐增大。基础释义器可换成任意注册名
（dipper_paraphrase / backtranslation_api 等）。

需要环境变量 OPENAI_API_KEY（本例以 backtranslation_api 为基础释义器）。

用法::

    OPENAI_API_KEY=sk-... python examples/attacks/recursive_paraphrase.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from _common import attack_and_report, load_ai_texts, print_demo_pairs, save_skip_result

if not os.environ.get("OPENAI_API_KEY"):
    save_skip_result("recursive_paraphrase",
                     "需要 OPENAI_API_KEY（基础释义器 backtranslation_api）")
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
print("2. 构造 RecursiveParaphraseAttack — 递归释义攻击")

from opendetectrl.attacks import RecursiveParaphraseAttack

attacker = RecursiveParaphraseAttack(
    base_paraphraser="backtranslation_api",  # 基础释义器（注册名）
    n_rounds=2,                              # 递归 2 轮
    model="gpt-4o-mini",                     # 以下透传给基础释义器
    pivot_lang="German",
)
print(f"    base_paraphraser=backtranslation_api, n_rounds={attacker.n_rounds}")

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

result = attack_and_report("recursive_paraphrase", attacker, texts,
                           note="backtranslation_api x 2 rounds")

print()
print(f"  summary: {result['n_changed']}/{result['n_texts']} texts changed, "
      f"similarity={result['avg_similarity']:.3f}")
