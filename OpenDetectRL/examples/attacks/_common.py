"""每个攻击器独立 example 脚本的公共逻辑。

本目录下每个 ``<attack_name>.py`` 都是一个自包含的攻击器使用示例，
完整覆盖攻击器生命周期：

1. **加载数据** — 从 DetectRL-X 英文 test 集采样 AI 生成文本（攻击的
   目标通常是 AI 文本，目的是让检测器将其误判为人类所写）；
2. **构造攻击器** — 显式传入参数（扰动比例、随机种子等），方便参考；
3. **单条演示** — 取几条文本调用 ``attacker.attack()``，逐条展示
   原始文本 vs 攻击后文本的对比（最多 5 条）；
4. **批量攻击** — 对全部采样文本应用攻击，统计扰动幅度（修改率、
   文本相似度、长度变化），保存结果 JSON。

单独运行某个示例::

    python examples/attacks/char_typo.py
"""
import json
import os
import random
import sys
import time
from difflib import SequenceMatcher

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from opendetectrl.datasets import filter_samples, load_dataset  # noqa: E402

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "attacks")


# ═══════════════════════════════════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════════════════════════════════

def load_ai_texts(n: int = 20, seed: int = 42):
    """从 DetectRL-X 英文 test 集采样 n 条 AI 生成文本作为攻击目标。

    Args:
        n: 采样条数（默认 20，足够演示且不会让模型类攻击跑太久）。
        seed: 随机种子。

    Returns:
        AI 生成文本字符串列表。
    """
    ds = load_dataset("detectrl_x")
    test_all = filter_samples(ds.load(split="test"), languages=["en"])
    ai_texts = [s.text for s in test_all if s.label == 1]

    rng = random.Random(seed)
    sampled = rng.sample(ai_texts, min(n, len(ai_texts)))
    print(f"DetectRL-X (en): 采样 {len(sampled)} 条 AI 生成文本 "
          f"(of {len(ai_texts)}, seed={seed})")
    return sampled


# ═══════════════════════════════════════════════════════════════════════════
# 攻击演示与统计
# ═══════════════════════════════════════════════════════════════════════════

def snippet(text: str, width: int = 90) -> str:
    """压缩空白并截断文本，用于控制台展示。"""
    text = " ".join(text.split())
    return text[:width] + ("..." if len(text) > width else "")


def similarity(a: str, b: str) -> float:
    """字符级相似度（difflib 比率，1.0 = 完全相同）。"""
    return SequenceMatcher(None, a, b).ratio()


def print_demo_pairs(texts, attacked):
    """逐条打印原始 vs 攻击后对比（调用方负责切片，最多 5 条）。"""
    for i, (orig, atk) in enumerate(zip(texts, attacked)):
        sim = similarity(orig, atk)
        print(f"\n  [{i + 1}] 相似度={sim:.2f}  长度 {len(orig)} → {len(atk)}")
        print(f"      原文: \"{snippet(orig)}\"")
        print(f"      攻击: \"{snippet(atk)}\"")


def attack_and_report(name, attacker, texts, note=None, verbose=True):
    """批量应用攻击，统计扰动幅度，保存结果 JSON。

    Args:
        name: 攻击器名称（用于结果文件名）。
        attacker: 已构造好的攻击器实例。
        texts: 待攻击文本列表。
        note: 可选备注（写入结果 JSON）。
        verbose: 是否打印结果摘要，默认 True。

    Returns:
        完整结果 dict，包含 ``n_changed``（被修改的文本数）、
        ``avg_similarity``（平均字符相似度）、``avg_length_ratio``
        （平均长度比）、``examples``（前后对比示例）、
        ``elapsed_sec``（耗时）等。
    """
    t0 = time.time()
    attacked = attacker.attack(texts)
    elapsed = time.time() - t0

    sims = [similarity(o, a) for o, a in zip(texts, attacked)]
    len_ratios = [len(a) / max(len(o), 1) for o, a in zip(texts, attacked)]
    n_changed = sum(1 for o, a in zip(texts, attacked) if o != a)

    examples = [
        {
            "original": snippet(o),
            "attacked": snippet(a),
            "similarity": round(s, 4),
        }
        for o, a, s in list(zip(texts, attacked, sims))[:5]
    ]

    result = {
        "attack": name,
        "status": "pass",
        "dataset": "detectrl_x / en (ai texts)",
        "n_texts": len(texts),
        "n_changed": n_changed,
        "avg_similarity": round(sum(sims) / max(len(sims), 1), 4),
        "avg_length_ratio": round(sum(len_ratios) / max(len(len_ratios), 1), 4),
        "examples": examples,
        "elapsed_sec": round(elapsed, 1),
    }
    if note:
        result["note"] = note

    if verbose:
        print(f"  修改率: {n_changed}/{len(texts)}  "
              f"平均相似度={result['avg_similarity']:.3f}  "
              f"平均长度比={result['avg_length_ratio']:.3f}")
        print(f"  耗时: {elapsed:.1f}s")

    path = _save_result(result)
    if verbose:
        print(f"\n  结果已保存: {path}")

    return result


def _save_result(result: dict) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"{result['attack']}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    return path


def save_skip_result(name: str, reason: str) -> str:
    """记录需要额外配置（GPU 模型 / API key）才能运行的攻击器，保存 JSON。"""
    path = _save_result({
        "attack": name,
        "status": "skip",
        "dataset": "detectrl_x / en (ai texts)",
        "reason": reason,
    })
    print(f"[{name}] SKIP  {reason}")
    print(f"Saved: {path}")
    return path
