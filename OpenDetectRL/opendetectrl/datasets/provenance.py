"""稳定身份、输入 manifest 与来源泄漏诊断。"""

from collections import Counter, defaultdict

from opendetectrl.experiments.artifacts import fingerprint


def text_id(text):
    return fingerprint(str(text))


def sample_id(sample):
    return fingerprint(
        {
            "record": sample.metadata.get("id"),
            "source": sample.metadata.get("source_id"),
            "text": sample.text,
            "label": sample.label,
            "domain": sample.domain,
            "generator": sample.generator,
            "language": sample.language,
            "attack": sample.attack_strategy,
        }
    )


def source_id(sample, group_key="source_id"):
    return str(
        sample.metadata.get(group_key) or sample.metadata.get("base_id") or text_id(sample.text)
    )


def manifest(samples):
    groups = Counter((s.domain, s.generator, s.language, s.label) for s in samples)
    return {
        "n_input": len(samples),
        "sha256": fingerprint([s.to_dict() for s in samples]),
        "label_counts": dict(Counter(str(s.label) for s in samples)),
        "groups": [
            dict(domain=d, generator=g, language=l, label=y, count=n)
            for (d, g, l, y), n in sorted(groups.items())
        ],
    }


def audit_splits(splits, group_key="source_id"):
    report = {"duplicates": {}, "overlaps": []}
    for name, samples in splits.items():
        counts = Counter(text_id(s.text) for s in samples)
        report["duplicates"][name] = {
            "n_duplicate_records": sum(n - 1 for n in counts.values()),
            "n_duplicate_texts": sum(n > 1 for n in counts.values()),
        }
    names = list(splits)
    for index, a in enumerate(names):
        for b in names[index + 1 :]:
            text_overlap = {text_id(s.text) for s in splits[a]} & {
                text_id(s.text) for s in splits[b]
            }
            group_overlap = {source_id(s, group_key) for s in splits[a]} & {
                source_id(s, group_key) for s in splits[b]
            }
            report["overlaps"].append(
                {
                    "splits": [a, b],
                    "text_overlap": len(text_overlap),
                    "source_overlap": len(group_overlap),
                }
            )
    return report


def training_splits(train, test, seed=0, group_key="source_id"):
    """按来源组划分原 train；原 test 原样保留，无法隔离时拒绝执行。"""
    import random

    groups = defaultdict(list)
    for sample in train:
        groups[source_id(sample, group_key)].append(sample)
    keys = sorted(groups)
    if len(keys) < 10:
        raise ValueError("至少需要 10 个独立来源组才能按 80/10/10 划分")
    random.Random(seed).shuffle(keys)
    count = max(1, round(len(keys) * 0.1))
    sections = {
        "validation": keys[:count],
        "calibration": keys[count : count * 2],
        "train": keys[count * 2 :],
    }
    result = {name: [s for key in ids for s in groups[key]] for name, ids in sections.items()}
    result["test"] = list(test)
    audit = audit_splits(result, group_key)
    if any(row["text_overlap"] or row["source_overlap"] for row in audit["overlaps"]):
        raise ValueError("训练／验证／校准／测试存在文本或来源泄漏")
    labels = {s.label for s in train}
    if any({s.label for s in result[name]} != labels for name in sections):
        raise ValueError("来源组划分后缺少类别，请提供明确的四个 split")
    return result
