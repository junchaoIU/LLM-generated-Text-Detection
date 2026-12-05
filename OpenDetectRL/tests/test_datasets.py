"""Tests for dataset loaders and filtering utilities."""
import json
import os
import tempfile

import numpy as np
import pytest

from opendetectrl import list_datasets, load_dataset
from opendetectrl.datasets import (
    BALANCE_DIMS,
    CHEATDataset,
    DatasetSample,
    cross_dim_splits,
    filter_samples,
    get_unique_values,
    read_jsonl,
    sample_balanced,
    to_binary_labels,
    to_ternary_labels,
    write_jsonl,
)


# ---------------------------------------------------------------------------
# Helper to create mock unified-format JSONL
# ---------------------------------------------------------------------------

def _make_mock_jsonl(tmpdir, n_human=5, n_ai=5):
    """Create a mock cheat_all.jsonl in *tmpdir* with unified-format samples."""
    path = os.path.join(tmpdir, "cheat_all.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for i in range(n_human):
            f.write(json.dumps({
                "text": f"human_text_{i}",
                "label": 0,
                "language": "en",
                "domain": "academic",
                "generator": "human",
                "category": "hwt",
                "attack_type": None,
                "attack_strategy": None,
                "length_bucket": None,
                "operation": None,
                "metadata": {"id": i, "subset": "human"},
            }) + "\n")
        for i in range(n_ai):
            f.write(json.dumps({
                "text": f"ai_text_{i}",
                "label": 1,
                "language": "en",
                "domain": "academic",
                "generator": "chatgpt",
                "category": "lgt",
                "attack_type": None,
                "attack_strategy": None,
                "length_bucket": None,
                "operation": None,
                "metadata": {"id": i, "subset": "generation"},
            }) + "\n")
    return path


# ---------------------------------------------------------------------------
# Registry tests
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_cheat_registered(self):
        names = list_datasets()
        assert "cheat" in names

    def test_load_dataset_returns_instance(self):
        ds = load_dataset("cheat", cache_dir="/tmp/test_cheat")
        assert isinstance(ds, CHEATDataset)
        assert ds.name == "cheat"
        assert ds.domain == "academic"
        assert "chatgpt" in ds.source_models


# ---------------------------------------------------------------------------
# DatasetSample serialization
# ---------------------------------------------------------------------------

class TestDatasetSampleSerialization:
    def test_to_dict_roundtrip(self):
        s = DatasetSample(
            text="hello",
            label=1,
            language="en",
            domain="news",
            generator="gpt-4o",
            category="lgt",
            attack_type="paraphrase",
            attack_strategy="dipper",
            length_bucket=256,
            operation=None,
            metadata={"id": 42},
        )
        d = s.to_dict()
        s2 = DatasetSample.from_dict(d)
        assert s2.text == s.text
        assert s2.label == s.label
        assert s2.language == s.language
        assert s2.domain == s.domain
        assert s2.generator == s.generator
        assert s2.category == s.category
        assert s2.attack_type == s.attack_type
        assert s2.attack_strategy == s.attack_strategy
        assert s2.length_bucket == s.length_bucket
        assert s2.operation == s.operation
        assert s2.metadata == s.metadata

    def test_from_dict_defaults(self):
        row = {"text": "hello", "label": 0}
        s = DatasetSample.from_dict(row)
        assert s.language == "en"
        assert s.category == "hwt"
        assert s.attack_type is None


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------

class TestJSONLIO:
    def test_write_and_read_jsonl(self):
        samples = [
            DatasetSample(text="a", label=0, category="hwt", generator="human"),
            DatasetSample(text="b", label=1, category="lgt", generator="gpt-4o"),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test.jsonl")
            write_jsonl(samples, path)
            loaded = read_jsonl(path)
            assert len(loaded) == 2
            assert loaded[0].text == "a"
            assert loaded[1].text == "b"
            assert loaded[0].category == "hwt"
            assert loaded[1].generator == "gpt-4o"


# ---------------------------------------------------------------------------
# CHEAT loader (unified format)
# ---------------------------------------------------------------------------

class TestCHEATLoader:
    def test_load_from_local_files(self):
        """Test loading from mock unified JSONL."""
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_mock_jsonl(tmpdir, n_human=5, n_ai=5)
            ds = CHEATDataset(cache_dir=tmpdir, subsets=["generation"])
            samples = ds.load(max_samples=6)

            assert len(samples) == 6
            human = [s for s in samples if s.label == 0]
            ai = [s for s in samples if s.label == 1]
            assert len(human) == 3
            assert len(ai) == 3
            assert all(s.metadata.get("subset") == "generation" for s in ai)

    def test_load_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_mock_jsonl(tmpdir, n_human=5, n_ai=5)
            ds = CHEATDataset(cache_dir=tmpdir, subsets=["generation"])
            samples = ds.load()
            assert len(samples) == 10

    def test_load_texts_labels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_mock_jsonl(tmpdir, n_human=3, n_ai=3)
            ds = CHEATDataset(cache_dir=tmpdir, subsets=["generation"])
            texts, labels = ds.load_texts_labels()
            assert len(texts) == 6
            assert set(labels) == {0, 1}

    def test_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ds = CHEATDataset(cache_dir=tmpdir)
            with pytest.raises(FileNotFoundError, match="convert_cheat"):
                ds.load()

    def test_structured_fields_populated(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_mock_jsonl(tmpdir, n_human=2, n_ai=2)
            ds = CHEATDataset(cache_dir=tmpdir, subsets=["generation"])
            samples = ds.load()
            human = [s for s in samples if s.label == 0]
            ai = [s for s in samples if s.label == 1]
            assert all(s.language == "en" for s in samples)
            assert all(s.domain == "academic" for s in samples)
            assert all(s.category == "hwt" for s in human)
            assert all(s.category == "lgt" for s in ai)
            assert all(s.generator == "human" for s in human)
            assert all(s.generator == "chatgpt" for s in ai)


# ---------------------------------------------------------------------------
# Filter utilities
# ---------------------------------------------------------------------------

class TestFilterSamples:
    @pytest.fixture
    def samples(self):
        return [
            DatasetSample(text="h1", label=0, language="en", domain="news",
                          generator="human", category="hwt"),
            DatasetSample(text="h2", label=0, language="zh", domain="academic",
                          generator="human", category="hwt"),
            DatasetSample(text="a1", label=1, language="en", domain="news",
                          generator="gpt-4o", category="lgt"),
            DatasetSample(text="a2", label=1, language="zh", domain="academic",
                          generator="deepseek", category="lgt"),
            DatasetSample(text="r1", label=1, language="en", domain="news",
                          generator="gpt-4o", category="hlt", operation="polishing"),
            DatasetSample(text="p1", label=1, language="en", domain="news",
                          generator="gpt-4o", category="lgt",
                          attack_type="paraphrase", attack_strategy="dipper"),
        ]

    def test_filter_by_language(self, samples):
        zh = filter_samples(samples, languages="zh")
        assert len(zh) == 2
        assert all(s.language == "zh" for s in zh)

    def test_filter_by_domain(self, samples):
        news = filter_samples(samples, domains="news")
        assert len(news) == 4

    def test_filter_by_generator(self, samples):
        gpt = filter_samples(samples, generators="gpt-4o")
        assert len(gpt) == 3

    def test_filter_by_category(self, samples):
        hlt = filter_samples(samples, categories="hlt")
        assert len(hlt) == 1
        assert hlt[0].text == "r1"

    def test_filter_by_attack_type(self, samples):
        attacked = filter_samples(samples, attack_types="paraphrase")
        assert len(attacked) == 1
        assert attacked[0].attack_strategy == "dipper"

    def test_filter_clean_only(self, samples):
        clean = filter_samples(samples, clean_only=True)
        assert len(clean) == 5
        assert all(s.attack_type is None for s in clean)

    def test_filter_multi_dim(self, samples):
        result = filter_samples(samples, languages="en", domains="news",
                                generators="gpt-4o")
        assert len(result) == 3
        assert all(s.language == "en" for s in result)
        assert all(s.domain == "news" for s in result)
        assert all(s.generator == "gpt-4o" for s in result)

    def test_filter_list_values(self, samples):
        result = filter_samples(samples, languages=["en", "zh"],
                                categories=["hwt", "lgt"])
        # h1(en,hwt), h2(zh,hwt), a1(en,lgt), a2(zh,lgt), p1(en,lgt) = 5
        assert len(result) == 5


# ---------------------------------------------------------------------------
# Cross-dimension splits
# ---------------------------------------------------------------------------

class TestCrossDimSplits:
    @pytest.fixture
    def samples(self):
        return [
            DatasetSample(text="en1", label=0, language="en", category="hwt"),
            DatasetSample(text="en2", label=1, language="en", category="lgt"),
            DatasetSample(text="zh1", label=0, language="zh", category="hwt"),
            DatasetSample(text="zh2", label=1, language="zh", category="lgt"),
            DatasetSample(text="ar1", label=0, language="ar", category="hwt"),
        ]

    def test_splits_by_language(self, samples):
        splits = cross_dim_splits(samples, "language")
        assert set(splits.keys()) == {"ar", "en", "zh"}
        # Held-out "ar": train=4, test=1
        train, test = splits["ar"]
        assert len(train) == 4
        assert len(test) == 1
        assert all(s.language != "ar" for s in train)
        assert all(s.language == "ar" for s in test)

    def test_splits_by_category(self, samples):
        splits = cross_dim_splits(samples, "category")
        assert set(splits.keys()) == {"hwt", "lgt"}
        train, test = splits["hwt"]
        assert len(test) == 3
        assert len(train) == 2

    def test_invalid_dimension(self, samples):
        with pytest.raises(ValueError, match="Unknown dimension"):
            cross_dim_splits(samples, "invalid_dim")


# ---------------------------------------------------------------------------
# Label conversion
# ---------------------------------------------------------------------------

class TestLabelConversion:
    @pytest.fixture
    def samples(self):
        return [
            DatasetSample(text="h", label=0, category="hwt"),
            DatasetSample(text="r", label=1, category="hlt"),
            DatasetSample(text="a", label=1, category="lgt"),
        ]

    def test_binary_labels(self, samples):
        labels = to_binary_labels(samples)
        np.testing.assert_array_equal(labels, [0, 1, 1])

    def test_ternary_labels(self, samples):
        labels = to_ternary_labels(samples)
        np.testing.assert_array_equal(labels, [0, 1, 2])

    def test_ternary_unknown_category_raises(self):
        s = DatasetSample(text="x", label=0, category="unknown")
        with pytest.raises(ValueError, match="Unknown category"):
            to_ternary_labels([s])


# ---------------------------------------------------------------------------
# 均等采样（sample_balanced）
# ---------------------------------------------------------------------------

class TestSampleBalanced:
    @pytest.fixture
    def samples(self):
        """两组 domain × generator × language 组合，数量严重不均衡（8:2）。"""
        out = []
        for i in range(8):
            out.append(DatasetSample(text=f"en_news_gpt_h{i}", label=0,
                                     language="en", domain="news",
                                     generator="gpt-4o", category="hwt"))
            out.append(DatasetSample(text=f"en_news_gpt_a{i}", label=1,
                                     language="en", domain="news",
                                     generator="gpt-4o", category="lgt"))
        for i in range(2):
            out.append(DatasetSample(text=f"zh_acad_ds_h{i}", label=0,
                                     language="zh", domain="academic",
                                     generator="deepseek", category="hwt"))
            out.append(DatasetSample(text=f"zh_acad_ds_a{i}", label=1,
                                     language="zh", domain="academic",
                                     generator="deepseek", category="lgt"))
        return out

    def test_default_dims_are_domain_model_language(self):
        assert BALANCE_DIMS == ("domain", "generator", "language")

    def test_balanced_across_groups(self, samples):
        # n_per_group=None -> 取最小组大小（2），每组严格等量
        picked = sample_balanced(samples)
        from collections import Counter
        counts = Counter((s.domain, s.generator, s.language) for s in picked)
        assert len(counts) == 2
        assert set(counts.values()) == {4}  # 每组 2 human + 2 AI

    def test_n_per_group_caps_at_group_size(self, samples):
        picked = sample_balanced(samples, n_per_group=3)
        from collections import Counter
        counts = Counter(
            (s.domain, s.generator, s.language, s.label) for s in picked
        )
        # 大组被截到 3/标签，小组只有 2/标签（不足则全保留）
        assert counts[("news", "gpt-4o", "en", 0)] == 3
        assert counts[("news", "gpt-4o", "en", 1)] == 3
        assert counts[("academic", "deepseek", "zh", 0)] == 2
        assert counts[("academic", "deepseek", "zh", 1)] == 2

    def test_include_label_false(self, samples):
        picked = sample_balanced(samples, n_per_group=2, include_label=False)
        # 每组（不分标签）各取 2 条 -> 共 4 条
        assert len(picked) == 4

    def test_model_alias(self, samples):
        a = sample_balanced(samples, dims=("domain", "generator", "language"),
                            n_per_group=2)
        b = sample_balanced(samples, dims=("domain", "model", "language"),
                            n_per_group=2)
        assert sorted(s.text for s in a) == sorted(s.text for s in b)

    def test_reproducible_with_seed(self, samples):
        a = sample_balanced(samples, n_per_group=2, seed=7)
        b = sample_balanced(samples, n_per_group=2, seed=7)
        assert [s.text for s in a] == [s.text for s in b]

    def test_invalid_dim_raises(self, samples):
        with pytest.raises(ValueError, match="Unknown dimension"):
            sample_balanced(samples, dims=("not_a_dim",))

    def test_empty_samples(self):
        assert sample_balanced([]) == []

    def test_load_balanced_on_cheat(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _make_mock_jsonl(tmpdir, n_human=5, n_ai=5)
            ds = CHEATDataset(cache_dir=tmpdir, subsets=["generation"])
            picked = ds.load_balanced(n_per_group=3)
            # 两组：(academic, human, en, 0) 和 (academic, chatgpt, en, 1)
            assert len(picked) == 6
            assert sum(s.label for s in picked) == 3  # 3 human + 3 AI


# ---------------------------------------------------------------------------
# Unique values
# ---------------------------------------------------------------------------

class TestGetUniqueValues:
    def test_unique_languages(self):
        samples = [
            DatasetSample(text="a", label=0, language="en"),
            DatasetSample(text="b", label=1, language="zh"),
            DatasetSample(text="c", label=0, language="en"),
        ]
        assert get_unique_values(samples, "language") == ["en", "zh"]

    def test_invalid_dimension(self):
        with pytest.raises(ValueError, match="Unknown dimension"):
            get_unique_values([], "invalid")


# ---------------------------------------------------------------------------
# Registry duplicate-protection tests
# ---------------------------------------------------------------------------

def test_registry_rejects_duplicate_dataset_name():
    from opendetectrl.datasets import BaseDataset, register_dataset

    class FakeDataset(BaseDataset):
        name = "dup_probe_dataset"

    register_dataset(FakeDataset)  # first registration: OK
    assert "dup_probe_dataset" in list_datasets()
    with pytest.raises(ValueError, match="already registered"):
        register_dataset(FakeDataset)  # duplicate: ValueError, not silent override


def test_load_dataset_unknown_name_raises_keyerror():
    with pytest.raises(KeyError, match="not found"):
        load_dataset("definitely_not_a_dataset")


EVAL_MODULES = [
    "examples.evaluate_detectrl_x",
    "examples.evaluate_statistical_detectors",
    "examples.evaluate_robustness",
]


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_detector_eval_cli_sampling_defaults(module_name):
    import importlib
    from opendetectrl.core.config import DEFAULT_EVAL_N_PER_GROUP, DEFAULT_SEED

    args = importlib.import_module(module_name).parse_args([])
    assert args.n_per_group == DEFAULT_EVAL_N_PER_GROUP == 50
    assert args.seed == DEFAULT_SEED == 0
    if hasattr(args, "languages"):
        assert args.languages == ["en"]


@pytest.mark.parametrize("module_name", EVAL_MODULES)
def test_detector_eval_cli_explicit_smoke_override(module_name):
    import importlib

    args = importlib.import_module(module_name).parse_args(
        ["--n-per-group", "2", "--seed", "7"])
    assert (args.n_per_group, args.seed) == (2, 7)


@pytest.mark.parametrize("module_name", EVAL_MODULES)
@pytest.mark.parametrize("n", ["0", "-1"])
def test_detector_eval_cli_rejects_empty_sampling(module_name, n):
    import importlib

    with pytest.raises(SystemExit) as error:
        importlib.import_module(module_name).parse_args(["--n-per-group", n])
    assert error.value.code == 2


@pytest.mark.parametrize("module_name", [EVAL_MODULES[0], EVAL_MODULES[2]])
@pytest.mark.parametrize("argv,expected", [
    (["--max-train", "4"], (None, 4, 300)),
    (["--max-test", "6"], (None, 100, 6)),
    (["--n-per-group", "3", "--max-train", "4"], (3, 4, 300)),
])
def test_detector_eval_cli_preserves_explicit_total_caps(module_name, argv, expected):
    import importlib

    args = importlib.import_module(module_name).parse_args(argv)
    assert (args.n_per_group, args.max_train, args.max_test) == expected


@pytest.mark.parametrize("module_name", [EVAL_MODULES[0], EVAL_MODULES[2]])
def test_detector_eval_cli_all_languages_is_explicit(module_name):
    import importlib

    args = importlib.import_module(module_name).parse_args(["--languages"])
    assert args.languages == [] and args.n_per_group == 50


def test_formal_sampling_size_labels_and_shared_seed(monkeypatch):
    from collections import Counter
    from examples.detectors import _common
    from opendetectrl.datasets import BaseDataset

    domains = ["academic", "news", "novel", "seo", "webtext", "wiki"]
    generators = ["deepseek-v3", "gemini-2.5-flash", "gpt-4o", "qwen-max"]
    splits = {
        split: [DatasetSample(
            text=f"{split}-{language}-{domain}-{generator}-{label}-{i}",
            label=label, language=language, domain=domain, generator=generator,
            metadata={"split": split},
        ) for language in ("en", "zh") for domain in domains
          for generator in generators for label in (0, 1) for i in range(60)]
        for split in ("train", "test")
    }

    class MockDataset(BaseDataset):
        def load(self, split="test", max_samples=None):
            return splits[split]

    dataset = MockDataset()
    monkeypatch.setattr(_common, "load_dataset", lambda name: dataset)
    train, test = _common.load_detectrl_x_en()
    for split, picked in zip(("train", "test"), (train, test)):
        assert len(picked) == 2400
        assert Counter(s.label for s in picked) == {0: 1200, 1: 1200}
        assert all(s.language == "en" for s in picked)
        counts = Counter((s.domain, s.generator, s.label) for s in picked)
        assert len(counts) == 48 and set(counts.values()) == {50}
        expected = sample_balanced(
            filter_samples(splits[split], languages=["en"]), n_per_group=50)
        assert [s.text for s in picked] == [s.text for s in expected]
    assert not set(s.text for s in train) & set(s.text for s in test)
    assert dataset.load_balanced(n_per_group=50) == dataset.load_balanced(
        n_per_group=50, seed=0)
