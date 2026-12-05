"""Tests for detector implementations.

These tests NEVER download models from the HuggingFace hub:

* criterion functions are unit-tested with synthetic logits;
* end-to-end smoke tests use a tiny randomly-initialized GPT-2 built in-memory
  together with a tiny word-level tokenizer;
* DetectGPT / NPR use the official ``random_fills_tokens`` option so that no
  T5 mask-filling model is required.

Full-size tests (Qwen3-4B proxy model, roberta-*-openai-detector) are meant
to run on the cluster; gate them with ``ODRL_CLUSTER_TESTS=1``.
"""
import os

import numpy as np
import pytest
import torch

from opendetectrl import list_detectors, load_detector
from opendetectrl.core import HFSourceModel
from opendetectrl.detectors.statistical import baselines, fast_detect_gpt
from opendetectrl.detectors.statistical.binoculars import entropy as binoculars_entropy
from opendetectrl.detectors.statistical.binoculars import perplexity as binoculars_perplexity
from opendetectrl.detectors.statistical.perturbation import (
    apply_extracted_fills,
    count_masks,
    extract_fills,
    tokenize_and_mask,
)

CLUSTER_TESTS = os.environ.get("ODRL_CLUSTER_TESTS") == "1"
cluster_only = pytest.mark.skipif(not CLUSTER_TESTS, reason="cluster tests disabled (set ODRL_CLUSTER_TESTS=1)")

TEXTS = [
    "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9",
    "w10 w11 w12 w13 w14 w15 w0 w1 w2 w3",
]


# ---------------------------------------------------------------------------
# Synthetic-logits unit tests (no model required)
# ---------------------------------------------------------------------------


class TestBaselineCriteria:
    def test_likelihood(self):
        # pos0: softmax([log3, 0]) = [0.75, 0.25], label 0 -> log(0.75)
        # pos1: softmax([0, 0]) = [0.5, 0.5], label 1 -> log(0.5)
        logits = torch.tensor([[[np.log(3.0), 0.0], [0.0, 0.0]]])
        labels = torch.tensor([[0, 1]])
        expected = (np.log(0.75) + np.log(0.5)) / 2
        assert baselines.get_likelihood(logits, labels) == pytest.approx(expected)

    def test_rank(self):
        # pos0: label 1 is the top token -> rank 1 -> -1
        # pos1: logits [5,1,2], label 2 -> rank 2 -> -2
        logits = torch.tensor([[[1.0, 5.0, 2.0], [5.0, 1.0, 2.0]]])
        labels = torch.tensor([[1, 2]])
        assert baselines.get_rank(logits, labels) == pytest.approx(-(1 + 2) / 2)

    def test_logrank(self):
        logits = torch.tensor([[[1.0, 5.0, 2.0], [5.0, 1.0, 2.0]]])
        labels = torch.tensor([[1, 2]])
        assert baselines.get_logrank(logits, labels) == pytest.approx(-(np.log(1) + np.log(2)) / 2)
        assert baselines.get_positive_logrank(logits, labels) == pytest.approx((np.log(1) + np.log(2)) / 2)

    def test_entropy(self):
        logits = torch.tensor([[[0.0, 0.0, 0.0, 0.0]]])
        labels = torch.tensor([[0]])
        assert baselines.get_entropy(logits, labels) == pytest.approx(np.log(4))


class TestFastDetectGPTCriteria:
    def test_analytic_deterministic_and_direction(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 8, 50)
        labels_high = logits.argmax(dim=-1)  # "machine-like": always top token
        labels_low = logits.argmin(dim=-1)  # "human-like": always bottom token
        d_high = fast_detect_gpt.get_sampling_discrepancy_analytic(logits, logits, labels_high)
        d_low = fast_detect_gpt.get_sampling_discrepancy_analytic(logits, logits, labels_low)
        assert d_high == pytest.approx(
            fast_detect_gpt.get_sampling_discrepancy_analytic(logits, logits, labels_high)
        )
        assert d_high > d_low

    def test_sampling_version_finite(self):
        torch.manual_seed(0)
        logits = torch.randn(1, 4, 20)
        labels = logits.argmax(dim=-1)
        d = fast_detect_gpt.get_sampling_discrepancy(logits, logits, labels)
        assert np.isfinite(d)


class TestBinocularsMetrics:
    def _encoding(self, input_ids, attention_mask):
        class Enc:  # duck-typed BatchEncoding
            pass

        enc = Enc()
        enc.input_ids = input_ids
        enc.attention_mask = attention_mask
        return enc

    def test_perplexity_matches_manual_ce(self):
        # logits seq must equal input_ids seq so that shifted dims match
        logits = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [0.0, 1.0, 0.0]]])
        enc = self._encoding(torch.tensor([[0, 2, 1]]), torch.tensor([[1, 1, 1]]))
        ce1 = torch.nn.functional.cross_entropy(logits[0, 0], torch.tensor(2))
        ce2 = torch.nn.functional.cross_entropy(logits[0, 1], torch.tensor(1))
        ppl = binoculars_perplexity(enc, logits)
        assert ppl[0] == pytest.approx(((ce1 + ce2) / 2).item())

    def test_perplexity_masks_padding(self):
        # 3 positions, last is padding (mask=0)
        logits = torch.tensor([[[1.0, 2.0, 3.0], [3.0, 2.0, 1.0], [10.0, -10.0, 0.0]]])
        enc = self._encoding(torch.tensor([[0, 2, 1]]), torch.tensor([[1, 1, 0]]))
        ppl_masked = binoculars_perplexity(enc, logits)[0]
        # padding at the last position is dropped: only the first CE counts
        ce1 = torch.nn.functional.cross_entropy(logits[0, 0], torch.tensor(2))
        assert ppl_masked == pytest.approx(ce1.item())

    def test_cross_entropy_positive_and_finite(self):
        torch.manual_seed(0)
        p_logits = torch.randn(1, 5, 30)
        q_logits = torch.randn(1, 5, 30)
        enc = self._encoding(torch.randint(0, 30, (1, 5)), torch.ones(1, 5, dtype=torch.long))
        x_ppl = binoculars_entropy(p_logits, q_logits, enc, pad_token_id=29)
        assert x_ppl[0] > 0 and np.isfinite(x_ppl[0])


class TestPerturbationPipeline:
    def test_tokenize_and_mask(self):
        np.random.seed(0)
        text = " ".join(f"w{i}" for i in range(30))
        masked = tokenize_and_mask(text, span_length=2, pct=0.3, buffer_size=1, ceil_pct=True)
        n = count_masks([masked])[0]
        assert n > 0
        assert f"<extra_id_{n - 1}>" in masked
        assert len(masked.split()) < 30

    def test_extract_and_apply_fills(self):
        masked = "w0 w1 <extra_id_0> w4 <extra_id_1> w7"
        # extract_fills expects the T5 output format: fills are bracketed by
        # the <extra_id_*> markers; one text -> list of fills
        t5_output = "<extra_id_0> aa bb <extra_id_1> cc <extra_id_2>"
        fills = extract_fills(["<pad>" + t5_output + "</s>"])
        assert fills == [["aa bb", "cc"]]
        filled = apply_extracted_fills([masked], fills)
        assert filled == ["w0 w1 aa bb w4 cc w7"]


# ---------------------------------------------------------------------------
# End-to-end smoke tests with a tiny in-memory GPT-2 (no downloads)
# ---------------------------------------------------------------------------


def _build_tiny_source_model() -> HFSourceModel:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<bos>", "<eos>"] + [f"w{i}" for i in range(16)]
    vocab = {w: i for i, w in enumerate(words)}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
        bos_token="<bos>",
    )

    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(vocab), n_positions=64, n_embd=32, n_layer=2, n_head=2
    )
    model = GPT2LMHeadModel(config)
    return HFSourceModel(model_name_or_path="tiny-gpt2", model=model, tokenizer=tokenizer, device="cpu")


@pytest.fixture(scope="module")
def tiny_model() -> HFSourceModel:
    return _build_tiny_source_model()


class TestDetectorsSmoke:
    @pytest.mark.parametrize(
        "name", ["log_likelihood", "rank", "log_rank", "entropy", "fast_detect_gpt", "lrr"]
    )
    def test_single_model_detectors(self, tiny_model, name):
        detector = load_detector(name, model=tiny_model)
        scores = detector.score(TEXTS)
        assert scores.shape == (len(TEXTS),)
        assert np.isfinite(scores).all()
        results = detector.predict(TEXTS)
        assert len(results) == len(TEXTS)
        assert all(r.label in ("ai", "human") for r in results)

    @pytest.mark.parametrize("name", ["log_likelihood", "rank", "log_rank", "entropy", "fast_detect_gpt", "lrr"])
    def test_baselines_short_texts(self, tiny_model, name):
        detector = load_detector(name, model=tiny_model)
        # empty / single-token texts have no scorable position
        scores = detector.score(["", "w1", TEXTS[0]])
        assert np.isnan(scores[:2]).all()
        assert scores[2] == pytest.approx(detector.score([TEXTS[0]])[0])
        assert all(r.label == "unknown" for r in detector.predict(["", "w1"]))

    def test_detect_gpt_random_fills_tokens(self, tiny_model):
        torch.manual_seed(0)
        detector = load_detector(
            "detect_gpt",
            model=tiny_model,
            n_perturbations=2,
            random_fills_tokens=True,
        )
        scores = detector.score(TEXTS)
        assert scores.shape == (len(TEXTS),)
        assert np.isfinite(scores).all()

    def test_npr_random_fills_tokens(self, tiny_model):
        torch.manual_seed(0)
        detector = load_detector(
            "npr",
            model=tiny_model,
            n_perturbations=2,
            random_fills_tokens=True,
        )
        scores = detector.score(TEXTS)
        assert scores.shape == (len(TEXTS),)
        assert np.isfinite(scores).all()
        assert (scores > 0).all()  # log-ranks are positive

    def test_binoculars(self, tiny_model):
        detector = load_detector(
            "binoculars",
            observer_model=tiny_model,
            performer_model=tiny_model,
            device="cpu",
        )
        raw = detector.compute_score(TEXTS)
        assert len(raw) == len(TEXTS)
        assert all(np.isfinite(v) for v in raw)
        scores = detector.score(TEXTS)
        assert np.allclose(scores, -np.asarray(raw))
        results = detector.predict(TEXTS)
        assert len(results) == len(TEXTS)
        assert all("binoculars_raw" in r.metadata for r in results)

    def test_registry_lists_detectors(self):
        names = list_detectors()
        for expected in [
            "log_likelihood",
            "rank",
            "log_rank",
            "entropy",
            "fast_detect_gpt",
            "detect_gpt",
            "lrr",
            "npr",
            "binoculars",
            "roberta_openai",
            "roberta_large_openai",
        ]:
            assert expected in names


class TestNewDetectorsRegistration:
    """New detectors added in this batch are all registered (no model needed)."""

    def test_registration(self):
        names = list_detectors()
        for expected in [
            "coco",
            "conda",
            "tweepfake",
            "gpt_paternity_test",
            "ship_of_theseus",
            "checkgpt",
            "private_watermark",
            "cater",
            "drw",
            "chatgpt_as_detector",
            "beat_llms",
        ]:
            assert expected in names, f"{expected} not registered"


class TestCATERDetector:
    def test_scores_binary_by_trigger_presence(self):
        detector = load_detector("cater", trigger_phrase="the quick brown fox")
        scores = detector.score(
            ["a text containing the quick brown fox jump", "a plain human text"]
        )
        assert scores.tolist() == [1.0, 0.0]

    def test_requires_trigger_phrase(self):
        with pytest.raises(RuntimeError):
            load_detector("cater")


class TestDRWDetector:
    def test_scores_fraction_of_triggers_found(self):
        detector = load_detector("drw", trigger_set=["alpha", "beta", "gamma"])
        scores = detector.score(
            ["alpha beta here", "gamma only", "nothing matches"]
        )
        assert scores.tolist() == pytest.approx([2 / 3, 1 / 3, 0.0])

    def test_requires_trigger_set(self):
        with pytest.raises(RuntimeError):
            load_detector("drw")


class TestPrivateWatermarkDetector:
    def test_requires_checkpoint(self):
        with pytest.raises(RuntimeError):
            load_detector("private_watermark")


class TestGPTPaternityTestDetector:
    def test_requires_fit_before_score(self):
        detector = load_detector("gpt_paternity_test")
        with pytest.raises(RuntimeError):
            detector.score(["w0 w1 w2 w3"])


class TestDRGDDetector:
    def test_requires_checkpoint(self):
        with pytest.raises(RuntimeError):
            load_detector("drgd")


class TestNotAIDetector:
    def test_registered(self):
        detector = load_detector("notai")
        assert detector is not None


# ---------------------------------------------------------------------------
# Presets (declarative default configurations)
# ---------------------------------------------------------------------------

class TestPresets:
    def test_detectors_covered_by_presets(self):
        """Every registered detector must be covered by the presets policy."""
        from opendetectrl.detectors.presets import SKIP_REASONS

        covered = (
            set(SKIP_REASONS)
            | {
                "log_likelihood", "rank", "log_rank", "entropy", "lrr",
                "dna_gpt", "gecscore", "gpt_who", "gltr", "polish_ratio",
                "text_fluoroscopy", "seqxgpt", "biscope",
                "stylometric", "detect_gpt", "npr", "fast_detect_gpt",
                "llmdet", "sniffer", "binoculars", "ghostbuster",
                "kgw_watermark", "unigram_watermark",
                "chatgpt_as_detector", "beat_llms", "checkgpt", "outfox",
                "raidar", "ship_of_theseus", "roberta_openai",
                "roberta_large_openai", "hf_classifier", "deberta_classifier",
                "radar", "radar_mix", "grover", "detective", "remodetect",
                "damage", "notai", "mpu", "tweepfake", "deepfake_wild",
                "coco", "conda",
            }
        )
        # Toy detectors registered by other test modules in the same
        # pytest session are not expected to appear in the presets.
        test_only = {"toy_length", "rob_toy_len", "rob_stable", "rob_broken"}
        registered = set(list_detectors()) - test_only
        missing = registered - covered
        assert not missing, f"detectors without presets: {sorted(missing)}"

    def test_preset_branches(self):
        from opendetectrl.core.config import (
            DEFAULT_AUX_MODELS,
            DEFAULT_OBSERVER_MODEL,
            DEFAULT_PROXY_MODEL,
        )
        from opendetectrl.detectors.presets import default_detector_kwargs

        qwen = "/model/snapshots/Qwen3-4B"
        assert DEFAULT_AUX_MODELS == ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B")
        assert default_detector_kwargs("stylometric") == {}
        assert default_detector_kwargs("rank") == {"model_name": DEFAULT_PROXY_MODEL}
        from opendetectrl.core.config import MODEL_CACHE_DIR
        for name in ("detect_gpt", "npr"):
            assert default_detector_kwargs(name, qwen) == {
                "model_name": qwen, "cache_dir": MODEL_CACHE_DIR}
        assert default_detector_kwargs("sniffer", qwen) == {
            "model_names": [qwen, "Qwen/Qwen3-1.7B"]}
        assert default_detector_kwargs("ghostbuster", qwen) == {
            "model_names": [qwen, "Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B"]}
        llmdet = default_detector_kwargs("llmdet", qwen)
        assert "model_name" not in llmdet  # would override the reference list
        assert llmdet["reference_model_names"] == [qwen, *DEFAULT_AUX_MODELS]
        assert default_detector_kwargs("binoculars", qwen) == {
            "observer_name_or_path": DEFAULT_OBSERVER_MODEL,
            "performer_name_or_path": qwen}
        assert DEFAULT_OBSERVER_MODEL == "Qwen/Qwen3-4B-Base"
        assert default_detector_kwargs("roberta_openai") == {}
        assert default_detector_kwargs("drgd") is None
        assert default_detector_kwargs("future_detector", qwen) == {
            "model_name": qwen}


class TestLlamaEvaluationOverrides:
    @pytest.mark.parametrize("name", [
        "log_likelihood", "rank", "log_rank", "entropy", "detect_gpt",
        "fast_detect_gpt", "npr", "lrr", "binoculars",
    ])
    def test_all_nine_detectors_use_llama(self, monkeypatch, name):
        from examples import evaluate_detectrl_x as example

        base = "meta-llama/Llama-3.1-8B"
        instruct = base + "-Instruct"
        monkeypatch.setattr(example, "resolve_model_path", lambda repo: "/cached/" + repo)
        args = example.parse_args([
            "--proxy-model", base, "--observer-model", base,
            "--performer-model", instruct, "--batch-size", "1",
        ])
        kwargs = example.detector_kwargs_from_args(name, args, "/cached/" + base)
        assert (args.n_per_group, args.languages, args.seed) == (50, ["en"], 0)
        assert kwargs["batch_size"] == 1
        assert kwargs["seed"] == 0
        assert kwargs["max_attempts"] == 10
        if name == "binoculars":
            assert kwargs["observer_name_or_path"] == "/cached/" + base
            assert kwargs["performer_name_or_path"] == "/cached/" + instruct
        elif name == "fast_detect_gpt":
            assert kwargs["scoring_model_name"] == "/cached/" + base
            assert kwargs["sampling_model_name"] == "/cached/" + base
        else:
            assert kwargs["model_name"] == "/cached/" + base
        assert "Qwen" not in repr(kwargs)

    @pytest.mark.parametrize("name", [
        "log_likelihood", "rank", "log_rank", "entropy", "detect_gpt",
        "fast_detect_gpt", "npr", "lrr", "binoculars",
    ])
    def test_fast_pairing_only_changes_fast_detect_gpt(self, monkeypatch, name):
        from examples import evaluate_detectrl_x as example

        base = "meta-llama/Llama-3.1-8B"
        instruct = base + "-Instruct"
        monkeypatch.setattr(example, "resolve_model_path", lambda repo: "/cached/" + repo)
        common = ["--proxy-model", base, "--observer-model", base,
                  "--performer-model", instruct, "--batch-size", "1"]
        original = example.detector_kwargs_from_args(
            name, example.parse_args(common), "/cached/" + base)
        args = example.parse_args(common + [
            "--fast-sampling-model", base, "--fast-scoring-model", instruct,
        ])
        paired = example.detector_kwargs_from_args(name, args, "/cached/" + base)
        expected = dict(original)
        if name == "fast_detect_gpt":
            expected["sampling_model_name"] = "/cached/" + base
            expected["scoring_model_name"] = "/cached/" + instruct
        assert paired == expected
        assert (args.n_per_group, args.languages, args.seed) == (50, ["en"], 0)

    @pytest.mark.parametrize("role", ["sampling", "scoring"])
    def test_fast_model_overrides_are_independent(self, monkeypatch, role):
        from examples import evaluate_detectrl_x as example

        monkeypatch.setattr(example, "resolve_model_path", lambda repo: "/cached/" + repo)
        args = example.parse_args([f"--fast-{role}-model", "custom-model"])
        kwargs = example.detector_kwargs_from_args("fast_detect_gpt", args, "proxy")
        assert kwargs[f"{role}_model_name"] == "/cached/custom-model"
        other = "scoring" if role == "sampling" else "sampling"
        assert kwargs[f"{other}_model_name"] == "proxy"

    def test_report_records_fast_model_roles(self):
        from examples import evaluate_detectrl_x as example

        base = "meta-llama/Llama-3.1-8B"
        args = example.parse_args([
            "--fast-sampling-model", base, "--fast-scoring-model", base + "-Instruct",
        ])
        report = example.render_markdown({}, "train=2400, test=2400", args)
        assert f"Fast-DetectGPT sampling override: {base}\n" in report
        assert f"Fast-DetectGPT scoring override: {base}-Instruct\n" in report

    def test_default_pairing_and_skip_unchanged(self):
        from examples import evaluate_detectrl_x as example
        from opendetectrl.core.config import DEFAULT_OBSERVER_MODEL, DEFAULT_PROXY_MODEL

        args = example.parse_args([])
        kwargs = example.detector_kwargs_from_args("binoculars", args, DEFAULT_PROXY_MODEL)
        assert kwargs["observer_name_or_path"] == DEFAULT_OBSERVER_MODEL
        assert kwargs["performer_name_or_path"] == DEFAULT_PROXY_MODEL
        assert example.detector_kwargs_from_args("drgd", args, DEFAULT_PROXY_MODEL) is None

    def test_report_uses_actual_proxy(self):
        from examples import evaluate_detectrl_x as example

        args = example.parse_args(["--proxy-model", "meta-llama/Llama-3.1-8B"])
        report = example.render_markdown({}, "train=2400, test=2400", args)
        assert "Proxy model: meta-llama/Llama-3.1-8B" in report
        assert "Qwen" not in report

    def test_download_selection_preserves_defaults(self):
        from examples import download_models

        defaults = download_models.parse_args([])
        assert defaults.repos == download_models.REPOS
        assert not set(defaults.repos).intersection(download_models.EXTRA_REPOS)
        args = download_models.parse_args([
            "--repos", *download_models.EXTRA_REPOS, "--strict",
            "--allow-patterns", "*.json", "*.safetensors", "*.model",
        ])
        assert args.repos == download_models.EXTRA_REPOS
        assert args.strict
        assert args.allow_patterns == ["*.json", "*.safetensors", "*.model"]


class TestOfficialModelPreset:
    @pytest.mark.parametrize("name", [
        "log_likelihood", "rank", "log_rank", "entropy", "detect_gpt",
        "fast_detect_gpt", "npr", "lrr", "binoculars",
    ])
    def test_nine_model_configs_and_protocol(self, monkeypatch, name):
        from examples import evaluate_detectrl_x as example

        monkeypatch.setenv("OPENDTRL_PROXY_MODEL", "meta-llama/Llama-3.1-8B")
        monkeypatch.setattr(example, "resolve_model_path", lambda repo: "/cached/" + repo)
        args = example.parse_args(["--model-preset", "official", "--batch-size", "1"])
        neo = "/cached/EleutherAI/gpt-neo-2.7B"
        kwargs = example.detector_kwargs_from_args(name, args, neo)
        if name == "fast_detect_gpt":
            assert kwargs["scoring_model_name"] == neo
            assert kwargs["sampling_model_name"] == "/cached/EleutherAI/gpt-j-6B"
        elif name == "binoculars":
            assert kwargs["observer_name_or_path"] == "/cached/tiiuae/falcon-7b"
            assert kwargs["performer_name_or_path"] == "/cached/tiiuae/falcon-7b-instruct"
        else:
            assert kwargs["model_name"] == neo
        if name in ("detect_gpt", "npr"):
            assert kwargs["mask_filling_model_name"] == "/cached/google-t5/t5-3b"
        else:
            assert "mask_filling_model_name" not in kwargs
        assert "n_perturbations" not in kwargs
        assert "torch_dtype" not in kwargs
        assert (kwargs["batch_size"], kwargs["seed"], kwargs["max_attempts"]) == (1, 0, 10)
        assert (args.n_per_group, args.languages, args.seed) == (50, ["en"], 0)
        assert args.detectors == list(example.OFFICIAL_DETECTORS)
        assert "Qwen" not in repr(kwargs) and "Llama" not in repr(kwargs)

    @pytest.mark.parametrize("flag", [
        "--proxy-model", "--observer-model", "--performer-model",
        "--fast-sampling-model", "--fast-scoring-model",
    ])
    def test_rejects_mixed_model_overrides(self, flag):
        from examples import evaluate_detectrl_x as example

        with pytest.raises(SystemExit) as exc:
            example.parse_args(["--model-preset", "official", flag, "another-model"])
        assert exc.value.code == 2

    def test_rejects_unsupported_detectors(self):
        from examples import evaluate_detectrl_x as example

        with pytest.raises(SystemExit):
            example.parse_args(["--model-preset", "official", "--detectors", "sniffer"])
        args = example.parse_args(["--model-preset", "official", "--detectors", "npr"])
        assert args.detectors == ["npr"]

    def test_report_and_download_model_sets_agree(self):
        from examples import download_models, evaluate_detectrl_x as example

        args = example.parse_args(["--model-preset", "official"])
        report = example.render_markdown({}, "train=2400, test=2400", args)
        assert "Model preset: official (仅模型配置)" in report
        assert "Proxy model: EleutherAI/gpt-neo-2.7B" in report
        downloads = download_models.parse_args(["--official-models", "--strict"])
        assert set(downloads.repos) == set(example.OFFICIAL_MODEL_ARGS.values()) | {
            example.OFFICIAL_MASK_MODEL}
        assert not set(download_models.OFFICIAL_REPOS).intersection(download_models.REPOS)
        assert downloads.strict
        assert not download_models.parse_args([]).official_models
        with pytest.raises(SystemExit):
            download_models.parse_args(["--official-models", "--repos", downloads.repos[0]])

    @pytest.mark.parametrize("repo", [
        "EleutherAI/gpt-neo-2.7B", "EleutherAI/gpt-j-6B", "google-t5/t5-3b",
        "tiiuae/falcon-7b", "tiiuae/falcon-7b-instruct",
    ])
    def test_downloads_one_weight_format_and_tokenizers(self, repo):
        import fnmatch
        from examples import download_models

        args = download_models.parse_args(["--official-models"])
        patterns = download_models.download_patterns(repo, args)
        assert fnmatch.fnmatch("merges.txt", "merges.txt") and "merges.txt" in patterns
        assert any(fnmatch.fnmatch("spiece.model", p) for p in patterns)
        assert any(fnmatch.fnmatch("tokenizer.json", p) for p in patterns)
        assert any(fnmatch.fnmatch("model.safetensors", p) for p in patterns)
        assert any(fnmatch.fnmatch("pytorch_model.bin", p) for p in patterns) == (
            repo == "EleutherAI/gpt-j-6B")
        explicit = download_models.parse_args(["--official-models", "--allow-patterns", "*.bin"])
        assert download_models.download_patterns(repo, explicit) == ["*.bin"]
        assert download_models.download_patterns(repo, download_models.parse_args([])) is None

    @pytest.mark.parametrize("scenario", [
        "ok", "missing_shard", "mismatched_fast", "mismatched_binoculars",
    ])
    def test_offline_preflight_without_loading_weights(self, tmp_path, monkeypatch, scenario):
        import json
        from types import SimpleNamespace
        import transformers
        from examples import download_models

        snapshots = {}
        for repo in download_models.OFFICIAL_REPOS:
            path = tmp_path / repo.replace("/", "--")
            path.mkdir()
            snapshots[repo] = str(path)
            if "falcon" in repo:
                shards = {"a": "model-00001-of-00002.safetensors",
                          "b": "model-00002-of-00002.safetensors"}
                (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shards}))
                for i, weight in enumerate(shards.values()):
                    if scenario != "missing_shard" or repo != "tiiuae/falcon-7b" or i == 0:
                        (path / weight).write_bytes(b"mock")
            else:
                weight = "pytorch_model.bin" if "gpt-j" in repo else "model.safetensors"
                (path / weight).write_bytes(b"mock")

        class Tokenizer:
            def __init__(self, path):
                self.path = path

            def __call__(self, text):
                mismatch = scenario == "mismatched_fast" and "gpt-j" in self.path
                return {"input_ids": [1, 3 if mismatch else 2]}

            def get_vocab(self):
                mismatch = scenario == "mismatched_binoculars" and "instruct" in self.path
                return {"a": 2 if mismatch else 1}

        def load_tokenizer(path, **kwargs):
            assert kwargs == {"local_files_only": True}
            return Tokenizer(path)

        def load_config(path, **kwargs):
            assert kwargs == {"local_files_only": True}
            return SimpleNamespace(model_type="mock")

        monkeypatch.setattr(transformers.AutoConfig, "from_pretrained", load_config)
        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", load_tokenizer)
        if scenario == "ok":
            download_models.validate_official_models(snapshots)
        else:
            with pytest.raises(ValueError):
                download_models.validate_official_models(snapshots)

    def test_strict_download_fails_on_preflight_failure(self, tmp_path, monkeypatch):
        from examples import download_models

        args = download_models.parse_args(["--official-models", "--strict"])
        monkeypatch.setattr(download_models, "parse_args", lambda: args)
        monkeypatch.setattr(download_models, "MODEL_CACHE_DIR", str(tmp_path))
        monkeypatch.setattr(download_models, "_clear_incomplete", lambda repo: None)
        monkeypatch.setattr(download_models, "snapshot_download", lambda repo, **kw: "/cached/" + repo)

        def fail_validation(snapshots):
            raise ValueError("模拟权重不完整")

        monkeypatch.setattr(download_models, "validate_official_models", fail_validation)
        assert download_models.main() == 1


class TestFullAcademicEvaluation:
    @pytest.mark.parametrize("model", ["qwen", "llama", "official"])
    def test_full_mode_preserves_model_roles_and_has_no_caps(self, monkeypatch, model):
        from examples import evaluate_detectrl_x as example

        monkeypatch.setattr(example, "resolve_model_path", lambda repo: "/cached/" + repo)
        argv = ["--domains", "academic", "--full-dataset", "--save-scores", "--batch-size", "1"]
        if model == "official":
            argv += ["--model-preset", "official"]
        else:
            base = "Qwen/Qwen3-4B" if model == "qwen" else "meta-llama/Llama-3.1-8B"
            observer = "Qwen/Qwen3-4B-Base" if model == "qwen" else base
            performer = base if model == "qwen" else base + "-Instruct"
            argv += ["--proxy-model", base, "--observer-model", observer,
                     "--performer-model", performer, "--fast-sampling-model", base,
                     "--fast-scoring-model", performer]
        args = example.parse_args(argv)
        assert (args.n_per_group, args.max_train, args.max_test) == (None, None, None)
        assert args.domains == ["academic"] and args.languages == ["en"]
        assert args.save_scores and args.full_dataset
        proxy = "/cached/" + args.proxy_model
        for name in example.OFFICIAL_DETECTORS:
            kwargs = example.detector_kwargs_from_args(name, args, proxy)
            assert (kwargs["batch_size"], kwargs["seed"], kwargs["max_attempts"]) == (1, 0, 10)
            if name == "binoculars":
                assert kwargs["observer_name_or_path"] == "/cached/" + args.observer_model
                assert kwargs["performer_name_or_path"] == "/cached/" + args.performer_model
            elif name == "fast_detect_gpt":
                assert kwargs["sampling_model_name"] == "/cached/" + args.fast_sampling_model
                assert kwargs["scoring_model_name"] == "/cached/" + args.fast_scoring_model
            else:
                assert kwargs["model_name"] == proxy
        report = example.render_markdown({}, "train=3200, test=2000", args)
        assert "FULL DATASET (不采样)" in report and "academic" in report
        assert "--max-train" not in report

    @pytest.mark.parametrize("flag", ["--n-per-group", "--max-train", "--max-test"])
    def test_rejects_caps_in_full_mode(self, flag):
        from examples import evaluate_detectrl_x as example

        with pytest.raises(SystemExit) as error:
            example.parse_args(["--full-dataset", flag, "50"])
        assert error.value.code == 2

    def test_full_academic_keeps_original_split_and_order(self, monkeypatch):
        from examples import evaluate_detectrl_x as example
        from opendetectrl.datasets import DatasetSample

        splits = {
            split: [DatasetSample(text=f"{split}-{generator}-{label}-{i}", label=label,
                                  domain="academic", generator=generator, metadata={"split": split})
                    for generator in ("qwen-max", "deepseek-v3", "gemini-2.5-flash", "gpt-4o")
                    for label in (0, 1) for i in range(n)]
            for split, n in (("train", 400), ("test", 250))
        }
        original = {split: list(rows) for split, rows in splits.items()}
        for rows in splits.values():
            rows += [DatasetSample("其他领域", 0, domain="wiki"),
                     DatasetSample("其他语言", 0, domain="academic", language="zh")]

        class Dataset:
            def load(self, split):
                return splits[split]

        monkeypatch.setattr(example, "load_dataset", lambda name: Dataset())

        def forbid_sampling(*args, **kwargs):
            raise AssertionError("全量模式不能执行任何采样")

        monkeypatch.setattr(example, "sample_balanced", forbid_sampling)
        monkeypatch.setattr(example, "subsample_balanced", forbid_sampling)
        args = example.parse_args(["--full-dataset", "--domains", "academic"])
        train_all, test_all, train, test = example.load_evaluation_samples(args)
        assert train is train_all and test is test_all
        assert train == original["train"] and test == original["test"]
        assert (len(train), len(test)) == (3200, 2000)
        assert example.sample_manifest(train)["label_counts"] == {"0": 1600, "1": 1600}
        assert example.sample_manifest(test)["label_counts"] == {"0": 1000, "1": 1000}
        assert not set(s.text for s in train) & set(s.text for s in test)
        args = example.parse_args(["--domains", "academic"])
        assert args.n_per_group == 50 and not args.full_dataset

    def test_manifest_detects_text_label_and_order_changes(self):
        from examples import evaluate_detectrl_x as example
        from opendetectrl.datasets import DatasetSample

        rows = [DatasetSample("human", 0), DatasetSample("ai", 1)]
        first = example.sample_manifest(rows)["sha256"]
        assert example.sample_manifest(list(rows))["sha256"] == first
        assert example.sample_manifest(rows[::-1])["sha256"] != first
        rows[0].label = 1
        assert example.sample_manifest(rows)["sha256"] != first
        rows[0].label = 0
        rows[0].text += "改动"
        assert example.sample_manifest(rows)["sha256"] != first

    @pytest.mark.parametrize("failure", [None, "test_failure", "wrong_shape"])
    def test_score_files_and_observed_dtype(self, tmp_path, monkeypatch, tiny_model, failure):
        import json
        from types import SimpleNamespace
        from examples import evaluate_detectrl_x as example
        from opendetectrl.datasets import DatasetSample

        train = [DatasetSample(f"train-{i}", y, domain="academic", metadata={"id": i})
                 for i, y in enumerate([0, 0, 1, 1, 0, 1])]
        test = [DatasetSample(f"test-{i}", y, domain="academic", metadata={"id": i})
                for i, y in enumerate([1, 1, 0, 0, 0, 1])]
        mask = torch.nn.Linear(2, 2, dtype=torch.float64)

        class Detector:
            batch_size, seed, max_attempts = 1, 0, 10
            model = tiny_model
            perturber = SimpleNamespace(mask_model=mask)

            def score(self, texts):
                if texts[0].startswith("train"):
                    return np.array([0.1, 0.2, 0.8, 0.9, np.nan, np.inf])
                if failure == "test_failure":
                    raise RuntimeError("模拟 test 失败")
                if failure == "wrong_shape":
                    return np.array([0.1])
                return np.array([0.9, 0.8, 0.2, 0.1, np.nan, -np.inf])

        monkeypatch.setattr(example, "load_detector", lambda name, **kwargs: Detector())
        if failure:
            with pytest.raises((RuntimeError, ValueError)):
                example.run_detector("mock", {}, train, test, score_output_dir=str(tmp_path))
        else:
            result = example.run_detector("mock", {}, train, test, score_output_dir=str(tmp_path))
            assert result["n_train_filtered"] == 2 and result["overall"]["n_filtered"] == 2
            assert result["overall"]["roc_auc"] == 1
            assert result["threshold"] == example.calibrate_threshold(
                np.array([0.1, 0.2, 0.8, 0.9, np.nan, np.inf]),
                np.array([s.label for s in train]), method="youden")
            assert set(result["score_files"]) == {"train", "test"}
        runtime = json.loads((tmp_path / "model_runtime.json").read_text())
        assert runtime["models"]["mask_model"]["weight_dtypes"] == ["torch.float64"]
        assert runtime["models"]["model"]["weight_dtypes"] == sorted({
            str(p.dtype) for p in tiny_model.model.parameters()})
        saved_train = [json.loads(line) for line in (tmp_path / "train_scores.jsonl").read_text().splitlines()]
        assert len(saved_train) == len(train)
        assert saved_train[4]["score"] is None and saved_train[4]["invalid_reason"] == "nan_score"
        assert saved_train[5]["invalid_reason"] == "positive_inf_score"
        assert [row["label"] for row in saved_train] == [s.label for s in train]
        assert [row["metadata"]["id"] for row in saved_train] == list(range(6))
        assert saved_train[0]["index"] == 0 and saved_train[0]["split"] == "train"
        if failure:
            assert not (tmp_path / "test_scores.jsonl").exists()
        else:
            saved_test = [json.loads(line) for line in (tmp_path / "test_scores.jsonl").read_text().splitlines()]
            assert saved_test[5]["invalid_reason"] == "negative_inf_score"
            assert saved_test[0]["text"] == test[0].text
            assert saved_test[0]["text_sha256"]

    @pytest.mark.parametrize("followup", ["0", "1"])
    def test_slurm_full_args_and_followup_survive_detector_failure(self, followup):
        import os
        from pathlib import Path
        import subprocess

        script = Path(__file__).parents[1] / "examples" / "run_fixed_detectors.slurm"
        body = script.read_text().split('DETECTORS=("$@")', 1)[1]
        stubs = '''
set -euo pipefail
DETECTORS=(detect_gpt fast_detect_gpt)
python() {
    printf 'PYTHON:%s\\n' "$*"
    case "$*" in *"--detectors detect_gpt "*) return 1 ;; esac
}
bash() {
    printf 'FOLLOWUP:%s:%s:%s:%s\\n' "$MODEL_PRESET" "$RUN_OFFICIAL_AFTER" "$RESULT_TAG" "$*"
    return 0
}
'''
        env = dict(os.environ, EVAL_FULL_DATASET="1", EVAL_DOMAINS="academic", SAVE_SCORES="1",
                   MODEL_PRESET="default", OPENDTRL_PROXY_MODEL="proxy", BATCH_SIZE="1",
                   RUN_OFFICIAL_AFTER=followup, OFFICIAL_RESULT_TAG="academic_official",
                   RESULT_TAG="academic_llama", SLURM_JOB_ID="mock")
        completed = subprocess.run(["bash", "-c", stubs + body], env=env,
                                   capture_output=True, text=True)
        assert completed.returncode == 1
        assert completed.stdout.count("PYTHON:") == 2
        assert "--full-dataset --domains academic --save-scores" in completed.stdout
        assert "--n-per-group" not in completed.stdout
        assert "失败检测器：detect_gpt" in completed.stdout
        if followup == "1":
            assert "FOLLOWUP:official:0:academic_official:" in completed.stdout
        else:
            assert "FOLLOWUP:" not in completed.stdout

    def test_score_writer_rejects_misalignment(self, tmp_path):
        from examples import evaluate_detectrl_x as example
        from opendetectrl.datasets import DatasetSample

        with pytest.raises(ValueError):
            example.save_sample_scores(str(tmp_path), "train", [DatasetSample("x", 0)], np.array([]))
        assert not (tmp_path / "train_scores.jsonl").exists()


# ---------------------------------------------------------------------------
# Interface consistency (batch, no model loading)
# ---------------------------------------------------------------------------

class TestAcceptanceNewRunner:
    @pytest.mark.parametrize("name", ["log_likelihood", "rank", "log_rank", "entropy"])
    def test_legacy_eval_runtime_recording_and_scores(self, tiny_model, tmp_path, monkeypatch, name):
        import json
        from examples import evaluate_detectrl_x as example
        from opendetectrl.datasets import DatasetSample
        detector = load_detector(name, model=tiny_model, batch_size=1, seed=0)
        expected = detector.score(TEXTS)
        monkeypatch.setattr(example, "load_detector", lambda *args, **kwargs: detector)
        samples = [DatasetSample(text, index % 2) for index, text in enumerate(TEXTS)]
        result = example.run_detector(name, {}, samples, samples, score_output_dir=str(tmp_path))
        runtime = json.loads((tmp_path / "model_runtime.json").read_text())
        assert "criterion" not in runtime["settings"]
        assert result["overall"]["n_input"] == 2
        actual = [json.loads(row)["score"] for row in (tmp_path / "test_scores.jsonl").read_text().splitlines()]
        np.testing.assert_array_equal(actual, expected)

    @pytest.mark.parametrize("name", ["log_likelihood", "rank", "log_rank", "entropy"])
    def test_baseline_recording_is_serializable_and_score_identical(self, tiny_model, tmp_path, name):
        import json
        from opendetectrl.core.specs import ComponentSpec, ExperimentSpec
        from opendetectrl.datasets import DatasetSample
        from opendetectrl.experiments.runner import ExperimentRunner

        detector = load_detector(name, model=tiny_model, batch_size=1, seed=0)
        assert callable(detector.criterion)
        expected = detector.score(TEXTS)
        original_tokenize = tiny_model.tokenize
        spec = ExperimentSpec(output_dir=str(tmp_path), batch_size=1)
        runner = ExperimentRunner(spec, detector_factory=lambda component: detector)
        samples = [DatasetSample(text, index % 2) for index, text in enumerate(TEXTS)]
        task, actual = runner.score_component(ComponentSpec(name), samples, "test")
        assert runner.store.get(task)["state"] == "pass"
        np.testing.assert_array_equal(actual, expected)
        assert tiny_model.tokenize == original_tokenize
        runtime = json.loads((tmp_path / task / "runtime.json").read_text())
        assert runtime["models"]["model"]["weight_dtypes"]
        assert len(runner.store.checkpoint(task)["rows"]) == len(samples)

    @pytest.mark.parametrize("dtype", [None, "float16", "bfloat16", "auto"])
    def test_managed_model_forwards_local_precision_without_network(self, tiny_model, tmp_path, monkeypatch, dtype):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from opendetectrl.core.model_manager import ModelManager
        from opendetectrl.core.specs import ModelSpec
        model_calls, tokenizer_calls = [], []
        monkeypatch.setattr(ModelManager, "resolve", lambda self, spec: str(tmp_path))
        monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda path, **kwargs:
                            model_calls.append((path, kwargs)) or tiny_model.model)
        monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda path, **kwargs:
                            tokenizer_calls.append((path, kwargs)) or tiny_model.tokenizer)
        source = ModelManager().source(ModelSpec("org/model", dtype=dtype, device="cpu"))
        assert source.model is tiny_model.model and str(source.device) == "cpu"
        assert model_calls[0][1]["local_files_only"] is True
        assert tokenizer_calls[0][1]["local_files_only"] is True
        if dtype is None:
            assert "torch_dtype" not in model_calls[0][1]
        else:
            assert model_calls[0][1]["torch_dtype"] == ("auto" if dtype == "auto" else getattr(torch, dtype))

    def test_runner_restores_deterministic_setting(self, tmp_path):
        from opendetectrl.core.specs import ComponentSpec, EvaluationSpec, ExperimentSpec
        from opendetectrl.datasets import DatasetSample
        from opendetectrl.experiments.runner import ExperimentRunner
        before = torch.are_deterministic_algorithms_enabled()
        warn_before = torch.is_deterministic_algorithms_warn_only_enabled()
        spec = ExperimentSpec(output_dir=str(tmp_path), evaluation=EvaluationSpec(deterministic=True))
        class Detector:
            def score(self, texts):
                assert torch.are_deterministic_algorithms_enabled()
                return np.zeros(len(texts))
        runner = ExperimentRunner(spec, lambda component: Detector())
        runner.score_component(ComponentSpec("mock"), [DatasetSample("input", 0)], "test")
        assert torch.are_deterministic_algorithms_enabled() == before
        assert torch.is_deterministic_algorithms_warn_only_enabled() == warn_before


class TestInterfaceConsistency:
    """Every registered detector must keep the ``BaseDetector`` contract."""

    def test_registered_classes_subclass_base_detector(self):
        from opendetectrl.core.base import BaseDetector
        from opendetectrl.core.registry import DETECTORS

        bad = [n for n in list_detectors() if not issubclass(DETECTORS.get(n), BaseDetector)]
        assert not bad, f"not BaseDetector subclasses: {bad}"

    def test_registered_classes_implement_score(self):
        from opendetectrl.core.base import BaseDetector
        from opendetectrl.core.registry import DETECTORS

        missing = [
            n for n in list_detectors()
            if getattr(DETECTORS.get(n), "score", None) is BaseDetector.score
        ]
        assert not missing, f"score() not implemented: {missing}"

    def test_requires_source_model_is_bool(self):
        from opendetectrl.core.registry import DETECTORS

        bad = {
            n: DETECTORS.get(n).requires_source_model
            for n in list_detectors()
            if not isinstance(DETECTORS.get(n).requires_source_model, bool)
        }
        assert not bad, f"requires_source_model must be bool: {bad}"


class TestOfficialAlignmentRegression:
    @pytest.mark.parametrize("retries", [0, 2, 10])
    def test_retry_limit_keeps_failed_items(self, monkeypatch, retries):
        from opendetectrl.detectors.statistical.perturbation import MaskFillPerturber, PerturbConfig

        cfg = PerturbConfig(max_attempts=retries)
        perturber = MaskFillPerturber(None, None, "cpu", config=cfg)
        calls = []

        def missing_fills(texts):
            calls.append(list(texts))
            return ["<extra_id_0>" for _ in texts]

        monkeypatch.setattr(perturber, "replace_masks", missing_fills)
        text = " ".join(f"w{i}" for i in range(30))
        assert perturber.perturb_texts([text]) == [""]
        assert len(calls) == retries + 1

    def test_ceil_pct_is_official_floor(self):
        text = " ".join(f"w{i}" for i in range(30))
        np.random.seed(0)
        assert count_masks([tokenize_and_mask(text, 2, 0.3, 1)])[0] == 2
        np.random.seed(0)
        assert count_masks([tokenize_and_mask(text, 2, 0.3, 1, ceil_pct=True)])[0] == 3

    @pytest.mark.parametrize("criterion, values, expected", [
        ("d", [-4.0, -6.0, np.nan], 3.0),
        ("z", [-4.0, -6.0, np.nan], 3.0),
        ("z", [-4.0, np.nan], 2.0),
        ("z", [-4.0, -4.0], 2.0),
        ("z", [np.nan, np.nan], np.nan),
    ])
    def test_detectgpt_official_std_and_nan_filter(self, tiny_model, monkeypatch, criterion, values, expected):
        det = load_detector("detect_gpt", model=tiny_model, random_fills_tokens=True,
                            criterion=criterion, n_perturbations=len(values))
        mapping = {"original": -2.0, **{f"p{i}": v for i, v in enumerate(values)}}
        monkeypatch.setattr(det, "_get_ll", mapping.__getitem__)
        monkeypatch.setattr(det, "_get_perturbations", lambda texts: [list(mapping)[1:] for _ in texts])
        assert det.score(["original"])[0] == pytest.approx(expected, nan_ok=True)

    def test_npr_and_lrr_official_ratios(self, tiny_model, monkeypatch):
        npr = load_detector("npr", model=tiny_model, random_fills_tokens=True)
        ranks = {"original": 2.0, "p1": 3.0, "p2": 5.0, "bad": np.nan}
        monkeypatch.setattr(npr, "_get_logrank", ranks.__getitem__)
        monkeypatch.setattr(npr, "_get_perturbations", lambda texts: [["p1", "bad", "p2"] for _ in texts])
        assert npr.score(["original"])[0] == 2.0
        ranks["p1"] = ranks["p2"] = np.nan
        assert np.isnan(npr.score(["original"])[0])
        lrr = load_detector("lrr", model=tiny_model)
        monkeypatch.setattr(lrr, "_get_ll", lambda text: -6.0)
        monkeypatch.setattr(lrr, "_get_logrank", lambda text: 2.0 if text == "normal" else 0.0)
        assert lrr.score(["normal"])[0] == 3.0
        assert np.isinf(lrr.score(["zero"])[0])

    @pytest.mark.parametrize("name", ["detect_gpt", "npr"])
    def test_perturbation_short_texts_and_seed(self, tiny_model, name):
        det = load_detector(name, model=tiny_model, random_fills_tokens=True,
                            n_perturbations=3, max_attempts=2, batch_size=1)
        assert det.perturber.config.max_attempts == 2
        assert np.isnan(det.score(["", "w1"])).all()
        assert np.allclose(det.score(TEXTS), det.score(TEXTS), equal_nan=True)

    def test_detector_passes_official_ceil_pct(self, tiny_model, monkeypatch):
        for name in ("detect_gpt", "npr"):
            det = load_detector(name, model=tiny_model, random_fills_tokens=True)
            calls = []

            def perturb(texts, ceil_pct):
                calls.append(ceil_pct)
                return texts

            monkeypatch.setattr(det.perturber, "perturb_texts", perturb)
            det._get_perturbations(TEXTS)
            assert calls == [False]

    def test_fastdetectgpt_same_name_loads_once(self, tiny_model, monkeypatch):
        calls = []

        def load(name, **kwargs):
            calls.append(name)
            return tiny_model

        monkeypatch.setattr(fast_detect_gpt, "HFSourceModel", load)
        det = load_detector("fast_detect_gpt", scoring_model_name="same", sampling_model_name="same")
        assert calls == ["same"]
        assert det.sampling_model is det.scoring_model
        assert det._same_model()

    def test_explicit_reference_model_is_not_ignored(self, tiny_model):
        from copy import copy
        det = load_detector("fast_detect_gpt", scoring_model=tiny_model,
                            sampling_model=copy(tiny_model),
                            scoring_model_name="same", sampling_model_name="same")
        assert not det._same_model()

    def test_binoculars_batch_short_input_and_calibrated_threshold(self, tiny_model, monkeypatch):
        det = load_detector("binoculars", observer_model=tiny_model,
                            performer_model=tiny_model, device="cpu", batch_size=2)
        calls = []
        original = det._get_logits

        def logits(encodings):
            calls.append(encodings.input_ids.shape[0])
            return original(encodings)

        monkeypatch.setattr(det, "_get_logits", logits)
        scores = det.score(["", TEXTS[0], "w1", TEXTS[1], TEXTS[0]])
        assert np.isnan(scores[[0, 2]]).all()
        assert np.isfinite(scores[[1, 3, 4]]).all()
        assert calls and max(calls) <= 2
        det.threshold = float(scores[1]) - 0.1
        assert det.predict([TEXTS[0]])[0].label == "ai"
        det.threshold = float(scores[1]) + 0.1
        assert det.predict([TEXTS[0]])[0].label == "human"
        assert det.predict([""])[0].label == "unknown"
        assert det.compute_score([]) == []

    def test_source_model_short_likelihood(self, tiny_model):
        assert np.isnan(tiny_model.get_mean_log_likelihood(""))
        assert np.isnan(tiny_model.get_mean_log_likelihood("w1"))

    def test_all_detectors_accept_runtime_parameters(self):
        import inspect
        from opendetectrl.core.registry import DETECTORS

        for name in list_detectors():
            params = inspect.signature(DETECTORS.get(name).__init__).parameters
            accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            for key in ("batch_size", "seed", "max_attempts"):
                assert key in params or accepts_kwargs, (name, key)
            if "batch_size" in params:
                assert params["batch_size"].default == 32, name


@pytest.mark.parametrize("name", ["llmdet", "text_fluoroscopy"])
def test_custom_predict_uses_unified_scoring_and_metadata(tiny_model, monkeypatch, name):
    detector = load_detector(name, model=tiny_model, batch_size=2, seed=7)
    calls = []

    def random_features(text):
        calls.append(text)
        value = float("nan") if not text else torch.rand(()).item()
        return (value, {"tiny": value}) if name == "llmdet" else (1, [0.2], -value)

    method = "_compute" if name == "llmdet" else "_compute_layer_features"
    monkeypatch.setattr(detector, method, random_features)
    texts = ["a", "", "b", "c", "d"]
    expected = detector.score(texts)
    calls.clear()
    results = detector.predict(texts)
    assert calls == texts  # metadata 复用同一次前向计算，不额外打分。
    assert np.allclose([r.score for r in results], expected, equal_nan=True)
    assert results[1].label == "unknown" and results[1].metadata["invalid_score"]
    for i in [0, 2, 3, 4]:
        assert results[i].confidence == detector.confidence_from_score(expected[i])
        key = "per_model_log_likelihood" if name == "llmdet" else "max_kl_layer"
        assert key in results[i].metadata
    assert not hasattr(detector, "_prediction_metadata")
    assert detector.predict([]) == []


@pytest.mark.parametrize("name", ["llmdet", "text_fluoroscopy"])
def test_custom_predict_empty_text_does_not_forward(tiny_model, name, monkeypatch):
    detector = load_detector(name, model=tiny_model)

    def unexpected_forward(*args, **kwargs):
        pytest.fail("空文本不应执行模型 forward")

    monkeypatch.setattr(tiny_model.model, "forward", unexpected_forward)
    result = detector.predict([""])[0]
    assert np.isnan(result.score) and result.label == "unknown"


# ---------------------------------------------------------------------------
# Cluster tests (real models; run with ODRL_CLUSTER_TESTS=1 on the cluster)
# ---------------------------------------------------------------------------


def test_drgd_ib_module_constructs_and_uses_mean_at_inference():
    """小型合成张量验证构造导入与推理路径，不作为 DRGD 效果验收。"""
    from opendetectrl.detectors.supervised.drgd import _IBModule

    module = _IBModule(input_dim=8, hidden_dim=6, latent_dim=3, kl_beta=1e-5, sample_size=5)
    values = torch.randn(2, 8)
    content, mu, _ = module.forward(values, training=False)
    assert module.mu_p.shape == module.std_p.shape == (3,)
    assert content.shape == (1, 2, 3)
    torch.testing.assert_close(content.squeeze(0), mu)
    sampled, _, _ = module.forward(values, training=True)
    assert sampled.shape == (5, 2, 3)
    assert torch.isfinite(sampled).all()


@cluster_only
class TestCluster:
    def test_roberta_openai_direction(self):
        detector = load_detector("roberta_openai")
        ai_text = (
            "In recent years, artificial intelligence has made significant progress in "
            "a variety of fields. Machine learning algorithms have been applied to tasks "
            "such as image recognition, natural language processing, and game playing."
        )
        scores = detector.score([ai_text])
        assert 0.0 <= scores[0] <= 1.0

    def test_qwen3_baselines(self):
        from opendetectrl.core.config import DEFAULT_PROXY_MODEL, resolve_model_path

        proxy = resolve_model_path(DEFAULT_PROXY_MODEL)
        detector = load_detector("log_likelihood", model_name=proxy)
        scores = detector.score(TEXTS)
        assert np.isfinite(scores).all()

    def test_qwen3_fast_detect_gpt(self):
        from opendetectrl.core.config import DEFAULT_PROXY_MODEL, resolve_model_path
        from opendetectrl.detectors.presets import default_detector_kwargs

        proxy = resolve_model_path(DEFAULT_PROXY_MODEL)
        detector = load_detector(
            "fast_detect_gpt", **default_detector_kwargs("fast_detect_gpt", proxy))
        scores = detector.score(TEXTS)
        assert np.isfinite(scores).all()
