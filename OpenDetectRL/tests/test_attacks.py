"""Comprehensive tests for all attack methods."""
from unittest.mock import MagicMock, patch

import pytest

from opendetectrl import list_attackers, load_attack
from opendetectrl.attacks import (
    # Back translation
    CharDeletionAttack,
    CharHomoglyphAttack,
    CharInsertionAttack,
    CharSwapAttack,
    CharTypoAttack,
    # Hybrid
    HybridAdaptiveAttack,
    HybridRecursiveAttack,
    HybridTextBuggerAttack,
    # Paraphrase
    DipperParaphraseAttack,
    LLMParaphraseAttack,
    RecursiveParaphraseAttack,
    # Sentence-level
    SentenceCompressionAttack,
    SentenceParaphraseSimpleAttack,
    SentenceShuffleAttack,
    # Word-level
    WordDeletionAttack,
    WordInsertionAttack,
    WordPunctuationAttack,
    WordShuffleAttack,
    WordSynonymAttack,
)


# ---------------------------------------------------------------------------
# Registration tests
# ---------------------------------------------------------------------------


def test_all_attackers_registered():
    """All attack methods should be registered."""
    attackers = list_attackers()

    # Back translation (3)
    assert "backtranslation_seq2seq" in attackers
    assert "backtranslation_decoder" in attackers
    assert "backtranslation_api" in attackers

    # Character-level (5)
    assert "char_typo" in attackers
    assert "char_homoglyph" in attackers
    assert "char_insertion" in attackers
    assert "char_deletion" in attackers
    assert "char_swap" in attackers

    # Word-level (5)
    assert "word_synonym" in attackers
    assert "word_deletion" in attackers
    assert "word_shuffle" in attackers
    assert "word_insertion" in attackers
    assert "word_punctuation" in attackers

    # Sentence-level (3)
    assert "sent_shuffle" in attackers
    assert "sent_paraphrase_simple" in attackers
    assert "sent_compression" in attackers

    # Hybrid (3)
    assert "hybrid_textbugger" in attackers
    assert "hybrid_adaptive" in attackers
    assert "hybrid_recursive" in attackers

    # Paraphrase (3)
    assert "dipper_paraphrase" in attackers
    assert "llm_paraphrase" in attackers
    assert "recursive_paraphrase" in attackers


# ---------------------------------------------------------------------------
# Character-level attack tests
# ---------------------------------------------------------------------------


def test_char_typo_attack():
    """Test character typo attack."""
    attacker = CharTypoAttack(perturb_ratio=0.1, seed=42)
    texts = ["hello world", "this is a test"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert all(isinstance(r, str) for r in result)
    # At least some perturbation should occur with seed=42
    assert result != texts or len(texts[0]) < 10  # Short texts might not change


def test_char_homoglyph_attack():
    """Test homoglyph substitution attack."""
    attacker = CharHomoglyphAttack(perturb_ratio=0.2, seed=42)
    texts = ["hello world"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)
    # Should contain some non-ASCII characters
    # (homoglyphs are from Cyrillic/Greek)


def test_char_insertion_attack():
    """Test invisible character insertion."""
    attacker = CharInsertionAttack(perturb_ratio=0.1, seed=42)
    texts = ["hello"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Result should be longer due to insertions
    assert len(result[0]) >= len(texts[0])


def test_char_deletion_attack():
    """Test character deletion."""
    attacker = CharDeletionAttack(perturb_ratio=0.1, seed=42)
    texts = ["hello world"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Result should be shorter or equal (might not delete if text too short)
    assert len(result[0]) <= len(texts[0])


def test_char_swap_attack():
    """Test adjacent character swapping."""
    attacker = CharSwapAttack(perturb_ratio=0.1, seed=42)
    texts = ["hello"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert len(result[0]) == len(texts[0])  # Length unchanged


# ---------------------------------------------------------------------------
# Word-level attack tests
# ---------------------------------------------------------------------------


def test_word_synonym_attack():
    """Test synonym replacement (requires NLTK)."""
    pytest.importorskip("nltk")
    try:
        attacker = WordSynonymAttack(perturb_ratio=0.3, seed=42)
        texts = ["The quick brown fox jumps over the lazy dog"]
        result = attacker.attack(texts)

        assert len(result) == len(texts)
        assert isinstance(result[0], str)
    except LookupError:
        pytest.skip("WordNet data not downloaded")


def test_word_deletion_attack():
    """Test word deletion."""
    attacker = WordDeletionAttack(perturb_ratio=0.2, seed=42)
    texts = ["The quick brown fox jumps over the lazy dog"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Result should have fewer or equal words
    assert len(result[0].split()) <= len(texts[0].split())


def test_word_shuffle_attack():
    """Test word shuffling."""
    attacker = WordShuffleAttack(window_size=3, shuffle_ratio=0.5, seed=42)
    texts = ["one two three four five six seven eight"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Same number of words
    assert len(result[0].split()) == len(texts[0].split())


def test_word_insertion_attack():
    """Test filler word insertion."""
    attacker = WordInsertionAttack(insertion_ratio=0.2, seed=42)
    texts = ["This is a test"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Result should have more words
    assert len(result[0].split()) >= len(texts[0].split())


def test_word_punctuation_attack():
    """Test punctuation perturbation."""
    attacker = WordPunctuationAttack(perturb_ratio=0.5, seed=42)
    texts = ["Hello, world! How are you?"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)


# ---------------------------------------------------------------------------
# Sentence-level attack tests
# ---------------------------------------------------------------------------


def test_sentence_shuffle_attack():
    """Test sentence shuffling."""
    attacker = SentenceShuffleAttack(shuffle_ratio=0.8, seed=42)
    texts = ["First sentence. Second sentence. Third sentence. Fourth sentence."]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert "First sentence." in result[0]  # First sentence preserved by default


def test_sentence_paraphrase_simple():
    """Test simple sentence paraphrasing."""
    attacker = SentenceParaphraseSimpleAttack(perturb_ratio=0.5, seed=42)
    texts = ["The cat chased the mouse. It was very fast."]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)


def test_sentence_compression():
    """Test sentence compression."""
    attacker = SentenceCompressionAttack(compression_ratio=0.7, seed=42)
    texts = ["It is very important to note that this is really quite significant."]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    # Compressed text should be shorter
    assert len(result[0].split()) < len(texts[0].split())


# ---------------------------------------------------------------------------
# Hybrid attack tests
# ---------------------------------------------------------------------------


def test_hybrid_textbugger():
    """Test TextBugger-style hybrid attack."""
    attacker = HybridTextBuggerAttack(
        char_attack_ratio=0.1,
        word_attack_ratio=0.1,
        seed=42
    )
    texts = ["The quick brown fox jumps over the lazy dog"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)


def test_hybrid_adaptive():
    """Test adaptive hybrid attack."""
    attacker = HybridAdaptiveAttack(intensity="medium", seed=42)
    texts = ["This is a test sentence for adaptive hybrid attack."]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)


def test_hybrid_recursive():
    """Test recursive attack."""
    attacker = HybridRecursiveAttack(
        base_attack="char_typo",
        n_iterations=2,
        seed=42
    )
    texts = ["hello world"]
    result = attacker.attack(texts)

    assert len(result) == len(texts)
    assert isinstance(result[0], str)


# ---------------------------------------------------------------------------
# Paraphrase attack tests
# ---------------------------------------------------------------------------


def _make_mock_openai_module(reply: str):
    """Build a fake ``openai`` module whose chat API returns ``reply``."""
    message = MagicMock()
    message.content = reply
    choice = MagicMock()
    choice.message = message
    response = MagicMock()
    response.choices = [choice]

    client = MagicMock()
    client.chat.completions.create.return_value = response

    openai_module = MagicMock()
    openai_module.OpenAI.return_value = client
    return openai_module, client


def test_llm_paraphrase_attack():
    """LLM paraphrase attack should return API output and pass base_url."""
    openai_module, client = _make_mock_openai_module("paraphrased text")

    with patch.dict("sys.modules", {"openai": openai_module}):
        attacker = LLMParaphraseAttack(
            api_key="k", base_url="http://localhost:8000/v1", model="m"
        )
        openai_module.OpenAI.assert_called_once_with(
            api_key="k", base_url="http://localhost:8000/v1"
        )
        result = attacker.attack(["original one", "original two"])

    assert result == ["paraphrased text", "paraphrased text"]
    assert client.chat.completions.create.call_count == 2


def test_llm_paraphrase_requires_openai():
    """LLM paraphrase attack should raise ImportError without openai."""
    with patch.dict("sys.modules", {"openai": None}):
        with pytest.raises(ImportError):
            LLMParaphraseAttack()


def test_recursive_paraphrase_with_instance():
    """Recursive paraphrase should apply the base attacker n_rounds times."""
    base = MagicMock()
    base.attack.side_effect = lambda texts: [t + "*" for t in texts]

    attacker = RecursiveParaphraseAttack(base_paraphraser=base, n_rounds=3)
    result = attacker.attack(["x"])

    assert result == ["x***"]
    assert base.attack.call_count == 3


def test_recursive_paraphrase_with_lightweight_attacker():
    """Recursive paraphrase should accept any BaseAttacker instance."""
    attacker = RecursiveParaphraseAttack(
        base_paraphraser=CharTypoAttack(perturb_ratio=0.1, seed=42),
        n_rounds=2,
    )
    result = attacker.attack(["hello world"])

    assert len(result) == 1
    assert isinstance(result[0], str)


def test_recursive_paraphrase_invalid_rounds():
    """n_rounds must be >= 1."""
    with pytest.raises(ValueError):
        RecursiveParaphraseAttack(base_paraphraser=MagicMock(), n_rounds=0)


def test_dipper_diversity_snapping():
    """Diversity values snap to the nearest valid step (multiples of 20)."""
    assert DipperParaphraseAttack._snap_to_step(55) == 60
    assert DipperParaphraseAttack._snap_to_step(0) == 0
    assert DipperParaphraseAttack._snap_to_step(97) == 100


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


def test_all_attackers_have_attack_method():
    """All registered attackers should implement attack()."""
    # Skip model-based attackers that require heavy dependencies
    skip_attackers = {
        "backtranslation_seq2seq",
        "backtranslation_decoder",
        "backtranslation_api",
        "dipper_paraphrase",
        "llm_paraphrase",
        "recursive_paraphrase",
    }

    for name in list_attackers():
        if name in skip_attackers:
            continue

        attacker = load_attack(name)
        assert hasattr(attacker, "attack")
        assert callable(attacker.attack)


def test_attacker_callable_interface():
    """All attackers should be callable via __call__."""
    attacker = CharTypoAttack(perturb_ratio=0.1, seed=42)

    # Should work via __call__
    result = attacker(["test text"])
    assert isinstance(result, list)
    assert len(result) == 1


def test_attacks_preserve_text_type():
    """All attacks should return list of strings."""
    attackers_to_test = [
        CharTypoAttack(perturb_ratio=0.1),
        WordDeletionAttack(perturb_ratio=0.1),
        SentenceShuffleAttack(shuffle_ratio=0.5),
        HybridTextBuggerAttack(char_attack_ratio=0.05, word_attack_ratio=0.05),
    ]

    for attacker in attackers_to_test:
        result = attacker.attack(["test sentence one.", "test sentence two."])
        assert isinstance(result, list)
        assert all(isinstance(r, str) for r in result)


# ---------------------------------------------------------------------------
# Reproducibility tests
# ---------------------------------------------------------------------------


def test_attacks_reproducible_with_seed():
    """Attacks with the same seed should produce identical results."""
    text = ["The quick brown fox jumps over the lazy dog"]

    attacker1 = CharTypoAttack(perturb_ratio=0.2, seed=42)
    result1 = attacker1.attack(text)

    attacker2 = CharTypoAttack(perturb_ratio=0.2, seed=42)
    result2 = attacker2.attack(text)

    assert result1 == result2


def test_attacks_different_with_different_seeds():
    """Attacks with different seeds should produce different results."""
    text = ["The quick brown fox jumps over the lazy dog"]

    attacker1 = CharTypoAttack(perturb_ratio=0.2, seed=42)
    result1 = attacker1.attack(text)

    attacker2 = CharTypoAttack(perturb_ratio=0.2, seed=123)
    result2 = attacker2.attack(text)

    # Very likely to be different (not guaranteed, but probability is high)
    assert result1 != result2 or len(text[0]) < 20


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


def test_empty_text():
    """Attackers should handle empty strings gracefully."""
    attackers_to_test = [
        CharTypoAttack(),
        CharHomoglyphAttack(),
        WordDeletionAttack(),
        SentenceShuffleAttack(),
    ]

    for attacker in attackers_to_test:
        result = attacker.attack([""])
        assert isinstance(result, list)
        assert isinstance(result[0], str)


def test_very_short_text():
    """Attackers should handle very short texts."""
    attackers_to_test = [
        CharTypoAttack(),
        WordDeletionAttack(),
        SentenceShuffleAttack(),
    ]

    for attacker in attackers_to_test:
        result = attacker.attack(["a"])
        assert isinstance(result, list)
        assert len(result) == 1


def test_text_without_spaces():
    """Attackers should handle text without spaces."""
    attacker = CharTypoAttack(perturb_ratio=0.2, seed=42)
    result = attacker.attack(["helloworld"])

    assert isinstance(result, list)
    assert isinstance(result[0], str)


# ---------------------------------------------------------------------------
# Interface consistency (batch, no heavy deps)
# ---------------------------------------------------------------------------

class TestInterfaceConsistency:
    """Every registered attacker must keep the ``BaseAttacker`` contract."""

    def test_registered_classes_subclass_base_attacker(self):
        from opendetectrl.attacks.base import BaseAttacker
        from opendetectrl.core.registry import ATTACKERS

        bad = [n for n in list_attackers() if not issubclass(ATTACKERS.get(n), BaseAttacker)]
        assert not bad, f"not BaseAttacker subclasses: {bad}"

    def test_registered_classes_implement_attack(self):
        from opendetectrl.attacks.base import BaseAttacker
        from opendetectrl.core.registry import ATTACKERS

        missing = [
            n for n in list_attackers()
            if getattr(ATTACKERS.get(n), "attack", None) is BaseAttacker.attack
        ]
        assert not missing, f"attack() not implemented: {missing}"
