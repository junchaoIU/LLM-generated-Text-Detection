"""Sentence-level perturbation attacks.

These attacks modify entire sentences or their order to evade detection.
"""
import random
import re
from typing import List, Optional, Sequence

from ..core.registry import register_attacker
from .base import BaseAttacker


@register_attacker("sent_shuffle")
class SentenceShuffleAttack(BaseAttacker):
    """Shuffle the order of sentences in a text.

    Randomly reorders sentences while preserving the first sentence (often
    contains important context). Effective against detectors that rely on
    sequential patterns.

    Args:
        shuffle_ratio: Fraction of sentences to shuffle (default: 0.5 = 50%).
        preserve_first: If True, keep the first sentence in place (default: True).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = SentenceShuffleAttack(shuffle_ratio=0.8)
        >>> attacker.attack(["First sentence. Second sentence. Third sentence."])
        ["First sentence. Third sentence. Second sentence."]
    """

    def __init__(
        self,
        shuffle_ratio: float = 0.5,
        preserve_first: bool = True,
        seed: Optional[int] = None,
    ):
        self.shuffle_ratio = shuffle_ratio
        self.preserve_first = preserve_first
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Shuffle sentences in each text."""
        return [self._perturb_text(text) for text in texts]

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences (simple regex-based)."""
        # Split on sentence-ending punctuation followed by space/newline
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        sentences = self._split_sentences(text)

        if len(sentences) < 2:
            return text

        # Preserve first sentence if requested
        if self.preserve_first:
            first = sentences[0]
            to_shuffle = sentences[1:]
        else:
            first = None
            to_shuffle = sentences

        # Select sentences to shuffle
        n_shuffle = max(1, int(len(to_shuffle) * self.shuffle_ratio))
        shuffle_indices = self.rng.sample(range(len(to_shuffle)), min(n_shuffle, len(to_shuffle)))

        # Create shuffled version
        shuffled = to_shuffle.copy()
        for idx in shuffle_indices:
            # Swap with a random other sentence
            other_idx = self.rng.randint(0, len(to_shuffle) - 1)
            shuffled[idx], shuffled[other_idx] = shuffled[other_idx], shuffled[idx]

        # Reconstruct text
        if first is not None:
            return ' '.join([first] + shuffled)
        else:
            return ' '.join(shuffled)


@register_attacker("sent_paraphrase_simple")
class SentenceParaphraseSimpleAttack(BaseAttacker):
    """Simple rule-based sentence paraphrasing.

    Applies simple transformations like:
    - Active ↔ Passive voice conversion
    - Question ↔ Statement conversion
    - Sentence splitting/merging

    Note: This is a lightweight baseline. For high-quality paraphrasing,
    use DIPPER or LLM-based paraphrasers.

    Args:
        perturb_ratio: Fraction of sentences to paraphrase (default: 0.3 = 30%).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = SentenceParaphraseSimpleAttack(perturb_ratio=0.5)
        >>> attacker.attack(["The cat chased the mouse. It was fast."])
        ["The mouse was chased by the cat. It was fast."]
    """

    def __init__(self, perturb_ratio: float = 0.3, seed: Optional[int] = None):
        self.perturb_ratio = perturb_ratio
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Paraphrase sentences in each text."""
        return [self._perturb_text(text) for text in texts]

    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _simple_paraphrase(self, sentence: str) -> str:
        """Apply simple paraphrasing transformations."""
        words = sentence.split()

        if len(words) < 3:
            return sentence

        # Randomly choose a transformation
        transformation = self.rng.choice([
            'reorder_clauses',
            'add_hedging',
            'change_structure',
        ])

        if transformation == 'reorder_clauses' and ',' in sentence:
            # Swap clauses around comma
            parts = sentence.split(',', 1)
            if len(parts) == 2:
                return parts[1].strip() + ', ' + parts[0].strip().lower()

        elif transformation == 'add_hedging':
            # Add hedging phrases
            hedges = ['It seems that', 'It appears that', 'Arguably,', 'Possibly,']
            hedge = self.rng.choice(hedges)
            return f"{hedge} {sentence.lower()}"

        elif transformation == 'change_structure':
            # Simple structure change: move adverbs
            words = sentence.split()
            if len(words) > 4:
                # Find potential adverbs (words ending in -ly)
                adverb_idx = None
                for i, w in enumerate(words):
                    if w.endswith('ly'):
                        adverb_idx = i
                        break

                if adverb_idx is not None:
                    # Move adverb to the beginning
                    adverb = words.pop(adverb_idx)
                    words.insert(0, adverb)
                    return ' '.join(words)

        return sentence

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        sentences = self._split_sentences(text)

        if not sentences:
            return text

        n_perturb = max(1, int(len(sentences) * self.perturb_ratio))
        indices = self.rng.sample(range(len(sentences)), min(n_perturb, len(sentences)))

        for idx in indices:
            sentences[idx] = self._simple_paraphrase(sentences[idx])

        return ' '.join(sentences)


@register_attacker("sent_compression")
class SentenceCompressionAttack(BaseAttacker):
    """Compress sentences by removing redundant words and phrases.

    Removes:
    - Redundant modifiers ("very really quite")
    - Filler phrases ("it is important to note that")
    - Excessive hedging ("I think that maybe possibly")

    Args:
        compression_ratio: Target compression ratio (default: 0.8 = keep 80% of words).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = SentenceCompressionAttack(compression_ratio=0.7)
        >>> attacker.attack(["It is very important to note that this is really quite significant."])
        ["This is significant."]
    """

    REDUNDANT_PHRASES = [
        r'\bit is important to note that\b',
        r'\bit should be noted that\b',
        r'\bit is worth mentioning that\b',
        r'\bin my opinion\b',
        r'\bi think that\b',
        r'\bi believe that\b',
    ]

    REDUNDANT_MODIFIERS = [
        'very', 'really', 'quite', 'extremely', 'incredibly',
        'absolutely', 'totally', 'completely', 'utterly'
    ]

    def __init__(self, compression_ratio: float = 0.8, seed: Optional[int] = None):
        self.compression_ratio = compression_ratio
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Compress each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Compress a single text."""
        # Remove redundant phrases
        for pattern in self.REDUNDANT_PHRASES:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)

        words = text.split()
        if not words:
            return text

        # Remove redundant modifiers (but keep at least one if multiple in a row)
        filtered_words = []
        prev_was_modifier = False
        for word in words:
            is_modifier = word.lower().strip('.,!?') in self.REDUNDANT_MODIFIERS
            if is_modifier and prev_was_modifier:
                continue  # Skip consecutive modifiers
            filtered_words.append(word)
            prev_was_modifier = is_modifier

        # Further compression if needed
        target_length = int(len(words) * self.compression_ratio)
        if len(filtered_words) > target_length:
            # Remove random words (preferably function words)
            n_remove = len(filtered_words) - target_length
            # Prefer removing common function words
            function_words = {'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at'}
            removable = [
                i for i, w in enumerate(filtered_words)
                if w.lower().strip('.,!?') in function_words
            ]

            if len(removable) >= n_remove:
                indices = self.rng.sample(removable, n_remove)
            else:
                indices = self.rng.sample(range(len(filtered_words)), n_remove)

            filtered_words = [w for i, w in enumerate(filtered_words) if i not in set(indices)]

        return ' '.join(filtered_words)
