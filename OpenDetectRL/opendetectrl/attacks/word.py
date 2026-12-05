"""Word/token-level perturbation attacks.

These attacks modify words in the text to evade detection. Based on:

- "TextFooler: A Model for Generating Adversarial Text Examples" (EMNLP 2020)
- "BERT-Attack: Adversarial Attack Against BERT Using BERT" (EMNLP 2020)
- "TextAttack: A Framework for Adversarial Attacks in NLP" (EMNLP 2020)
"""
import random
from typing import List, Optional, Sequence

from ..core.registry import register_attacker
from .base import BaseAttacker


@register_attacker("word_synonym")
class WordSynonymAttack(BaseAttacker):
    """Replace words with synonyms.

    Uses WordNet to find synonyms and replaces a fraction of content words
    (nouns, verbs, adjectives, adverbs) with semantically similar alternatives.

    Args:
        perturb_ratio: Fraction of replaceable words to perturb (default: 0.1 = 10%).
        max_candidates: Maximum number of synonym candidates to consider (default: 5).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = WordSynonymAttack(perturb_ratio=0.2)
        >>> attacker.attack(["The quick brown fox jumps"])
        ["The fast brown fox leaps"]  # quick→fast, jumps→leaps
    """

    def __init__(
        self,
        perturb_ratio: float = 0.1,
        max_candidates: int = 5,
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.max_candidates = max_candidates
        self.rng = random.Random(seed)

        # Lazy load WordNet
        self._wordnet = None

    def _get_synonyms(self, word: str) -> List[str]:
        """Get synonyms for a word using WordNet."""
        if self._wordnet is None:
            try:
                from nltk.corpus import wordnet
                self._wordnet = wordnet
            except ImportError:
                raise ImportError(
                    "WordSynonymAttack requires NLTK. "
                    "Install with: pip install nltk && python -m nltk.downloader wordnet"
                )

        synonyms = set()
        for syn in self._wordnet.synsets(word):
            for lemma in syn.lemmas():
                synonym = lemma.name().replace('_', ' ')
                if synonym.lower() != word.lower():
                    synonyms.add(synonym)

        return list(synonyms)[:self.max_candidates]

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Replace words with synonyms in each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        words = text.split()
        if not words:
            return text

        # Find replaceable words (alphabetic, length > 3)
        replaceable = [
            i for i, w in enumerate(words)
            if w.isalpha() and len(w) > 3
        ]

        if not replaceable:
            return text

        n_perturb = max(1, int(len(replaceable) * self.perturb_ratio))
        indices = self.rng.sample(replaceable, min(n_perturb, len(replaceable)))

        for idx in indices:
            word = words[idx]
            synonyms = self._get_synonyms(word.lower())
            if synonyms:
                replacement = self.rng.choice(synonyms)
                # Preserve capitalization
                if word[0].isupper():
                    replacement = replacement.capitalize()
                words[idx] = replacement

        return ' '.join(words)


@register_attacker("word_deletion")
class WordDeletionAttack(BaseAttacker):
    """Randomly delete words from text.

    Removes a fraction of words, prioritizing function words (articles,
    prepositions) that contribute less to meaning.

    Args:
        perturb_ratio: Fraction of words to delete (default: 0.05 = 5%).
        preserve_content_words: If True, only delete function words like
            "the", "a", "of", etc. (default: False).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = WordDeletionAttack(perturb_ratio=0.1)
        >>> attacker.attack(["The quick brown fox jumps over the lazy dog"])
        ["quick brown fox jumps over lazy dog"]  # Removed "The" and "the"
    """

    # Common English function words
    FUNCTION_WORDS = {
        'the', 'a', 'an', 'of', 'to', 'in', 'on', 'at', 'by', 'for',
        'with', 'from', 'as', 'is', 'are', 'was', 'were', 'be', 'been',
        'and', 'or', 'but', 'if', 'then', 'than', 'that', 'this', 'these',
        'those', 'it', 'its', 'his', 'her', 'their', 'our', 'your', 'my'
    }

    def __init__(
        self,
        perturb_ratio: float = 0.05,
        preserve_content_words: bool = False,
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.preserve_content_words = preserve_content_words
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Delete random words from each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        words = text.split()
        if not words:
            return text

        # Find deletable words
        if self.preserve_content_words:
            deletable = [
                i for i, w in enumerate(words)
                if w.lower() in self.FUNCTION_WORDS
            ]
        else:
            deletable = list(range(len(words)))

        if not deletable:
            return text

        n_delete = max(1, int(len(deletable) * self.perturb_ratio))
        indices = set(self.rng.sample(deletable, min(n_delete, len(deletable))))

        # Keep words that are not in the deletion set
        return ' '.join(w for i, w in enumerate(words) if i not in indices)


@register_attacker("word_shuffle")
class WordShuffleAttack(BaseAttacker):
    """Shuffle words within local windows.

    Randomly reorders words within small windows (e.g., 3-5 words), preserving
    local semantics while disrupting global patterns.

    Args:
        window_size: Size of the shuffling window (default: 3).
        shuffle_ratio: Fraction of windows to shuffle (default: 0.3 = 30%).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = WordShuffleAttack(window_size=3, shuffle_ratio=0.5)
        >>> attacker.attack(["The quick brown fox jumps over"])
        ["quick The brown fox over jumps"]  # Words shuffled within windows
    """

    def __init__(
        self,
        window_size: int = 3,
        shuffle_ratio: float = 0.3,
        seed: Optional[int] = None,
    ):
        self.window_size = window_size
        self.shuffle_ratio = shuffle_ratio
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Shuffle words within local windows."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        words = text.split()
        if len(words) < self.window_size:
            return text

        # Create windows
        windows = [
            list(range(i, min(i + self.window_size, len(words))))
            for i in range(0, len(words), self.window_size)
        ]

        # Select windows to shuffle
        n_shuffle = max(1, int(len(windows) * self.shuffle_ratio))
        shuffle_indices = self.rng.sample(range(len(windows)), min(n_shuffle, len(windows)))

        for win_idx in shuffle_indices:
            window = windows[win_idx]
            # Shuffle the words in this window
            shuffled_words = [words[i] for i in window]
            self.rng.shuffle(shuffled_words)
            for i, idx in enumerate(window):
                words[idx] = shuffled_words[i]

        return ' '.join(words)


@register_attacker("word_insertion")
class WordInsertionAttack(BaseAttacker):
    """Insert random filler words into text.

    Inserts common filler words (e.g., "actually", "basically", "really")
    at random positions to disrupt detection patterns.

    Args:
        insertion_ratio: Number of words to insert as a fraction of text length
            (default: 0.05 = 5%).
        filler_words: List of filler words to insert. If None, uses default set.
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = WordInsertionAttack(insertion_ratio=0.1)
        >>> attacker.attack(["This is a test"])
        ["This is actually a really test"]  # Inserted fillers
    """

    DEFAULT_FILLERS = [
        'actually', 'basically', 'really', 'very', 'quite', 'just',
        'simply', 'literally', 'seriously', 'obviously', 'clearly',
        'definitely', 'certainly', 'probably', 'possibly', 'perhaps'
    ]

    def __init__(
        self,
        insertion_ratio: float = 0.05,
        filler_words: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ):
        self.insertion_ratio = insertion_ratio
        self.filler_words = filler_words or self.DEFAULT_FILLERS
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Insert filler words into each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        words = text.split()
        if not words:
            return text

        n_insert = max(1, int(len(words) * self.insertion_ratio))
        positions = sorted(self.rng.sample(range(len(words) + 1), min(n_insert, len(words) + 1)), reverse=True)

        for pos in positions:
            words.insert(pos, self.rng.choice(self.filler_words))

        return ' '.join(words)


@register_attacker("word_punctuation")
class WordPunctuationAttack(BaseAttacker):
    """Add, remove, or modify punctuation marks.

    Perturbs punctuation to disrupt tokenization and perplexity-based detection.

    Args:
        perturb_ratio: Fraction of punctuation marks to perturb (default: 0.2 = 20%).
        operations: List of operations to apply. Options: ``"add"``, ``"remove"``,
            ``"replace"``. Default: all three.
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = WordPunctuationAttack(perturb_ratio=0.3)
        >>> attacker.attack(["Hello, world! How are you?"])
        ["Hello world. How are you,"]  # Punctuation changed
    """

    PUNCTUATION = '.,;:!?'

    def __init__(
        self,
        perturb_ratio: float = 0.2,
        operations: Optional[List[str]] = None,
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.operations = operations or ["add", "remove", "replace"]
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Perturb punctuation in each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        chars = list(text)

        # Find punctuation positions
        punct_positions = [i for i, c in enumerate(chars) if c in self.PUNCTUATION]

        if not punct_positions:
            return text

        n_perturb = max(1, int(len(punct_positions) * self.perturb_ratio))
        indices = self.rng.sample(punct_positions, min(n_perturb, len(punct_positions)))

        # Process in reverse order to maintain positions
        for idx in sorted(indices, reverse=True):
            operation = self.rng.choice(self.operations)

            if operation == "remove":
                del chars[idx]
            elif operation == "replace":
                chars[idx] = self.rng.choice(self.PUNCTUATION)
            elif operation == "add" and idx < len(chars):
                # Insert a new punctuation after this one
                chars.insert(idx + 1, self.rng.choice(self.PUNCTUATION))

        return ''.join(chars)
