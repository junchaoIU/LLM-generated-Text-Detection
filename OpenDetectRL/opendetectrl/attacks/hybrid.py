"""Hybrid attacks combining multiple perturbation levels.

These attacks combine character-level, word-level, and sentence-level
perturbations for maximum evasion effectiveness.
"""
import random
from typing import List, Optional, Sequence

from ..core.registry import register_attacker
from .base import BaseAttacker
from .character import (
    CharDeletionAttack,
    CharHomoglyphAttack,
    CharInsertionAttack,
    CharSwapAttack,
    CharTypoAttack,
)
from .word import (
    WordDeletionAttack,
    WordInsertionAttack,
    WordPunctuationAttack,
    WordShuffleAttack,
    WordSynonymAttack,
)


@register_attacker("hybrid_textbugger")
class HybridTextBuggerAttack(BaseAttacker):
    """TextBugger-style hybrid attack combining character and word perturbations.

    Based on "TextBugger: Generating Adversarial Text Against Real-world
    Applications" (NDSS 2019). Combines multiple perturbation types:
    - Character-level: typos, homoglyphs
    - Word-level: deletion, punctuation

    Args:
        char_attack_ratio: Fraction of characters to perturb (default: 0.05).
        word_attack_ratio: Fraction of words to perturb (default: 0.1).
        use_homoglyphs: If True, use homoglyph substitution (more effective).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = HybridTextBuggerAttack(char_attack_ratio=0.1)
        >>> attacker.attack(["The quick brown fox"])
        ["Teh quick brwn fox"]  # Multiple perturbation types applied
    """

    def __init__(
        self,
        char_attack_ratio: float = 0.05,
        word_attack_ratio: float = 0.1,
        use_homoglyphs: bool = True,
        seed: Optional[int] = None,
    ):
        self.char_attack_ratio = char_attack_ratio
        self.word_attack_ratio = word_attack_ratio
        self.seed = seed
        self.rng = random.Random(seed)

        # Initialize sub-attackers
        if use_homoglyphs:
            self.char_attacker = CharHomoglyphAttack(perturb_ratio=char_attack_ratio, seed=seed)
        else:
            self.char_attacker = CharTypoAttack(perturb_ratio=char_attack_ratio, seed=seed)

        self.word_deletion = WordDeletionAttack(perturb_ratio=word_attack_ratio, seed=seed)
        self.punctuation = WordPunctuationAttack(perturb_ratio=word_attack_ratio, seed=seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Apply hybrid attack to each text."""
        results = []
        for text in texts:
            # Randomly select 2-3 attack types
            attack_types = self.rng.sample(
                ['char', 'word_del', 'punct'],
                k=self.rng.randint(2, 3)
            )

            perturbed = text
            for attack_type in attack_types:
                if attack_type == 'char':
                    perturbed = self.char_attacker.attack([perturbed])[0]
                elif attack_type == 'word_del':
                    perturbed = self.word_deletion.attack([perturbed])[0]
                elif attack_type == 'punct':
                    perturbed = self.punctuation.attack([perturbed])[0]

            results.append(perturbed)

        return results


@register_attacker("hybrid_adaptive")
class HybridAdaptiveAttack(BaseAttacker):
    """Adaptive hybrid attack that combines multiple strategies.

    Randomly applies a combination of character, word, and sentence-level
    perturbations. Each text receives a different combination, making the
    attack harder to defend against.

    Args:
        intensity: Attack intensity level (``"low"``, ``"medium"``, ``"high"``).
            Controls the perturbation ratios.
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = HybridAdaptiveAttack(intensity="medium")
        >>> attacker.attack(["This is a test sentence."])
        ["Ths is a tset sentence."]  # Various perturbations applied
    """

    INTENSITY_CONFIGS = {
        'low': {
            'char_ratio': 0.02,
            'word_ratio': 0.05,
            'n_attacks': 1,
        },
        'medium': {
            'char_ratio': 0.05,
            'word_ratio': 0.1,
            'n_attacks': 2,
        },
        'high': {
            'char_ratio': 0.1,
            'word_ratio': 0.2,
            'n_attacks': 3,
        },
    }

    def __init__(self, intensity: str = "medium", seed: Optional[int] = None):
        if intensity not in self.INTENSITY_CONFIGS:
            raise ValueError(f"intensity must be one of {list(self.INTENSITY_CONFIGS.keys())}")

        self.intensity = intensity
        config = self.INTENSITY_CONFIGS[intensity]
        self.n_attacks = config['n_attacks']
        self.seed = seed
        self.rng = random.Random(seed)

        # Initialize all sub-attackers
        self.attackers = {
            'char_typo': CharTypoAttack(perturb_ratio=config['char_ratio'], seed=seed),
            'char_homoglyph': CharHomoglyphAttack(perturb_ratio=config['char_ratio'], seed=seed),
            'char_insertion': CharInsertionAttack(perturb_ratio=config['char_ratio'], seed=seed),
            'char_deletion': CharDeletionAttack(perturb_ratio=config['char_ratio'], seed=seed),
            'char_swap': CharSwapAttack(perturb_ratio=config['char_ratio'], seed=seed),
            'word_deletion': WordDeletionAttack(perturb_ratio=config['word_ratio'], seed=seed),
            'word_shuffle': WordShuffleAttack(shuffle_ratio=config['word_ratio'], seed=seed),
            'word_insertion': WordInsertionAttack(insertion_ratio=config['word_ratio'], seed=seed),
            'word_punctuation': WordPunctuationAttack(perturb_ratio=config['word_ratio'], seed=seed),
        }

        # Try to load synonym attack (requires NLTK)
        try:
            self.attackers['word_synonym'] = WordSynonymAttack(
                perturb_ratio=config['word_ratio'], seed=seed
            )
        except ImportError:
            pass  # Skip if NLTK not available

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Apply adaptive hybrid attack to each text."""
        results = []

        for text in texts:
            # Randomly select N attack types
            available_attacks = list(self.attackers.keys())
            selected_attacks = self.rng.sample(
                available_attacks,
                k=min(self.n_attacks, len(available_attacks))
            )

            perturbed = text
            for attack_name in selected_attacks:
                attacker = self.attackers[attack_name]
                perturbed = attacker.attack([perturbed])[0]

            results.append(perturbed)

        return results


@register_attacker("hybrid_recursive")
class HybridRecursiveAttack(BaseAttacker):
    """Recursive attack that applies the same perturbation multiple times.

    Based on "Recursive Paraphrasing Attack" from arXiv 2303.11156.
    Applies a base attack recursively, with each iteration further
    perturbing the text.

    Args:
        base_attack: Name of the base attack to apply recursively
            (e.g., ``"char_typo"``, ``"word_deletion"``).
        n_iterations: Number of times to apply the attack (default: 2).
        decay_factor: Reduce perturbation ratio by this factor each iteration
            (default: 0.5). Prevents over-perturbation.
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = HybridRecursiveAttack(
        ...     base_attack="char_typo",
        ...     n_iterations=3,
        ...     decay_factor=0.7
        ... )
        >>> attacker.attack(["hello world"])
        ["helo wrld"]  # Progressively more perturbed
    """

    def __init__(
        self,
        base_attack: str = "char_typo",
        n_iterations: int = 2,
        decay_factor: float = 0.5,
        seed: Optional[int] = None,
    ):
        self.base_attack = base_attack
        self.n_iterations = n_iterations
        self.decay_factor = decay_factor
        self.seed = seed
        self.rng = random.Random(seed)

        # Create base attacker with initial ratio
        self._base_attack_cls = self._get_attack_class(base_attack)
        self._initial_ratio = 0.1  # Will be adjusted per iteration

    def _get_attack_class(self, name: str):
        """Get attack class by name."""
        attack_map = {
            'char_typo': CharTypoAttack,
            'char_homoglyph': CharHomoglyphAttack,
            'char_insertion': CharInsertionAttack,
            'char_deletion': CharDeletionAttack,
            'char_swap': CharSwapAttack,
            'word_deletion': WordDeletionAttack,
            'word_shuffle': WordShuffleAttack,
            'word_insertion': WordInsertionAttack,
            'word_punctuation': WordPunctuationAttack,
        }

        if name not in attack_map:
            raise ValueError(f"Unknown base attack: {name}. Available: {list(attack_map.keys())}")

        return attack_map[name]

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Apply recursive attack to each text."""
        results = []

        for text in texts:
            perturbed = text
            ratio = self._initial_ratio

            for iteration in range(self.n_iterations):
                # Create attacker with current ratio
                attacker = self._base_attack_cls(
                    perturb_ratio=ratio,
                    seed=self.rng.randint(0, 1000000)  # Different seed each iteration
                )

                # Apply attack
                perturbed = attacker.attack([perturbed])[0]

                # Decay the ratio for next iteration
                ratio *= self.decay_factor

            results.append(perturbed)

        return results
