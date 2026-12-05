"""Character-level perturbation attacks.

These attacks modify individual characters in the text to evade detection
while preserving readability. Based on:

- "Character-Level Perturbations Disrupt LLM Watermarks" (NDSS 2026)
- "TextBugger: Generating Adversarial Text Against Real-world Applications" (NDSS 2019)
"""
import random
import string
from typing import List, Optional, Sequence

from ..core.registry import register_attacker
from .base import BaseAttacker


@register_attacker("char_typo")
class CharTypoAttack(BaseAttacker):
    """Introduce random typos by substituting characters.

    Randomly replaces a fraction of characters with nearby keyboard characters
    or random letters, simulating human typing errors.

    Args:
        perturb_ratio: Fraction of characters to perturb (default: 0.05 = 5%).
        use_keyboard_layout: If True, substitute with nearby keys on QWERTY
            keyboard (more realistic). If False, use random letters.
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = CharTypoAttack(perturb_ratio=0.1)
        >>> attacker.attack(["hello world"])
        ["helo world"]  # or "helo wrold", etc.
    """

    # QWERTY keyboard layout for realistic typos
    KEYBOARD_NEIGHBORS = {
        'a': 'qwsz', 'b': 'vghn', 'c': 'xdfv', 'd': 'serfcx', 'e': 'wdsr',
        'f': 'drtgvc', 'g': 'ftyhbv', 'h': 'gyujnb', 'i': 'ujko', 'j': 'huikmn',
        'k': 'jiolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
        'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'awedxz', 't': 'rfgy',
        'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu',
        'z': 'asx'
    }

    def __init__(
        self,
        perturb_ratio: float = 0.05,
        use_keyboard_layout: bool = True,
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.use_keyboard_layout = use_keyboard_layout
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Introduce typos into each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        chars = list(text)
        n_perturb = max(1, int(len(chars) * self.perturb_ratio))
        indices = self.rng.sample(range(len(chars)), min(n_perturb, len(chars)))

        for idx in indices:
            if chars[idx].isalpha():
                if self.use_keyboard_layout and chars[idx].lower() in self.KEYBOARD_NEIGHBORS:
                    # Use keyboard neighbors for realistic typos
                    neighbors = self.KEYBOARD_NEIGHBORS[chars[idx].lower()]
                    replacement = self.rng.choice(neighbors)
                    chars[idx] = replacement.upper() if chars[idx].isupper() else replacement
                else:
                    # Random letter
                    replacement = self.rng.choice(string.ascii_lowercase)
                    chars[idx] = replacement.upper() if chars[idx].isupper() else replacement

        return ''.join(chars)


@register_attacker("char_homoglyph")
class CharHomoglyphAttack(BaseAttacker):
    """Replace characters with visually similar Unicode homoglyphs.

    Homoglyphs are characters that look identical or very similar but have
    different Unicode code points. This is highly effective against tokenizers
    while remaining visually imperceptible to humans.

    Based on "Character-Level Perturbations Disrupt LLM Watermarks" (NDSS 2026),
    which found homoglyph substitution to be the most effective character attack.

    Args:
        perturb_ratio: Fraction of characters to replace (default: 0.1 = 10%).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = CharHomoglyphAttack(perturb_ratio=0.2)
        >>> attacker.attack(["hello"])
        ["hello"]  # May look identical but uses Cyrillic 'о' (U+043E) instead of Latin 'o'
    """

    # Common homoglyph mappings (Latin -> Cyrillic/Greek/Lookalike)
    HOMOGLYPHS = {
        'a': ['а', 'ɑ', 'α'],  # Cyrillic a, Latin alpha, Greek alpha
        'c': ['с', 'ϲ'],  # Cyrillic es, Greek lunate sigma
        'e': ['е', 'ε'],  # Cyrillic ie, Greek epsilon
        'i': ['і', 'ι', 'ɩ'],  # Cyrillic i, Greek iota, Latin iota
        'o': ['о', 'ο', '0'],  # Cyrillic o, Greek omicron, digit zero
        'p': ['р', 'ρ'],  # Cyrillic er, Greek rho
        's': ['ѕ', 'ς'],  # Cyrillic dze, Greek final sigma
        'x': ['х', 'χ'],  # Cyrillic ha, Greek chi
        'y': ['у', 'γ'],  # Cyrillic u, Greek gamma
        'A': ['А', 'Α'],  # Cyrillic A, Greek Alpha
        'B': ['В', 'Β'],  # Cyrillic Ve, Greek Beta
        'E': ['Е', 'Ε'],  # Cyrillic Ie, Greek Epsilon
        'H': ['Н', 'Η'],  # Cyrillic En, Greek Eta
        'K': ['К', 'Κ'],  # Cyrillic Ka, Greek Kappa
        'M': ['М', 'Μ'],  # Cyrillic Em, Greek Mu
        'O': ['О', 'Ο'],  # Cyrillic O, Greek Omicron
        'P': ['Р', 'Ρ'],  # Cyrillic Er, Greek Rho
        'T': ['Т', 'Τ'],  # Cyrillic Te, Greek Tau
        'X': ['Х', 'Χ'],  # Cyrillic Ha, Greek Chi
    }

    def __init__(self, perturb_ratio: float = 0.1, seed: Optional[int] = None):
        self.perturb_ratio = perturb_ratio
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Replace characters with homoglyphs."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        chars = list(text)
        # Find replaceable characters
        replaceable = [i for i, c in enumerate(chars) if c in self.HOMOGLYPHS]

        if not replaceable:
            return text

        n_perturb = max(1, int(len(replaceable) * self.perturb_ratio))
        indices = self.rng.sample(replaceable, min(n_perturb, len(replaceable)))

        for idx in indices:
            chars[idx] = self.rng.choice(self.HOMOGLYPHS[chars[idx]])

        return ''.join(chars)


@register_attacker("char_insertion")
class CharInsertionAttack(BaseAttacker):
    """Insert zero-width or invisible characters into text.

    Inserts Unicode zero-width spaces, non-breaking spaces, or other invisible
    characters that disrupt tokenization without affecting visual appearance.

    Args:
        perturb_ratio: Number of characters to insert as a fraction of text length
            (default: 0.05 = 5%).
        char_type: Type of character to insert:
            - ``"zero_width"``: Zero-width space (U+200B)
            - ``"zero_width_joiner"``: Zero-width joiner (U+200D)
            - ``"nbsp"``: Non-breaking space (U+00A0)
            - ``"mixed"``: Random mix of all types
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = CharInsertionAttack(perturb_ratio=0.1, char_type="zero_width")
        >>> text = attacker.attack(["hello"])[0]
        >>> len(text) > len("hello")  # True, but visually identical
        True
    """

    INVISIBLE_CHARS = {
        'zero_width': '​',  # U+200B
        'zero_width_joiner': '‍',  # U+200D
        'zero_width_non_joiner': '‌',  # U+200C
        'nbsp': ' ',  # U+00A0
        'word_joiner': '⁠',  # U+2060
    }

    def __init__(
        self,
        perturb_ratio: float = 0.05,
        char_type: str = "mixed",
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.char_type = char_type
        self.rng = random.Random(seed)

        if char_type == "mixed":
            self.insert_chars = list(self.INVISIBLE_CHARS.values())
        else:
            self.insert_chars = [self.INVISIBLE_CHARS[char_type]]

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Insert invisible characters into each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        if not text:
            return text

        chars = list(text)
        n_insert = max(1, int(len(chars) * self.perturb_ratio))
        positions = sorted(self.rng.sample(range(len(chars) + 1), min(n_insert, len(chars) + 1)), reverse=True)

        for pos in positions:
            chars.insert(pos, self.rng.choice(self.insert_chars))

        return ''.join(chars)


@register_attacker("char_deletion")
class CharDeletionAttack(BaseAttacker):
    """Randomly delete characters from text.

    Removes a fraction of characters, simulating accidental deletions or
    aggressive editing. Effective at disrupting tokenization patterns.

    Args:
        perturb_ratio: Fraction of characters to delete (default: 0.03 = 3%).
        preserve_spaces: If True, never delete space characters (default: True).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = CharDeletionAttack(perturb_ratio=0.1)
        >>> attacker.attack(["hello world"])
        ["helo wrld"]  # Some characters removed
    """

    def __init__(
        self,
        perturb_ratio: float = 0.03,
        preserve_spaces: bool = True,
        seed: Optional[int] = None,
    ):
        self.perturb_ratio = perturb_ratio
        self.preserve_spaces = preserve_spaces
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Delete random characters from each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        chars = list(text)

        # Find deletable positions
        if self.preserve_spaces:
            deletable = [i for i, c in enumerate(chars) if not c.isspace()]
        else:
            deletable = list(range(len(chars)))

        if not deletable:
            return text

        n_delete = max(1, int(len(deletable) * self.perturb_ratio))
        indices = sorted(self.rng.sample(deletable, min(n_delete, len(deletable))), reverse=True)

        for idx in indices:
            del chars[idx]

        return ''.join(chars)


@register_attacker("char_swap")
class CharSwapAttack(BaseAttacker):
    """Swap adjacent characters randomly.

    Randomly swaps pairs of adjacent characters, creating subtle perturbations
    that are often overlooked by human readers but disrupt tokenization.

    Args:
        perturb_ratio: Fraction of character pairs to swap (default: 0.05 = 5%).
        seed: Random seed for reproducibility.

    Example::

        >>> attacker = CharSwapAttack(perturb_ratio=0.1)
        >>> attacker.attack(["hello"])
        ["hlelo"]  # or "ehllo", etc.
    """

    def __init__(self, perturb_ratio: float = 0.05, seed: Optional[int] = None):
        self.perturb_ratio = perturb_ratio
        self.rng = random.Random(seed)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Swap adjacent characters in each text."""
        return [self._perturb_text(text) for text in texts]

    def _perturb_text(self, text: str) -> str:
        """Perturb a single text."""
        if len(text) < 2:
            return text

        chars = list(text)
        n_swaps = max(1, int(len(chars) * self.perturb_ratio / 2))  # Divide by 2 since each swap affects 2 chars

        for _ in range(n_swaps):
            # Pick a random position (not the last character)
            idx = self.rng.randint(0, len(chars) - 2)
            # Swap with next character
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]

        return ''.join(chars)
