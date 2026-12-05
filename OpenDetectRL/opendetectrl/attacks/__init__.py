from opendetectrl.attacks.base import BaseAttacker
from opendetectrl.attacks.backtranslation import (
    BackTranslationAPI,
    BackTranslationDecoder,
    BackTranslationSeq2Seq,
)
from opendetectrl.attacks.character import (
    CharDeletionAttack,
    CharHomoglyphAttack,
    CharInsertionAttack,
    CharSwapAttack,
    CharTypoAttack,
)
from opendetectrl.attacks.hybrid import (
    HybridAdaptiveAttack,
    HybridRecursiveAttack,
    HybridTextBuggerAttack,
)
from opendetectrl.attacks.paraphrase import (
    DipperParaphraseAttack,
    LLMParaphraseAttack,
    RecursiveParaphraseAttack,
)
from opendetectrl.attacks.sentence import (
    SentenceCompressionAttack,
    SentenceParaphraseSimpleAttack,
    SentenceShuffleAttack,
)
from opendetectrl.attacks.word import (
    WordDeletionAttack,
    WordInsertionAttack,
    WordPunctuationAttack,
    WordShuffleAttack,
    WordSynonymAttack,
)

__all__ = [
    # Base
    "BaseAttacker",
    # Back translation (3)
    "BackTranslationSeq2Seq",
    "BackTranslationDecoder",
    "BackTranslationAPI",
    # Paraphrase (3)
    "DipperParaphraseAttack",
    "LLMParaphraseAttack",
    "RecursiveParaphraseAttack",
    # Character-level (5)
    "CharTypoAttack",
    "CharHomoglyphAttack",
    "CharInsertionAttack",
    "CharDeletionAttack",
    "CharSwapAttack",
    # Word-level (5)
    "WordSynonymAttack",
    "WordDeletionAttack",
    "WordShuffleAttack",
    "WordInsertionAttack",
    "WordPunctuationAttack",
    # Sentence-level (3)
    "SentenceShuffleAttack",
    "SentenceParaphraseSimpleAttack",
    "SentenceCompressionAttack",
    # Hybrid (3)
    "HybridTextBuggerAttack",
    "HybridAdaptiveAttack",
    "HybridRecursiveAttack",
]
