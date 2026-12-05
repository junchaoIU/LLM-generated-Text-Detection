"""Paraphrase attacks: rewrite text while preserving meaning.

Paraphrasing is the strongest known attack against AI-text detectors.
This module provides three implementations:

1. **DipperParaphraseAttack**: Uses the DIPPER paraphraser
   (``kalpeshk2011/dipper-paraphraser-xxl``), the model used in
   "Paraphrasing evades detectors of AI-generated text, but retrieval
   is an easy defense" (Krishna et al., NeurIPS 2023).

2. **LLMParaphraseAttack**: Uses any OpenAI-compatible chat API to
   paraphrase text. A flexible, model-free alternative to DIPPER.

3. **RecursiveParaphraseAttack**: Applies a base paraphraser multiple
   times, from "Can AI-Generated Text be Reliably Detected?"
   (Sadasivan et al., arXiv 2303.11156). Detection rates drop sharply
   with each recursive round.
"""
from typing import List, Optional, Sequence, Union

from ..core.registry import register_attacker
from .base import BaseAttacker


@register_attacker("dipper_paraphrase")
class DipperParaphraseAttack(BaseAttacker):
    """Paraphrase attack using the DIPPER model (T5-XXL based, 11B).

    DIPPER (Discourse Paraphraser) rewrites text with controllable
    lexical and order diversity. It is the standard paraphrase attack in
    the AI-text detection literature (Krishna et al., NeurIPS 2023;
    RAID benchmark, ACL 2024) and evades most watermarking and
    perplexity-based detectors.

    Args:
        model_name: HuggingFace model name. Defaults to the official
            ``"kalpeshk2011/dipper-paraphraser-xxl"`` (requires ~40GB
            memory in fp16; use ``device_map="auto"`` or quantization
            on smaller GPUs).
        lex_diversity: Lexical diversity level, one of
            {0, 20, 40, 60, 80, 100}. Higher means more word changes.
            The paper uses 60. Values are rounded to the nearest step.
        order_diversity: Sentence-order diversity level, same scale as
            ``lex_diversity``. 0 keeps the original sentence order.
        device: Device to run on (default: auto-detect CUDA/CPU).
            Ignored when ``device_map`` is given.
        device_map: Optional ``transformers`` device map (e.g. ``"auto"``)
            for sharded/multi-GPU loading of the 11B model.
        cache_dir: HuggingFace model cache directory.
        max_length: Maximum generation length per paragraph (default: 512).
        sent_interval: Group this many sentences per generation call when
            the input has no paragraph breaks (default: 3, as in the
            official DIPPER code).

    Example::

        >>> attacker = DipperParaphraseAttack(lex_diversity=60, order_diversity=0)
        >>> attacker.attack(["The quick brown fox jumps over the lazy dog."])
        ["A speedy brown fox leaps over the idle dog."]

    Note:
        DIPPER processes input paragraph-by-paragraph (split on ``\\n``).
        Long inputs are split into sentence groups automatically.
    """

    _DIVERSITY_STEPS = (0, 20, 40, 60, 80, 100)

    def __init__(
        self,
        model_name: str = "kalpeshk2011/dipper-paraphraser-xxl",
        lex_diversity: int = 60,
        order_diversity: int = 0,
        device: Optional[str] = None,
        device_map: Optional[Union[str, dict]] = None,
        cache_dir: Optional[str] = None,
        max_length: int = 512,
        sent_interval: int = 3,
    ):
        self.model_name = model_name
        self.lex_diversity = self._snap_to_step(lex_diversity)
        self.order_diversity = self._snap_to_step(order_diversity)
        self.max_length = max_length
        self.sent_interval = max(1, sent_interval)

        try:
            import torch
            from transformers import T5ForConditionalGeneration, T5Tokenizer
        except ImportError:
            raise ImportError(
                "DipperParaphraseAttack requires 'torch' and 'transformers'. "
                "Install with: pip install torch transformers"
            )

        if device is None and device_map is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.device_map = device_map

        self.tokenizer = T5Tokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        self.model = T5ForConditionalGeneration.from_pretrained(
            model_name,
            cache_dir=cache_dir,
            device_map=device_map,
            torch_dtype=torch.float16 if device_map is not None else None,
        )
        if device_map is None:
            self.model = self.model.to(device)
        self.model.eval()

    @classmethod
    def _snap_to_step(cls, value: int) -> int:
        """Snap a diversity value to the nearest valid step (multiples of 20)."""
        return min(cls._DIVERSITY_STEPS, key=lambda s: abs(s - value))

    def _split_paragraphs(self, text: str) -> List[str]:
        """Split text on blank lines, falling back to sentence groups."""
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
        if len(paragraphs) > 1:
            return paragraphs

        # No paragraph breaks: group sentences so each chunk is paraphrased
        # with discourse context, as in the official DIPPER implementation.
        import re

        sentences = [
            s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()
        ]
        if len(sentences) <= self.sent_interval:
            return [" ".join(sentences)] if sentences else []
        return [
            " ".join(sentences[i : i + self.sent_interval])
            for i in range(0, len(sentences), self.sent_interval)
        ]

    def _paraphrase_paragraph(self, paragraph: str) -> str:
        """Run DIPPER on a single paragraph."""
        import torch

        input_text = (
            f"{paragraph} <lex_{self.lex_diversity}> "
            f"<order_{self.order_diversity}>"
        )
        batch = self.tokenizer(
            [input_text], return_tensors="pt", truncation=True,
            max_length=self.max_length,
        )
        batch = {k: v.to(self.model.device) for k, v in batch.items()}

        with torch.inference_mode():
            outputs = self.model.generate(
                **batch,
                do_sample=True,
                top_p=0.75,
                top_k=None,
                max_length=self.max_length,
            )
        decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return decoded[0].strip()

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Paraphrase each text with DIPPER."""
        results = []
        for text in texts:
            paragraphs = self._split_paragraphs(text)
            if not paragraphs:
                results.append(text)
                continue
            paraphrased = [self._paraphrase_paragraph(p) for p in paragraphs]
            results.append(" ".join(paraphrased))
        return results


@register_attacker("llm_paraphrase")
class LLMParaphraseAttack(BaseAttacker):
    """Paraphrase attack using any OpenAI-compatible chat API.

    A model-free alternative to DIPPER: asks an LLM to rewrite the text
    while preserving its meaning. Works with OpenAI, Azure, vLLM, or any
    compatible endpoint.

    Args:
        api_key: API key (or set ``OPENAI_API_KEY`` env variable).
        base_url: API base URL for Azure/vLLM/other compatible services.
        model: Model name (e.g., ``"gpt-3.5-turbo"``, ``"gpt-4"``).
        temperature: Sampling temperature (default: 0.7). Higher values
            produce more diverse paraphrases.
        max_tokens: Maximum tokens to generate (default: 1024).
        system_prompt: Instruction given to the model. If ``None``, a
            default paraphrasing instruction is used.

    Example::

        >>> attacker = LLMParaphraseAttack(model="gpt-3.5-turbo")
        >>> attacker.attack(["The quick brown fox jumps over the lazy dog."])
        ["A fast brown fox leaps over an idle dog."]
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are a professional paraphrasing assistant. Rewrite the user's "
        "text with different wording and sentence structure while exactly "
        "preserving its meaning, facts, and approximate length. Output only "
        "the rewritten text, with no explanations or quotation marks."
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 1024,
        system_prompt: Optional[str] = None,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT

        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "LLMParaphraseAttack requires the 'openai' package. "
                "Install with: pip install openai"
            )

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key
        if base_url is not None:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)

    def _paraphrase_one(self, text: str) -> str:
        """Paraphrase a single text via the chat API."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": text},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return response.choices[0].message.content.strip()

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Paraphrase each text with the LLM API."""
        return [self._paraphrase_one(text) for text in texts]


@register_attacker("recursive_paraphrase")
class RecursiveParaphraseAttack(BaseAttacker):
    """Recursively apply a paraphraser multiple times.

    From "Can AI-Generated Text be Reliably Detected?" (Sadasivan et al.,
    arXiv 2303.11156): each recursive paraphrasing round further degrades
    detector performance (e.g., watermark detectors drop from ~97% to
    ~80% TPR after two rounds), at the cost of semantic drift.

    Args:
        base_paraphraser: A ``BaseAttacker`` instance used as the
            paraphraser, or the registry name of one (e.g.,
            ``"dipper_paraphraser"``, ``"llm_paraphrase"``,
            ``"backtranslation_api"``).
        n_rounds: Number of recursive paraphrasing rounds (default: 2).
        **paraphraser_kwargs: Constructor arguments for the base
            paraphraser when it is given as a registry name.

    Example::

        >>> attacker = RecursiveParaphraseAttack(
        ...     base_paraphraser="backtranslation_api",
        ...     n_rounds=2,
        ...     model="gpt-3.5-turbo",
        ... )
        >>> attacked = attacker.attack(["AI-generated text here."])
    """

    def __init__(
        self,
        base_paraphraser: Union[str, BaseAttacker] = "llm_paraphrase",
        n_rounds: int = 2,
        **paraphraser_kwargs,
    ):
        if n_rounds < 1:
            raise ValueError("n_rounds must be >= 1")
        self.n_rounds = n_rounds

        if isinstance(base_paraphraser, str):
            from ..core.registry import load_attack

            self.paraphraser = load_attack(base_paraphraser, **paraphraser_kwargs)
        else:
            # Duck-typing: any object with an ``attack`` method works, so
            # users can plug in custom paraphrasers without subclassing.
            if not callable(getattr(base_paraphraser, "attack", None)):
                raise TypeError(
                    "base_paraphraser must be a registry name or an object "
                    "with a callable 'attack' method"
                )
            if paraphraser_kwargs:
                raise ValueError(
                    "paraphraser_kwargs are only used when base_paraphraser "
                    "is a registry name"
                )
            self.paraphraser = base_paraphraser

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Apply the base paraphraser ``n_rounds`` times."""
        results = list(texts)
        for _ in range(self.n_rounds):
            results = self.paraphraser.attack(results)
        return results
