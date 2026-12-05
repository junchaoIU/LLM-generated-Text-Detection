"""Back-translation attacks: translate to a pivot language and back.

This module provides three implementations of back-translation attacks:

1. **BackTranslationSeq2Seq**: Uses encoder-decoder translation models
   (e.g., MarianMT, T5) for high-quality translation.

2. **BackTranslationDecoder**: Uses decoder-only LLMs (e.g., GPT, Qwen)
   with translation prompts.

3. **BackTranslationAPI**: Uses OpenAI-compatible APIs for translation.

All three follow the same pattern: source language → pivot language → source
language, which paraphrases the text while preserving its meaning.
"""
from typing import List, Optional, Sequence

from ..core.config import DEFAULT_PROXY_MODEL
from ..core.registry import register_attacker
from .base import BaseAttacker


@register_attacker("backtranslation_seq2seq")
class BackTranslationSeq2Seq(BaseAttacker):
    """Back-translation using Seq2Seq translation models (e.g., MarianMT).

    This approach uses dedicated encoder-decoder translation models, which
    are fast and produce high-quality translations. Requires two models:
    one for source→pivot and one for pivot→source.

    Args:
        src_lang: Source language code (e.g., ``"en"``, ``"zh"``).
        pivot_lang: Pivot language code (e.g., ``"de"``, ``"fr"``, ``"zh"``).
        model_name: Optional model name template. If ``None``, uses
            Helsinki-NLP MarianMT models:
            ``"Helsinki-NLP/opus-mt-{src}-{pivot}"`` and
            ``"Helsinki-NLP/opus-mt-{pivot}-{src}"``.
        device: Device to run on (default: auto-detect CUDA/CPU).
        cache_dir: HuggingFace model cache directory.
        max_length: Maximum sequence length for translation (default: 512).

    Example::

        >>> attacker = BackTranslationSeq2Seq(src_lang="en", pivot_lang="de")
        >>> texts = ["This is a test sentence."]
        >>> attacked = attacker.attack(texts)
        >>> print(attacked[0])
        "This is a test phrase."
    """

    def __init__(
        self,
        src_lang: str = "en",
        pivot_lang: str = "de",
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_length: int = 512,
    ):
        self.src_lang = src_lang
        self.pivot_lang = pivot_lang
        self.max_length = max_length

        # Determine model names
        if model_name is None:
            # Default: Helsinki-NLP MarianMT models
            forward_model_name = f"Helsinki-NLP/opus-mt-{src_lang}-{pivot_lang}"
            backward_model_name = f"Helsinki-NLP/opus-mt-{pivot_lang}-{src_lang}"
        else:
            # Custom model (e.g., "t5-base" for both directions)
            forward_model_name = backward_model_name = model_name

        # Set device
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # Load models and tokenizers
        try:
            from transformers import MarianMTModel, MarianTokenizer
        except ImportError:
            raise ImportError(
                "BackTranslationSeq2Seq requires the 'transformers' package. "
                "Install with: pip install transformers"
            )

        # Load forward model (src -> pivot)
        self.forward_tokenizer = MarianTokenizer.from_pretrained(
            forward_model_name, cache_dir=cache_dir
        )
        self.forward_model = MarianMTModel.from_pretrained(
            forward_model_name, cache_dir=cache_dir
        ).to(self.device)
        self.forward_model.eval()

        # Load backward model (pivot -> src)
        self.backward_tokenizer = MarianTokenizer.from_pretrained(
            backward_model_name, cache_dir=cache_dir
        )
        self.backward_model = MarianMTModel.from_pretrained(
            backward_model_name, cache_dir=cache_dir
        ).to(self.device)
        self.backward_model.eval()

    def _translate(self, texts: Sequence[str], tokenizer, model) -> List[str]:
        """Translate a batch of texts using the given model."""
        import torch

        # Tokenize
        batch = tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        # Generate translation
        with torch.inference_mode():
            translated = model.generate(**batch, max_length=self.max_length)

        # Decode
        return tokenizer.batch_decode(translated, skip_special_tokens=True)

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Translate texts to pivot language and back to source language.

        Args:
            texts: Input texts in the source language.

        Returns:
            Back-translated texts (same length as input).
        """
        # Step 1: source -> pivot
        pivot_texts = self._translate(texts, self.forward_tokenizer, self.forward_model)

        # Step 2: pivot -> source
        back_translated = self._translate(pivot_texts, self.backward_tokenizer, self.backward_model)

        return back_translated


@register_attacker("backtranslation_decoder")
class BackTranslationDecoder(BaseAttacker):
    """Back-translation using decoder-only LLMs (e.g., GPT, Qwen, Llama).

    This approach uses general-purpose decoder-only language models with
    translation prompts. More flexible than Seq2Seq models but may require
    careful prompt engineering.

    Args:
        model_name: HuggingFace model name (default ``"Qwen/Qwen3-4B"``;
            e.g. ``"meta-llama/Llama-3-8B"``).
        src_lang: Source language name (e.g., ``"English"``, ``"Chinese"``).
        pivot_lang: Pivot language name (e.g., ``"German"``, ``"French"``).
        device: Device to run on (default: auto-detect CUDA/CPU).
        cache_dir: HuggingFace model cache directory.
        max_new_tokens: Maximum tokens to generate (default: 512).
        temperature: Sampling temperature (default: 0.7).

    Example::

        >>> attacker = BackTranslationDecoder(
        ...     model_name="Qwen/Qwen3-4B",
        ...     src_lang="English",
        ...     pivot_lang="German",
        ... )
        >>> texts = ["This is a test sentence."]
        >>> attacked = attacker.attack(texts)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_PROXY_MODEL,
        src_lang: str = "English",
        pivot_lang: str = "German",
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
        max_new_tokens: int = 512,
        temperature: float = 0.7,
    ):
        self.model_name = model_name
        self.src_lang = src_lang
        self.pivot_lang = pivot_lang
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

        # Set device
        if device is None:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        # Load model and tokenizer
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError:
            raise ImportError(
                "BackTranslationDecoder requires the 'transformers' package. "
                "Install with: pip install transformers"
            )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, cache_dir=cache_dir, padding_side="left"
        )
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, cache_dir=cache_dir
        ).to(self.device)
        self.model.eval()

    def _translate_with_prompt(
        self, texts: Sequence[str], source_lang: str, target_lang: str
    ) -> List[str]:
        """Translate texts using a decoder LLM with a translation prompt."""
        import torch

        # Construct translation prompts
        prompts = [
            f"Translate the following {source_lang} text to {target_lang}.\n\n"
            f"{source_lang}: {text}\n\n{target_lang}:"
            for text in texts
        ]

        # Tokenize
        batch = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        ).to(self.device)

        # Generate translation
        with torch.inference_mode():
            outputs = self.model.generate(
                **batch,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        # Decode and extract translations
        translations = []
        for i, output in enumerate(outputs):
            # Remove the prompt part
            generated = output[batch.input_ids[i].shape[0]:]
            text = self.tokenizer.decode(generated, skip_special_tokens=True)
            # Clean up (remove extra whitespace, stop at newline if present)
            text = text.strip().split("\n")[0].strip()
            translations.append(text)

        return translations

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Translate texts to pivot language and back to source language.

        Args:
            texts: Input texts in the source language.

        Returns:
            Back-translated texts (same length as input).
        """
        # Step 1: source -> pivot
        pivot_texts = self._translate_with_prompt(texts, self.src_lang, self.pivot_lang)

        # Step 2: pivot -> source
        back_translated = self._translate_with_prompt(
            pivot_texts, self.pivot_lang, self.src_lang
        )

        return back_translated


@register_attacker("backtranslation_api")
class BackTranslationAPI(BaseAttacker):
    """Back-translation using OpenAI-compatible APIs.

    This approach uses external API services (e.g., OpenAI, Azure OpenAI,
    or any OpenAI-compatible endpoint) for translation. No local model
    loading required, but requires API access.

    Args:
        api_key: OpenAI API key (or set ``OPENAI_API_KEY`` env variable).
        base_url: API base URL (default: OpenAI). Set to use Azure or
            other OpenAI-compatible services.
        model: Model name (e.g., ``"gpt-3.5-turbo"``, ``"gpt-4"``).
        src_lang: Source language name (e.g., ``"English"``, ``"Chinese"``).
        pivot_lang: Pivot language name (e.g., ``"German"``, ``"French"``).
        temperature: Sampling temperature (default: 0.7).
        max_tokens: Maximum tokens to generate (default: 512).

    Example::

        >>> attacker = BackTranslationAPI(
        ...     model="gpt-3.5-turbo",
        ...     src_lang="English",
        ...     pivot_lang="German",
        ... )
        >>> texts = ["This is a test sentence."]
        >>> attacked = attacker.attack(texts)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        src_lang: str = "English",
        pivot_lang: str = "German",
        temperature: float = 0.7,
        max_tokens: int = 512,
    ):
        self.model = model
        self.src_lang = src_lang
        self.pivot_lang = pivot_lang
        self.temperature = temperature
        self.max_tokens = max_tokens

        # Initialize OpenAI client
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError(
                "BackTranslationAPI requires the 'openai' package. "
                "Install with: pip install openai"
            )

        client_kwargs = {}
        if api_key is not None:
            client_kwargs["api_key"] = api_key
        if base_url is not None:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)

    def _translate_with_api(
        self, texts: Sequence[str], source_lang: str, target_lang: str
    ) -> List[str]:
        """Translate texts using OpenAI API."""
        translations = []

        for text in texts:
            prompt = (
                f"Translate the following {source_lang} text to {target_lang}. "
                f"Only output the translation, without any explanation.\n\n"
                f"{source_lang}: {text}\n\n{target_lang}:"
            )

            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

            translation = response.choices[0].message.content.strip()
            translations.append(translation)

        return translations

    def attack(self, texts: Sequence[str]) -> List[str]:
        """Translate texts to pivot language and back to source language.

        Args:
            texts: Input texts in the source language.

        Returns:
            Back-translated texts (same length as input).
        """
        # Step 1: source -> pivot
        pivot_texts = self._translate_with_api(texts, self.src_lang, self.pivot_lang)

        # Step 2: pivot -> source
        back_translated = self._translate_with_api(
            pivot_texts, self.pivot_lang, self.src_lang
        )

        return back_translated
