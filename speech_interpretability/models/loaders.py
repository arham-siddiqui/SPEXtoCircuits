from __future__ import annotations

from dataclasses import dataclass


MODEL_REGISTRY = {
    "hubert-base": "facebook/hubert-base-ls960",
    "wav2vec2-base": "facebook/wav2vec2-base-960h",
    "wavlm-base": "microsoft/wavlm-base",
}


@dataclass
class SpeechModelBundle:
    name: str
    model: object
    processor: object
    sample_rate: int
    hidden_size: int
    num_layers: int


def load_speech_model(model_name: str, device: str = "cpu") -> SpeechModelBundle:
    """Load a Hugging Face speech SSL model with hidden-state output enabled."""

    try:
        from transformers import AutoModel, AutoProcessor
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "transformers is required for real HuBERT/Wav2Vec extraction. "
            "Install with `python3 -m pip install -e .`."
        ) from exc

    hf_name = MODEL_REGISTRY.get(model_name, model_name)
    processor = AutoProcessor.from_pretrained(hf_name)
    model = AutoModel.from_pretrained(hf_name, output_hidden_states=True).to(device).eval()
    config = model.config
    return SpeechModelBundle(
        name=hf_name,
        model=model,
        processor=processor,
        sample_rate=getattr(processor, "sampling_rate", 16_000),
        hidden_size=int(getattr(config, "hidden_size")),
        num_layers=int(getattr(config, "num_hidden_layers")) + 1,
    )
