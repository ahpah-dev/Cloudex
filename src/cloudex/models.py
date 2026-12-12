"""Strictly local model and tokenizer loading."""

from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def check_config(config):
    if config.model_type not in {"llama", "qwen2", "qwen3"}:
        raise ValueError("Expected a dense Llama, Qwen2 or Qwen3 text model")
    if getattr(config, "use_sliding_window", False) or "sliding_attention" in (
        getattr(config, "layer_types", None) or []
    ):
        raise ValueError("Sliding-window attention is unsupported")
    rope = getattr(config, "rope_scaling", None) or {}
    if rope.get("rope_type", rope.get("type")) in {"dynamic", "longrope"}:
        raise ValueError("Sequence-dependent rotary scaling is incompatible with prefix reuse")


def local_dir(path):
    folder = Path(path).expanduser()
    if not folder.is_dir():
        raise ValueError(f"Local directory does not exist: {folder}")
    return folder.resolve()


def load_local(path, *, device="auto", weights="auto", adapter=None):
    """Return a single-device model and tokenizer without fetching remote files."""
    path = local_dir(path)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda") or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError(f"Unavailable device: {device}")
    if weights not in ("auto", "fp32", "nf4", "int8"):
        raise ValueError(f"Unknown weight format: {weights}")
    config = AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    check_config(config)
    if getattr(config, "quantization_config", None):
        raise ValueError("Use a floating-point checkpoint and choose quantization at load time")
    dtype = torch.float32
    options = {}
    if device == "cuda" and weights != "fp32":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if weights in ("nf4", "int8"):
        if device != "cuda":
            raise ValueError("Weight quantization needs CUDA and cloudex[quant]")
        from transformers import BitsAndBytesConfig

        if weights == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        path,
        config=config,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        device_map={"": device},
        dtype=dtype,
        attn_implementation="sdpa",
        **options,
    )
    if adapter is not None:
        from peft import PeftModel

        folder = local_dir(adapter)
        if not (folder / "adapter_model.safetensors").is_file():
            raise ValueError("Expected adapter_model.safetensors in the adapter directory")
        model = PeftModel.from_pretrained(model, str(folder), local_files_only=True)
    return model.eval(), tokenizer
