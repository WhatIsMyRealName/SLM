"""Mesure locale à charge synthétique ; ne mesure pas la qualité du modèle."""

from __future__ import annotations

import math
from pathlib import Path
import time

from slm.tokenization import LocalCodec, file_hash
from slm.training import _create_model


def benchmark(checkpoint: Path, tokenizer: Path, prompt: Path, *, lengths: list[int],
              new_tokens: int = 128, threads: int = 12, device: str = "cpu", rope_factor: float = 1.0) -> list[dict]:
    import torch

    if not lengths or min(lengths) < 1 or new_tokens < 2 or threads < 1 or not math.isfinite(rope_factor) or rope_factor < 1:
        raise ValueError("Longueurs, nombre de threads ou facteur RoPE invalides")
    if device != "cpu" and not getattr(torch, device).is_available():
        raise ValueError("Backend indisponible")
    torch.set_num_threads(threads)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["identity"]["data"]["tokenizer_sha256"] != file_hash(tokenizer):
        raise ValueError("Tokenizer incompatible")
    config = dict(state["identity"]["config"]["model"])
    original_context = config["max_position_embeddings"]
    if rope_factor > 1:
        config["rope_scaling"] = {"rope_type": "linear", "factor": float(rope_factor)}
        config["max_position_embeddings"] = int(original_context * rope_factor)
    if max(lengths) + new_tokens > config["max_position_embeddings"]:
        raise ValueError("Prompt + génération dépassent le contexte ; ajuster les longueurs ou --rope-factor")
    model = _create_model(config, state["identity"]["data"]["special_ids"]["<|end_message|>"])
    model.load_state_dict(state["model"])
    del state
    model.to(device).eval()
    codec = LocalCodec(tokenizer)
    base = codec.encode_text(prompt.read_text(encoding="utf-8"))
    if not base:
        raise ValueError("Prompt vide")

    def synchronize():
        if device != "cpu":
            getattr(torch, device).synchronize()

    results = []
    with torch.inference_mode():
        # Échauffement court, hors des mesures.
        model(input_ids=torch.tensor([base[:16]], device=device), use_cache=False, logits_to_keep=1)
        for length in lengths:
            # Répétition contrôlée pour comparer le coût, pas la compréhension longue.
            ids = (base * ((length + len(base) - 1) // len(base)))[:length]
            inputs = torch.tensor([ids], device=device)
            synchronize()
            started = time.perf_counter()
            output = model(input_ids=inputs, use_cache=True, logits_to_keep=1)
            token = output.logits[:, -1:].argmax(dim=-1)
            cache = output.past_key_values
            synchronize()
            prefill_seconds = time.perf_counter() - started
            started = time.perf_counter()
            for _ in range(new_tokens - 1):
                output = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
                token = output.logits[:, -1:].argmax(dim=-1)
                cache = output.past_key_values
            synchronize()
            decoding_seconds = time.perf_counter() - started
            results.append({"prompt_tokens": length, "generated_tokens": new_tokens,
                            "prefill_seconds": prefill_seconds,
                            "decode_tokens_per_second": (new_tokens - 1) / decoding_seconds,
                            "dtype": "float32", "device": device, "threads": threads,
                            "rope_factor": rope_factor, "synthetic_repeated_prompt": True})
            del output, cache
    return results
