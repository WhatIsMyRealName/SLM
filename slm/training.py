"""Pilote PyTorch mono-processus, données locales, sauvegardes aux frontières de pas.

Aucun téléchargement de modèle : LlamaForCausalLM est initialisé depuis sa config.
Le réseau n'est pas utilisé par ce module.
"""

from __future__ import annotations

from array import array
from contextlib import nullcontext
import json
import math
import mmap
from pathlib import Path
import random
import signal
import struct
import sys
import time
import tomllib
from typing import TYPE_CHECKING

from slm.tokenization import file_hash

if TYPE_CHECKING:
    from transformers import LlamaForCausalLM


def _create_model(config: dict, end_message_id: int) -> LlamaForCausalLM:
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(LlamaConfig(**{**config, "pad_token_id": None,
                                          "eos_token_id": end_message_id, "bos_token_id": None}))
    model.set_attn_implementation("sdpa")
    return model


def learning_rate(tokens: int, config: dict) -> float:
    budget = config["token_budget"]
    warmup = max(1, int(budget * config["warmup_fraction"]))
    peak, minimum = config["learning_rate"], config["min_learning_rate"]
    if tokens < warmup:
        return peak * (tokens + 1) / warmup
    progress = min(1.0, (tokens - warmup) / max(1, budget - warmup))
    return minimum + (peak - minimum) * (1 + math.cos(math.pi * progress)) / 2


class TokenData:
    def __init__(self, directory: Path, split: str, length: int, kind: str):
        self.file = (directory / f"{split}.bin").open("rb")
        self.mask_file = (directory / f"{split}.mask").open("rb")
        if self.file.seek(0, 2) == 0:
            self.file.close()
            self.mask_file.close()
            raise ValueError(f"Lot {split} vide")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.masks = mmap.mmap(self.mask_file.fileno(), 0, access=mmap.ACCESS_READ)
        self.length = length
        self.kind = kind
        self.records: list[tuple[int, int]] = []
        if kind == "sft":
            self.records = list(struct.iter_unpack("<QQ", (directory / f"{split}.idx").read_bytes()))
            if any(size < 2 or size > length for _, size in self.records):
                self.close()
                raise ValueError("Dialogue SFT trop court ou dépassant la séquence ; aucun découpage silencieux")
        self.count = len(self.records) if kind == "sft" else (len(self.data) // 2) // length
        if not self.count:
            self.close()
            raise ValueError(f"Lot {split} trop petit pour une séquence de {length} tokens")

    def sample(self, index: int) -> tuple[list[int], list[int]]:
        start, size = self.records[index] if self.kind == "sft" else (index * self.length, self.length)
        values = array("H")
        values.frombytes(self.data[start * 2:(start + size) * 2])
        if sys.byteorder != "little":
            values.byteswap()
        ids = list(values)
        mask = self.masks[start:start + size]
        labels = [token if keep else -100 for token, keep in zip(ids, mask, strict=True)]
        if not any(label != -100 for label in labels[1:]):
            raise ValueError("Séquence sans cible supervisée")
        return ids, labels

    def close(self):
        self.data.close()
        self.masks.close()
        self.file.close()
        self.mask_file.close()


def save_checkpoint(path: Path, payload: dict) -> None:
    import os
    import torch

    temporary = path.with_suffix(".tmp")
    try:
        with temporary.open("wb") as output:
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def train(config_path: Path, data_path: Path, output: Path, *, device: str = "cpu",
          resume: Path | None = None, initialize: Path | None = None, max_steps: int | None = None) -> dict:
    import torch
    import transformers

    config = tomllib.loads(config_path.read_text(encoding="utf-8"))
    settings = config["training"]
    model_config = dict(config["model"])
    metadata = json.loads((data_path / "metadata.json").read_text(encoding="utf-8"))
    for name, digest in metadata["files"].items():
        if file_hash(data_path / name) != digest:
            raise ValueError(f"Données modifiées : {name}")
    if resume and initialize:
        raise ValueError("Choisir reprise exacte ou initialisation d'une nouvelle expérience")
    if device not in {"cpu", "cuda", "xpu"}:
        raise ValueError("Backend attendu : cpu, cuda ou xpu")
    if device != "cpu" and not getattr(torch, device).is_available():
        raise ValueError(f"Backend {device} indisponible")
    length = settings["sequence_length"]
    if length < 2 or length > model_config["max_position_embeddings"]:
        raise ValueError("Longueur de séquence hors de la configuration du modèle")
    if settings["tokens_per_step"] < length or settings["tokens_per_step"] % length:
        raise ValueError("tokens_per_step doit être un multiple positif de sequence_length")
    if settings["token_budget"] < 1 or settings["checkpoint_seconds"] <= 0 or settings["eval_every_steps"] < 1:
        raise ValueError("Budget et fréquences doivent être positifs")
    if settings["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Précision inconnue")
    if device == "cpu" and settings["dtype"] != "float32":
        raise ValueError("Le pilote CPU utilise float32 ; tester les autres précisions séparément")
    if metadata["vocab_size"] > model_config["vocab_size"]:
        raise ValueError("Vocabulaire du modèle trop petit")
    torch.set_num_threads(settings["threads"])
    random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    dtype = getattr(torch, settings["dtype"])
    special = metadata["special_ids"]
    model_config["use_cache"] = False
    model = _create_model(model_config, special["<|end_message|>"])
    model.to(device)
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    decay = [parameter for parameter in model.parameters() if parameter.requires_grad and parameter.ndim >= 2]
    no_decay = [parameter for parameter in model.parameters() if parameter.requires_grad and parameter.ndim < 2]
    optimizer = torch.optim.AdamW([
        {"params": decay, "weight_decay": settings["weight_decay"]},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=settings["learning_rate"], betas=(settings["beta1"], settings["beta2"]), eps=settings["eps"])
    scaler = torch.amp.GradScaler(device, enabled=device != "cpu" and dtype == torch.float16)
    train_data = TokenData(data_path, "train", length, metadata["kind"])
    try:
        validation = TokenData(data_path, "validation", length, metadata["kind"])
    except Exception:
        train_data.close()
        raise
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("step-*.pt")) and resume is None:
        train_data.close()
        validation.close()
        raise ValueError("Répertoire d'expérience non vide : utiliser --resume ou un nouveau répertoire")
    rng = random.Random(settings["seed"])
    order = list(range(train_data.count))
    rng.shuffle(order)
    cursor, step, tokens, best = 0, 0, 0, float("inf")
    identity = {"config": config, "data": metadata,
                "code": {f"{package}/{path.name}": file_hash(path)
                         for package in ("slm", "scrapping")
                         for path in sorted((Path(__file__).parent.parent / package).glob("*.py"))}}
    if resume or initialize:
        # Fichiers locaux générés par ce projet uniquement : torch.load utilise pickle.
        state = torch.load(resume or initialize, map_location="cpu", weights_only=False)
        if state["identity"]["data"]["tokenizer_sha256"] != metadata["tokenizer_sha256"]:
            raise ValueError("Tokenizer incompatible avec la sauvegarde")
        previous_model = state["identity"]["config"]["model"]
        positional_fields = {"max_position_embeddings", "rope_theta", "rope_scaling"}
        if ({key: value for key, value in previous_model.items() if key not in positional_fields}
                != {key: value for key, value in config["model"].items() if key not in positional_fields}):
            raise ValueError("Architecture incompatible avec la sauvegarde")
        model.load_state_dict(state["model"])
        if resume:
            if state["identity"] != identity:
                raise ValueError("Reprise exacte : configuration ou données différentes")
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            order, cursor = state["order"], state["cursor"]
            step, tokens, best = state["step"], state["scheduler"]["tokens"], state["best"]
            rng.setstate(state["sampler_rng"])
            random.setstate(state["python_rng"])
            torch.set_rng_state(state["torch_rng"])
            saved_device = state["device"]
            if device != "cpu" and device == saved_device:
                getattr(torch, device).set_rng_state_all(state["accelerator_rng"])
        del state
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}

    def autocast():
        return nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)

    def loss_for(data: TokenData, index: int):
        ids, labels = data.sample(index)
        inputs = torch.tensor([ids], device=device)
        targets = torch.tensor([labels], device=device)
        with autocast():
            loss = model(input_ids=inputs, labels=targets).loss
        return loss, len(ids), sum(label != -100 for label in labels[1:])

    def evaluate() -> float:
        model.eval()
        weighted_loss, targets = 0.0, 0
        with torch.no_grad():
            batches = min(settings["eval_batches"], validation.count)
            if batches < 1:
                raise ValueError("Nombre de lots de validation nul")
            for index in range(batches):
                loss, _, count = loss_for(validation, index * validation.count // batches)
                weighted_loss += loss.item() * count
                targets += count
        model.train()
        return weighted_loss / targets

    def checkpoint(is_best: bool = False):
        payload = {
            "identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(), "scheduler": {"tokens": tokens}, "step": step,
            "best": best, "order": order, "cursor": cursor, "sampler_rng": rng.getstate(),
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(), "device": device,
            "accelerator_rng": getattr(torch, device).get_rng_state_all() if device != "cpu" else None,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "code_sha256": file_hash(Path(__file__))},
        }
        path = output / f"step-{step:09d}.pt"
        save_checkpoint(path, payload)
        if is_best:
            save_checkpoint(output / "best.pt", payload)
        # Ne supprimer d'anciens fichiers qu'après une nouvelle sauvegarde complète.
        for old in sorted(output.glob("step-*.pt"))[:-2]:
            old.unlink()

    accumulated = settings["tokens_per_step"] // length
    last_save = time.monotonic()
    started = time.monotonic()
    initial_tokens = tokens
    model.train()
    try:
        while tokens < settings["token_budget"] and not stopping and (max_steps is None or step < max_steps):
            optimizer.zero_grad(set_to_none=True)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate(tokens, settings)
            # Normaliser par le nombre total de cibles pour les dialogues de tailles différentes.
            selected: list[int] = []
            counts: list[int] = []
            for _ in range(accumulated):
                if cursor == len(order):
                    rng.shuffle(order)
                    cursor = 0
                index = order[cursor]
                cursor += 1
                selected.append(index)
                _, labels = train_data.sample(index)
                counts.append(sum(label != -100 for label in labels[1:]))
            total_targets = sum(counts)
            step_tokens, weighted_loss = 0, 0.0
            for index, count in zip(selected, counts, strict=True):
                loss, size, _ = loss_for(train_data, index)
                if not torch.isfinite(loss):
                    raise ValueError("Perte non finie ; reprendre la dernière sauvegarde valide")
                scaler.scale(loss * count / total_targets).backward()
                step_tokens += size
                weighted_loss += loss.item() * count / total_targets
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            tokens += step_tokens
            record = {"step": step, "tokens": tokens, "train_loss": weighted_loss,
                      "gradient_norm": float(norm), "learning_rate": optimizer.param_groups[0]["lr"],
                      "tokens_per_second": (tokens - initial_tokens) / max(1e-6, time.monotonic() - started)}
            improved = False
            if step % settings["eval_every_steps"] == 0:
                record["validation_loss"] = evaluate()
                improved = record["validation_loss"] < best
                best = min(best, record["validation_loss"])
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if improved or stopping or time.monotonic() - last_save >= settings["checkpoint_seconds"]:
                checkpoint(improved)
                last_save = time.monotonic()
        checkpoint()
        return {"step": step, "tokens": tokens, "stopped": stopping}
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        train_data.close()
        validation.close()
