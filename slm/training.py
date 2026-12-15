"""Pilote PyTorch mono-processus, données locales, sauvegardes aux frontières de pas.

Aucun téléchargement de modèle : LlamaForCausalLM est initialisé depuis sa config.
Le réseau n'est pas utilisé par ce module.
"""

from __future__ import annotations

from array import array
from contextlib import ExitStack, closing, nullcontext
import json
import math
import mmap
from pathlib import Path
import random
import shutil
import signal
import struct
import sys
import time
import tomllib
from typing import TYPE_CHECKING
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

from slm.metrics import Timing, prepare_run, validation_metrics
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
        size_bytes = self.file.seek(0, 2)
        if not size_bytes or size_bytes != 2 * self.mask_file.seek(0, 2):
            self.file.close()
            self.mask_file.close()
            raise ValueError(f"Lot {split} vide ou masque incohérent")
        self.data = mmap.mmap(self.file.fileno(), 0, access=mmap.ACCESS_READ)
        self.masks = mmap.mmap(self.mask_file.fileno(), 0, access=mmap.ACCESS_READ)
        self.length = length
        self.kind = kind
        self.records: list[tuple[int, int]] = []
        if kind in {"sft", "packed"}:
            offset = 0
            try:
                raw = (directory / f"{split}.idx").read_bytes()
                if len(raw) % 16:
                    raise ValueError("Index de séquences tronqué")
                for start, size in struct.iter_unpack("<QQ", raw):
                    if size < 2 or size > length:
                        raise ValueError("Dialogue SFT ou bloc trop court ou dépassant la séquence")
                    if start != offset or start + size > len(self.masks):
                        raise ValueError("Index de séquences incohérent")
                    if 1 not in self.masks[start + 1:start + size]:
                        raise ValueError("Séquence indexée sans cible supervisée")
                    self.records.append((start, size))
                    offset += size
                if offset != len(self.masks):
                    raise ValueError("Index de séquences incomplet")
            except Exception:
                self.close()
                raise
        self.count = len(self.records) if kind in {"sft", "packed"} else (len(self.data) // 2) // length
        if not self.count:
            self.close()
            raise ValueError(f"Lot {split} trop petit pour une séquence de {length} tokens")

    def sample(self, index: int) -> tuple[list[int], list[int]]:
        start, size = self.records[index] if self.kind in {"sft", "packed"} else (index * self.length, self.length)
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

    config_bytes = config_path.read_bytes()
    config = tomllib.loads(config_bytes.decode())
    settings = config["training"]
    model_config = dict(config["model"])
    metadata = json.loads((data_path / "metadata.json").read_text(encoding="utf-8"))
    if resume and initialize:
        raise ValueError("Choisir reprise exacte ou initialisation d'une nouvelle expérience")
    if device not in {"cpu", "cuda", "xpu"}:
        raise ValueError("Backend attendu : cpu, cuda ou xpu")
    if device != "cpu" and not getattr(torch, device).is_available():
        raise ValueError(f"Backend {device} indisponible")
    length = settings["sequence_length"]
    if type(length) is not int or length < 2 or length > model_config["max_position_embeddings"]:
        raise ValueError("Longueur de séquence hors de la configuration du modèle")
    if (type(settings["tokens_per_step"]) is not int or settings["tokens_per_step"] < length
            or settings["tokens_per_step"] % length):
        raise ValueError("tokens_per_step doit être un multiple positif de sequence_length")
    phase = settings.get("phase")
    if phase not in ("pretrain", "sft") or phase != metadata["kind"]:
        raise ValueError("Phase absente ou incompatible avec les données")
    sft = phase == "sft"
    if sft and not (resume or initialize):
        raise ValueError("SFT : fournir --initialize ou --resume")
    budget_key, excluded = ("epochs", "token_budget") if sft else ("token_budget", "epochs")
    if excluded in settings or any(type(settings.get(k)) is not int or settings[k] < 1
                                   for k in (budget_key, "eval_every_steps", "eval_batches", "threads")):
        raise ValueError(f"Vérifier {budget_key} et les fréquences, retirer {excluded}")
    for key in ("learning_rate", "min_learning_rate", "warmup_fraction", "gradient_clip",
                "checkpoint_seconds", "eps", "weight_decay", "beta1", "beta2"):
        if type(settings.get(key)) not in (float, int) or not math.isfinite(settings[key]):
            raise ValueError(f"Paramètre numérique absent ou non fini : {key}")
    if settings["gradient_clip"] <= 0:
        raise ValueError("gradient_clip doit être strictement positif")
    if not 0 <= settings["warmup_fraction"] < 1 or not 0 <= settings["min_learning_rate"] <= settings["learning_rate"]:
        raise ValueError("Calendrier d'apprentissage invalide")
    if settings["checkpoint_seconds"] <= 0 or (max_steps is not None and max_steps < 1):
        raise ValueError("Budget et fréquences doivent être positifs")
    if settings["dtype"] not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Précision inconnue")
    if device == "cpu" and settings["dtype"] != "float32":
        raise ValueError("Le pilote CPU utilise float32 ; tester les autres précisions séparément")
    if metadata["vocab_size"] > model_config["vocab_size"]:
        raise ValueError("Vocabulaire du modèle trop petit")
    if resume is None and output.exists() and any(output.iterdir()):
        raise ValueError("Répertoire d'expérience non vide : utiliser --resume ou un nouveau répertoire")
    required = {f"{split}.{ext}" for split in ("train", "validation") for ext in ("bin", "mask", "idx")}
    if not required.issubset(metadata["files"]):
        raise ValueError("Empreintes des données incomplètes")
    for name, digest in metadata["files"].items():
        if file_hash(data_path / name) != digest:
            raise ValueError(f"Données modifiées : {name}")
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
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        layout = phase
        if "pack_length" in metadata:
            if sft or metadata["pack_length"] != length:
                raise ValueError("La longueur de regroupement doit correspondre à la séquence de préentraînement")
            layout = "packed"
        train_data = stack.enter_context(closing(TokenData(data_path, "train", length, layout)))
        validation = stack.enter_context(closing(TokenData(data_path, "validation", length, layout)))
        budget = len(train_data.masks) * settings["epochs"] if sft else settings["token_budget"]
        schedule = {**settings, "token_budget": budget}
        epoch, supervised = 1, 0
        run_id = uuid4().hex
        elapsed = 0.0
        recent: list[tuple[int, float]] = []
        best_step = 0
        origin = str(initialize) if initialize else None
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
            checkpoint_path = resume or initialize
            try:
                with ZipFile(checkpoint_path) as archive:
                    if archive.testzip() is not None:
                        raise ValueError("Sauvegarde corrompue")
            except BadZipFile as exc:
                raise ValueError("Sauvegarde tronquée ou invalide") from exc
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if any(state["identity"]["data"][key] != metadata[key]
                   for key in ("tokenizer_sha256", "special_ids", "vocab_size")):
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
                epoch, supervised, origin = state["epoch"], state["supervised_tokens"], state["origin"]
                elapsed, recent = state["elapsed_seconds"], state["recent"]
                run_id, best_step = state["run_id"], state["best_step"]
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
        prepare_run(output, config_bytes, identity, model, device, train_data.count, budget, origin, run_id, step)
        if resume:
            # Une reprise antérieure ne doit pas laisser de sauvegardes futures actives.
            for path in output.glob("step-*.pt"):
                if int(path.stem[5:]) > step:
                    path.rename(output / f"abandoned-{uuid4().hex}-{path.name}")
            best_path = output / "best.pt"
            if best_path.exists():
                previous_best = torch.load(best_path, map_location="meta", weights_only=False)["step"]
                if previous_best != best_step:
                    best_path.rename(output / f"abandoned-{uuid4().hex}-best.pt")
            if best_step and not best_path.exists():
                source = output / f"step-{best_step:09d}.pt"
                if source.exists() or step == best_step:
                    temporary = best_path.with_suffix(".tmp")
                    try:
                        shutil.copyfile(source if source.exists() else resume, temporary)
                        temporary.replace(best_path)
                    finally:
                        temporary.unlink(missing_ok=True)
                else:
                    print("Meilleur checkpoint historique absent, prochaine validation comme référence", file=sys.stderr)
                    best, best_step = float("inf"), 0
        stopping = False

        def request_stop(signum, frame):
            nonlocal stopping
            stopping = True

        previous = {sig: signal.signal(sig, request_stop) for sig in (signal.SIGINT, signal.SIGTERM)}

        def autocast():
            return nullcontext() if dtype == torch.float32 else torch.autocast(device_type=device, dtype=dtype)

        def loss_for(ids: list[int], labels: list[int]):
            inputs = torch.tensor([ids], device=device)
            targets = torch.tensor([labels], device=device)
            with autocast():
                loss = model(input_ids=inputs, labels=targets).loss
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie, reprendre la dernière sauvegarde valide")
            return loss

        def evaluate() -> float:
            model.eval()
            weighted_loss, targets = 0.0, 0
            with torch.no_grad():
                batches = min(settings["eval_batches"], validation.count)
                for index in range(batches):
                    ids, labels = validation.sample(index * validation.count // batches)
                    loss = loss_for(ids, labels)
                    count = sum(label != -100 for label in labels[1:])
                    weighted_loss += loss.item() * count
                    targets += count
            model.train()
            return weighted_loss / targets

        def checkpoint(is_best: bool = False):
            payload = {
                "run_id": run_id, "elapsed_seconds": elapsed, "recent": list(timing.recent), "best_step": best_step,
                "phase": phase, "epoch": epoch, "supervised_tokens": supervised, "origin": origin,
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
        timing = Timing(elapsed, recent)
        saved_step = -1
        model.train()
        try:
            while tokens < budget and not stopping and (max_steps is None or step < max_steps):
                started = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate(tokens, schedule)
                # Normaliser par le nombre total de cibles pour les dialogues de tailles différentes.
                selected: list[tuple[list[int], list[int]]] = []
                counts: list[int] = []
                for _ in range(accumulated):
                    if cursor == len(order):
                        epoch += 1
                        rng.shuffle(order)
                        cursor = 0
                    ids, labels = train_data.sample(order[cursor])
                    cursor += 1
                    selected.append((ids, labels))
                    counts.append(sum(label != -100 for label in labels[1:]))
                    if sft and cursor == len(order):
                        break
                total_targets = sum(counts)
                step_tokens, weighted_loss = 0, 0.0
                for (ids, labels), count in zip(selected, counts, strict=True):
                    loss = loss_for(ids, labels)
                    scaler.scale(loss * count / total_targets).backward()
                    step_tokens += len(ids)
                    weighted_loss += loss.item() * count / total_targets
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["gradient_clip"], error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
                step += 1
                tokens += step_tokens
                supervised += total_targets
                gradient_norm = float(norm)
                compute = time.monotonic() - started
                record = {"epoch": epoch, "supervised_tokens": supervised, "step": step,
                          "tokens": tokens, "train_loss": weighted_loss, "gradient_norm": gradient_norm,
                          "learning_rate": optimizer.param_groups[0]["lr"]}
                if sft:
                    record["dialogues"] = (epoch - 1) * train_data.count + cursor
                improved = False
                if step % settings["eval_every_steps"] == 0 or tokens >= budget:
                    validation_loss = evaluate()
                    record.update(validation_metrics(validation_loss, device))
                    if validation_loss < best:
                        best, best_step, improved = validation_loss, step, True
                record.update(timing.record(tokens, step_tokens, budget, compute))
                elapsed = record["elapsed_seconds"]
                line = json.dumps(record, allow_nan=False)
                with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(line + "\n")
                print(line, flush=True)
                if improved or stopping or time.monotonic() - last_save >= settings["checkpoint_seconds"]:
                    checkpoint(improved)
                    saved_step = step
                    last_save = time.monotonic()
            if step != saved_step:
                checkpoint()
            return {"step": step, "tokens": tokens, "stopped": stopping}
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
