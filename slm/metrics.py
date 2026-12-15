"""Chronométrage et journal local d'une expérience mono-processus."""

from collections import deque
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import resource
import shutil
import sys
import time
from uuid import uuid4


def recover_log(path: Path, step: int) -> None:
    """Archiver la queue abandonnée avant de tronquer, sans charger le journal en mémoire."""
    if not path.exists():
        return
    with path.open("r+b") as log:
        last = 0
        while raw := log.readline():
            if not raw.endswith(b"\n"):
                break
            current = json.loads(raw)["step"]
            if current > step:
                break
            if current <= last:
                raise ValueError("Ordre des pas invalide dans le journal")
            last = current
        else:
            return
        offset = log.tell() - len(raw)
        log.seek(offset)
        with path.with_name(f"metrics-abandoned-{uuid4().hex}.jsonl").open("xb") as archive:
            shutil.copyfileobj(log, archive)
        log.truncate(offset)


def prepare_run(output: Path, config_bytes: bytes, identity: dict, model, device: str,
                count: int, budget: int, origin: str | None, run_id: str, step: int) -> None:
    import torch
    import transformers

    path = output / "metadata.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8"))["run_id"] != run_id:
            raise ValueError("Répertoire associé à une autre expérience")
        recover_log(output / "metrics.jsonl", step)
        return
    if any(output.iterdir()):
        raise ValueError("Répertoire sans métadonnées d'expérience")
    data = identity["data"]
    config = identity["config"]
    metadata = {
        "run_id": run_id, "started": datetime.now(timezone.utc).isoformat(),
        "phase": config["training"]["phase"], "origin": origin, "device": device,
        "hardware": platform.machine() if device == "cpu" else getattr(torch, device).get_device_name(),
        "python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "sequences": count, "budget_tokens": budget, "config": config,
        "files": data["files"], "code": identity["code"], "corpus_sha256": data["corpus_sha256"],
        "tokenizer_sha256": data["tokenizer_sha256"], "counts": data.get("counts", {}),
    }
    (output / "config.toml").write_bytes(config_bytes)
    path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")


class Timing:
    def __init__(self, elapsed: float, recent: list[tuple[int, float]]):
        self.recent = deque(recent, maxlen=20)
        self.last = time.monotonic()
        self.start = self.last - elapsed

    def record(self, tokens: int, step_tokens: int, budget: int, compute: float) -> dict[str, float]:
        now = time.monotonic()
        elapsed = max(now - self.start, 1e-9)
        self.recent.append((step_tokens, now - self.last))
        self.last = now
        result = {
            "progress": min(1.0, tokens / budget), "elapsed_seconds": elapsed,
            "step_seconds": compute, "tokens_per_second": tokens / elapsed,
            "compute_tokens_per_second": step_tokens / max(compute, 1e-9),
        }
        if len(self.recent) >= 5:
            seconds = sum(t for _, t in self.recent)
            result["eta_seconds"] = max(0, budget - tokens) * seconds / sum(n for n, _ in self.recent)
        return result


def validation_metrics(loss: float, device: str) -> dict[str, float | int]:
    import torch

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    values = {"validation_loss": loss, "peak_cpu_memory_bytes": rss if sys.platform == "darwin" else rss * 1024}
    if loss < math.log(sys.float_info.max):
        values["validation_perplexity"] = math.exp(loss)
    if device != "cpu":
        values["peak_device_memory_bytes"] = getattr(torch, device).max_memory_allocated()
    return values
