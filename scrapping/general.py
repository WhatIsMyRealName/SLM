"""Importer une tranche du Dataset Viewer ou de son équivalent JSONL hors ligne."""

from datetime import datetime, timezone
from hashlib import sha256
from http.client import HTTPException
import json
import math
from pathlib import Path
import time
import unicodedata
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from scrapping.corpus import new_corpus, rows, split_for
from scrapping.crawler import USER_AGENT, document_group, normalize_url, write_atomic

DATASETS = {
    "fineweb": ("HuggingFaceFW/fineweb-2", "fra_Latn"),
    "wikipedia": ("wikimedia/wikipedia", "20231101.fr"),
}


def fetch_batch(dataset: str, config: str, offset: int, length: int, timeout: float) -> dict:
    query = urlencode(dict(dataset=dataset, config=config, split="train", offset=offset, length=length))
    request = Request("https://datasets-server.huggingface.co/rows?" + query,
                      headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=timeout) as response:
                payload = json.load(response)
                if not isinstance(payload, dict):
                    raise ValueError("Réponse du Dataset Viewer invalide")
                payload["revision"] = response.headers.get("X-Revision")
                return payload
        except HTTPError as exc:
            exc.close()
            if exc.code not in {408, 429, 500, 502, 503, 504} or attempt == 2:
                raise
            delay = exc.headers.get("Retry-After", "")
            time.sleep(int(delay) if delay.isdigit() else 2 ** (attempt + 1))
        except (HTTPException, OSError) as exc:
            if attempt == 2:
                raise OSError(f"Lecture interrompue à la ligne {offset}") from exc
            time.sleep(2 ** attempt)
    raise AssertionError


def collect(source: str, output: Path, *, limit: int, offset: int = 0, timeout: float = 30,
            local: Path | None = None) -> dict:
    """Chaque lot complet est réutilisable après interruption, sans réécrire le corpus final."""
    if limit <= 0 or offset < 0 or timeout <= 0 or not math.isfinite(timeout):
        raise ValueError("Nombre de lignes, position ou délai invalide")
    dataset, config = DATASETS[source]
    output.mkdir(parents=True, exist_ok=True)
    target = output / "corpus.jsonl"
    if target.exists():
        raise ValueError(f"{target} existe déjà, choisir un autre dossier")
    identity = {"dataset": dataset, "config": config, "offset": offset, "limit": limit,
                "local": str(local.resolve()) if local else None}
    plan = output / "collection.json"
    if plan.exists() and json.loads(plan.read_text()) != identity:
        raise ValueError("Paramètres de reprise différents")
    if local and not local.is_file():
        raise ValueError(f"Export local introuvable : {local}")
    write_atomic(plan, json.dumps(identity, indent=2))
    seen: set[str] = set()
    counts = dict(train=0, validation=0, test=0, rejected=0, duplicates=0)
    revision = None
    with new_corpus(target) as dest:
        def add(row: dict, index: int, stamp: str) -> None:
            raw = row.get("text")
            if not isinstance(raw, str) or not raw.strip() or not isinstance(row.get("url"), str):
                counts["rejected"] += 1
                return
            try:
                url = normalize_url(row["url"])
            except ValueError:
                counts["rejected"] += 1
                return
            text = unicodedata.normalize("NFC", raw.replace("\r\n", "\n").replace("\r", "\n")).strip()
            digest = sha256(text.encode()).hexdigest()
            if digest in seen:
                counts["duplicates"] += 1
                return
            seen.add(digest)
            group = document_group(url)
            split = split_for(group)
            record = dict(id=str(row.get("id", index)), title=row.get("title", ""), url=url, text=text,
                          source=source, dataset=dataset, config=config, revision=revision, row=index,
                          license="unknown", retrieved_at=stamp, content_hash=digest, split_group=group, split=split)
            print(json.dumps(record, ensure_ascii=False), file=dest)
            counts[split] += 1

        if local:
            stamp = datetime.fromtimestamp(local.stat().st_mtime, timezone.utc).isoformat()
            for index, row in enumerate(rows(local)):
                if index >= offset:
                    add(row, index, stamp)
                if index + 1 >= offset + limit:
                    break
        else:
            start = offset
            while start < offset + limit:
                length = min(100, offset + limit - start)
                cache = output / f"batch-{start:012}.json"
                if cache.exists():
                    batch = json.loads(cache.read_text(encoding="utf-8"))
                else:
                    batch = fetch_batch(dataset, config, start, length, timeout)
                    batch["retrieved_at"] = datetime.now(timezone.utc).isoformat()
                    time.sleep(0.5)
                entries = batch.get("rows")
                if not isinstance(entries, list) or not 0 < len(entries) <= length:
                    raise ValueError(f"Lot absent ou invalide à la ligne {start}")
                if start == offset:
                    revision = batch.get("revision")
                if revision != batch.get("revision"):
                    raise ValueError("Révision distante modifiée, choisir un nouveau dossier")
                for i, entry in enumerate(entries, start):
                    if not isinstance(entry, dict) or entry.get("row_idx") != i or not isinstance(entry.get("row"), dict):
                        raise ValueError(f"Ligne inattendue à la position {i}")
                    if entry.get("truncated_cells"):
                        counts["rejected"] += 1
                    else:
                        add(entry["row"], i, batch["retrieved_at"])
                if not cache.exists():
                    write_atomic(cache, json.dumps(batch, ensure_ascii=False))
                start += len(entries)
                if start >= batch.get("num_rows_total", offset + limit):
                    break
        if not seen:
            raise ValueError("Aucun document exploitable")
    return counts
