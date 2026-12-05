"""Préparation locale, sans collecte ni détection de licence implicite."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Iterator

from scrapping.pages import extract_page


def rows(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError("Objet JSON attendu")
                    yield value
                except (ValueError, TypeError) as error:
                    raise ValueError(f"{path.name}, ligne {number} : {error}") from error


def split_for(group: str) -> str:
    bucket = int(sha256(group.encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 96 else "validation" if bucket < 98 else "test"


def clean_manifest(manifest: Path, destination: Path) -> dict[str, int]:
    """Manifest : path, url, split_group, source, license, retrieved_at.

    split_group doit déjà réunir les versions et quasi-doublons d'une page.
    TODO : proposer ces groupes automatiquement à l'échelle du corpus général.
    """
    counts = {"train": 0, "validation": 0, "test": 0, "duplicates": 0}
    seen: set[str] = set()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as output:
        for row in rows(manifest):
            for key in ("path", "url", "split_group", "source", "license", "retrieved_at"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Métadonnée obligatoire : {key}")
            html = (manifest.parent / row["path"]).read_text(encoding="utf-8")
            document = extract_page(html, row["url"], retrieved_at=row["retrieved_at"])
            if document.content_hash in seen:
                counts["duplicates"] += 1
                continue
            seen.add(document.content_hash)
            split = split_for(row["split_group"])
            record = {**document.to_dict(), "split": split, "split_group": row["split_group"],
                      "source": row["source"], "license": row["license"], "text": document.content}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
    return counts
