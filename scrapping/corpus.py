"""Préparation locale, sans collecte ni détection de licence implicite."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Iterator, TextIO
from urllib.parse import urlsplit

from scrapping.pages import Document, extract_page


@contextmanager
def new_corpus(destination: Path) -> Iterator[TextIO]:
    """Ne publier le JSONL qu'après validation complète et fermeture du fichier."""
    if destination.exists():
        raise ValueError(f"{destination} existe déjà")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        path = Path(tmp) / destination.name
        with path.open("x", encoding="utf-8") as output:
            yield output
        path.rename(destination)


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


MENU_LINK = re.compile(r"- (?:\[[^\]]+\]\(https?://[^)]+\)|<https?://[^>]+>)")


def training_text(document: Document, seen_menus: set[tuple[str, str]]) -> str:
    """Ne répéter qu’une fois les listes de navigation identiques du même hôte."""
    if not document.footer:
        return document.content
    host = urlsplit(document.url).netloc
    kept = []
    for block in document.footer.split("\n\n"):
        lines = block.splitlines()
        if len(lines) > 1 and all(MENU_LINK.fullmatch(line) for line in lines):
            key = (host, sha256(block.encode()).hexdigest())
            if key in seen_menus:
                continue
            seen_menus.add(key)
        kept.append(block)
    prefix = document.content.removesuffix(document.footer)
    if not kept:
        return prefix.rstrip().rsplit("\n\n", 1)[0]
    return prefix + "\n\n".join(kept)


def clean_manifest(manifest: Path, destination: Path) -> dict[str, int]:
    """Manifest : path, url, split_group, source, license, retrieved_at.

    split_group doit déjà réunir les versions et quasi-doublons d'une page.
    TODO : proposer ces groupes automatiquement à l'échelle du corpus général.
    """
    counts = {"train": 0, "validation": 0, "test": 0, "duplicates": 0}
    seen: set[str] = set()
    menus: dict[str, set[tuple[str, str]]] = {split: set() for split in ("train", "validation", "test")}
    with new_corpus(destination) as output:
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
                      "source": row["source"], "license": row["license"], "text": training_text(document, menus[split])}
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
        if not seen:
            raise ValueError("Aucune capture dans le manifeste")
    return counts
