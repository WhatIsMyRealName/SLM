"""Mélanger des documents entiers par budget, sans charger leurs textes en RAM."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryFile
import tomllib

from scrapping.corpus import new_corpus, rows
from scrapping.crawler import document_group
from slm.tokenization import LocalCodec


def mix(recipe: str, config: Path, output: Path, *, budget: int, seed: int,
        tokenizer: Path | None = None) -> dict:
    settings = tomllib.loads(config.read_text(encoding="utf-8"))
    weights = settings.get(recipe)
    if not isinstance(weights, dict) or not isinstance(settings.get("files"), dict) or weights.keys() - settings["files"].keys():
        raise ValueError(f"Recette {recipe} ou fichiers manquants dans {config}")
    if budget < 1 or not weights or any(type(w) is not int or w < 1 for w in weights.values()):
        raise ValueError("Budget et poids strictement positifs attendus")
    bpe = recipe == "bpe"
    if bpe != (tokenizer is None):
        raise ValueError("Fournir --tokenizer uniquement pour les mélanges après le BPE")
    codec = LocalCodec(tokenizer) if tokenizer else None
    # Vérifier les partitions sur toutes les sources avant la sélection, même pour le BPE.
    owners: dict[str, str] = {}
    seen: set[str] = set()
    rng = random.Random(seed)
    train: dict[str, list[int]] = {name: [] for name in weights}
    totals: Counter[str] = Counter()
    splits: Counter[str] = Counter()
    duplicates = 0
    with new_corpus(output) as dest, TemporaryFile(dir=output.parent) as spool:
        for name, path in settings["files"].items():
            for record in rows(Path(path)):
                split = record.get("split")
                if split not in {"train", "validation", "test"} or not record.get("split_group"):
                    raise ValueError(f"Lot ou groupe absent dans {path}")
                keys = [record["split_group"]]
                if record.get("url"):
                    keys.append(document_group(record["url"]))
                if "messages" in record:
                    if not bpe and name in weights:
                        raise ValueError("Réserver les dialogues au BPE et au SFT")
                    text = "\n".join(m["python"] if "python" in m else m["content"] for m in record["messages"])
                    keys.extend(document_group(url) for url in record.get("source_urls", []))
                    record = dict(text=text, split_group=record["split_group"], split=split, source=name)
                else:
                    text = record.get("text")
                if not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Document vide dans {path}")
                digest = sha256(text.encode()).hexdigest()
                keys.append(digest)
                if any(owners.setdefault(k, split) != split for k in keys):
                    raise ValueError(f"Fuite entre lots pour {name}, groupe {record['split_group']}")
                if name not in weights or (bpe and split != "train"):
                    continue
                if digest in seen:
                    duplicates += 1
                    continue
                seen.add(digest)
                if split != "train":
                    print(json.dumps(record, ensure_ascii=False), file=dest)
                    splits[split] += 1
                else:
                    # Les textes restent sur disque pendant le mélange.
                    train[name].append(spool.tell())
                    spool.write((json.dumps(record, ensure_ascii=False) + "\n").encode())
        targets = {name: budget * w // sum(weights.values()) for name, w in weights.items()}
        for name, items in train.items():
            if not items:
                raise ValueError(f"Aucun document d’entraînement pour {name}")
            rng.shuffle(items)
        # Intercaler les sources selon leur progression relative, sans répéter les textes.
        active = list(train)
        while active:
            name = min(active, key=lambda n: totals[n] / weights[n])
            items = train[name]
            if not items or totals[name] >= targets[name]:
                active.remove(name)
                continue
            spool.seek(items.pop())
            line = spool.readline().decode()
            text = json.loads(line)["text"]
            size = len(codec.encode_text(text)) + 1 if codec else len(text.encode())
            if bpe and totals[name] + size > targets[name]:
                continue
            dest.write(line)
            totals[name] += size
            splits["train"] += 1
        if not all(totals[n] for n in weights):
            raise ValueError("Budget trop faible pour inclure toutes les sources")
        if not bpe and not splits["validation"]:
            raise ValueError("Aucun document de validation")
    return dict(unit="bytes" if bpe else "tokens", targets=targets, actual=dict(totals),
                deficits={n: targets[n] - totals[n] for n in weights if totals[n] < targets[n]},
                documents=dict(splits), duplicates=duplicates, seed=seed)
