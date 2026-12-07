"""BPE local ; les marqueurs sont ajoutés par ID, les données restent ordinaires."""

from __future__ import annotations

from array import array
from hashlib import sha256
import json
from pathlib import Path
import sys
import struct
from typing import Sequence

from scrapping.corpus import rows
from slm.protocol import SPECIAL_TOKENS, encode_python, encode_message


class LocalCodec:
    def __init__(self, path: Path):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_padding()
        self.tokenizer.no_truncation()
        self.special_ids: dict[str, int] = {}
        for token in SPECIAL_TOKENS:
            token_id = self.tokenizer.token_to_id(token)
            if token_id is None:
                raise ValueError(f"Token réservé absent : {token}")
            self.special_ids[token] = token_id
        # tokenizers 0.22 : True fait passer les chaînes spéciales dans le modèle
        # BPE ordinaire au lieu de les convertir en identifiants réservés.
        self.tokenizer.encode_special_tokens = True

    def encode_text(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if set(ids).intersection(self.special_ids.values()):
            raise ValueError("Un texte ordinaire a produit un identifiant réservé")
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def train_tokenizer(corpus: Path, destination: Path, *, vocab_size: int = 16384,
                    max_bytes: int = 200_000_000) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if destination.exists():
        raise ValueError("Refus d'écraser un tokenizer existant")
    if vocab_size < 256 + len(SPECIAL_TOKENS) or max_bytes < 1:
        raise ValueError("Taille de vocabulaire ou budget d'échantillonnage invalide")

    def texts():
        consumed = 0
        for row in rows(corpus):
            if row["split"] != "train":
                continue
            # L'ordre du corpus doit être mélangé entre sources en amont.
            text = row["text"]
            raw = text.encode("utf-8")[:max_bytes - consumed]
            text = raw.decode("utf-8", errors="ignore")
            consumed += len(raw)
            if text:
                yield text
            if consumed >= max_bytes:
                break
        if consumed == 0:
            raise ValueError("Aucun texte d'entraînement")

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                                  special_tokens=list(SPECIAL_TOKENS),
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tokenizer.train_from_iterator(texts(), trainer=trainer)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination))


def encode_record(codec: LocalCodec, row: dict) -> tuple[list[int], list[int]]:
    """Masque 1 sur les cibles de l'assistant ; zéro sur les autres rôles."""
    if "messages" not in row:
        ids = codec.encode_text(row["text"]) + [codec.special_ids["<|end_message|>"]]
        return ids, [1] * len(ids)
    ids: list[int] = []
    mask: list[int] = []
    for message in row["messages"]:
        role = message["role"]
        if "call" in message:
            raise ValueError("Ancien format d'appel abandonné : fournir un champ python")
        is_python = "python" in message
        if is_python:
            if role != "assistant" or "content" in message:
                raise ValueError("Un bloc Python appartient uniquement à l'assistant, sans content")
            part = [codec.special_ids["<|assistant|>"]] + encode_python(codec, message["python"])
            part.append(codec.special_ids["<|end_message|>"])
        else:
            part = encode_message(codec, role, message["content"])
        ids.extend(part)
        # Le rôle est injecté par l'hôte. Pour Python, end_message est aussi injecté ;
        # pour une réponse, le modèle apprend à produire end_message lui-même.
        if role == "assistant":
            mask.extend([0] + [1] * (len(part) - 1 - int(is_python)) + ([0] if is_python else []))
        else:
            mask.extend([0] * len(part))
    return ids, mask


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_tokens(corpus: Path, tokenizer_path: Path, destination: Path) -> dict:
    codec = LocalCodec(tokenizer_path)
    if codec.tokenizer.get_vocab_size() > 65536:
        raise ValueError("Le format uint16 limite le vocabulaire à 65 536 tokens")
    destination.mkdir(parents=True, exist_ok=False)
    # Un seul parcours du corpus, écritures séquentielles ; pas de corpus entier en RAM.
    from contextlib import ExitStack
    counts = {split: 0 for split in ("train", "validation", "test")}
    kind: str | None = None
    groups: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    with ExitStack() as stack:
        outputs = {split: (stack.enter_context((destination / f"{split}.bin").open("wb")),
                           stack.enter_context((destination / f"{split}.mask").open("wb")),
                           stack.enter_context((destination / f"{split}.idx").open("wb"))) for split in counts}
        for row in rows(corpus):
            row_kind = "sft" if "messages" in row else "pretrain"
            if kind is not None and kind != row_kind:
                raise ValueError("Préparer préentraînement et dialogues SFT dans deux répertoires distincts")
            kind = row_kind
            split = row["split"]
            if split not in outputs:
                raise ValueError("Lot de données inconnu")
            group = row.get("split_group")
            if not isinstance(group, str) or not group:
                raise ValueError("split_group obligatoire avant tokenisation")
            fingerprint = sha256(json.dumps(row.get("messages", row.get("text")), ensure_ascii=False,
                                             sort_keys=True).encode()).hexdigest()
            if groups.get(group, split) != split or fingerprints.get(fingerprint, split) != split:
                raise ValueError("Fuite entre lots : groupe ou contenu partagé")
            groups[group] = split
            fingerprints[fingerprint] = split
            ids, mask = encode_record(codec, row)
            values = array("H", ids)
            if sys.byteorder != "little":
                values.byteswap()
            outputs[split][0].write(values.tobytes())
            outputs[split][1].write(bytes(mask))
            outputs[split][2].write(struct.pack("<QQ", counts[split], len(ids)))
            counts[split] += len(ids)
    metadata = {"counts": counts, "vocab_size": codec.tokenizer.get_vocab_size(),
                "special_ids": codec.special_ids, "tokenizer_sha256": file_hash(tokenizer_path),
                "corpus_sha256": file_hash(corpus), "format": "uint16-le+uint8-mask", "kind": kind,
                "files": {path.name: file_hash(path) for path in sorted(destination.iterdir())}}
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
