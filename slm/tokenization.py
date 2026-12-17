"""BPE local ; les marqueurs sont ajoutés par ID, les données restent ordinaires."""

from __future__ import annotations

from array import array
from hashlib import sha256
import json
import re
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
        digits = "0123456789"
        if len(self.tokenizer.encode(digits, add_special_tokens=False).ids) != len(digits):
            raise ValueError("Tokenizer sans découpage chiffre par chiffre : le réentraîner")

    def encode_text(self, text: str) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if set(ids).intersection(self.special_ids.values()):
            raise ValueError("Un texte ordinaire a produit un identifiant réservé")
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=False)


def train_tokenizer(corpus: Path, destination: Path, *, vocab_size: int = 32768,
                    max_bytes: int = 200_000_000) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if destination.exists():
        raise ValueError("Refus d'écraser un tokenizer existant")
    if not 256 + len(SPECIAL_TOKENS) <= vocab_size <= 65536 or max_bytes < 1:
        raise ValueError("Taille de vocabulaire ou budget d'échantillonnage invalide")

    def texts():
        consumed = 0
        for row in rows(corpus):
            if row["split"] != "train":
                continue
            # L'ordre du corpus doit être mélangé entre sources en amont.
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Texte d’entraînement absent ou vide")
            raw = text.encode("utf-8")[:max_bytes - consumed]
            text = raw.decode("utf-8", errors="ignore")
            if not text:
                break
            consumed += len(raw)
            yield text
            if consumed >= max_bytes:
                break
        if consumed == 0:
            raise ValueError("Aucun texte d'entraînement")

    tokenizer = Tokenizer(models.BPE())
    # Un token par chiffre : même découpage pour tous les nombres et toutes les dates,
    # quelle que soit leur fréquence dans le corpus.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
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
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Document sans texte")
        ids = codec.encode_text(row["text"]) + [codec.special_ids["<|end_message|>"]]
        return ids, [1] * len(ids)
    ids: list[int] = []
    mask: list[int] = []
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("Dialogue sans messages")
    expected = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Message invalide")
        role = message.get("role")
        if role != expected and not (index == 0 and role == "system"):
            raise ValueError(f"Dialogue invalide au message {index + 1}, rôle attendu : {expected}")
        if "call" in message:
            raise ValueError("Ancien format d'appel abandonné : fournir un champ python")
        is_python = "python" in message
        if is_python:
            if role != "assistant" or "content" in message:
                raise ValueError("Un bloc Python appartient uniquement à l'assistant, sans content")
            part = [codec.special_ids["<|assistant|>"]] + encode_python(codec, message["python"])
            part.append(codec.special_ids["<|end_message|>"])
            expected = "tool"
        else:
            if not isinstance(message.get("content"), str) or not message["content"].strip():
                raise ValueError("Message sans contenu")
            part = encode_message(codec, role, message["content"])
            expected = "assistant" if role in {"user", "tool"} else "user"
        ids.extend(part)
        # Le rôle est injecté par l'hôte. Pour Python, end_message est aussi injecté ;
        # pour une réponse, le modèle apprend à produire end_message lui-même.
        if role == "assistant":
            mask.extend([0] + [1] * (len(part) - 1 - int(is_python)) + ([0] if is_python else []))
        else:
            mask.extend([0] * len(part))
    if expected != "user" or len(messages) < 2:
        raise ValueError("Dialogue incomplet, réponse finale attendue")
    return ids, mask


def file_hash(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def document_sizes(codec: LocalCodec, text: str, size: int, length: int) -> list[int]:
    """Conserver les tokens exacts, préférer une coupure avant un titre pour les longues pages."""
    if size <= length:
        return [size]
    from bisect import bisect_right

    offsets = codec.tokenizer.encode(text, add_special_tokens=False).offsets
    starts = [start for start, _ in offsets]
    boundaries = [bisect_right(starts, m.start() - 1) for m in re.finditer(r"(?m)^#{1,6} ", text)]
    parts = []
    pos = 0
    while size - pos > length:
        end = min(pos + length, size - 2)
        i = bisect_right(boundaries, end)
        if i and boundaries[i - 1] - pos >= length // 2:
            end = boundaries[i - 1]
        parts.append(end - pos)
        pos = end
    return [*parts, size - pos]


def prepare_tokens(corpus: Path, tokenizer_path: Path, destination: Path, *, pack_length: int | None = None) -> dict:
    if pack_length is not None and pack_length < 4:
        raise ValueError("Taille de regroupement minimale de quatre tokens")
    codec = LocalCodec(tokenizer_path)
    if codec.tokenizer.get_vocab_size() > 65536:
        raise ValueError("Le format uint16 limite le vocabulaire à 65 536 tokens")
    destination.mkdir(parents=True, exist_ok=False)
    # Un seul parcours du corpus, écritures séquentielles ; pas de corpus entier en RAM.
    from contextlib import ExitStack
    counts = {split: 0 for split in ("train", "validation", "test")}
    pending = dict.fromkeys(counts, 0)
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
            if pack_length and kind == "sft":
                raise ValueError("Les dialogues sont déjà indexés séparément")
            split = row.get("split")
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
            if pack_length:
                if len(ids) < 2:
                    raise ValueError("Document vide")
                for size in document_sizes(codec, row["text"], len(ids), pack_length):
                    if pending[split] + size > pack_length:
                        start = counts[split] - pending[split]
                        outputs[split][2].write(struct.pack("<QQ", start, pending[split]))
                        pending[split] = 0
                    pending[split] += size
                    counts[split] += size
            else:
                outputs[split][2].write(struct.pack("<QQ", counts[split], len(ids)))
                counts[split] += len(ids)
        if kind is None:
            raise ValueError("Corpus vide")
        for split, size in pending.items():
            if size:
                outputs[split][2].write(struct.pack("<QQ", counts[split] - size, size))
    metadata = {"counts": counts, "vocab_size": codec.tokenizer.get_vocab_size(),
                "special_ids": codec.special_ids, "tokenizer_sha256": file_hash(tokenizer_path),
                "corpus_sha256": file_hash(corpus), "format": "uint16-le+uint8-mask", "kind": kind,
                "files": {path.name: file_hash(path) for path in sorted(destination.iterdir())}}
    if pack_length:
        metadata["pack_length"] = pack_length
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
