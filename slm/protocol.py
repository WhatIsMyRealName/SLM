"""Dialogue et blocs Python délimités par leurs identifiants réservés."""

from __future__ import annotations

from typing import Protocol, Sequence


SPECIAL_TOKENS = (
    "<|system|>", "<|user|>", "<|assistant|>", "<|end_message|>",
    "<|python|>", "<|end_python|>", "<|tool_result|>", "<|end_tool_result|>",
)


class Codec(Protocol):
    special_ids: dict[str, int]

    def encode_text(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


def allowed_markers(codec: Codec, generated: Sequence[int], *, scripts_left: bool = True) -> set[int]:
    """Marqueurs permis ; les tokens ordinaires restent permis avant la fin.

    Le token Python n'est permis qu'au début du message. Une réponse ordinaire
    se termine par end_message ; un bloc Python par end_python, puis l'hôte
    ajoute end_message. L'adaptateur doit masquer les autres IDs réservés.
    """
    ids = codec.special_ids
    if not generated:
        return {ids["<|end_message|>"]} | ({ids["<|python|>"]} if scripts_left else set())
    end = ids["<|end_python|>"] if generated[0] == ids["<|python|>"] else ids["<|end_message|>"]
    return set() if end in generated else {end}


def parse_python(codec: Codec, generated: Sequence[int]) -> str:
    if len(generated) < 3 or generated[0] != codec.special_ids["<|python|>"] or generated[-1] != codec.special_ids["<|end_python|>"]:
        raise ValueError("Bloc Python incomplet : aucune exécution")
    if set(generated[1:-1]).intersection(codec.special_ids.values()):
        raise ValueError("Token réservé interdit dans le code")
    code = codec.decode(generated[1:-1])
    if not code.strip():
        raise ValueError("Bloc Python vide")
    return code


def encode_python(codec: Codec, code: str) -> list[int]:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Bloc Python vide")
    return [codec.special_ids["<|python|>"]] + codec.encode_text(code) + [codec.special_ids["<|end_python|>"]]


def encode_message(codec: Codec, role: str, text: str) -> list[int]:
    if role == "tool":
        start, end = "<|tool_result|>", "<|end_tool_result|>"
    elif role in {"system", "user", "assistant"}:
        start, end = f"<|{role}|>", "<|end_message|>"
    else:
        raise ValueError("Rôle inconnu")
    return [codec.special_ids[start]] + codec.encode_text(text) + [codec.special_ids[end]]
