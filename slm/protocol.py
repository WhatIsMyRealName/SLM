"""Protocole basé sur les identifiants réservés, jamais sur une regex du texte."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence


TOOL_ARITY = {"fetch": 1, "grep": 2, "read": 3, "search": 1}
SPECIAL_TOKENS = (
    "<|pad|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end_message|>",
    "<|fetch|>", "<|grep|>", "<|read|>", "<|search|>", "<|arg_sep|>", "<|end_call|>",
    "<|answer|>", "<|end_answer|>", "<|tool_result|>", "<|end_tool_result|>",
)


class Codec(Protocol):
    special_ids: dict[str, int]

    def encode_text(self, text: str) -> list[int]: ...
    def decode(self, ids: Sequence[int]) -> str: ...


@dataclass(frozen=True)
class Call:
    name: str
    arguments: tuple[str, ...]


def allowed_markers(codec: Codec, generated: Sequence[int], *, calls_left: bool = True) -> set[int]:
    """Marqueurs spéciaux permis au prochain pas ; le texte reste permis après le début.

    Au tout premier pas, seuls ces marqueurs sont permis (aucun token ordinaire).
    L'adaptateur de génération doit masquer tous les autres identifiants spéciaux.
    """
    ids = codec.special_ids
    if not generated:
        return {ids["<|answer|>"]} | ({ids[f"<|{name}|>"] for name in TOOL_ARITY} if calls_left else set())
    if generated[0] == ids["<|answer|>"]:
        return set() if ids["<|end_answer|>"] in generated else {ids["<|end_answer|>"]}
    name = next((name for name in TOOL_ARITY if generated[0] == ids[f"<|{name}|>"]), None)
    if name is None or ids["<|end_call|>"] in generated:
        return set()
    separators = generated.count(ids["<|arg_sep|>"])
    return {ids["<|arg_sep|>"]} if separators < TOOL_ARITY[name] - 1 else {ids["<|end_call|>"]}


def parse_call(codec: Codec, generated: Sequence[int]) -> Call:
    if not generated or generated[-1] != codec.special_ids["<|end_call|>"]:
        raise ValueError("Appel incomplet : aucune exécution")
    name = next((name for name in TOOL_ARITY
                 if generated[0] == codec.special_ids[f"<|{name}|>"]), None)
    if name is None:
        raise ValueError("Token d'outil attendu")
    fields: list[list[int]] = [[]]
    for token in generated[1:-1]:
        if token == codec.special_ids["<|arg_sep|>"]:
            fields.append([])
        elif token in codec.special_ids.values():
            raise ValueError("Token spécial interdit dans un paramètre")
        else:
            fields[-1].append(token)
    arguments = tuple(codec.decode(field).strip() for field in fields)
    if len(arguments) != TOOL_ARITY[name] or any(not arg for arg in arguments):
        raise ValueError("Nombre de paramètres incorrect ou paramètre vide")
    return Call(name, arguments)


def encode_call(codec: Codec, call: Call) -> list[int]:
    if call.name not in TOOL_ARITY or len(call.arguments) != TOOL_ARITY[call.name]:
        raise ValueError("Signature inconnue")
    result = [codec.special_ids[f"<|{call.name}|>"]]
    for index, value in enumerate(call.arguments):
        if not value.strip():
            raise ValueError("Paramètre vide")
        if index:
            result.append(codec.special_ids["<|arg_sep|>"])
        result.extend(codec.encode_text(value))
    return result + [codec.special_ids["<|end_call|>"]]


def encode_message(codec: Codec, role: str, text: str, *, answer: bool = False) -> list[int]:
    if role == "tool":
        start, end = "<|tool_result|>", "<|end_tool_result|>"
    elif role in {"system", "user", "assistant"}:
        start, end = f"<|{role}|>", "<|end_message|>"
    else:
        raise ValueError("Rôle inconnu")
    body = codec.encode_text(text)
    if answer:
        if role != "assistant":
            raise ValueError("Seul l'assistant produit une réponse")
        body = [codec.special_ids["<|answer|>"]] + body + [codec.special_ids["<|end_answer|>"]]
    return [codec.special_ids[start]] + body + [codec.special_ids[end]]
