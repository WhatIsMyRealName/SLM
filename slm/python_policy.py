"""Validation ergonomique du code ; l'isolation Linux est la frontière de sécurité."""

from __future__ import annotations

import ast

OPERATIONS = frozenset({"get", "search", "grep", "display", "date", "now"})


def validate_python(code: str, *, max_chars: int = 20_000) -> ast.Module:
    if not isinstance(code, str) or not code.strip() or len(code) > max_chars:
        raise ValueError("Code vide ou trop long")
    tree = ast.parse(code, filename="<model>", mode="exec")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("Les imports ne sont pas autorisés")
        if isinstance(node, ast.Name) and node.id in {"open", "__import__"}:
            raise ValueError("open() et __import__() ne sont pas disponibles")
    # Vérifier aussi les contraintes de compilation (return au niveau global, etc.).
    compile(tree, "<model>", "exec")
    return tree
