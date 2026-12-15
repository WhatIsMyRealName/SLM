"""Scores reproductibles de premier niveau ; pas un juge de fidélité sémantique."""

from __future__ import annotations

from pathlib import Path

from scrapping.corpus import rows
from slm.python_policy import OPERATIONS, validate_python


def _strings(row: dict, key: str) -> list[str]:
    values = row.get(key, [])
    if not isinstance(values, list) or not all(isinstance(v, str) and v.strip() for v in values):
        raise ValueError(f"{key} doit contenir une liste de chaînes non vides")
    return values


def score_predictions(references: Path, predictions: Path) -> dict:
    expected = list(rows(references))
    predicted_rows = list(rows(predictions))
    for row in expected + predicted_rows:
        if type(row.get("id")) not in (str, int) or not str(row["id"]).strip():
            raise ValueError("Identifiant d’évaluation absent ou invalide")
    actual = {row["id"]: row for row in predicted_rows}
    if len(actual) != len(predicted_rows) or len({row["id"] for row in expected}) != len(expected):
        raise ValueError("Identifiants d'évaluation dupliqués")
    if not expected or set(actual) != {row["id"] for row in expected}:
        raise ValueError("Prédictions manquantes ou identifiants inattendus")
    successful, valid, calls_count, citations, correct_citations = 0, 0, 0, 0, 0
    for reference in expected:
        prediction = actual[reference["id"]]
        if "calls" in prediction or "required_tools" in reference:
            raise ValueError("Ancien format d'évaluation abandonné : utiliser scripts et required_operations")
        scripts = prediction.get("scripts", [])
        if not isinstance(scripts, list):
            raise ValueError("scripts doit être une liste de sources Python")
        case_valid = True
        for code in scripts:
            calls_count += 1
            try:
                validate_python(code)
                good = True
            except (ValueError, SyntaxError, RecursionError):
                good = False
            valid += good
            case_valid = case_valid and good
        operations = prediction.get("operations", [])
        if not isinstance(operations, list) or not all(
            isinstance(op, dict) and isinstance(op.get("name"), str)
            and op.get("status") in ("ok", "not_found", "error") for op in operations
        ):
            raise ValueError("Traces d’opérations invalides")
        executed = {op["name"] for op in operations if op["status"] in {"ok", "not_found"}}
        urls = set(_strings(prediction, "urls"))
        supported = set(_strings(reference, "supported_urls"))
        required = set(_strings(reference, "required_urls"))
        tools = set(_strings(reference, "required_operations"))
        terms = _strings(reference, "required_terms")
        if not (terms or required or tools) or not required <= supported or not tools <= OPERATIONS:
            raise ValueError(f"Critères absents ou incohérents pour {reference['id']}")
        citations += len(urls)
        correct_citations += len(urls & supported)
        answer = prediction.get("answer", "")
        if not isinstance(answer, str):
            raise ValueError("Réponse textuelle attendue")
        answer = answer.strip().casefold()
        terms_ok = all(term.casefold() in answer for term in terms)
        successful += bool(answer) and terms_ok and tools <= executed and required <= urls <= supported and case_valid
    return {"cases": len(expected), "task_success_proxy": successful / len(expected),
            "script_validity_proxy": valid / calls_count if calls_count else None,
            "source_accuracy_proxy": correct_citations / citations if citations else None,
            "note": "Syntaxe Python et traces déclarées, sans exécution ; fidélité, sécurité et pertinence à revoir humainement."}
