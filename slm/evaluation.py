"""Scores reproductibles de premier niveau ; pas un juge de fidélité sémantique."""

from __future__ import annotations

from pathlib import Path

from scrapping.corpus import rows
from slm.python_policy import OPERATIONS, validate_python


def score_predictions(references: Path, predictions: Path) -> dict:
    expected = list(rows(references))
    predicted_rows = list(rows(predictions))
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
        executed = {operation.get("name") for operation in operations
                    if isinstance(operation, dict) and isinstance(operation.get("name"), str)
                    and operation["name"] in OPERATIONS and operation.get("status") in {"ok", "not_found"}}
        urls = set(prediction.get("urls", []))
        supported = set(reference.get("supported_urls", []))
        citations += len(urls)
        correct_citations += len(urls & supported)
        answer = prediction.get("answer", "").casefold()
        terms_ok = all(term.casefold() in answer for term in reference.get("required_terms", []))
        tools_ok = set(reference.get("required_operations", [])).issubset(executed)
        urls_ok = set(reference.get("required_urls", [])).issubset(urls) and urls.issubset(supported)
        successful += terms_ok and tools_ok and urls_ok and case_valid
    return {"cases": len(expected), "task_success_proxy": successful / len(expected),
            "script_validity_proxy": valid / calls_count if calls_count else None,
            "source_accuracy_proxy": correct_citations / citations if citations else None,
            "note": "Syntaxe Python et traces déclarées, sans exécution ; fidélité, sécurité et pertinence à revoir humainement."}
