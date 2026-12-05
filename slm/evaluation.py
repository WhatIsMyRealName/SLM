"""Scores reproductibles de premier niveau ; pas un juge de fidélité sémantique."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from scrapping.corpus import rows
from slm.protocol import TOOL_ARITY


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
        calls = prediction.get("calls", [])
        case_valid = True
        for call in calls:
            calls_count += 1
            name, arguments = call.get("name"), call.get("arguments", [])
            good = name in TOOL_ARITY and len(arguments) == TOOL_ARITY[name] and all(isinstance(a, str) and a.strip() for a in arguments)
            if good and name == "read":
                good = all(a.isdecimal() for a in arguments[1:]) and int(arguments[2]) > 0
            if good and name == "fetch":
                good = urlsplit(arguments[0]).scheme == "https" and bool(urlsplit(arguments[0]).hostname)
            valid += bool(good)
            case_valid = case_valid and good
        urls = set(prediction.get("urls", []))
        supported = set(reference.get("supported_urls", []))
        citations += len(urls)
        correct_citations += len(urls & supported)
        answer = prediction.get("answer", "").casefold()
        terms_ok = all(term.casefold() in answer for term in reference.get("required_terms", []))
        tools_ok = all(any(call.get("name") == name for call in calls) for name in reference.get("required_tools", []))
        urls_ok = set(reference.get("required_urls", [])).issubset(urls) and urls.issubset(supported)
        successful += terms_ok and tools_ok and urls_ok and case_valid
    return {"cases": len(expected), "task_success_proxy": successful / len(expected),
            "call_validity_proxy": valid / calls_count if calls_count else None,
            "source_accuracy_proxy": correct_citations / citations if citations else None,
            "note": "Vérifications lexicales et structurelles ; fidélité, exhaustivité et pertinence à revoir humainement."}
