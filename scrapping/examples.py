"""Dialogues locaux sur des extraits ou des pages fictives. Scripts exécutés en isolation."""

import json
from pathlib import Path

from scrapping.corpus import new_corpus, rows
from scrapping.crawler import document_group
from scrapping.pages import extract_page
from slm.tools import ToolResult, ToolSession


class FixtureSession(ToolSession):
    def __init__(self) -> None:
        super().__init__()
        self.timeout_once = False
        self.fetched: list[str] = []

    def fetch(self, url: str, *, timeout: float | None = None) -> ToolResult:
        target = self.check_url(url)
        for document in self.documents.values():
            if self.check_url(document.url) == target:
                if self.timeout_once:
                    self.timeout_once = False
                    raise TimeoutError("Durée maximale du GET dépassée")
                self.fetched.append(document.url)
                return self.read(document.id, 0, self.limits.max_read_chars, tool="get")
        raise ValueError("URL sans capture locale")


def replay(row: dict, answer: str) -> list[dict[str, str]]:
    """Produire une seule trace par scénario, partagée par ses reformulations."""
    scripts = row.get("scripts", [])
    if not isinstance(scripts, list) or not all(isinstance(s, str) for s in scripts):
        raise ValueError("Liste de scripts attendue")
    if not scripts and any(key in row for key in ("url", "html", "evidence", "scripts", "timeout_once", "annex")):
        raise ValueError(f"Scénario sans script : {row['group']}")
    if not scripts:
        return []
    group = row["group"]
    url = row.get("url", "")
    evidence = row.get("evidence")
    if not isinstance(evidence, str) or not evidence:
        raise ValueError(f"Preuve absente : {group}")
    actions = []
    with FixtureSession() as session:
        retry = row.get("timeout_once", False)
        if type(retry) is not bool or (retry and (not url or len(scripts) < 2)):
            raise ValueError(f"Reprise invalide : {group}")
        session.timeout_once = retry
        annex = row.get("annex")
        if annex is not None and (not url or not isinstance(annex, str) or not annex.strip()):
            raise ValueError(f"Annexe invalide : {group}")
        if url:
            if not isinstance(row.get("html"), str) or url not in answer.replace(url + "/details", ""):
                raise ValueError(f"Capture ou citation absente : {group}")
            session.add(extract_page(row["html"], url))
            if annex and url + "/details" not in answer:
                raise ValueError(f"Citation de l’annexe absente : {group}")
        for index, script in enumerate(scripts):
            code = script.replace("{url}", url)
            before = len(session.operations)
            result = session.run(code)
            ops = session.operations[before:]
            if retry and index == 0:
                if (result.status != "error" or result.error != "RuntimeError: Durée maximale du GET dépassée"
                        or ops != [{"name": "get", "status": "error"}]):
                    raise ValueError(f"Échec attendu du premier GET absent : {group}")
            elif result.status != "ok" or any(op["status"] == "error" for op in ops):
                raise ValueError(f"Script {group} en échec : {result.error}")
            if result.truncated:
                raise ValueError(f"Script {group} tronqué")
            if annex and index == 0:
                if session.fetched != [url] or url + "/details" not in result.output:
                    raise ValueError(f"Lien vers l’annexe absent : {group}")
                session.add(extract_page(annex, url + "/details"))
            actions.extend([{"role": "assistant", "python": code},
                            {"role": "tool", "content": result.render()}])
        if annex and url + "/details" not in session.fetched:
            raise ValueError(f"Annexe non consultée : {group}")
        if (url and not session.operations) or (retry and url not in session.fetched):
            raise ValueError(f"Opération absente ou en erreur : {group}")
        if evidence not in result.output:
            raise ValueError(f"Preuve absente du résultat : {group}")
    return actions


def examples(inputs: list[Path], destination: Path) -> dict[str, int]:
    counts = dict(train=0, validation=0, test=0)
    groups: dict[str, str] = {}
    seen: set[tuple[str, ...]] = set()
    with new_corpus(destination) as output:
        for path in inputs:
            for row in rows(path):
                group, split = row.get("group"), row.get("split")
                if (not isinstance(group, str) or not group.strip() or not isinstance(split, str)
                        or split not in counts or groups.setdefault(group, split) != split):
                    raise ValueError(f"Groupe ou lot incohérent dans {path}")
                url = row.get("url", "")
                if not isinstance(url, str) or not isinstance(row.get("answer"), str):
                    raise ValueError(f"Réponse ou URL invalide : {group}")
                sources = [url] if url else []
                if row.get("annex"):
                    sources.append(url + "/details")
                if any(groups.setdefault(document_group(src), split) != split for src in sources):
                    raise ValueError(f"Capture partagée entre lots : {group}")
                questions = row.get("questions")
                if not isinstance(questions, list) or not questions or not all(isinstance(q, str) for q in questions):
                    raise ValueError(f"Liste de questions attendue : {group}")
                history = row.get("history", [])
                if not isinstance(history, list):
                    raise ValueError(f"Historique invalide : {group}")
                prefix = []
                for turn in history:
                    if (not isinstance(turn, dict) or turn.keys() != {"user", "assistant"}
                            or not all(isinstance(text, str) and text.strip() for text in turn.values())):
                        raise ValueError(f"Tour incomplet : {group}")
                    for role in ("user", "assistant"):
                        prefix.append({"role": role, "content": turn[role].strip()})
                answer = row["answer"].replace("{url}", url)
                actions = replay(row, answer)
                context = tuple(turn["content"] for turn in prefix)
                for question in questions:
                    question = question.strip()
                    prompt = (*context, question)
                    if not question or prompt in seen or not answer.strip():
                        raise ValueError(f"Dialogue vide ou question répétée : {group}")
                    seen.add(prompt)
                    messages = [*prefix, {"role": "user", "content": question}, *actions,
                                {"role": "assistant", "content": answer}]
                    record = dict(split=split, split_group=group, messages=messages, source=str(path), fixture=True)
                    if sources:
                        record["source_urls"] = sources
                    if "category" in row:
                        record["category"] = row["category"]
                    print(json.dumps(record, ensure_ascii=False), file=output)
                    counts[split] += 1
        if not all(counts.values()):
            raise ValueError("Les exemples doivent couvrir train, validation et test")
    return counts
