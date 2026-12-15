"""Exécuteur de lecture. Construire une session ne fait aucune requête réseau."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
import re
import json
import math
import subprocess
import sys
import tomllib
import time
from zoneinfo import ZoneInfo
from urllib.error import URLError
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scrapping.pages import Document, canonical_url, extract_page
from slm.python_policy import OPERATIONS, validate_python
from slm.python_runtime import ScriptResult, execute_python


@dataclass(frozen=True)
class ToolLimits:
    allowed_hosts: tuple[str, ...] = ("ma-vie-etudiante.centralelille.fr",)
    timeout_seconds: int = 10
    max_html_bytes: int = 2_097_152
    max_document_chars: int = 500_000
    max_result_chars: int = 3_000
    max_read_chars: int = 2_000
    max_calls: int = 8
    max_documents: int = 64
    max_store_chars: int = 2_000_000
    max_scripts: int = 8
    max_code_chars: int = 20_000
    script_wall_seconds: float = 15.0
    script_cpu_seconds: int = 2
    script_memory_bytes: int = 268_435_456
    timezone: str = "Europe/Paris"

    def validate(self) -> None:
        numeric = (self.timeout_seconds, self.max_html_bytes, self.max_document_chars,
                   self.max_result_chars, self.max_read_chars, self.max_calls,
                   self.max_documents, self.max_store_chars, self.max_scripts,
                   self.max_code_chars, self.script_wall_seconds, self.script_cpu_seconds,
                   self.script_memory_bytes)
        if any(not math.isfinite(value) or value <= 0 for value in numeric) or self.max_result_chars < 400:
            raise ValueError("Budgets des outils invalides")
        ZoneInfo(self.timezone)


@dataclass(frozen=True)
class ToolResult:
    tool: str
    status: str
    content: str
    document: str = ""
    url: str = ""
    title: str = ""
    start: int = 0
    next_start: int = 0
    total_chars: int = 0
    truncated: bool = False

    def render(self) -> str:
        """Enveloppe écrite par l'hôte ; le corps reste du Markdown non fiable.

        Les positions sont des indices de caractères Unicode, base 0, fin exclue.
        L'hôte doit encoder TOUT ce texte sans reconnaissance des tokens spéciaux.
        """
        return (
            f"Outil : {self.tool}\nStatut : {self.status}\nDocument : {self.document}\n"
            f"URL : {self.url}\nTitre : {self.title}\n"
            f"Plage : [{self.start}, {self.next_start}) / {self.total_chars} caractères\n"
            f"Tronqué : {'oui' if self.truncated else 'non'}\nContenu :\n{self.content}"
        )


class CheckedRedirect(HTTPRedirectHandler):
    def __init__(self, check):
        super().__init__()
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.check(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)


class ToolSession:
    def __init__(self, limits: ToolLimits | None = None):
        self.limits = limits or ToolLimits()
        self.limits.validate()
        self.documents: dict[str, Document] = {}
        self.index: dict[str, dict[str, int]] = {}
        self.calls = 0
        self.scripts = 0
        self.operations: list[dict[str, str]] = []
        self.stored_chars = 0

    @classmethod
    def from_config(cls, path: Path) -> ToolSession:
        values = tomllib.loads(path.read_text(encoding="utf-8"))["tools"]
        values["allowed_hosts"] = tuple(values["allowed_hosts"])
        return cls(ToolLimits(**values))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self) -> None:
        self.documents.clear()
        self.index.clear()
        self.stored_chars = 0
        self.operations.clear()

    def check_url(self, url: str) -> str:
        url = canonical_url(url)
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in self.limits.allowed_hosts or parsed.port not in {None, 443}:
            raise ValueError("URL hors du périmètre HTTPS autorisé")
        url = quote(url, safe=":/?@!$&'()*+,;=%[]")
        if len(url) > 1024:
            raise ValueError("URL trop longue")
        return url

    def add(self, document: Document) -> str:
        self.check_url(document.url)
        if document.id in self.documents:
            return document.id
        if (len(document.content) > self.limits.max_document_chars
                or len(self.documents) >= self.limits.max_documents
                or self.stored_chars + len(document.content) > self.limits.max_store_chars):
            raise ValueError("Budget de stockage de session atteint")
        self.documents[document.id] = document
        self.stored_chars += len(document.content)
        for word, count in Counter(words(document.title + " " + document.content)).items():
            self.index.setdefault(word, {})[document.id] = count
        return document.id

    def run(self, code: str) -> ScriptResult:
        if self.scripts >= self.limits.max_scripts:
            return ScriptResult("error", error="Budget de scripts épuisé")
        self.scripts += 1
        try:
            validate_python(code, max_chars=self.limits.max_code_chars)
            deadline = time.monotonic() + self.limits.script_wall_seconds
            return execute_python(code, wall_seconds=self.limits.script_wall_seconds,
                                  cpu_seconds=self.limits.script_cpu_seconds,
                                  memory_bytes=self.limits.script_memory_bytes,
                                  output_chars=self.limits.max_result_chars - 350,
                                  operation=lambda message: self._operation(message, deadline))
        except (ValueError, SyntaxError, RecursionError, OSError) as error:
            return ScriptResult("error", error=str(error)[:200])

    def _operation(self, message: object, deadline: float) -> dict:
        """Seul point d'entrée du worker : aucun objet Python hôte ne le traverse."""
        if self.calls >= self.limits.max_calls:
            return {"status": "error", "error": "Budget d'opérations épuisé"}
        self.calls += 1  # Les demandes invalides consomment aussi le budget.
        name = "invalid"
        try:
            if not isinstance(message, dict) or set(message) != {"op", "args"}:
                raise ValueError("Demande d'opération invalide")
            name, args = message["op"], message["args"]
            if not isinstance(name, str) or name not in OPERATIONS or not isinstance(args, list):
                raise ValueError("Opération inconnue")
            arity = {"get": 1, "search": 1, "grep": 2, "display": 3, "date": 0, "now": 0}
            if len(args) != arity[name]:
                raise ValueError("Nombre de paramètres incorrect")
            if name in {"get", "search", "grep", "display"} and not isinstance(args[0], str):
                raise ValueError("URL, requête ou identifiant textuel attendu")
            if name == "grep" and not isinstance(args[1], str):
                raise ValueError("Texte recherché attendu")
            if name == "display" and any(type(value) is not int for value in args[1:]):
                raise ValueError("Positions entières attendues")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("Durée maximale du script dépassée")
            if name == "get":
                result = self.fetch(args[0], timeout=min(self.limits.timeout_seconds, remaining))
            elif name == "grep":
                result = self.grep(*args)
            elif name == "display":
                result = self.read(*args)
            elif name == "search":
                result = self.search(args[0])
            else:
                current = datetime.now(ZoneInfo(self.limits.timezone))
                self.operations.append({"name": name, "status": "ok"})
                return {"status": "ok", "value": current.date().isoformat() if name == "date" else current.isoformat()}
            rendered = result.render()
            if len(rendered) > self.limits.max_result_chars:
                raise ValueError("Enveloppe de résultat trop longue")
            self.operations.append({"name": name, "status": result.status})
            return {"status": "ok", "value": {**asdict(result), "rendered": rendered}}
        except (ValueError, LookupError, OSError, URLError, UnicodeError, HTTPException) as error:
            self.operations.append({"name": name if isinstance(name, str) and name in OPERATIONS else "invalid", "status": "error"})
            message = "Document inconnu ou supprimé" if isinstance(error, KeyError) else str(error)[:200]
            return {"status": "error", "error": message}

    def fetch(self, url: str, *, timeout: float | None = None) -> ToolResult:
        url = self.check_url(url)
        duration = self.limits.timeout_seconds if timeout is None else timeout
        payload = json.dumps({"url": url, "limits": asdict(self.limits)})
        try:
            # Un processus de confiance distinct impose une échéance totale,
            # incluant DNS, redirections, téléchargement et extraction HTML.
            completed = subprocess.run([sys.executable, "-I", "-B", str(Path(__file__).with_name("_fetch_worker.py"))],
                                       input=payload, capture_output=True, text=True, encoding="utf-8",
                                       env={}, timeout=duration, check=False)
        except subprocess.TimeoutExpired as error:
            raise TimeoutError("Durée maximale du GET dépassée") from error
        if completed.returncode != 0:
            raise ValueError("Processus GET arrêté avant son résultat")
        value = json.loads(completed.stdout)
        if value["status"] != "ok":
            raise ValueError(value["error"])
        document = Document(**{**value["document"], "links": tuple(tuple(link) for link in value["document"]["links"])})
        self.add(document)
        return self.read(document.id, 0, self.limits.max_read_chars, tool="get")

    def _fetch_document(self, url: str) -> Document:
        """Exécuté par le helper de confiance, jamais dans le worker Python généré."""
        url = self.check_url(url)
        opener = build_opener(CheckedRedirect(self.check_url))
        request = Request(url, headers={"User-Agent": "SLM-etudiant/0.1", "Accept-Encoding": "identity"})
        with opener.open(request, timeout=self.limits.timeout_seconds) as response:
            final_url = self.check_url(response.url)
            if response.headers.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                raise ValueError("Seules les pages HTML sont prises en charge")
            raw = response.read(self.limits.max_html_bytes + 1)
            if len(raw) > self.limits.max_html_bytes:
                raise ValueError("Page HTML trop volumineuse")
            charset = response.headers.get_content_charset() or "utf-8"
        html = raw.decode(charset, errors="strict")
        return extract_page(html, final_url, retrieved_at=datetime.now(timezone.utc).isoformat(),
                            max_chars=self.limits.max_document_chars)

    def read(self, document_id: str, start: int, length: int, *, tool: str = "read") -> ToolResult:
        document = self.documents[document_id]
        if start < 0 or start >= len(document.content) or not 1 <= length <= self.limits.max_read_chars:
            raise ValueError("Plage invalide ou longueur au-delà de la limite")
        envelope = ToolResult(tool, "ok", "", document.id, document.url, document.title[:200],
                              start, len(document.content), len(document.content), True)
        available = self.limits.max_result_chars - len(envelope.render())
        if available < 1:
            raise ValueError("Métadonnées trop longues pour le budget de résultat")
        end = min(start + length, start + available, len(document.content))
        return replace(envelope, content=document.content[start:end], next_start=end,
                       truncated=end < len(document.content))

    def grep(self, document_id: str, query: str) -> ToolResult:
        document = self.documents[document_id]
        if not query.strip() or len(query) > 200:
            raise ValueError("Recherche vide ou trop longue")
        # re.escape interdit la sémantique regex ; les offsets restent ceux du texte original.
        match = re.search(re.escape(query), document.content, flags=re.IGNORECASE)
        if match is None:
            return ToolResult("grep", "not_found", "Aucune occurrence", document.id,
                              document.url, document.title[:200], total_chars=len(document.content))
        length = min(self.limits.max_read_chars, len(query) + 600)
        start = max(0, match.start() - 150)
        result = self.read(document.id, start, length, tool="grep")
        if result.next_start < match.end():
            result = self.read(document.id, match.start(), length, tool="grep")
        if result.next_start < match.end():
            raise ValueError("Budget de lecture insuffisant pour afficher la correspondance")
        return result

    def search(self, query: str) -> ToolResult:
        terms = set(words(query))
        if not terms or len(query) > 200:
            raise ValueError("Requête vide ou trop longue")
        scores: Counter[str] = Counter()
        for word in terms:
            for document_id, count in self.index.get(word, {}).items():
                scores[document_id] += 1 + min(count, 3)
        lines: list[str] = []
        truncated = False
        available = min(self.limits.max_read_chars,
                        self.limits.max_result_chars - len(ToolResult("search", "ok", "").render()))
        for document_id in sorted(scores, key=lambda key: (-scores[key], key)):
            document = self.documents[document_id]
            line = f"- {document.id} | {document.title[:150]} | {document.url}\n  {document.content[:180]}"
            if not lines and len(line) > available:
                if available < len(document.id) + 2:
                    raise ValueError("Budget de lecture insuffisant pour afficher un identifiant")
                lines.append(line[:available])
                truncated = True
                break
            if len("\n".join(lines + [line])) > available or len(lines) == 5:
                truncated = True
                break
            lines.append(line)
        return ToolResult("search", "ok" if scores else "not_found", "\n".join(lines) or "Aucune page indexée correspondante",
                          truncated=truncated)
