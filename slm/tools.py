"""Exécuteur de lecture. Construire une session ne fait aucune requête réseau."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
import re
import tomllib
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scrapping.pages import Document, canonical_url, extract_page
from slm.protocol import Call, TOOL_ARITY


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
        self.documents: dict[str, Document] = {}
        self.index: dict[str, dict[str, int]] = {}
        self.calls = 0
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

    def check_url(self, url: str) -> str:
        url = canonical_url(url)
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.hostname not in self.limits.allowed_hosts or parsed.port not in {None, 443}:
            raise ValueError("URL hors du périmètre HTTPS autorisé")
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

    def run(self, call: Call) -> ToolResult:
        if self.calls >= self.limits.max_calls:
            return ToolResult(call.name, "error", "Budget d'appels épuisé ; répondre avec les éléments disponibles.")
        self.calls += 1 # Les tentatives invalides consomment aussi le budget.
        try:
            if call.name not in TOOL_ARITY or len(call.arguments) != TOOL_ARITY[call.name]:
                raise ValueError("Signature d'outil incorrecte")
            if any(not value.strip() for value in call.arguments):
                raise ValueError("Paramètre vide")
            if call.name == "fetch":
                result = self.fetch(call.arguments[0])
            elif call.name == "grep":
                result = self.grep(*call.arguments)
            elif call.name == "read":
                result = self.read(call.arguments[0], int(call.arguments[1]), int(call.arguments[2]))
            else:
                result = self.search(call.arguments[0])
            if len(result.render()) > self.limits.max_result_chars:
                raise ValueError("Enveloppe de résultat trop longue")
            return result
        except (ValueError, LookupError, URLError, TimeoutError, UnicodeError, HTTPException) as error:
            # Ne jamais renvoyer les paramètres complets ou un traceback au modèle.
            message = "Document inconnu ou supprimé" if isinstance(error, KeyError) else str(error)[:200]
            return ToolResult(call.name, "error", message)

    def fetch(self, url: str) -> ToolResult:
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
        document = extract_page(html, final_url, retrieved_at=datetime.now(timezone.utc).isoformat(),
                                max_chars=self.limits.max_document_chars)
        self.add(document)
        return self.read(document.id, 0, self.limits.max_read_chars, tool="fetch")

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
        return ToolResult(tool, "ok", document.content[start:end], document.id, document.url,
                          document.title[:200], start, end, len(document.content), end < len(document.content))

    def grep(self, document_id: str, query: str) -> ToolResult:
        document = self.documents[document_id]
        if not query.strip() or len(query) > 200:
            raise ValueError("Recherche vide ou trop longue")
        # re.escape interdit la sémantique regex ; les offsets restent ceux du texte original.
        match = re.search(re.escape(query), document.content, flags=re.IGNORECASE)
        if match is None:
            return ToolResult("grep", "not_found", "Aucune occurrence", document.id,
                              document.url, document.title[:200], total_chars=len(document.content))
        start = max(0, match.start() - 150)
        return self.read(document.id, start, min(self.limits.max_read_chars, len(query) + 600), tool="grep")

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
        for document_id in sorted(scores, key=lambda key: (-scores[key], key)):
            document = self.documents[document_id]
            line = f"- {document.id} | {document.title[:150]} | {document.url}\n  {document.content[:180]}"
            if len("\n".join(lines + [line])) > self.limits.max_read_chars or len(lines) == 5:
                truncated = True
                break
            lines.append(line)
        return ToolResult("search", "ok" if scores else "not_found", "\n".join(lines) or "Aucune page indexée correspondante",
                          truncated=truncated)
