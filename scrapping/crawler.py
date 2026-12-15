"""Collecte HTML à périmètre configurable, par hôte exact, avec file persistante et export local.

Aucune action au chargement du module. Seul crawl() effectue des requêtes GET.
"""

from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from scrapping.pages import canonical_url, extract_page, resolve_link

USER_AGENT = "SLM-etudiant/0.1"
ASSETS = {".pdf", ".zip", ".gz", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".css", ".js", ".mp3", ".mp4", ".woff", ".woff2", ".doc", ".docx", ".xls", ".xlsx"}


def normalize_url(url: str) -> str:
    parsed = urlsplit(canonical_url(url))
    if parsed.port not in {None, 80, 443}:
        host = parsed.netloc
    else:
        host = parsed.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parsed.port is not None and parsed.port != (443 if parsed.scheme == "https" else 80):
            host += f":{parsed.port}"
    query = [(key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=True)
             if not key.casefold().startswith("utm_") and key.casefold() not in {"fbclid", "gclid"}]
    path = quote(parsed.path, safe="/%:@!$&'()*+,;=-._~")
    return urlunsplit((parsed.scheme, host, path, urlencode(sorted(query)), ""))


@dataclass(frozen=True)
class Site:
    host: str
    port: int | None
    https_only: bool

    @classmethod
    def from_url(cls, url: str) -> Site:
        parsed = urlsplit(url)
        standard = 443 if parsed.scheme == "https" else 80
        return cls(parsed.hostname or "", None if parsed.port in {None, standard} else parsed.port,
                   parsed.scheme == "https")

    def check(self, url: str) -> str:
        url = normalize_url(url)
        parsed = urlsplit(url)
        standard = 443 if parsed.scheme == "https" else 80
        port = None if parsed.port in {None, standard} else parsed.port
        if parsed.hostname != self.host or port != self.port or (self.https_only and parsed.scheme != "https"):
            raise ValueError("Lien ou redirection hors du site de départ")
        return url


class LinkParser(HTMLParser):
    """Découverte indépendante de l'extraction : les menus peuvent guider le crawl."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []
        self.base: str | None = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag in {"a", "area"} and values.get("href"):
            self.hrefs.append(values["href"])
        elif tag == "base" and values.get("href") and self.base is None:
            self.base = values["href"]


def document_group(url: str) -> str:
    """Réunir les écritures échappées et Unicode d’un article entre export et site."""
    parsed = urlsplit(url)
    if parsed.hostname == "fr.wikipedia.org" and parsed.path.startswith("/wiki/"):
        return "https://fr.wikipedia.org" + unquote(parsed.path).replace(" ", "_")
    return normalize_url(url)


def discover_links(html: str, url: str, site: Site) -> list[str]:
    parser = LinkParser()
    parser.feed(html)
    base = resolve_link(url, parser.base) if parser.base else url
    if urlsplit(base).scheme not in {"http", "https"}:
        base = url
    links: dict[str, None] = {}
    for href in parser.hrefs:
        try:
            candidate = site.check(urljoin(base, href))
        except ValueError:
            continue
        if Path(urlsplit(candidate).path).suffix.casefold() not in ASSETS:
            links[candidate] = None
    return list(links)


@dataclass(frozen=True)
class CrawlLimits:
    timeout_seconds: float = 10.0
    max_depth: int | None = None
    max_pages: int | None = None
    max_links: int | None = None
    delay: float = 0.0
    wikipedia: bool = False

    def check_path(self, url: str) -> str:
        if self.wikipedia:
            parsed = urlsplit(url)
            path = unquote(parsed.path)
            if (parsed.netloc != "fr.wikipedia.org" or parsed.scheme != "https" or parsed.query
                    or not path.startswith("/wiki/") or not path[6:] or ":" in path or "/" in path[6:]):
                raise ValueError("Seuls les articles de Wikipédia en français sont admis")
        return url

    def validate(self) -> None:
        if self.max_pages is not None and self.max_pages < 1:
            raise ValueError("Nombre de pages invalide")
        if self.max_links is not None and self.max_links < 1:
            raise ValueError("Nombre de liens par page invalide")
        if self.max_depth is not None and self.max_depth < 0:
            raise ValueError("Profondeur invalide")
        if self.wikipedia and (self.max_depth is None or self.max_pages is None):
            raise ValueError("Wikipédia exige --max-depth et --max-pages")
        if self.delay < 0 or not math.isfinite(self.delay):
            raise ValueError("Délai entre requêtes invalide")
        if self.timeout_seconds <= 0 or not math.isfinite(self.timeout_seconds):
            raise ValueError("Timeout du crawler invalide")


class CrawlRedirect(HTTPRedirectHandler):
    max_redirections = 5
    max_repeats = 2

    def __init__(self, check):
        super().__init__()
        self.check = check

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        try:
            self.check(newurl) # Vérifier avant toute connexion à la cible.
        except BaseException:
            fp.close()
            raise
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class SiteClient:
    def __init__(self, site: Site, limits: CrawlLimits):
        self.site = site
        self.limits = limits
        self.last_request = 0.0

    def check_request(self, url: str) -> str:
        url = self.limits.check_path(self.site.check(url))
        remaining = self.last_request + self.limits.delay - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        self.last_request = time.monotonic()
        return url

    def fetch(self, url: str) -> tuple[str, str]:
        url = self.check_request(url)
        opener = build_opener(CrawlRedirect(self.check_request))
        with opener.open(Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}),
                         timeout=self.limits.timeout_seconds) as response:
            final_url = self.site.check(response.url)
            if response.headers.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                raise ValueError("Type non HTML : contenu non téléchargé")
            raw = response.read()
            charset = response.headers.get_content_charset()
        if charset is None:
            match = re.search(rb"charset\s*=\s*[\"']?([a-zA-Z0-9_-]+)", raw[:4096], re.IGNORECASE)
            charset = match[1].decode("ascii") if match else "utf-8"
        return final_url, raw.decode(charset, errors="strict")


def write_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def crawl(sources: Path, output: Path, *, limits: CrawlLimits | None = None) -> dict:
    limits = limits or CrawlLimits()
    limits.validate()
    seeds = list(dict.fromkeys(normalize_url(line.strip()) for line in sources.read_text(encoding="utf-8").splitlines()
                              if line.strip() and not line.lstrip().startswith("#")))
    if not seeds:
        raise ValueError("Liste de sources vide")
    for seed in seeds:
        limits.check_path(seed)
    output.mkdir(parents=True, exist_ok=True)
    (output / "html").mkdir(exist_ok=True)
    (output / "documents").mkdir(exist_ok=True)
    sites = {str(index): Site.from_url(seed) for index, seed in enumerate(seeds)}
    # Regrouper les graines du même site, sans élargir une frontière HTTPS à HTTP.
    owners: dict[Site, str] = {}
    seed_sites = []
    for key, seed in zip(sites, seeds, strict=True):
        site = sites[key]
        owners.setdefault(site, key)
        seed_sites.append((seed, owners[site]))
    sizes = dict.fromkeys(owners.values(), 0)
    for _, key in seed_sites:
        sizes[key] += 1
        if limits.max_pages and sizes[key] > limits.max_pages:
            raise ValueError("Plus de sources que de pages autorisées pour cet hôte")
    clients = {key: SiteClient(site, limits) for site, key in owners.items()}
    database = sqlite3.connect(output / "crawl.sqlite3")
    database.row_factory = sqlite3.Row
    try:
        database.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, site TEXT NOT NULL,
                depth INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                attempts INTEGER NOT NULL DEFAULT 0,
                final_url TEXT, html_path TEXT, document_path TEXT, retrieved_at TEXT, error TEXT
            );
            CREATE INDEX IF NOT EXISTS pending_pages ON pages(status, id);
        ''')
        identity = json.dumps({"seeds": seeds, "attempts_per_page": 2, "depth": limits.max_depth,
                               "pages": limits.max_pages, "links": limits.max_links,
                               "wiki": limits.wikipedia},
                              sort_keys=True)
        stored = database.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if stored and stored[0] != identity:
            raise ValueError("Sources ou format de collecte différents : choisir un autre répertoire de collecte")
        database.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (identity,))
        database.execute("INSERT OR REPLACE INTO metadata VALUES ('limits', ?)", (json.dumps(asdict(limits)),))
        for seed, site in seed_sites:
            database.execute("INSERT OR IGNORE INTO pages(url,site,depth) VALUES (?,?,0)", (seed, site))
        database.commit()
        sizes.update(database.execute("SELECT site, count(*) FROM pages GROUP BY site"))
        while True:
            row = database.execute("SELECT * FROM pages WHERE status='pending' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                break
            key, url = row["site"], row["url"]
            if row["attempts"] >= 2:
                database.execute("UPDATE pages SET status='error', error=? WHERE id=?",
                                 ("Deux tentatives déjà effectuées avant interruption", row["id"]))
                database.commit()
                continue
            # Compter avant la requête, même en cas d'interruption du processus.
            database.execute("UPDATE pages SET attempts=attempts+1 WHERE id=?", (row["id"],))
            database.commit()
            result = {"status": "error", "final_url": None, "html_path": None, "document_path": None,
                      "retrieved_at": datetime.now(timezone.utc).isoformat(), "error": None}
            fetched = False
            try:
                final_url, html = clients[key].fetch(url)
                fetched = True
                result["final_url"] = final_url
                # Deux URL demandées peuvent aboutir à la même cible avec des contenus différents.
                stem = sha256(url.encode()).hexdigest()
                result["html_path"] = f"html/{stem}.html"
                write_atomic(output / result["html_path"], html)
                # Découvrir même si l'extraction du contenu échoue ; ne pas
                # confondre les liens de navigation et le texte du corpus.
                if limits.max_depth is None or row["depth"] < limits.max_depth:
                    added = 0
                    for target in discover_links(html, final_url, clients[key].site):
                        if (limits.max_pages and sizes[key] >= limits.max_pages
                                or limits.max_links and added >= limits.max_links):
                            break
                        try:
                            limits.check_path(target)
                        except ValueError:
                            continue
                        inserted = database.execute("INSERT OR IGNORE INTO pages(url,site,depth) VALUES (?,?,?)",
                                                    (target, key, row["depth"] + 1))
                        sizes[key] += inserted.rowcount
                        added += inserted.rowcount
                document = extract_page(html, final_url, retrieved_at=result["retrieved_at"])
                result["document_path"] = f"documents/{stem}.json"
                write_atomic(output / result["document_path"], json.dumps(document.to_dict(), ensure_ascii=False, indent=2))
                result["status"] = "ok"
            except (ValueError, LookupError, OSError, URLError, HTTPException) as error:
                result["error"] = str(error)[:500]
                # Seuls les échecs réseau peuvent bénéficier d'une nouvelle requête.
                transient = (isinstance(error, HTTPError) and (error.code in {408, 429} or 500 <= error.code < 600)
                             or isinstance(error, (OSError, URLError, HTTPException)) and not isinstance(error, HTTPError))
                if not fetched and transient and not isinstance(error, PermissionError) and row["attempts"] + 1 < 2:
                    result["status"] = "pending"
                if isinstance(error, HTTPError):
                    error.close()
            database.execute("UPDATE pages SET status=:status, final_url=:final_url, html_path=:html_path, document_path=:document_path, retrieved_at=:retrieved_at, error=:error WHERE id=:id",
                             {**result, "id": row["id"]})
            database.commit()
            print(json.dumps({"url": url, "status": result["status"], "error": result["error"]}, ensure_ascii=False), flush=True)
    finally:
        try:
            database.rollback() # Un arrêt au milieu d'une page la laisse à reprendre.
            export_results(database, output)
        finally:
            database.close()
    return summary(output)


def export_results(database: sqlite3.Connection, output: Path) -> None:
    # L'export est régénéré depuis la base : pas de lignes dupliquées à la reprise.
    records: dict[str, dict] = {}
    events = []
    for row in database.execute("SELECT * FROM pages ORDER BY id"):
        value = dict(row)
        events.append(value)
        if row["status"] == "ok":
            records[row["final_url"]] = {"path": row["html_path"], "url": row["final_url"],
                                         "split_group": document_group(row["final_url"]), "source": urlsplit(row["final_url"]).hostname,
                                         "license": "unknown", "retrieved_at": row["retrieved_at"]}
    write_atomic(output / "manifest.jsonl", "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in records.values()))
    write_atomic(output / "events.jsonl", "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in events))


def summary(output: Path) -> dict:
    with closing(sqlite3.connect(output / "crawl.sqlite3")) as database:
        counts = dict(database.execute("SELECT status,count(*) FROM pages GROUP BY status"))
    return {"output": str(output), "counts": counts}
