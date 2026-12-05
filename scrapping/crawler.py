"""Collecte HTML bornée, par hôte exact, avec file persistante et export local.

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
from pathlib import Path
import re
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

from scrapping.pages import canonical_url, extract_page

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
    return urlunsplit((parsed.scheme, host, parsed.path, urlencode(sorted(query)), ""))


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


def discover_links(html: str, url: str, site: Site) -> list[str]:
    parser = LinkParser()
    parser.feed(html)
    base = urljoin(url, parser.base) if parser.base else url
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
    max_pages_per_site: int = 50 # Tentatives, y compris les refus et erreurs.
    max_depth: int = 4
    max_urls: int = 5000
    delay_seconds: float = 1.0
    timeout_seconds: float = 10.0
    max_html_bytes: int = 2_097_152
    max_document_chars: int = 500_000

    def validate(self) -> None:
        if (self.max_pages_per_site < 1 or self.max_depth < 0 or self.max_urls < 1
                or self.delay_seconds < 0 or self.timeout_seconds <= 0
                or self.max_html_bytes < 1 or self.max_document_chars < 1):
            raise ValueError("Limites du crawler invalides")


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
        self.delay = limits.delay_seconds
        self.robots: dict[str, RobotFileParser] = {}

    def wait(self) -> None:
        remaining = self.delay - (time.monotonic() - self.last_request)
        if remaining > 0:
            time.sleep(remaining)
        self.last_request = time.monotonic()

    def robot_rules(self, url: str) -> RobotFileParser:
        parsed = urlsplit(url)
        origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
        if origin not in self.robots:
            rules = RobotFileParser(origin + "/robots.txt")

            def robot_redirect(target):
                self.site.check(target)
                self.wait()

            opener = build_opener(CrawlRedirect(robot_redirect))
            try:
                self.wait()
                with opener.open(Request(rules.url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}),
                                 timeout=self.limits.timeout_seconds) as response:
                    raw = response.read(min(self.limits.max_html_bytes, 512_000) + 1)
                    if len(raw) > min(self.limits.max_html_bytes, 512_000):
                        raise ValueError("robots.txt trop volumineux")
                rules.parse(raw.decode("utf-8-sig", errors="replace").splitlines())
            except HTTPError as error:
                try:
                    if error.code == 404:
                        rules.parse([])
                    elif error.code in {401, 403}:
                        rules.parse(["User-agent: *", "Disallow: /"])
                    else:
                        raise
                finally:
                    error.close()
            self.robots[origin] = rules
            self.delay = max(self.delay, rules.crawl_delay(USER_AGENT) or rules.crawl_delay("*") or 0)
        return self.robots[origin]

    def before_request(self, url: str) -> None:
        url = self.site.check(url)
        if not self.robot_rules(url).can_fetch(USER_AGENT, url):
            raise PermissionError("URL interdite par robots.txt")
        self.wait()

    def fetch(self, url: str) -> tuple[str, str]:
        self.before_request(url)
        opener = build_opener(CrawlRedirect(self.before_request))
        with opener.open(Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}),
                         timeout=self.limits.timeout_seconds) as response:
            final_url = self.site.check(response.url)
            if response.headers.get_content_type() not in {"text/html", "application/xhtml+xml"}:
                raise ValueError("Type non HTML : contenu non téléchargé")
            raw = response.read(self.limits.max_html_bytes + 1)
            if len(raw) > self.limits.max_html_bytes:
                raise ValueError("Page HTML trop volumineuse")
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
    if not seeds or len(seeds) > limits.max_urls:
        raise ValueError("Liste de sources vide ou dépassant la limite d'URL")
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
    clients = {key: SiteClient(site, limits) for site, key in owners.items()}
    database = sqlite3.connect(output / "crawl.sqlite3")
    database.row_factory = sqlite3.Row
    try:
        database.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, site TEXT NOT NULL,
                depth INTEGER NOT NULL, status TEXT NOT NULL DEFAULT 'pending',
                final_url TEXT, html_path TEXT, document_path TEXT, retrieved_at TEXT, error TEXT
            );
            CREATE INDEX IF NOT EXISTS pending_pages ON pages(status, id);
        ''')
        identity = json.dumps({"seeds": seeds, "max_depth": limits.max_depth}, sort_keys=True)
        stored = database.execute("SELECT value FROM metadata WHERE key='identity'").fetchone()
        if stored and stored[0] != identity:
            raise ValueError("Sources ou profondeur différentes : choisir un autre répertoire de collecte")
        database.execute("INSERT OR IGNORE INTO metadata VALUES ('identity', ?)", (identity,))
        database.execute("INSERT OR REPLACE INTO metadata VALUES ('limits', ?)", (json.dumps(asdict(limits)),))
        for seed, site in seed_sites:
            database.execute("INSERT OR IGNORE INTO pages(url,site,depth) VALUES (?,?,0)", (seed, site))
        database.commit()
        attempted = {key: database.execute("SELECT count(*) FROM pages WHERE site=? AND status != 'pending'", (key,)).fetchone()[0]
                     for key in clients}
        total_urls = database.execute("SELECT count(*) FROM pages").fetchone()[0]
        while True:
            eligible = [key for key, count in attempted.items() if count < limits.max_pages_per_site]
            if not eligible:
                break
            row = database.execute(f"SELECT * FROM pages WHERE status='pending' AND site IN ({','.join('?' for _ in eligible)}) ORDER BY id LIMIT 1",
                                   eligible).fetchone()
            if row is None:
                break
            key, url = row["site"], row["url"]
            attempted[key] += 1
            result = {"status": "error", "final_url": None, "html_path": None, "document_path": None,
                      "retrieved_at": datetime.now(timezone.utc).isoformat(), "error": None}
            try:
                final_url, html = clients[key].fetch(url)
                result["final_url"] = final_url
                stem = sha256(final_url.encode()).hexdigest()
                result["html_path"] = f"html/{stem}.html"
                write_atomic(output / result["html_path"], html)
                # Découvrir même si l'extraction du contenu échoue ; ne pas
                # confondre les liens de navigation et le texte du corpus.
                if row["depth"] < limits.max_depth:
                    for target in discover_links(html, final_url, clients[key].site):
                        if total_urls >= limits.max_urls:
                            break
                        inserted = database.execute("INSERT OR IGNORE INTO pages(url,site,depth) VALUES (?,?,?)",
                                                    (target, key, row["depth"] + 1)).rowcount
                        total_urls += inserted
                document = extract_page(html, final_url, retrieved_at=result["retrieved_at"], max_chars=limits.max_document_chars)
                result["document_path"] = f"documents/{stem}.json"
                write_atomic(output / result["document_path"], json.dumps(document.to_dict(), ensure_ascii=False, indent=2))
                result["status"] = "ok"
            except (ValueError, LookupError, OSError, URLError, HTTPException) as error:
                result["error"] = str(error)[:500]
                result["status"] = "blocked" if isinstance(error, PermissionError) else "error"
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
                                         "split_group": row["final_url"], "source": urlsplit(row["final_url"]).hostname,
                                         "license": "unknown", "retrieved_at": row["retrieved_at"]}
    write_atomic(output / "manifest.jsonl", "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in records.values()))
    write_atomic(output / "events.jsonl", "".join(json.dumps(value, ensure_ascii=False) + "\n" for value in events))


def summary(output: Path) -> dict:
    with closing(sqlite3.connect(output / "crawl.sqlite3")) as database:
        counts = dict(database.execute("SELECT status,count(*) FROM pages GROUP BY status"))
    return {"output": str(output), "counts": counts}
