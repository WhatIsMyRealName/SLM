from __future__ import annotations

from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import sqlite3
from threading import Thread
import unittest
from unittest.mock import patch

from scrapping.crawler import CrawlLimits, Site, crawl, discover_links, normalize_url
from tests.support import LocalFiles


@contextmanager
def website(routes: dict):
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            route = routes.get(self.path, (404, {"Content-Type": "text/plain"}, "absent"))
            status, headers, body = route() if callable(route) else route
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body.encode("utf-8") if isinstance(body, str) else body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def html(content: str):
    return 200, {"Content-Type": "text/html; charset=utf-8"}, content


class CrawlerTests(LocalFiles):
    limits = CrawlLimits()

    def run_crawl(self, root, limits=None):
        (self.root / "sources").write_text(root + "/\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            return crawl(self.root / "sources", self.root / "crawl", limits=limits or self.limits)

    def test_normalization_and_host_boundary(self):
        self.assertEqual(normalize_url("https://example.org:443/a?utm_source=x&b=2&a=1#title"), "https://example.org/a?a=1&b=2")
        site = Site.from_url("https://example.org/")
        for url in ("https://example.org.evil.test/", "https://sub.example.org/", "http://example.org/", "https://example.org:444/"):
            with self.assertRaises(ValueError):
                site.check(url)
        links = discover_links('<base href="/services/"><nav><a href="a">A</a></nav><a href="https://other.test">X</a><a href="guide.pdf">PDF</a>', "https://example.org/", site)
        self.assertEqual(links, ["https://example.org/services/a"])

    def test_unicode_links_are_fetched_once(self):
        routes = {"/": html('<base href="https://["><a href="/été 1">A</a><a href="/%C3%A9t%C3%A9%201">B</a>'),
                  "/%C3%A9t%C3%A9%201": html("<main>Calendrier</main>")}
        with website(routes) as (root, requests):
            self.assertEqual(self.run_crawl(root)["counts"], {"ok": 2})
            self.assertEqual(requests, ["/", "/%C3%A9t%C3%A9%201"])

    def test_failed_redirect_does_not_overwrite_valid_capture(self):
        replies = iter([html("<main>Première capture</main>"), html("<main></main>")])
        routes = {"/": html('<a href="/page">Page</a><a href="/alias">Autre lien</a>'),
                  "/alias": (302, {"Location": "/page"}, ""), "/page": lambda: next(replies)}
        with website(routes) as (root, _):
            self.assertEqual(self.run_crawl(root)["counts"], {"ok": 2, "error": 1})
            folder = self.root / "crawl"
            records = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
            page, = [r for r in records if r["url"] == root + "/page"]
            self.assertIn("Première capture", (folder / page["path"]).read_text())

    def test_internal_crawl_checks_external_redirect(self):
        external_routes = {"/": html("<main>Externe</main>")}
        with website(external_routes) as (external, external_requests):
            routes = {
                "/": html(f'''<nav><a href="/services">Services</a></nav><main><h1>Accueil</h1>
                    <a href="/services?utm_source=test#x">Doublon</a><a href="/suite">Suite</a>
                    <a href="{external}/">Externe</a><a href="/redirect">Redirection</a>
                    <a href="/guide.pdf">PDF</a></main><footer><a href="/contact">Contact</a></footer>'''),
                "/suite": html("<main>Accessible</main>"),
                "/services": html('<main><h1>Services</h1><button>Aide au logement</button></main>'),
                "/contact": html('<main>Contact scolarité</main>'),
                "/redirect": (302, {"Location": external + "/"}, ""),
            }
            with website(routes) as (root, requests):
                result = self.run_crawl(root)
                self.assertEqual(result["counts"], {"ok": 4, "error": 1})
                self.assertIn("/suite", requests)
                self.assertNotIn("/guide.pdf", requests)
                self.assertEqual(requests.count("/services"), 1)
                self.assertFalse(external_requests)
                output = self.root / "crawl"
                rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 4)
                self.assertTrue(all((output / row["path"]).exists() for row in rows))
                documents = [json.loads(path.read_text()) for path in (output / "documents").glob("*.json")]
                self.assertTrue(any("Aide au logement" in doc["content"] for doc in documents))
                self.assertTrue(any("Contact" in doc["footer"] for doc in documents))

    def test_resumption_preserves_pending_queue_and_does_not_refetch(self):
        routes = {"/": html('<main><a href="/a">A</a><a href="/b">B</a></main>'),
                  "/a": html('<main>Une aide.</main>'), "/b": html('<main>Une bourse.</main>')}
        with website(routes) as (root, requests):
            first = self.run_crawl(root)
            self.assertEqual(first["counts"], {"ok": 3})
            second = self.run_crawl(root)
            self.assertEqual(second["counts"], {"ok": 3})
            self.assertEqual(requests.count("/"), 1)
            self.assertEqual(len((self.root / "crawl/manifest.jsonl").read_text().splitlines()), 3)

    def test_redirect_stays_on_site(self):
        routes = {"/": (302, {"Location": "/suite"}, ""), "/suite": html("<main>Suite</main>")}
        with website(routes) as (root, requests):
            result = self.run_crawl(root)
            self.assertEqual(result["counts"], {"ok": 1})
            self.assertIn("/suite", requests)

    def test_unlimited_crawl_depth_and_non_html_response(self):
        routes = {"/": html('<main><a href="/file">Fichier</a><a href="/a">A</a></main>'),
                  "/file": (200, {"Content-Type": "application/pdf"}, b"%PDF"),
                  "/a": html('<main><a href="/deeper">Suite</a></main>'), "/deeper": html("<main>Fin</main>")}
        with website(routes) as (root, requests):
            result = self.run_crawl(root)
            self.assertEqual(result["counts"], {"error": 1, "ok": 3})
            self.assertIn("/deeper", requests)

    def test_interruption_rolls_back_page_and_can_resume(self):
        routes = {"/": html('<main><a href="/a">A</a></main>'), "/a": html('<main>Suite</main>')}
        with website(routes) as (root, requests):
            with patch("scrapping.crawler.extract_page", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_crawl(root)
            with closing(sqlite3.connect(self.root / "crawl/crawl.sqlite3")) as connection:
                self.assertEqual(connection.execute("SELECT url,status FROM pages").fetchall(), [(root + "/", "pending")])
            self.assertEqual(self.run_crawl(root)["counts"], {"ok": 2})

    def test_retries_network_errors_at_most_twice_across_resumption(self):
        calls = 0

        def temporary_failure():
            nonlocal calls
            calls += 1
            return (503, {}, "indisponible") if calls == 1 else html("<main>Rétabli</main>")

        routes = {"/": html('<main><a href="/temporary">Temporaire</a><a href="/failure">Échec</a></main>'),
                  "/temporary": temporary_failure, "/failure": (503, {}, "indisponible")}
        with website(routes) as (root, requests):
            self.assertEqual(self.run_crawl(root)["counts"], {"error": 1, "ok": 2})
            self.run_crawl(root)
            self.assertEqual(requests.count("/temporary"), 2)
            self.assertEqual(requests.count("/failure"), 2)
            with closing(sqlite3.connect(self.root / "crawl/crawl.sqlite3")) as connection:
                self.assertEqual(connection.execute("SELECT max(attempts) FROM pages").fetchone()[0], 2)

    def test_crawl_follows_a_long_chain_to_its_last_page(self):
        routes = {f"/{index}": html(f'<main>Page {index}<a href="/{index + 1}">Suite</a></main>')
                  for index in range(60)}
        routes["/"] = html('<main><a href="/0">Départ</a></main>')
        routes["/60"] = html("<main>Fin</main>")
        with website(routes) as (root, requests):
            self.assertEqual(self.run_crawl(root)["counts"], {"ok": 62})
            self.assertEqual(len(requests), 62)
            self.assertIn("/60", requests)

    def test_second_interruption_does_not_allow_a_third_attempt(self):
        with website({"/": html("<main>Texte</main>")}) as (root, requests):
            for _ in range(2):
                with patch("scrapping.crawler.extract_page", side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.run_crawl(root)
            self.assertEqual(self.run_crawl(root)["counts"], {"error": 1})
            self.assertEqual(requests.count("/"), 2)

    def test_large_html_and_markdown_are_not_limited(self):
        content = "Texte complet. " * 150_000
        with website({"/": html(f"<main>{content}</main>")}) as (root, _):
            self.assertEqual(self.run_crawl(root)["counts"], {"ok": 1})
            document_path = next((self.root / "crawl/documents").glob("*.json"))
            self.assertEqual(json.loads(document_path.read_text())["content"], content.strip())

    def test_rejects_bad_limits_before_any_network_call(self):
        with self.assertRaises(ValueError):
            self.run_crawl("https://example.org", replace(self.limits, timeout_seconds=0))


if __name__ == "__main__":
    unittest.main()
