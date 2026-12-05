from __future__ import annotations

from contextlib import closing, contextmanager, redirect_stdout
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from scrapping.crawler import CrawlLimits, Site, crawl, discover_links, normalize_url


@contextmanager
def website(routes: dict):
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            status, headers, body = routes.get(self.path, (404, {"Content-Type": "text/plain"}, "absent"))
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


class CrawlerTests(unittest.TestCase):
    limits = CrawlLimits(max_pages_per_site=20, max_depth=3, delay_seconds=0)

    def run_crawl(self, root, directory, limits=None):
        path = Path(directory)
        (path / "sources").write_text(root + "/\n", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            return crawl(path / "sources", path / "crawl", limits=limits or self.limits)

    def test_normalization_and_host_boundary(self):
        self.assertEqual(normalize_url("https://example.org:443/a?utm_source=x&b=2&a=1#title"), "https://example.org/a?a=1&b=2")
        site = Site.from_url("https://example.org/")
        for url in ("https://example.org.evil.test/", "https://sub.example.org/", "http://example.org/", "https://example.org:444/"):
            with self.assertRaises(ValueError):
                site.check(url)
        links = discover_links('<base href="/services/"><nav><a href="a">A</a></nav><a href="https://other.test">X</a><a href="guide.pdf">PDF</a>', "https://example.org/", site)
        self.assertEqual(links, ["https://example.org/services/a"])

    def test_internal_crawl_robots_navigation_and_external_redirect(self):
        external_routes = {"/": html("<main>Externe</main>")}
        with website(external_routes) as (external, external_requests):
            routes = {
                "/robots.txt": (200, {"Content-Type": "text/plain"}, "User-agent: *\nDisallow: /private\n"),
                "/": html(f'''<nav><a href="/services">Services</a></nav><main><h1>Accueil</h1>
                    <a href="/services?utm_source=test#x">Doublon</a><a href="/private">Interdit</a>
                    <a href="{external}/">Externe</a><a href="/redirect">Redirection</a>
                    <a href="/guide.pdf">PDF</a></main><footer><a href="/contact">Contact</a></footer>'''),
                "/services": html('<main><h1>Services</h1><button>Aide au logement</button></main>'),
                "/contact": html('<main>Contact scolarité</main>'),
                "/redirect": (302, {"Location": external + "/"}, ""),
            }
            with website(routes) as (root, requests), tempfile.TemporaryDirectory() as temporary:
                result = self.run_crawl(root, temporary)
                self.assertEqual(result["counts"]["ok"], 3)
                self.assertEqual(result["counts"]["blocked"], 1)
                self.assertNotIn("/private", requests)
                self.assertNotIn("/guide.pdf", requests)
                self.assertEqual(requests.count("/services"), 1)
                self.assertFalse(external_requests)
                output = Path(temporary) / "crawl"
                rows = [json.loads(line) for line in (output / "manifest.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 3)
                self.assertTrue(all((output / row["path"]).exists() for row in rows))
                documents = [json.loads(path.read_text()) for path in (output / "documents").glob("*.json")]
                self.assertTrue(any("Aide au logement" in doc["content"] for doc in documents))
                self.assertTrue(any("Contact" in doc["footer"] for doc in documents))

    def test_resumption_preserves_pending_queue_and_does_not_refetch(self):
        routes = {"/": html('<main><a href="/a">A</a><a href="/b">B</a></main>'),
                  "/a": html('<main>Une aide.</main>'), "/b": html('<main>Une bourse.</main>')}
        with website(routes) as (root, requests), tempfile.TemporaryDirectory() as temporary:
            first = self.run_crawl(root, temporary, replace(self.limits, max_pages_per_site=1))
            self.assertEqual(first["counts"], {"ok": 1, "pending": 2})
            second = self.run_crawl(root, temporary)
            self.assertEqual(second["counts"], {"ok": 3})
            self.assertEqual(requests.count("/"), 1)
            self.assertEqual(len((Path(temporary) / "crawl/manifest.jsonl").read_text().splitlines()), 3)

    def test_redirect_to_robots_disallowed_page_is_not_requested(self):
        routes = {"/robots.txt": (200, {}, "User-agent: *\nDisallow: /private\n"),
                  "/": (302, {"Location": "/private"}, ""), "/private": html("<main>secret</main>")}
        with website(routes) as (root, requests), tempfile.TemporaryDirectory() as temporary:
            result = self.run_crawl(root, temporary)
            self.assertEqual(result["counts"], {"blocked": 1})
            self.assertNotIn("/private", requests)

    def test_depth_and_non_html_response(self):
        routes = {"/": html('<main><a href="/file">Fichier</a><a href="/a">A</a></main>'),
                  "/file": (200, {"Content-Type": "application/pdf"}, b"%PDF"),
                  "/a": html('<main><a href="/deeper">Suite</a></main>'), "/deeper": html("<main>Fin</main>")}
        with website(routes) as (root, requests), tempfile.TemporaryDirectory() as temporary:
            result = self.run_crawl(root, temporary, replace(self.limits, max_depth=1))
            self.assertEqual(result["counts"], {"error": 1, "ok": 2})
            self.assertNotIn("/deeper", requests)

    def test_interruption_rolls_back_page_and_can_resume(self):
        routes = {"/": html('<main><a href="/a">A</a></main>'), "/a": html('<main>Suite</main>')}
        with website(routes) as (root, requests), tempfile.TemporaryDirectory() as temporary:
            with patch("scrapping.crawler.extract_page", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    self.run_crawl(root, temporary)
            with closing(sqlite3.connect(Path(temporary) / "crawl/crawl.sqlite3")) as connection:
                self.assertEqual(connection.execute("SELECT url,status FROM pages").fetchall(), [(root + "/", "pending")])
            self.assertEqual(self.run_crawl(root, temporary)["counts"], {"ok": 2})

    def test_rejects_bad_limits_before_any_network_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                self.run_crawl("https://example.org", temporary, replace(self.limits, max_pages_per_site=0))


if __name__ == "__main__":
    unittest.main()
