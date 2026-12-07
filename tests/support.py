"""Fichiers locaux temporaires nettoyés par unittest, même après un échec."""

import json
from pathlib import Path
import tempfile
import unittest

from scrapping.pages import extract_page
from slm.tools import ToolSession

URL = "https://ma-vie-etudiante.centralelille.fr/demarches"


class DocumentSession(unittest.TestCase):
    html = "<main><h1>Aides</h1><p>Logement étudiant.</p></main>"

    def setUp(self):
        self.session = self.enterContext(ToolSession())
        self.document = extract_page(self.html, URL)
        self.session.add(self.document)


class LocalFiles(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def write_rows(self, name: str, *rows: dict) -> Path:
        path = self.root / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path
