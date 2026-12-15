from __future__ import annotations

from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import tempfile
import subprocess
import time
import unittest
from unittest.mock import patch
from zoneinfo import ZoneInfo

from slm.evaluation import score_predictions
from slm.python_policy import validate_python
from slm.tools import ToolLimits, ToolSession
from tests.support import DocumentSession, LocalFiles, URL


class PythonTests(DocumentSession):
    """Exécutent réellement Bubblewrap : aucun repli sur exec dans les tests."""

    def test_basic_python_and_session_document_operations(self):
        result = self.session.run(f'''
class Aide:
    def __init__(self, value):
        self.value = value

def carres(n):
    return [i * i for i in range(n)]

print(Aide(sum(carres(5))).value)
print(search("logement")["content"])
print(grep({self.document.id!r}, "LOGEMENT")["content"])
display({self.document.id!r}, 0, 100)
print(eval("1+2"))
exec("print(42)")
''')
        self.assertEqual(result.status, "ok", result.error)
        self.assertIn("30\n", result.output)
        self.assertIn("Logement étudiant", result.output)
        self.assertIn("3\n42\n", result.output)
        self.assertEqual([op["name"] for op in self.session.operations], ["search", "grep", "display"])

    def test_failed_script_preserves_output_and_session_documents(self):
        result = self.session.run('saved = 42; print("Avant erreur"); 1 / 0')
        self.assertEqual(result.status, "error")
        self.assertEqual(result.output, "Avant erreur\n")
        self.assertIn("ZeroDivisionError", result.error)
        following = self.session.run(f'print("saved" in globals()); display({self.document.id!r})')
        self.assertEqual(following.status, "ok", following.error)
        self.assertTrue(following.output.startswith("False\n"))
        self.assertIn("Logement étudiant", following.output)

    def test_get_is_mediated_and_uses_only_http_get(self):
        class Response:
            url = URL
            def __enter__(self): return self
            def __exit__(self, *exc): pass
            def read(self, size): return b"<main>Logement actuel</main>"

        from email.message import Message
        response = Response()
        response.headers = Message()
        response.headers["Content-Type"] = "text/html; charset=utf-8"
        with patch("slm.tools.build_opener") as network:
            network.return_value.open.return_value = response
            document = self.session._fetch_document(URL)
            request = network.return_value.open.call_args.args[0]
            self.assertEqual(request.get_method(), "GET")
            self.assertEqual(request.full_url, URL)
        # Le téléchargement réel est supervisé séparément ; le modèle reste isolé.
        completed = subprocess.CompletedProcess([], 0, json.dumps({"status": "ok", "document": asdict(document)}))
        with patch("slm.tools.subprocess.run", return_value=completed) as downloader:
            result = self.session.run(f'page = get({URL!r}); display(page["document"])')
            self.assertEqual(result.status, "ok", result.error)
            self.assertIn("Logement actuel", result.output)
            self.assertEqual(downloader.call_args.kwargs["env"], {})
            self.assertGreater(downloader.call_args.kwargs["timeout"], 0)
        self.assertEqual(self.session.operations[0], {"name": "get", "status": "ok"})

    def test_get_has_a_total_deadline(self):
        with patch("slm.tools.subprocess.run", side_effect=subprocess.TimeoutExpired("get", 0.1)):
            result = self.session.run(f"get({URL!r})")
        self.assertEqual(result.status, "error")
        self.assertIn("Durée maximale du GET", result.error)

    def test_get_rejects_non_html_and_oversized_responses(self):
        from email.message import Message
        from io import BytesIO
        self.session.limits = replace(self.session.limits, max_html_bytes=16)
        for content_type, body, error in (("application/pdf", b"%PDF", "pages HTML"),
                                          ("text/html", b"<main>" + b"x" * 32, "trop volumineuse")):
            with self.subTest(content_type=content_type), patch("slm.tools.build_opener") as network:
                response = network.return_value.open.return_value.__enter__.return_value
                response.url = URL
                response.headers = Message()
                response.headers["Content-Type"] = content_type
                response.read.side_effect = BytesIO(body).read
                with self.assertRaisesRegex(ValueError, error):
                    self.session._fetch_document(URL)
                if content_type != "text/html":
                    response.read.assert_not_called()

    def test_trusted_get_helper_validates_urls_without_network(self):
        payload = json.dumps({"url": "https://example.com/", "limits": asdict(ToolLimits())})
        import sys
        completed = subprocess.run([sys.executable, "-I", "-B", "slm/_fetch_worker.py"],
                                   input=payload, capture_output=True, text=True, env={}, timeout=3)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["status"], "error")


    def test_date_and_now_use_configured_timezone(self):
        before = datetime.now(ZoneInfo("Europe/Paris"))
        result = self.session.run('print(date()); print(now())')
        after = datetime.now(ZoneInfo("Europe/Paris"))
        self.assertEqual(result.status, "ok", result.error)
        day, stamp = result.output.splitlines()
        self.assertIn(day, {before.date().isoformat(), after.date().isoformat()})
        self.assertLessEqual(before, datetime.fromisoformat(stamp))
        self.assertLessEqual(datetime.fromisoformat(stamp), after)

    def test_imports_and_open_are_rejected_before_startup(self):
        with patch("slm.tools.execute_python") as worker:
            for code in ('import os', 'from os import environ', 'open("secret")', '__import__("os")'):
                self.assertEqual(self.session.run(code).status, "error")
            worker.assert_not_called()

    def test_dynamic_imports_and_file_access_are_also_denied(self):
        for code in ('exec("import os")', 'eval("open")',
                     'get.__globals__["sys"].modules["io"].open("/worker.py")'):
            result = self.session.run(code)
            self.assertEqual(result.status, "error", result.output)

    def test_introspection_has_no_host_files_environment_or_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            sentinel = Path(temporary) / "private.txt"
            sentinel.write_text("private-test-data")
            code = f'''
os = get.__globals__["sys"].modules["os"]
print(os.path.exists({str(sentinel)!r}))
print(os.path.exists({str(Path(__file__).resolve().parents[1])!r}))
print(os.path.exists("/proc"))
print(os.environ.get("SLM_TEST_PRIVATE"))
print(os.listdir("/sys/class/net") if os.path.exists("/sys/class/net") else "no-host-network")
'''
            with patch.dict("os.environ", {"SLM_TEST_PRIVATE": "do-not-inherit"}):
                result = self.session.run(code)
            self.assertEqual(result.status, "ok", result.error)
            self.assertEqual(result.output, "False\nFalse\nFalse\nNone\nno-host-network\n")
            self.assertEqual(sentinel.read_text(), "private-test-data")

    def test_linux_isolation_blocks_host_network_without_python_filters(self):
        import socket
        from slm.python_runtime import sandbox_command
        # Programme de test de confiance : contourne volontairement les filtres
        # Python pour vérifier la frontière réseau du système lui-même.
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            probe = f"""
import socket
try:
    connection = socket.create_connection(("127.0.0.1", {port}), timeout=0.2)
except OSError:
    print("isolated")
else:
    connection.close()
    print("reachable")
"""
            completed = subprocess.run(sandbox_command()[:-1] + ["-c", probe],
                                       capture_output=True, text=True, env={}, timeout=3)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout, "isolated\n")

    def test_loop_is_stopped_by_wall_limit(self):
        self.session.limits = replace(self.session.limits, script_wall_seconds=0.3)
        start = time.monotonic()
        result = self.session.run("while True: pass")
        self.assertEqual(result.status, "error")
        self.assertIn("Durée maximale", result.error)
        self.assertLess(time.monotonic() - start, 3)

    def test_memory_and_output_limits(self):
        result = self.session.run('print("x" * 10000)')
        self.assertEqual(result.status, "ok", result.error)
        self.assertTrue(result.truncated)
        self.assertLessEqual(len(result.render()), self.session.limits.max_result_chars)
        result = self.session.run('a = "x" * 1000000000')
        self.assertEqual(result.status, "error")
        self.assertIn("MemoryError", result.error)

    def test_script_and_operation_budgets_cannot_be_bypassed_by_loops(self):
        self.session.limits = replace(self.session.limits, max_calls=2, max_scripts=1)
        result = self.session.run("for _ in range(3): print(date())")
        self.assertEqual(result.status, "error")
        self.assertEqual(self.session.calls, 2)
        self.assertEqual(len(self.session.operations), 2)
        self.assertEqual(self.session.run("print(1)").status, "error")

    def test_unavailable_sandbox_never_falls_back_to_host_execution(self):
        with patch("slm.python_runtime.shutil.which", return_value=None):
            result = self.session.run('print("must not execute")')
        self.assertEqual(result.status, "error")
        self.assertEqual(result.output, "")
        self.assertIn("Bubblewrap", result.error)

    def test_bad_urls_and_rpc_requests_never_reach_network(self):
        with patch("slm.tools.subprocess.run") as downloader:
            result = self.session.run('get("https://example.com/")')
            self.assertEqual(result.status, "error")
            for request in ({"op": "system", "args": ["id"]}, {"op": "get", "args": [URL], "method": "POST"},
                            {"op": "display", "args": [self.document.id, True, 10]}, [],
                            {"op": ["get"], "args": []}):
                self.assertEqual(self.session._operation(request, time.monotonic() + 1)["status"], "error")
            downloader.assert_not_called()

    def test_malformed_worker_result_is_rejected(self):
        code = 'get.__globals__["sys"].__stdout__.write(\'{"done":true,"status":[],"output":"","error":"","truncated":false}\\n\')'
        result = self.session.run(code)
        self.assertEqual(result.status, "error")
        self.assertIn("Canal du worker invalide", result.error)

    def test_config_loads_python_limits(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "tools.toml"
            config.write_text('[tools]\nallowed_hosts = ["example.org"]\nmax_scripts = 2\ntimezone = "UTC"\n')
            with ToolSession.from_config(config) as session:
                self.assertEqual(session.limits.allowed_hosts, ("example.org",))
                self.assertEqual(session.limits.max_scripts, 2)
                self.assertEqual(session.limits.timezone, "UTC")


class PythonEvaluationTests(LocalFiles):
    def test_scoring_validates_scripts_without_executing_them(self):
        ref = self.write_rows("ref.jsonl", {"id": "a", "required_operations": ["date"], "required_terms": ["décembre"]})
        pred = self.write_rows("pred.jsonl", {"id": "a", "scripts": ['raise RuntimeError("Ne pas exécuter")'],
                                            "operations": [{"name": "date", "status": "ok"}], "answer": "7 décembre"})
        result = score_predictions(ref, pred)
        self.assertEqual(result["script_validity_proxy"], 1)
        self.assertEqual(result["task_success_proxy"], 1)
        self.write_rows("pred.jsonl", {"id": "a", "scripts": ["import os"], "answer": "décembre"})
        result = score_predictions(ref, pred)
        self.assertEqual(result["script_validity_proxy"], 0)
        self.assertEqual(result["task_success_proxy"], 0)

    def test_scores_require_successful_operations_and_supported_citations(self):
        reference = {"id": "a", "required_operations": ["date"], "required_urls": [URL], "supported_urls": [URL]}
        ref = self.write_rows("ref.jsonl", reference)
        valid = {"id": "a", "answer": "Le 7 décembre.", "operations": [{"name": "date", "status": "ok"}], "urls": [URL]}
        for changes, success, accuracy in (({}, 1, 1), ({"answer": " "}, 0, 1), ({"operations": []}, 0, 1),
                                           ({"operations": [{"name": "date", "status": "error"}]}, 0, 1),
                                           ({"urls": []}, 0, None),
                                           ({"urls": [URL, "https://example.org/invente"]}, 0, 0.5)):
            with self.subTest(changes=changes):
                pred = self.write_rows("pred.jsonl", {**valid, **changes})
                scores = score_predictions(ref, pred)
                self.assertEqual(scores["task_success_proxy"], success)
                self.assertEqual(scores["source_accuracy_proxy"], accuracy)

    def test_scoring_rejects_vacuous_or_malformed_criteria(self):
        pred = self.write_rows("pred.jsonl", {"id": "a", "answer": "OK"})
        for fields in ({}, {"required_terms": "OK"}, {"required_terms": [""]},
                       {"required_operations": ["inconnue"]}, {"required_urls": [URL]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                score_predictions(self.write_rows("ref.jsonl", {"id": "a", **fields}), pred)

    def test_global_return_is_not_a_valid_script(self):
        with self.assertRaises(SyntaxError):
            validate_python("return 42")


if __name__ == "__main__":
    unittest.main()
