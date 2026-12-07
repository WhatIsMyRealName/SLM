"""Worker autonome lancé uniquement dans l'isolation Linux par python_runtime."""

from __future__ import annotations

import ast
import builtins
from contextlib import redirect_stdout, redirect_stderr
import json
import resource
import sys


# Ce fichier est monté seul dans le sandbox : aucune dépendance au projet.
def main() -> None:
    channel_in, channel_out = sys.stdin, sys.stdout
    payload = json.loads(channel_in.readline())
    for kind, value in ((resource.RLIMIT_AS, payload["memory_bytes"]),
                        (resource.RLIMIT_CPU, payload["cpu_seconds"]),
                        (resource.RLIMIT_NPROC, 0), (resource.RLIMIT_FSIZE, 0),
                        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_NOFILE, 32)):
        resource.setrlimit(kind, (value, value))

    def send(value):
        channel_out.write(json.dumps(value, ensure_ascii=True) + "\n")
        channel_out.flush()

    def rpc(name, *args):
        send({"op": name, "args": args})
        line = channel_in.readline(65_537)
        if not line or len(line) > 65_536:
            raise RuntimeError("Canal d'outil interrompu")
        result = json.loads(line)
        if result["status"] == "error":
            raise RuntimeError(result["error"])
        return result["value"]

    class Output:
        def __init__(self):
            self.parts = []
            self.size = 0
            self.truncated = False

        def write(self, text):
            available = max(0, payload["output_chars"] - self.size)
            self.parts.append(text[:available]) if available else None
            self.size += min(len(text), available)
            self.truncated |= len(text) > available
            return len(text)

        def flush(self):
            pass

    def display(document, start=0, length=2000):
        result = rpc("display", document, start, length)
        print(result["rendered"])

    # Ces interdictions rendent l'API explicite ; elles ne remplacent pas Bubblewrap.
    def unavailable(*args, **kwargs):
        raise PermissionError("Imports et accès aux fichiers non disponibles")

    def audit(event, args):
        if event in {"open", "import", "os.system", "os.fork", "os.posix_spawn", "subprocess.Popen", "socket.__new__"}:
            raise PermissionError("Opération système non disponible")

    code = payload["code"]
    tree = ast.parse(code, filename="<model>", mode="exec")
    if any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(tree)):
        raise ValueError("Les imports ne sont pas autorisés")
    compiled = compile(tree, "<model>", "exec")
    namespace = {"__name__": "__model__", "__builtins__": vars(builtins).copy(),
                 "get": lambda url: rpc("get", url),
                 "search": lambda query: rpc("search", query),
                 "grep": lambda document, query: rpc("grep", document, query),
                 "display": display,
                 "date": lambda: rpc("date"), "now": lambda: rpc("now")}
    namespace["__builtins__"].pop("open", None)
    namespace["__builtins__"].pop("__import__", None)
    builtins.open = unavailable
    builtins.__import__ = unavailable
    sys.addaudithook(audit)
    output = Output()
    status, error = "ok", ""
    with redirect_stdout(output), redirect_stderr(output):
        try:
            exec(compiled, namespace, namespace)
        except BaseException as exc:
            status = "error"
            # Ne pas exposer de traceback du worker ; conserver la sortie partielle.
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
    send({"done": True, "status": status, "output": "".join(output.parts),
          "error": error, "truncated": output.truncated})


if __name__ == "__main__":
    main()
