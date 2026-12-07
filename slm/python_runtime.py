"""Exécution Linux isolée et médiation JSON des opérations autorisées.

Aucun exec de code généré dans le processus hôte, aucun repli non isolé.
Le worker est considéré comme non fiable, y compris ses messages JSON.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import sys
import time
from typing import BinaryIO, Callable


@dataclass(frozen=True)
class ScriptResult:
    status: str
    output: str = ""
    error: str = ""
    truncated: bool = False

    def render(self) -> str:
        return f"Statut : {self.status}\nTronqué : {'oui' if self.truncated else 'non'}\nErreur : {self.error}\nSortie :\n{self.output}"


def sandbox_command() -> list[str]:
    executable = shutil.which("bwrap")
    if sys.platform != "linux" or executable is None:
        raise ValueError("Exécution Python indisponible : Linux et Bubblewrap sont requis")
    runtime = Path(sys.base_prefix).resolve()
    interpreter = Path(sys.executable).resolve().relative_to(runtime)
    command = [executable, "--unshare-all", "--unshare-user", "--disable-userns", "--assert-userns-disabled",
               "--cap-drop", "ALL", "--die-with-parent", "--new-session", "--clearenv",
               "--ro-bind", str(runtime), "/runtime",
               "--ro-bind", str(Path(__file__).with_name("_python_worker.py")), "/worker.py"]
    # Bibliothèques partagées du système ; aucun /home, /etc, /proc ou /run monté.
    for directory in ("/usr/lib", "/usr/lib64", "/lib", "/lib64"):
        if Path(directory).exists():
            command.extend(("--ro-bind", directory, directory))
    command.extend(("--dir", "/tmp", "--chdir", "/tmp", "--remount-ro", "/",
                    f"/runtime/{interpreter}", "-I", "-S", "-B", "-u", "/worker.py"))
    return command


def _write_before(stream: BinaryIO, data: bytes, deadline: float) -> bool:
    """Écrire entièrement sans dépasser l'échéance, même si le worker ne lit plus."""
    os.set_blocking(stream.fileno(), False)
    pending = memoryview(data)
    with selectors.DefaultSelector() as writer:
        writer.register(stream, selectors.EVENT_WRITE)
        while pending:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not writer.select(remaining):
                return False
            try:
                pending = pending[os.write(stream.fileno(), pending):]
            except BlockingIOError:
                continue
    return True


def execute_python(code: str, *, wall_seconds: float, cpu_seconds: int, memory_bytes: int,
                   output_chars: int, operation: Callable[[object], dict]) -> ScriptResult:
    command = sandbox_command()
    payload = {"code": code, "cpu_seconds": cpu_seconds, "memory_bytes": memory_bytes, "output_chars": output_chars}
    deadline = time.monotonic() + wall_seconds
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env={}, bufsize=0, start_new_session=True) as process:
        assert process.stdin is not None and process.stdout is not None and process.stderr is not None
        try:
            # Le worker lit cette ligne avant tout code généré ; taille bornée par validate_python.
            data = (json.dumps(payload, ensure_ascii=True) + "\n").encode()
            if not _write_before(process.stdin, data, deadline):
                return ScriptResult("error", error="Démarrage du worker trop long")
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ, "stdout")
                selector.register(process.stderr, selectors.EVENT_READ, "stderr")
                buffer = bytearray()
                diagnostics = bytearray()
                while selector.get_map():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return ScriptResult("error", error="Durée maximale du script dépassée")
                    for key, _ in selector.select(remaining):
                        chunk = os.read(key.fileobj.fileno(), 4096)
                        if not chunk:
                            selector.unregister(key.fileobj)
                            continue
                        if key.data == "stderr":
                            diagnostics.extend(chunk)
                            if len(diagnostics) > 4096:
                                return ScriptResult("error", error="Diagnostics du worker trop volumineux")
                            continue
                        buffer.extend(chunk)
                        if len(buffer) > 65_536:
                            return ScriptResult("error", error="Message du worker trop volumineux")
                        while b"\n" in buffer:
                            line, _, rest = buffer.partition(b"\n")
                            buffer = bytearray(rest)
                            message = json.loads(line)
                            if isinstance(message, dict) and message.get("done") is True:
                                if (not isinstance(message.get("status"), str) or message["status"] not in {"ok", "error"}
                                        or not isinstance(message.get("output"), str)
                                        or not isinstance(message.get("error"), str)
                                        or not isinstance(message.get("truncated"), bool)):
                                    raise ValueError("Résultat du worker invalide")
                                return ScriptResult(message["status"], message["output"][:output_chars],
                                                    message["error"][:200], message["truncated"] or len(message["output"]) > output_chars)
                            response = operation(message)
                            if time.monotonic() >= deadline:
                                return ScriptResult("error", error="Durée maximale du script dépassée")
                            encoded = (json.dumps(response, ensure_ascii=True) + "\n").encode()
                            if len(encoded) > 65_536:
                                raise ValueError("Résultat d'opération trop volumineux")
                            if not _write_before(process.stdin, encoded, deadline):
                                return ScriptResult("error", error="Canal du worker bloqué")
                detail = diagnostics.decode("utf-8", errors="replace")[:300].strip()
                return ScriptResult("error", error="Worker arrêté ou isolation indisponible" + (f" : {detail}" if detail else ""))
        except (ValueError, OSError, UnicodeError, RecursionError) as error:
            return ScriptResult("error", error=f"Canal du worker invalide ({type(error).__name__})")
        finally:
            # Inclut les descendants éventuels ; le namespace PID meurt avec bwrap.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
