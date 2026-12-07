"""Helper de confiance : un GET HTML, arrêté par l'hôte à son échéance totale.

Il ne reçoit et n'exécute jamais le code généré par le modèle.
"""

from dataclasses import asdict
import json
from pathlib import Path
import resource
import sys

# -I ignore le répertoire du script ; charger uniquement le projet identifié.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from slm.tools import ToolLimits, ToolSession


def main() -> None:
    payload = json.load(sys.stdin)
    values = payload["limits"]
    values["allowed_hosts"] = tuple(values["allowed_hosts"])
    limits = ToolLimits(**values)
    # Borner aussi le travail du parseur sur un HTML hostile.
    for kind, value in ((resource.RLIMIT_AS, limits.script_memory_bytes),
                        (resource.RLIMIT_CPU, limits.script_cpu_seconds),
                        (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(kind, (value, value))
    try:
        with ToolSession(limits) as session:
            document = session._fetch_document(payload["url"])
        result = {"status": "ok", "document": asdict(document)}
    except Exception as error:
        result = {"status": "error", "error": f"{type(error).__name__}: {str(error)[:200]}"}
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
