#!/usr/bin/env bash
# Synchronise uniquement le venv du dépôt, indépendamment du shell ou notebook actif.
set -euo pipefail
cd "$(dirname "$0")"
export UV_PROJECT_ENVIRONMENT="$PWD/.venv"

profile=${1:-auto}
if (( $# > 1 )) || [[ ! $profile =~ ^(auto|cpu|cuda)$ ]]; then
    echo "Usage: $0 [auto|cpu|cuda]" >&2
    exit 2
fi
if ! command -v uv >/dev/null; then
    echo "Installez uv avec python3 -m pip install uv, puis relancez le script." >&2
    exit 1
fi

if [[ $profile == auto ]]; then
    profile=cpu
    if [[ -n ${CUDA_VISIBLE_DEVICES-all} && ${CUDA_VISIBLE_DEVICES-all} != -1 ]] && command -v nvidia-smi >/dev/null; then
        if ! devices=$(nvidia-smi --query-gpu=uuid --format=csv,noheader); then
            echo "Échec de nvidia-smi. Vérifiez le pilote ou choisissez explicitement cpu." >&2
            exit 1
        fi
        if [[ $devices == *GPU-* ]]; then
            profile=cuda
        fi
    fi
fi
if [[ $profile == cuda && $(uname -sm) != "Linux x86_64" ]]; then
    echo "Le profil CUDA cible Linux x86_64." >&2
    exit 1
fi
echo "Profil PyTorch sélectionné : $profile"
uv sync --locked --no-default-groups --group "$profile"
uv pip check --python .venv/bin/python
.venv/bin/python - "$profile" <<'PY'
import sys
import torch

device = sys.argv[1]
if device == "cuda":
    if not torch.cuda.is_available():
        sys.exit("CUDA indisponible. Vérifiez le pilote, le GPU et CUDA_VISIBLE_DEVICES.")
    print(torch.cuda.get_device_name(0))
elif torch.version.cuda is not None:
    sys.exit("Le profil CPU a installé une distribution CUDA inattendue.")
x = torch.ones((16, 16), device=device)
if (x @ x).sum().item() != 4096:
    sys.exit("Échec du calcul de contrôle.")
print(f"Python {sys.version.split()[0]} · PyTorch {torch.__version__} · {device} opérationnel")
PY
