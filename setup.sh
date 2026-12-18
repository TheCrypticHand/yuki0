#!/usr/bin/env bash
# Create a virtual environment and install PyTorch plus this project.
# Linux, macOS, and cloud GPU images (Colab, Kaggle, RunPod, Vast).
# Notebooks that already provide PyTorch keep that install unless --force-torch is set.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

CHANNEL="${LM_TORCH_CHANNEL:-auto}"
SKIP_VENV=0
FORCE_TORCH=0
FORCE_VENV=0

usage() {
  cat <<'EOF'
Usage: bash setup.sh [options]

Options:
  --torch CHANNEL   auto (default), cu124, cu121, cu126, cu128, cpu, or default.
                    auto uses a CUDA wheel when nvidia-smi exists, the default
                    macOS wheel (Metal), or a CPU wheel otherwise.
                    The LM_TORCH_CHANNEL environment variable sets the same value
                    when this flag is omitted.
  --skip-venv       Install into the current Python. This is the default in Colab and Kaggle.
  --venv            Create .venv even in a notebook.
  --force-torch     Reinstall PyTorch even if it already imports.
  -h, --help        Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --torch)
      CHANNEL="$2"
      shift 2
      ;;
    --skip-venv)
      SKIP_VENV=1
      shift
      ;;
    --venv)
      FORCE_VENV=1
      shift
      ;;
    --force-torch)
      FORCE_TORCH=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "$CHANNEL" in
  auto|cu128|cu126|cu124|cu121|cpu|default) ;;
  *)
    echo "Unknown torch channel: $CHANNEL" >&2
    exit 1
    ;;
esac

in_notebook=0
if [[ -n "${COLAB_RELEASE_TAG:-}" || -n "${COLAB_GPU:-}" || -n "${KAGGLE_KERNEL_RUN_TYPE:-}" ]]; then
  in_notebook=1
fi
if [[ "$in_notebook" -eq 1 && "$FORCE_VENV" -eq 0 ]]; then
  SKIP_VENV=1
  echo "Notebook environment detected. Installing into the current Python."
  echo "Pass --venv to create a virtual environment instead."
fi

if [[ "$SKIP_VENV" -eq 0 ]]; then
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    PY_BOOT="${PYTHON:-python3}"
    "$PY_BOOT" -m venv "$ROOT/.venv"
  fi
  PY="$ROOT/.venv/bin/python"
else
  if command -v python3 >/dev/null 2>&1; then
    PY="$(command -v python3)"
  else
    PY="$(command -v python)"
  fi
fi

"$PY" - <<'PY'
import sys
if sys.version_info < (3, 10):
    raise SystemExit(f"Python 3.10 or newer is required, found {sys.version.split()[0]}")
PY

"$PY" -m pip install --upgrade pip

if [[ "$CHANNEL" == "auto" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    CHANNEL="default"
  elif command -v nvidia-smi >/dev/null 2>&1; then
    CHANNEL="cu124"
  else
    CHANNEL="cpu"
  fi
  echo "Selected PyTorch channel: $CHANNEL"
fi

install_torch=1
if [[ "$FORCE_TORCH" -eq 0 ]]; then
  if "$PY" -c "import torch" >/dev/null 2>&1; then
    if [[ "$in_notebook" -eq 1 ]]; then
      install_torch=0
      echo "PyTorch is already installed. Pass --force-torch to replace it."
    fi
  fi
fi

if [[ "$install_torch" -eq 1 ]]; then
  if [[ "$CHANNEL" == "cpu" ]]; then
    "$PY" -m pip install --upgrade torch --index-url https://download.pytorch.org/whl/cpu
  elif [[ "$CHANNEL" == "default" ]]; then
    "$PY" -m pip install --upgrade torch
  else
    "$PY" -m pip install --upgrade torch --index-url "https://download.pytorch.org/whl/${CHANNEL}"
  fi
fi

if ! "$PY" -m pip install -r "$ROOT/requirements.txt"; then
  echo "Full requirements install failed. Retrying without bitsandbytes." >&2
  echo "NF4 QLoRA needs an NVIDIA GPU and bitsandbytes. The from-scratch track does not." >&2
  filtered="$(mktemp)"
  grep -vi '^bitsandbytes' "$ROOT/requirements.txt" > "$filtered"
  "$PY" -m pip install -r "$filtered"
  rm -f "$filtered"
fi

"$PY" -m pip install --no-deps -e "$ROOT"

echo
"$PY" -m lmkit.hardware
"$PY" - "$CHANNEL" <<'PY'
import shutil, sys
import torch
channel = sys.argv[1]
print(f"torch {torch.__version__}")
print(f"cuda_available {torch.cuda.is_available()}")
if torch.cuda.is_available():
    name = torch.cuda.get_device_name(0)
    major, minor = torch.cuda.get_device_capability(0)
    print(f"gpu {name}")
    print(f"capability {major}.{minor}")
    print("recommended_precision " + ("fp16" if major < 8 else "bf16"))
    if "2080" in name:
        print("This is an RTX 2080-class GPU. Train and chat with --profile rtx_2080_super.")
elif channel != "cpu" and shutil.which("nvidia-smi"):
    print("nvidia-smi is available but this PyTorch build cannot see a GPU.", file=sys.stderr)
    print("Re-run: bash setup.sh --force-torch --torch cu124", file=sys.stderr)
    raise SystemExit(2)
PY

echo
echo "Setup complete."
if [[ "$SKIP_VENV" -eq 0 ]]; then
  echo "Activate it with: source .venv/bin/activate"
fi
echo "Then, for example:"
echo "  python -m from_scratch.train --preset tiny --data examples/tiny_corpus.txt --output runs/tiny --steps 200 --profile rtx_2080_super"
