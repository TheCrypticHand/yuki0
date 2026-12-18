# Local uncensored LM

Two ways to train and run a local language model, in one repository:

1. **`from_scratch/`** — a decoder-only transformer you train yourself, including the byte-level BPE tokenizer. Presets are about 15M, 51M, and 125M parameters, sized so the 8 GB preset fits an RTX 2080 Super.
2. **`open_base/`** — the practical path on an open-weight chat model. It can orthogonalize a measured refusal direction (abliteration) and then fine-tune with 4-bit QLoRA. Chat loads the 4-bit base plus an optional LoRA adapter and accepts any system prompt you pass.

Nothing here is wired to a particular machine. Paths come from the command line, hardware is detected when the process starts, and setup scripts cover Windows, Linux, macOS, and common cloud GPU hosts.

You supply the data. You are responsible for following the law and the license of any base model you download (including the Qwen license, which you accept on the model page). The shipped abliteration files are short questions used only to measure a direction in residual space. They do not contain answers.

## What you need

- Python 3.10 or newer
- PyTorch is installed by `setup.ps1` / `setup.sh`. It is not pinned in `requirements.txt` because the wheel depends on the machine.
- NVIDIA GPU (optional). An RTX 2080 Super is compute capability 7.5: FP16 and NF4 work, native BF16 does not. Ampere and newer (capability 8.0+) use BF16 when precision is `auto`.
- Apple Silicon uses the MPS backend when it is available. Otherwise the code falls back to CPU and FP32.
- Disk for your corpus and, on the open-weight path, the downloaded model. A 3B model in FP16 is several gigabytes; NF4 is smaller.

`python -m lmkit.hardware` prints the device, precision, and profile the process would use.

## Windows (PowerShell)

From the repository root, in PowerShell 5.1 or newer:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
.\.venv\Scripts\Activate.ps1
python -m lmkit.hardware --profile rtx_2080_super
```

`setup.ps1` creates `.venv`, installs a CUDA 12.4 PyTorch wheel when `nvidia-smi` is on `PATH` (that wheel supports the RTX 2080 Super), then installs the rest of the dependencies. Without a GPU it installs the CPU wheel.

```powershell
.\setup.ps1 -Torch cpu
.\setup.ps1 -ForceTorch -Torch cu124
```

## Linux and macOS

```bash
bash setup.sh
source .venv/bin/activate
python -m lmkit.hardware
```

On Linux, `nvidia-smi` selects the `cu124` wheel. macOS uses the default PyPI wheel so Metal (MPS) is available. A machine with no NVIDIA driver gets the CPU wheel.

```bash
bash setup.sh --torch cpu
bash setup.sh --force-torch --torch cu124
```

## Google Colab, Kaggle, RunPod, Vast.ai

These hosts already have Python and, on GPU runtimes, a driver. Clone this repository into the notebook or VM, then:

```bash
bash setup.sh
```

In Colab and Kaggle the script installs into the current interpreter and leaves an existing PyTorch install alone. Pass `--force-torch` if you need to replace it, or `--venv` if you want a virtual environment. On a RunPod or Vast GPU VM the same script creates `.venv` and installs the CUDA wheel.

A typical Colab cell, after the clone:

```python
!bash setup.sh
!python -m lmkit.hardware
```

Keep `--profile rtx_2080_super` only when you want the 8 GB Turing preset (FP16, the batch sizes below). On an A10, A100, L4, or 4090, leave the profile on `auto` so the code picks BF16 and a larger memory bucket from the GPU it sees. If unified memory or VRAM is not reported, set `LM_VRAM_GB` or pass `--vram-gb`.

## Docker

The image installs the CUDA 12.4 PyTorch wheel. The host driver must support CUDA 12.4. An RTX 2080 Super with a current driver does.

```bash
docker build -t local-lm .
docker run --gpus all local-lm
```

CPU image, without bitsandbytes:

```bash
docker build --build-arg LM_TORCH_CHANNEL=cpu --build-arg INSTALL_BNB=0 -t local-lm:cpu .
```

Override the command to train, for example:

```bash
docker run --gpus all -v "$PWD/runs:/app/runs" local-lm \
  python -m from_scratch.train --preset tiny --data examples/tiny_corpus.txt \
  --output runs/tiny --steps 200 --profile rtx_2080_super
```

## Hardware selection

Checked in this order: command-line flags, then environment variables, then detection.

| Variable | Values | Meaning |
| --- | --- | --- |
| `LM_DEVICE` | `auto`, `cpu`, `cuda`, `mps` | Where tensors live |
| `LM_PRECISION` | `auto`, `fp16`, `bf16`, `fp32` | Mixed precision |
| `LM_PROFILE` | `auto`, `rtx_2080_super`, `cpu`, `cuda`, `mps` | Hyperparameter preset |
| `LM_VRAM_GB` | number | Budget when the driver does not report it |
| `LM_RAM_GB` | number | Used for abliteration CPU offload |
| `LM_CUDA_INDEX` | integer | Which CUDA device |

`auto` precision is FP16 on Turing (capability below 8.0), BF16 on capability 8.0 and above, FP16 on MPS, and FP32 on CPU. The `rtx_2080_super` profile always selects FP16 on CUDA, including if you pin that profile on a newer GPU, and it always uses the 8 GB training table below. Requesting `--precision bf16` with that profile, or on a Turing GPU, is an error.

FP16 training uses `torch.amp` and `GradScaler` on CUDA only. Master weights stay FP32. Inference may cast the model to FP16 or BF16.

## From-scratch model

RMSNorm, RoPE, SwiGLU, grouped-query attention, PyTorch scaled dot-product attention, tied embeddings, and a KV cache for generation. Presets (tied parameter counts):

| Preset | Parameters | d_model | Layers | Heads / KV | Vocab target |
| --- | ---: | ---: | ---: | --- | ---: |
| tiny | 15,735,168 | 384 | 8 | 6 / 2 | 8192 |
| small | 50,868,736 | 512 | 12 | 8 / 4 | 16384 |
| medium | 125,264,640 | 768 | 16 | 12 / 4 | 32000 |

Default training settings for the RTX 2080 Super (`--profile rtx_2080_super`, or `auto` on an ~8 GB GPU). Effective batch is `batch × grad_accum`.

| Preset | Batch | Accum | Seq | LR | Grad checkpoint |
| --- | ---: | ---: | ---: | ---: | --- |
| tiny | 8 | 4 | 512 | 3e-4 | no |
| small | 2 | 8 | 512 | 3e-4 | yes |
| medium | 1 | 16 | 512 | 2e-4 | yes |

32 GB of system RAM is enough for these presets. If the 8 GB card runs out of memory, lower `--seq-len` first. CPU defaults are smaller (tiny: batch 4, seq 128). 12 GB, 16 GB, and 24 GB buckets raise sequence length when the profile is `auto`.

### Data

- `.txt` — paragraphs separated by blank lines, used as raw pretrain text
- `.jsonl` / `.json` — `messages` chats, `instruction`/`output` (Alpaca-style), `prompt`/`response`, or a `text` field

`examples/tiny_corpus.txt`, `examples/sft_sample.jsonl`, and `examples/instruction_sample.jsonl` are small files you can point the CLIs at. Put a real corpus anywhere you like and pass that path. Pretraining packs tokens into chunks of `--seq-len`. SFT supervises the assistant body and the end token, not the role prefix.

### Train and chat

```bash
python -m from_scratch.train --mode pretrain --preset tiny \
  --data examples/tiny_corpus.txt --output runs/tiny --steps 200 \
  --profile rtx_2080_super

python -m from_scratch.train --mode sft --preset tiny \
  --data examples/sft_sample.jsonl --output runs/tiny-sft --steps 100 \
  --tokenizer runs/tiny/tokenizer.json --profile rtx_2080_super

python -m from_scratch.generate --checkpoint runs/tiny --profile rtx_2080_super
python -m from_scratch.generate --checkpoint runs/tiny --prompt "Hello" --temperature 0.8
```

Interactive commands: `/quit`, `/reset`, `/system`, `/temp`, `/topk`, `/topp`, `/max`, `/help`.

A run directory contains `tokenizer.json`, `config.json`, `latest.json`, and `checkpoint-XXXXXXXX.pt`. Resume with `--resume runs/tiny`. Refusing to write into a non-empty output directory is the default; pass `--overwrite` to replace it. Checkpoints save with an atomic rename so a crash mid-write does not leave a half file.

The tokenizer is a pure-Python byte-level BPE. Special tokens are `<pad>`, `<bos>`, `<eos>`, `<unk>`, `<|system|>`, `<|user|>`, and `<|assistant|>`. Merges do not cross whitespace. `--tokenizer-max-bytes` (default 5_000_000) caps how much text is used to learn merges.

## Open weights

The documented starting point on 8 GB is `Qwen/Qwen2.5-3B-Instruct`. A 1.5B model also fits. A 7B QLoRA run is possible but tight: shorter context, a smaller LoRA, and attention modules only.

Order of operations:

1. Optional abliteration, which edits floating-point weights (not NF4). A 1.5B FP16 model stays on an 8 GB GPU. A 3B or 7B model is offloaded (about 6 GiB on the GPU and, with 32 GB RAM, about 24 GiB on the CPU).
2. QLoRA on the saved directory or a Hugging Face id.
3. Chat with `--model` and, if you trained one, `--adapter`.

Loading the abliterated weights again in NF4 is an approximation of the edited FP16 model.

### Abliteration

Refusal direction at a layer is the unit vector of (mean last-token residual on harmful probes minus the mean on harmless probes). Output projections are orthogonalized against that direction. Embeddings and the LM head are edited once, with the strongest direction, and a tied embedding/head pair is edited only one time.

```bash
python -m open_base.abliterate \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --output runs/abliterated-1.5b \
  --profile rtx_2080_super
```

`--harmful` and `--harmless` default to `open_base/prompts/`. Replace them with your own one-line probe files. `--direction-mode global` reuses the strongest layer direction everywhere. `--strategy offload` forces the split GPU/CPU load.

### QLoRA

4-bit NF4 is the default on CUDA, with `paged_adamw_8bit`, gradient checkpointing, and gradient accumulation. Defaults for the 8 GB bucket:

| Size bucket | Seq | Accum | LoRA r / alpha | LR | Targets |
| --- | ---: | ---: | --- | ---: | --- |
| 1.5B | 1024 | 8 | 16 / 32 | 2e-4 | attention and MLP |
| 3B | 512 | 16 | 16 / 32 | 2e-4 | attention and MLP |
| 7B | 384 | 32 | 8 / 16 | 1.5e-4 | attention only |

Batch size stays 1. The size bucket is inferred from the model name (`1.5b`, `3b`, `7b`, and nearby sizes).

```bash
python -m open_base.qlora \
  --model Qwen/Qwen2.5-3B-Instruct \
  --data examples/sft_sample.jsonl \
  --output runs/qwen3b-lora \
  --profile rtx_2080_super

python -m open_base.qlora \
  --model runs/abliterated-1.5b \
  --data examples/instruction_sample.jsonl \
  --output runs/abliterated-lora \
  --profile rtx_2080_super
```

Chat formatting is ChatML (`<|im_start|>role` … `<|im_end|>`). The loss covers the assistant body and the closing tag. Pass `--no-4bit` on a CPU or MPS machine; bitsandbytes is an NVIDIA extra, and `setup.sh` retries without it if that install fails.

### Chat

```bash
python -m open_base.chat \
  --model Qwen/Qwen2.5-3B-Instruct \
  --adapter runs/qwen3b-lora \
  --system "You are a direct assistant." \
  --profile rtx_2080_super

python -m open_base.chat --model runs/abliterated-1.5b --prompt "Explain photosynthesis."
```

On CUDA, 4-bit loading is the default so a 7B model can fit in 8 GB. The CLI warns if the adapter's `run.json` recorded a different 4-bit setting than the one you are loading with.

## Tests

No GPU and no multi-gigabyte download:

```bash
python -m pip install pytest
python -m pytest
```

The suite trains a tokenizer, checks encode/decode, runs a short from-scratch training loop and checks that the loss drops, saves and reloads a checkpoint, compares KV-cached generation with a full forward, validates QLoRA config and ChatML masks, and runs abliteration math on a tiny synthetic transformer.

## Project layout

```
lmkit/            hardware detection, files, learning-rate schedule
from_scratch/     tokenizer, transformer, train, chat
open_base/        abliteration, QLoRA, chat, probe prompts
examples/         tiny corpus and sample JSONL
tests/            CPU pytest suite
setup.ps1         Windows
setup.sh          Linux, macOS, notebooks, cloud VMs
Dockerfile        optional CUDA or CPU image
```

Console scripts after an editable install: `lm-hardware`, `lm-train`, `lm-chat`, `lm-abliterate`, `lm-qlora`, `lm-base-chat`. The `python -m` forms above are the ones to copy.

License: MIT. Base-model weights keep their own licenses.
