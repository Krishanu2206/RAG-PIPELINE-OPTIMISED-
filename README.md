# Minimal RAG Pipeline (FAISS with Optional GPU)

This FastAPI app implements a simple RAG pipeline using:

- FAISS for dense retrieval (GPU on Linux if available)
- OpenAI for embeddings and answers
- PyMuPDF for PDF parsing (plus basic HTML parsing)

## Quick start (Windows, default CPU)

1. Create environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. Set your OpenAI key

```powershell
$env:OPENAI_API_KEY = "sk-..."
```

3. Run the server

```powershell
uvicorn app:app --host 0.0.0.0 --port 8000
```

## FAISS GPU on Linux (Conda/Mamba)

0. Install Conda/Mamba inside WSL (if `conda` is not found)

```bash
# Recommended: micromamba (fast, lightweight)
curl -L https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj bin/micromamba
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
./bin/micromamba shell init -s bash -p "$MAMBA_ROOT_PREFIX"
source ~/.bashrc

# Create and use envs with `micromamba`
# (You can use `mamba` or `conda` if already installed.)
```

1. Create a GPU environment with CUDA + faiss-gpu

```bash
# Using micromamba (or replace with `mamba`/`conda` as available)
micromamba env create -f environment.linux.yml
micromamba activate rag-linux
```

2. Set your key and force GPU (optional guard)

```bash
export OPENAI_API_KEY=sk-...
export FORCE_FAISS_GPU=true
uvicorn app:app --host 0.0.0.0 --port 8000
```

## Windows (CPU via Conda)

```powershell
conda env create -f environment.windows.yml
conda activate rag-windows
$env:OPENAI_API_KEY = "sk-..."
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API

POST /api/v1/hackrx/run

```json
{
  "documents": "<url-or-path>",
  "questions": ["What is it?"]
}
```

## Notes

- Linux GPU support is provided via `faiss-gpu` in `environment.linux.yml` (includes `cudatoolkit`).
- Native Windows typically uses CPU FAISS. For GPU on Windows, use WSL2 Ubuntu and the Linux env.
- Logs: see `data/logs/app.log`. Indexed docs cache in `data/local_index`.
