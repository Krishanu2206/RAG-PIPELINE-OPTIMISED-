from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import os, uvicorn
from models import RunRequest, RunResponse, StoreKnownRequest, StoreKnownResponse
from services import run_rag, store_known

origins = ["*"]

app = FastAPI(title="RAG", version="1.0.0")

app.add_middleware(
	CORSMiddleware,
	allow_origins=origins,
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

# --- Auth (Bearer) ---
_DEFAULT_TOKEN = "780ce402dcefc8c9d0601379a4e85660dff21fbfdf19d6d3d6aa8e0d081f78ad"
security = HTTPBearer(auto_error=True)

def require_bearer_token(credentials: HTTPAuthorizationCredentials = Depends(security)) -> None:
	expected = os.getenv("EXPECTED_TOKEN", _DEFAULT_TOKEN)
	if (credentials.scheme or "").lower() != "bearer" or credentials.credentials != expected:
		raise HTTPException(status_code=401, detail="Unauthorized")

@app.post("/api/v1/hackrx/run", response_model=RunResponse)
async def hackrx_run(payload: RunRequest, _: None = Depends(require_bearer_token)):
	try:
		answers = await run_rag(str(payload.documents), payload.questions)
		# Normalize any transient error strings to empty to avoid confusing UI
		answers = [a if not (isinstance(a, str) and a.startswith("I'm unable to answer right now:")) else "" for a in answers]
		return RunResponse(answers=answers)
	except Exception as e:
		raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/v1/hackrx/store-known", response_model=StoreKnownResponse)
async def hackrx_store_known(payload: StoreKnownRequest, _: None = Depends(require_bearer_token)):
	try:
		pairs = [(p.question, p.answer) for p in payload.pairs]
		stored = await store_known(payload.documents, pairs)
		return StoreKnownResponse(stored=stored)
	except Exception as e:
		raise HTTPException(status_code=500, detail=str(e))

# No public demo endpoints; only production API routes above

if __name__ == "__main__":
	port = int(os.getenv("PORT", "8000"))
	uvicorn.run("app:app", host="0.0.0.0", port=port)
