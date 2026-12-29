# BEON interview

Minimal FastAPI service that answers questions about BEON.tech: `POST /ask` and `GET /health`.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"hello\"}'
```

`POST /ask` returns `{"answer": "...", "refused": false, "sources": ["mission"]}`. Off-topic and
prompt-injection questions return 200 with `refused: true` and `sources: []`. Blank or over-2000-character
questions return 422; provider failures return 503.

`GET /health` returns `{"status": "ok"}` without calling the model provider.

```powershell
curl.exe http://127.0.0.1:8000/health
```
