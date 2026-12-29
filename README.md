# BEON interview

Minimal FastAPI service with one `POST /ask` endpoint.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
```

```powershell
curl.exe -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{\"question\": \"hello\"}'
```
