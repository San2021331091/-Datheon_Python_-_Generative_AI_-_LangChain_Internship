# Backend

FAISS is the default vector store. On this Windows machine, run the backend in its Linux container because Windows Application Control blocks the local FAISS native library.

From the project root:

```powershell
docker compose up --build -d backend
```

The API is available at `http://127.0.0.1:8000`. Uploaded files, the document catalog, and FAISS indexes persist under `backend/data`.
