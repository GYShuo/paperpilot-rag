from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, RedirectResponse

from paper_rag.api.main import app

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/workspace")


@app.get("/workspace", include_in_schema=False)
def workspace() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html")


@app.get("/workspace/art.webp", include_in_schema=False)
def workspace_art() -> FileResponse:
    path = WEB_DIR / "workspace.webp"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Workspace image is unavailable")
    return FileResponse(path, media_type="image/webp")
