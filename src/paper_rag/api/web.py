from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse, RedirectResponse, Response

from paper_rag.api.main import app

WEB_DIR = Path(__file__).resolve().parents[1] / "web"
CSS_FILES = (
    "tokens.css",
    "layout.css",
    "library.css",
    "qa.css",
    "panels.css",
    "responsive.css",
)
JS_FILES = (
    "state.js",
    "api.js",
    "viewer.js",
    "library.js",
    "notebook.js",
    "topics.js",
    "qa.js",
    "main.js",
)


@app.get("/", include_in_schema=False)
def home() -> RedirectResponse:
    return RedirectResponse("/workspace")


@app.get("/workspace", include_in_schema=False)
def workspace() -> FileResponse:
    return FileResponse(
        WEB_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/workspace/css/{filename}", include_in_schema=False)
def workspace_css(filename: str) -> FileResponse:
    if filename not in CSS_FILES:
        raise HTTPException(status_code=404, detail="Stylesheet not found")
    path = WEB_DIR / "css" / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Stylesheet not found")
    return FileResponse(
        path,
        media_type="text/css",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/workspace/js/{filename}", include_in_schema=False)
def workspace_js(filename: str) -> FileResponse:
    if filename not in JS_FILES:
        raise HTTPException(status_code=404, detail="Script not found")
    path = WEB_DIR / "js" / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Script not found")
    return FileResponse(
        path,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/workspace/styles.css", include_in_schema=False)
def workspace_styles() -> Response:
    combined = "\n".join(
        (WEB_DIR / "css" / name).read_text(encoding="utf-8") for name in CSS_FILES
    )
    return Response(
        content=combined,
        media_type="text/css",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/workspace/app.js", include_in_schema=False)
def workspace_script() -> Response:
    return Response(
        content='import "/workspace/js/main.js";\n',
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/workspace/art.webp", include_in_schema=False)
def workspace_art() -> FileResponse:
    path = WEB_DIR / "workspace.webp"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Workspace image is unavailable")
    return FileResponse(path, media_type="image/webp")
