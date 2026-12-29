"""Serve the built frontend next to the API; the build can be swapped without a restart."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response

RESERVED = ("api", "docs", "redoc", "openapi.json")


def dist_dir() -> Path:
    """Current build: QLIB_STUDIO_FRONTEND_DIST, a deployed release, or frontend/dist."""
    studio = Path(__file__).resolve().parents[2]
    env = os.environ.get("QLIB_STUDIO_FRONTEND_DIST")
    if env:
        return Path(env)
    deployed = studio / "storage" / "frontend" / "current"
    return deployed if (deployed / "index.html").is_file() else studio / "frontend" / "dist"


def _file(base: Path, rel: str) -> Path | None:
    try:
        p = (base / rel).resolve()
    except (OSError, ValueError):
        return None
    return p if base in p.parents and p.is_file() else None


def mount_spa(app: FastAPI, locate: Callable[[], Path] = dist_dir) -> None:
    @app.api_route("/{path:path}", methods=["GET", "HEAD"], include_in_schema=False)
    def spa(path: str, request: Request) -> Response:
        missing = JSONResponse({"detail": "Not Found"}, status_code=404)
        if path.split("/", 1)[0] in RESERVED:
            return missing
        base = locate().resolve()
        index = base / "index.html"
        if not index.is_file():
            return missing
        if path:
            hit = _file(base, path)
            if hit is None and path.startswith("assets/") and base.parent.name == "releases":
                # A tab opened before a swap may still request the previous build's chunks.
                prev = base.parent.parent / "previous"
                hit = _file(prev.resolve(), path) if prev.exists() else None
            if hit is not None:
                cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
                return FileResponse(hit, headers={"Cache-Control": cache})
            if path.startswith("assets/") or "." in path.rsplit("/", 1)[-1]:
                return missing
        if "text/html" not in request.headers.get("accept", ""):
            return missing
        return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-cache"})
