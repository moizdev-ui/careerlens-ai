from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.main import app as fastapi_app


class RestoreRequestPath:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http":
            headers = {key.lower(): value for key, value in scope.get("headers", [])}
            original = next(
                (headers[key] for key in (b"x-vercel-original-path", b"x-forwarded-uri", b"x-now-route-matches") if key in headers),
                None,
            )
            path = (original or scope.get("path", "/").encode()).decode().split("?", 1)[0]
            if path.startswith("/api/index"):
                path = path[len("/api/index"):] or "/"
            scope = {**scope, "path": path, "raw_path": path.encode()}
        await self.app(scope, receive, send)


app = RestoreRequestPath(fastapi_app)
