"""FastAPI application factory for the vCenter web UI."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from vcenter.web.deps import get_templates
from vcenter.web.routes.explore import router as explore_router
from vcenter.web.routes.health import router as health_router
from vcenter.web.routes.troubleshoot import router as troubleshoot_router

logger = logging.getLogger(__name__)

app = FastAPI(title="vCenter Web UI", docs_url=None, redoc_url=None)

if app.debug:  # pragma: no cover
    raise RuntimeError("vcenter.web must not run with debug=True (exposes tracebacks)")

# The UI has no login and binds 127.0.0.1; a DNS-rebinding page arrives with its own Host name.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

_STATIC = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=_STATIC), name="static")

app.include_router(health_router)  # first — always reachable, no auth gate needed
app.include_router(explore_router)
app.include_router(troubleshoot_router)


@app.exception_handler(Exception)
async def vcenter_error_handler(request: Request, exc: Exception) -> Response:
    logger.exception("Unhandled exception on %s", request.url.path)
    try:
        templates = get_templates()
        ctx = {"detail": str(exc), "retry_url": str(request.url)}
        return templates.TemplateResponse(request, "error.html", ctx, status_code=503)
    except Exception:  # noqa: BLE001
        return Response("Service Unavailable", status_code=503, media_type="text/plain")
