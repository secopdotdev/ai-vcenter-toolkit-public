"""FastAPI dependencies shared across routes."""

from __future__ import annotations

from pathlib import Path

from fastapi.templating import Jinja2Templates

_TEMPLATE_DIR = Path(__file__).parent / "templates"
_templates = Jinja2Templates(directory=_TEMPLATE_DIR)


def get_templates() -> Jinja2Templates:
    return _templates
