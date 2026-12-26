"""template.env holds no secret and agrees with the keys the code reads."""

from __future__ import annotations

import re
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_KEY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
_KEY_NAME = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=")
# Keys whose value exists only in .env. Everything else must match the template exactly.
_SECRET = re.compile(
    r"PASSWORD|SECRET|TOKEN|API_KEY",
    re.IGNORECASE,
)


def _parse(path: Path) -> list[tuple[str, str | None, str | None]]:
    """Each line as (raw line, key, value); key and value are None for comments and blanks."""
    rows: list[tuple[str, str | None, str | None]] = []
    for line in path.read_text().split("\n"):
        m = _KEY_LINE.match(line)
        rows.append((line, m.group(1), m.group(2)) if m else (line, None, None))
    return rows


def test_template_holds_no_secret_values() -> None:
    leaked = [k for _, k, v in _parse(_ROOT / "template.env") if k and _SECRET.search(k) and v]
    assert leaked == []


def _key_names(path: Path) -> list[str]:
    """Key names only. The value half of a line is never bound to a name, so no secret can reach a
    local that pytest might print (``-l``/``--showlocals``)."""
    names: list[str] = []
    for line in path.read_text().split("\n"):
        m = _KEY_NAME.match(line)
        if m:
            names.append(m.group(1))
    return names


def test_key_names_never_binds_a_value(tmp_path: Path) -> None:
    f = tmp_path / "x.env"
    f.write_text("# c\nA_KEY=hunter2hunter2\nB_KEY=\n")
    assert _key_names(f) == ["A_KEY", "B_KEY"]


def test_template_verifies_vcenter_tls_by_default() -> None:
    values = {k: v for _, k, v in _parse(_ROOT / "template.env") if k}
    assert values["VCENTER_TLS_INSECURE"] == "false"
    ca = values["VCENTER_TLS_CA_FILE"] or ""
    assert ca == ""


def test_the_docs_say_a_blank_vcenter_ca_file_is_not_enough() -> None:
    """build_ssl_context refuses a blank CA file, so neither file may promise a default."""
    template = (_ROOT / "template.env").read_text()
    assert "system trust store" not in template
    assert "blank refuses to connect" in template
    readme = (_ROOT / "README.md").read_text()
    usage = readme.split("\n## Usage\n")[1].split("\n## ")[0]
    assert "VCENTER_TLS_CA_FILE" in usage.split("python -m vcenter.report")[0]


# Read by code, deliberately not template keys: secrets and settings read outside `Settings`
# that only ever arrive in the process environment, never from a file. ESXI_TLS_INSECURE is a
# per-run opt-out, not a secret: esxi_host reads only the process environment, so template.env
# documents it commented out.
_CODE_ONLY = {
    "ESXI_PASSWORD",
    "ESXI_TLS_INSECURE",
    "VCENTER_BW_BIN_DIR",
    "VCENTER_PASSWORD_BACKUP",
    "VCENTER_USER_BACKUP",
}
_CODE_KEY = re.compile(r"""["']((?:ESXI|VCENTER)_[A-Z0-9_]+)["']""")


def _code_env_keys() -> set[str]:
    from vcenter.config import Settings

    keys = {"VCENTER_" + f.upper() for f in Settings.model_fields}
    for sub in ("vcenter", "scripts"):
        for py in (_ROOT / sub).rglob("*.py"):
            keys |= set(_CODE_KEY.findall(py.read_text()))
    return keys


def test_template_and_code_agree_on_esxi_and_vcenter_keys() -> None:
    """Both directions: no code-read key is missing from the template, no template key is dead."""
    tmpl = {k for k in _key_names(_ROOT / "template.env") if k.startswith(("ESXI_", "VCENTER_"))}
    code = _code_env_keys()
    assert sorted(code - tmpl - _CODE_ONLY) == [], "read by code, absent from template.env"
    assert sorted(tmpl - code) == [], "in template.env, read by no code (dead key)"


def test_code_only_entries_are_still_read_by_the_code() -> None:
    assert sorted(_CODE_ONLY - _code_env_keys()) == []
