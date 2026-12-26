"""Singleton vCenter session with automatic reconnect.

One ServiceInstance is shared across all requests.  All callers run inside
asyncio.to_thread() so the GIL and the lock here are safe.
"""

from __future__ import annotations

import logging
import threading

from pyVim.connect import Disconnect
from pyVmomi import vim

from vcenter.client import bounded_smart_connect, build_ssl_context
from vcenter.config import load_settings
from vcenter.creds import require_password

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_si: object | None = None
_login_rejected = False


class LoginRejectedError(RuntimeError):
    """vCenter refused the login; no further attempt is made in this process."""


def _connect() -> object:
    # The web UI is read-only exploration (report / explore / health / troubleshoot),
    # so it connects with the least-privilege RO account. UPN and password both by role.
    settings = load_settings()
    pwd = require_password(settings, "ro")
    ctx = build_ssl_context(settings)
    return bounded_smart_connect(
        host=settings.host,
        user=settings.user_for_role("ro"),
        pwd=pwd,
        port=settings.port,
        sslContext=ctx,
    )


def _login() -> object:
    """``_connect`` until vCenter rejects the credential once; then never again.

    Retrying a rejected password on every request can lock the account. The password
    comes from the process environment, so correcting it needs a restart anyway.
    Call with ``_lock`` held.
    """
    global _login_rejected
    if not _login_rejected:
        try:
            return _connect()
        except vim.fault.InvalidLogin:
            logger.error("vCenter rejected the web UI login; not retrying")
            _login_rejected = True
    raise LoginRejectedError(
        "vCenter rejected the login. Correct the credential and restart the web UI."
    )


def get_content() -> object:
    """Return ServiceContent, reconnecting once if the session is lost or expired.

    The lock covers every use of the shared session, so threads that hit a lost session
    together make one new login, not one each.
    """
    global _si
    with _lock:
        if _si is None:
            logger.info("Connecting to vCenter")
            _si = _login()
        try:
            content = _si.RetrieveContent()  # type: ignore[union-attr, attr-defined]
            # ServiceContent is served without a login too: only currentSession (unset,
            # or a fault) shows that the session expired.
            expired = content.sessionManager.currentSession is None
        except Exception:  # noqa: BLE001 - any failure here means: reconnect
            expired = True
        if expired:
            logger.warning("vCenter session lost — reconnecting")
            try:
                Disconnect(_si)
            except Exception:  # noqa: BLE001, S110 - the dead session cannot log out
                pass
            _si = None  # a failed reconnect must not leave the disconnected session behind
            _si = _login()
            content = _si.RetrieveContent()  # type: ignore[union-attr, attr-defined]
        return content
