"""Connection layer: build a TLS context and open a pyVmomi session."""

from __future__ import annotations

import logging
import socket
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pyVim.connect import Disconnect, SmartConnect

from vcenter.config import Role, Settings, load_settings
from vcenter.creds import require_password

logger = logging.getLogger(__name__)

# Seconds any single SOAP socket operation may block. Not a limit on a whole vCenter task:
# run_task polls with short requests under its own deadline.
SOAP_TIMEOUT = 120.0

# The default socket timeout is process-wide: overlapping connects must not save each other's value.
_DEFAULT_TIMEOUT_LOCK = threading.Lock()


def bounded_smart_connect(**kwargs: Any) -> Any:
    """``SmartConnect`` with every socket operation bounded by ``SOAP_TIMEOUT``.

    pyVmomi 9.1 gives ``httpConnectionTimeout`` to the SOAP stub only; its first request
    (API version discovery) uses the process default timeout, set here for the connect and
    then restored.
    """
    with _DEFAULT_TIMEOUT_LOCK:
        previous = socket.getdefaulttimeout()
        socket.setdefaulttimeout(SOAP_TIMEOUT)
        try:
            return SmartConnect(httpConnectionTimeout=SOAP_TIMEOUT, **kwargs)
        finally:
            socket.setdefaulttimeout(previous)


def build_ssl_context(settings: Settings) -> ssl.SSLContext:
    """Build the SSL context per the configured TLS policy.

    - tls_ca_file set  -> verified context trusting that CA/cert.
    - tls_insecure     -> unverified context (loudly warned).
    - neither          -> ValueError (fail fast).
    """
    if settings.tls_ca_file:
        return ssl.create_default_context(cafile=settings.tls_ca_file)
    if settings.tls_insecure:
        logger.warning(
            "TLS verification DISABLED (VCENTER_TLS_INSECURE=true) for %s -- "
            "connection is vulnerable to MITM. Pin the CA via VCENTER_TLS_CA_FILE.",
            settings.host,
        )
        # Intentional: unverified context only when the user explicitly opts in
        # via VCENTER_TLS_INSECURE=true (loudly warned above). Lab escape hatch.
        return ssl._create_unverified_context()  # noqa: S323
    raise ValueError(
        "No TLS trust configured. Set VCENTER_TLS_CA_FILE to the vCenter CA "
        "certificate, or set VCENTER_TLS_INSECURE=true to skip verification."
    )


@contextmanager
def vcenter_session(settings: Settings | None = None, *, role: Role = "ro") -> Iterator[object]:
    """Open an authenticated pyVmomi session as *role*, yielding the ServiceInstance.

    Defaults to ``ro`` (least privilege): read paths get a read-only session unless
    they explicitly request ``role="rw"`` (destructive ops) or ``role="admin"``
    (break-glass). The UPN and password are both selected by role.
    """
    settings = settings or load_settings()
    upn = settings.user_for_role(role)
    password = require_password(settings, role)
    context = build_ssl_context(settings)
    si = bounded_smart_connect(
        host=settings.host,
        user=upn,
        pwd=password,
        port=settings.port,
        sslContext=context,
    )
    try:
        yield si
    finally:
        Disconnect(si)
