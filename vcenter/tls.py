"""TLS certificate-chain fetch/inspect tool for CA pinning.

Fetches the vCenter host's presented TLS certificate chain over an
**intentionally unverified** handshake (no credentials — TLS connect only),
prints the leaf certificate's SHA-256 thumbprint and SAN list for the operator
to visually confirm out-of-band (e.g. against the vSphere Client / VAMI
console), and — only on ``--submit`` with an explicit ``--out`` path — writes
the full chain to a PEM file.

This module is deliberately **not** the connection-trust policy. That is
``vcenter.client.build_ssl_context()``, which already fully implements
``VCENTER_TLS_CA_FILE`` consumption and needs zero changes. This module exists
solely to produce the artifact (a PEM file) an operator needs before they can
safely set ``VCENTER_TLS_CA_FILE`` and retire ``VCENTER_TLS_INSECURE``.

``fetch_server_chain`` builds its own unverified ``ssl.SSLContext`` for the
single, narrow purpose of inspecting a not-yet-trusted certificate -- it never
imports or touches ``VCENTER_TLS_INSECURE``, never calls
``vcenter.client.build_ssl_context()``, and never calls
``vcenter.creds.require_password`` / ``vcenter.client.vcenter_session``. No
credentials are used or required anywhere in this module.

Usage (dry-run by default -- shows the thumbprint/SAN list, writes nothing):
  python -m vcenter.tls --out ~/vcenter-ca.pem
  python -m vcenter.tls --out ~/vcenter-ca.pem --submit
"""

from __future__ import annotations

import argparse
import os
import socket
import ssl
import sys
from pathlib import Path

from cryptography import x509

from vcenter.config import load_settings

# ---------------------------------------------------------------------------
# Pure functions (no I/O)
# ---------------------------------------------------------------------------


def leaf_thumbprint(der: bytes) -> str:
    """Return the uppercase, colon-separated SHA-256 hex thumbprint of *der*.

    Matches the vSphere Client / VAMI console's colon-separated display format
    so the operator can visually diff the two, e.g. ``"AB:CD:EF:...:12"``.
    Never a bare ``.hexdigest()`` string.
    """
    import hashlib

    digest_hex = hashlib.sha256(der).hexdigest().upper()
    return ":".join(digest_hex[i : i + 2] for i in range(0, len(digest_hex), 2))


def leaf_sans(der: bytes) -> list[str]:
    """Return the DNS SAN entries of the DER-encoded certificate *der*.

    Returns ``[]`` (never raises) when the certificate carries no Subject
    Alternative Name extension.
    """
    cert = x509.load_der_x509_certificate(der)
    try:
        san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName)
    except x509.ExtensionNotFound:
        return []
    return san_ext.value.get_values_for_type(x509.DNSName)


def check_hostname_match(host: str, sans: list[str]) -> bool:
    """Return True if *host* is present in *sans*, case-insensitively."""
    host_lower = host.lower()
    return any(host_lower == san.lower() for san in sans)


def write_chain_pem(der_chain: list[bytes], out_path: Path) -> None:
    """Write *der_chain* PEM-encoded, concatenated, to *out_path*.

    Creates parent directories if missing. Writes atomically (temp file +
    ``os.replace``), so it is crash-safe and never a partial write.
    Idempotent -- re-running with the same chain produces byte-identical
    output. A file with other content (a pin already in use) is never replaced:
    ``FileExistsError``.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pem_content = "".join(ssl.DER_cert_to_PEM_cert(der) for der in der_chain)
    if out_path.exists() and out_path.read_bytes() != pem_content.encode():
        raise FileExistsError(
            f"{out_path} already exists with other content; choose a new --out or remove it"
        )

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(pem_content)
    os.replace(tmp_path, out_path)


# ---------------------------------------------------------------------------
# I/O function
# ---------------------------------------------------------------------------


def fetch_server_chain(host: str, port: int = 443, timeout: float = 10.0) -> list[bytes]:
    """Fetch the TLS certificate chain presented by *host*:*port*.

    Performs an **intentionally unverified** TLS handshake -- no credentials,
    no prior trust anchor. This is the entire point: the operator has not yet
    decided to trust this certificate, so nothing here can verify it. The
    operator's own out-of-band thumbprint comparison
    is the actual trust-establishment step, not this code path. This
    is distinct from, and never reuses, ``vcenter.client.build_ssl_context()``
    -- that function implements the real, already-trusted connection policy.

    Returns:
        The list of DER-encoded certificates as presented by the server, leaf
        first (per ``ssl.SSLSocket.get_unverified_chain()``'s stdlib contract).
    """
    context = ssl.create_default_context()
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE  # noqa: S323 -- deliberate, see docstring

    sock = socket.create_connection((host, port), timeout=timeout)
    wrapped = context.wrap_socket(sock, server_hostname=host)
    try:
        return wrapped.get_unverified_chain()
    finally:
        wrapped.close()


# ---------------------------------------------------------------------------
# CLI -- STAGE -> PAUSE -> SUBMIT
# ---------------------------------------------------------------------------


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vcenter.tls",
        description=(
            "Fetch the vCenter host's TLS certificate chain (no credentials "
            "needed) and inspect its thumbprint/SAN list. Dry-run by default "
            "-- pass --submit and --out to write the chain to a PEM file."
        ),
    )
    parser.add_argument(
        "--host",
        default=None,
        help="Host to connect to (default: VCENTER_HOST from settings/.env)",
    )
    parser.add_argument("--port", type=int, default=443, help="Port (default 443)")
    parser.add_argument(
        "--out",
        default=None,
        help="Path to write the PEM chain to (required with --submit)",
    )
    parser.add_argument(
        "--submit",
        action="store_true",
        help="Write the fetched chain to --out (default is dry-run preview only)",
    )
    parser.add_argument(
        "--ro",
        action="store_true",
        dest="ro_preflight",
        help=(
            "Preflight: fetch and check the chain, write nothing (disables --submit). "
            "Exits 1 if the host name is not in the certificate."
        ),
    )
    args = parser.parse_args(argv)
    if args.ro_preflight:
        args.submit = False
        print("[PREFLIGHT] validation only (nothing written)")

    if args.submit and not args.out:
        parser.error("--out is required when --submit is passed")

    host = args.host
    if host is None:
        host = load_settings().host

    chain = fetch_server_chain(host, args.port)
    leaf = chain[0]
    thumbprint = leaf_thumbprint(leaf)
    sans = leaf_sans(leaf)

    print(f"host       : {host}")
    print(f"thumbprint : {thumbprint}")
    print(f"SANs       : {', '.join(sans) if sans else '(none)'}")

    name_matches = check_hostname_match(host, sans)
    if not name_matches:
        print(
            "[WARNING] host not in certificate SAN list -- VCENTER_TLS_CA_FILE "
            "verification will fail with a hostname mismatch after pinning",
            file=sys.stderr,
        )

    if args.submit:
        try:
            write_chain_pem(chain, Path(args.out))
        except FileExistsError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"[WRITTEN] {args.out}")
        print(
            "Verify the thumbprint above against the vSphere console "
            "out-of-band before trusting this file."
        )
    else:
        print(
            f"[DRY-RUN] pass --submit --out {args.out or '<path>'} to write "
            "this chain to a PEM file"
        )

    return 1 if args.ro_preflight and not name_matches else 0


if __name__ == "__main__":
    raise SystemExit(_main())
