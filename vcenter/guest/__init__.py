"""Guest-credential provisioning: inject a `devops` login into every clone-deployed VM.

This subpackage turns a freshly-cloned VM into one the workstation can log into
autonomously and securely, without ever exposing a secret value to the session:

* :mod:`vcenter.guest.cloudinit` — PURE builders that fold a non-root ``devops``
  user (SSH pubkey auth, NOPASSWD sudo, key-only SSH) into the cloud-init userdata.
* :mod:`vcenter.guest.keys` — one dedicated Ed25519 keypair on this workstation.
* :mod:`vcenter.guest.vault` — value-safe Bitwarden client (external Bitwarden CLIs).
* :mod:`vcenter.guest.creds` — deploy-time password mint+store, and the operator
  retrieval CLI (writes a mode-0600 file, prints only the path).
* :mod:`vcenter.guest.sshconfig` — append-only ``~/.ssh/config`` onboarding.

Security invariant (secrets rule): a generated password value never
reaches stdout, argv, logs, an exception message, or a returned dataclass — only its
sha512-crypt hash is embedded in cloud-init, and the plaintext travels only inside the
``bw-*`` wrapper call (``bw-set --stdin``) or a child environment.
"""
