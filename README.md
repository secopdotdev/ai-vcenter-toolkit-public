# ai-vcenter-toolkit

Python command-line tools for VMware vCenter and ESXi, built so that an AI coding agent can run
them without being handed the keys or a loaded gun.

Each tool does one thing, previews changes by default, and refuses when it cannot tell whether an
action is safe. Most print JSON with `--json`. It is just as usable by a person.

> These tools change real infrastructure. Read the code, start with a read-only account, and try
> them on something you can afford to lose.

## The problems it solves

### 1. An agent runs a command and something changes by surprise

Commands that change vCenter or ESXi are a dry run unless you pass `--submit`. Most also accept
`--ro`, a preflight that validates without changing anything. It logs in with the read-only
account, except in `backup` (the backup account) and `esxi_host` (the one ESXi login, `root`
unless `ESXI_USERNAME` says otherwise).

```bash
python -m vcenter.power --name test-app --action off --safety-config vm-safety.yaml            # plan only
python -m vcenter.power --name test-app --action off --safety-config vm-safety.yaml --ro       # read-only preflight
python -m vcenter.power --name test-app --action off --safety-config vm-safety.yaml --submit   # do it
```

Run `--help` on any module for its exact flags: not every command has every one of them.

### 2. An agent picks the wrong VM

Guarded commands (`power`, `destroy`, `reconfigure`, `snapshot`, `template`, `migrate`, `grow`,
`maintenance`, `unregister`, `library rm-item` and `rm-library`) consult a safety file. Each name lands in one of three classes: disposable (allowed),
owned (needs `--approve`), or anything else (always denied). With no safety file, everything is
denied. `maintenance --action enter` takes a host, which must be listed by exact name under
`owned_hosts` (see the comment in `vm-safety.yaml`) and approved with `--approve`. Ask before acting:

```console
$ python -m vcenter.safety --vm test-scratch --op destroy --safety-config vm-safety.yaml --json
{"approved": false, "disposition": "ALLOW", "is_destructive": true, "kind": "vm", "label": "validation-test", "op": "destroy", "vm": "test-scratch"}
$ echo $?
0
$ python -m vcenter.safety --vm prod-web --op destroy --safety-config vm-safety.yaml --json
{"approved": false, "disposition": "REQUIRE_APPROVAL", "is_destructive": true, "kind": "vm", "label": "webapp", "op": "destroy", "vm": "prod-web"}
$ echo $?
3
$ python -m vcenter.safety --vm someone-elses-vm --op destroy --safety-config vm-safety.yaml --json
{"approved": false, "disposition": "DENY", "is_destructive": true, "kind": "vm", "label": "off-limits", "op": "destroy", "vm": "someone-elses-vm"}
$ echo $?
4
```

**Everything else does not consult the safety file.** That includes commands that only create
(`deploy`, `provision`, `onboard`) and ones that can disrupt: `esxi_host power` and `shutdown`
(an agent refused by `power` can act on the same VM through `esxi_host`), `cluster`, `host`,
`networking`, `uplink_remediation`, `rbac` and `guest.growdisk`. For those, the only limit is the
account you hand out: do not give an agent `ESXI_PASSWORD` or the administrator password.

The safety file is a guard against mistakes. An agent that can edit it, or that holds an account
with more rights than it needs, can get around it: pair it with problem 4.

### 3. Credentials end up in the AI session's context

Anything an agent reads or prints can be kept in its transcript and sent to a model provider. So
the password must never be something the agent reads.

**How this toolkit does it**

- vCenter and ESXi passwords are read only from the process environment
  (`VCENTER_PASSWORD_RO`, `_OPS`, `_RW`, `VCENTER_PASSWORD`, `ESXI_PASSWORD`), as are the backup
  and NetBox secrets named in `template.env`. There is no password flag, no keyring and no `.env`
  fallback: a `.env` file supplies non-secret settings only.
- Your secret manager's "run" command puts the value into one child process. The agent writes a
  *reference* and never sees the value:

  ```bash
  # 1Password
  VCENTER_PASSWORD_RO=op://vault/vcenter-ro/password op run -- python -m vcenter.report
  # Bitwarden Secrets Manager (the secret's name is the variable name)
  bws run -- 'python -m vcenter.report'
  ```

- A missing login password is an error that names the variable, not a prompt. (Only
  `guest.firstlogon`, run by a person, prompts for a guest password when `--password-env` is
  omitted.)
- Guest VM passwords are generated in memory and stored in Bitwarden through `bw-*` wrapper CLIs,
  passed on stdin, never on a command line (see "Guest credential injection").
- **Two commands write a guest password to disk** (mode 0600) and print only the path: `onboard`
  saves it to `~/.vcenter-creds/<vm>.<field>`, and `guest.creds get` to whatever `--to-file`
  names. An agent running as you can read either file: deny it, or delete the file after use.
  `destroy` cleans up `~/.vcenter-creds` only.

**What you still have to do**, because the toolkit cannot do it for you:

- Deny the agent `env`, `printenv`, reading `.env*`, `~/.vcenter-creds` and the guest SSH key, and your secret manager's "get/reveal"
  commands. `docs/agent-settings.example.json` is a starting point for Claude Code. Deny rules
  are a speed bump, not a sandbox: the secret manager's "run" command (`op run`, `bws run`) that
  the agent needs can also run a command that prints the value, so review what it runs.
- Unlock the secret manager yourself. Do not let the agent hold the master password.
- An agent that can write and run arbitrary code under the same account can read its own child's
  environment. If that matters, run the tools under a separate user or behind a broker.

### 4. One all-powerful account for everything

Three role tiers, each a strict superset of the one before:

| `--role` | Typical use | Default for |
|---|---|---|
| `ro` | inventory, reports, previews | read commands |
| `ops` | power, snapshots, maintenance | `power`, `maintenance`, `migrate` |
| `rw` | VM lifecycle | most other mutating commands |

`rbac`, `cluster` and several `host` actions default to `admin`, your configured
`VCENTER_USER`. Do not give an agent that password.

`python -m vcenter.rbac` shows and manages the matching vCenter roles. A role whose account is not
configured fails; nothing falls back to the administrator. `backup` has its own account,
`VCENTER_USER_BACKUP` with `VCENTER_PASSWORD_BACKUP`, and refuses to run without it (naming the
administrator there is your choice).

### 5. "It could not check" looks like "it passed"

The guards treat unreadable or unparseable state as a refusal. Commands exit non-zero on failure;
several separate "a check failed" from "could not check" (for example `esxi_host facts`: 0, 1, 2).
Read `--help` or the module docstring before scripting on a specific code.

### 6. Man-in-the-middle on a self-signed lab certificate

TLS verification is on. Pin your CA with `VCENTER_TLS_CA_FILE` (required: blank refuses to
connect); for direct ESXi access pin the host's own certificate with `ESXI_TLS_CA_FILE`. Turning
verification off takes an explicit variable and logs a warning. `python -m vcenter.tls` inspects
certificates.

## Requirements

- Python 3.13 or newer and [uv](https://docs.astral.sh/uv/).
- Linux (including WSL). Other platforms were not tried for this release.
- To act on anything: a vCenter Server (or, for `esxi_host`, an ESXi host) you can reach over
  HTTPS, and accounts on it. The first usage example and the tests need neither.

## Install

From the repository root (the package is not installed; run everything from here):

```bash
uv venv --python 3.13
uv sync --locked
source .venv/bin/activate   # makes `python` the one with the dependencies
cp template.env .env        # non-secret settings only
```

## Usage

This example needs no vCenter. It asks the safety file whether a VM may be destroyed:

```bash
python -m vcenter.safety --vm prod-web --op destroy --safety-config vm-safety.yaml --json
```

Against your own vCenter, set `VCENTER_HOST`, `VCENTER_USER` and `VCENTER_USER_RO` in `.env`. Set
`VCENTER_TLS_CA_FILE` there too, to a PEM file with your vCenter's CA certificate. Without it (and
with verification left on) every vCenter connection is refused, even for a publicly signed
certificate: in that case name your system CA bundle, for example
`/etc/ssl/certs/ca-certificates.crt`. Then have your secret manager supply `VCENTER_PASSWORD_RO`
(section 3), and start with a read:

```bash
python -m vcenter.report
```

Replace the VM names in `vm-safety.yaml` with your own before you act on anything.

## Commands

Run each as `python -m vcenter.<name>`.

| Area | Modules |
|---|---|
| Look | `report`, `events`, `netscan`, `uplinks`, `library`, `tls`, `safety` |
| VM lifecycle | `provision`, `provision_baseline`, `deploy`, `onboard`, `template`, `reconfigure`, `grow`, `migrate`, `unregister`, `destroy` |
| Day two | `power`, `snapshot`, `maintenance`, `host`, `cluster`, `backup`, `rbac` |
| Network | `networking`, `uplink_remediation`, `netbox` (module, no CLI) |
| Guests | `guest.keys`, `guest.sshconfig`, `guest.readiness`, `guest.firstlogon`, `guest.growdisk`, `guest.creds`, `guest.inject` |
| Without vCenter | `esxi_host` (direct to the host, including an ordered shutdown for UPS events) |
| Browser | `web` (read-only UI on `127.0.0.1:8000`, no login of its own: keep it on loopback) |

`cluster evict-host` finds vCenter's own host by VM name, so the vCenter Server VM must be in the
inventory with `vcenter` or `vcsa` in its name; if no VM matches, every eviction is refused.

Example specs are in `vcenter/examples/`: network zones and a Talos Kubernetes node and template.
All names and addresses in them are made up.

## Guest credential injection

On by default: each cloned VM gets a key-only SSH login, and its generated password goes to
Bitwarden. It needs wrapper commands named `bw-find`, `bw-set`, `bw-create`, `bw-run` and
`bw-status`, on `PATH` or in `$VCENTER_BW_BIN_DIR`, with the behavior described in
`vcenter/guest/vault.py`. They are not included.
Without them, set `VCENTER_GUEST_INJECT=false` (or `guest_inject = false` in a spec).

Some guest helpers (`guest.keys init`, `guest.sshconfig`, `guest.creds get`,
`guest.inject finalize`) write local files without `--submit`.

## For agents

`AGENTS.md` holds the operating rules to give an agent working with these tools.

## Development

Tests need no vCenter and no credentials. Installing the dependencies needs a package index.

```bash
uv run python -m pytest -q -n auto --cov=vcenter --cov-fail-under=90
uv run python -m scripts.coverage_floor
uv run pyright --pythonpath .venv/bin/python
uv run ruff check vcenter scripts tests && uv run ruff format --check vcenter scripts tests
```

## Known limits

- **This public copy was not run against a live service.** No vCenter, ESXi host, NetBox,
  Bitwarden or backup target was contacted while it was prepared. The tests replace them with fakes,
  so behavior against your versions is unverified: try each command as a dry run first.
- The safety file covers only the guarded commands listed in section 2.
- The `bw-*` wrapper commands that guest credential injection needs are not included.
- The web UI has no login of its own.

## License

MIT, see [LICENSE](LICENSE). Vendored web assets are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
