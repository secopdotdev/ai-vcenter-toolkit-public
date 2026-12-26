"""Tests for vcenter.guest.cloudinit — PURE cloud-init userdata builders."""

from __future__ import annotations

import pytest
import yaml

from vcenter.guest.cloudinit import build_guest_userdata, hash_password


class TestHashPassword:
    def test_returns_sha512_crypt_hash(self) -> None:
        h = hash_password("hunter2")
        assert h.startswith("$6$")

    def test_different_calls_produce_different_hashes(self) -> None:
        # sha512_crypt salts each hash, so two calls on the same password differ.
        assert hash_password("hunter2") != hash_password("hunter2")


class TestBuildGuestUserdataDefaults:
    def test_empty_base_injects_default_user_plus_devops(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey="ssh-ed25519 AAAA test", password_hash=None
        )
        assert out.startswith("#cloud-config\n")
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["users"][0] == "default"
        devops = parsed["users"][1]
        assert devops["name"] == "devops"
        assert devops["sudo"] == "ALL=(ALL) NOPASSWD:ALL"
        assert devops["groups"] == ["sudo"]
        assert devops["ssh_authorized_keys"] == ["ssh-ed25519 AAAA test"]
        assert devops["lock_passwd"] is False

    def test_pubkey_is_stripped(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey="  ssh-ed25519 AAAA test  \n", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        devops = parsed["users"][1]
        assert devops["ssh_authorized_keys"] == ["ssh-ed25519 AAAA test"]

    def test_whitespace_only_base_treated_as_empty(self) -> None:
        out = build_guest_userdata(
            "   \n  ", username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["users"][0] == "default"


class TestBuildGuestUserdataSshPwauth:
    def test_ssh_pwauth_forced_false_when_base_omits_it(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["ssh_pwauth"] is False

    def test_ssh_pwauth_forced_false_even_if_base_set_true(self) -> None:
        base = yaml.safe_dump({"ssh_pwauth": True})
        out = build_guest_userdata(
            base, username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["ssh_pwauth"] is False


class TestBuildGuestUserdataPasswordHash:
    def test_password_hash_given_adds_chpasswd(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey="ssh-ed25519 AAAA", password_hash="<crypt-hash>"
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["chpasswd"] == {
            "expire": False,
            "users": [{"name": "devops", "password": "<crypt-hash>", "type": "hash"}],
        }

    def test_password_hash_none_omits_chpasswd(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert "chpasswd" not in parsed


class TestBuildGuestUserdataMerge:
    def test_existing_users_list_preserved_and_devops_appended(self) -> None:
        base = yaml.safe_dump({"users": ["default", {"name": "alice"}]})
        out = build_guest_userdata(
            base, username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["users"][0] == "default"
        assert parsed["users"][1] == {"name": "alice"}
        assert parsed["users"][2]["name"] == "devops"

    def test_other_base_keys_preserved(self) -> None:
        base = yaml.safe_dump({"packages": ["curl", "vim"], "timezone": "UTC"})
        out = build_guest_userdata(
            base, username="devops", pubkey="ssh-ed25519 AAAA", password_hash=None
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["packages"] == ["curl", "vim"]
        assert parsed["timezone"] == "UTC"

    def test_custom_username_used_throughout(self) -> None:
        out = build_guest_userdata(
            "",
            username="opsuser",
            pubkey="ssh-ed25519 AAAA",
            password_hash="$6$x$y",
        )
        parsed = yaml.safe_load(out.split("\n", 1)[1])
        assert parsed["users"][1]["name"] == "opsuser"
        assert parsed["chpasswd"]["users"][0]["name"] == "opsuser"


class TestBuildGuestUserdataRejectsNonMapping:
    def test_shell_script_userdata_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="cloud-config"):
            build_guest_userdata(
                "#!/bin/bash\necho hi",
                username="devops",
                pubkey="ssh-ed25519 AAAA",
                password_hash=None,
            )

    def test_yaml_list_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="cloud-config"):
            build_guest_userdata(
                "- a\n- b\n",
                username="devops",
                pubkey="ssh-ed25519 AAAA",
                password_hash=None,
            )

    def test_yaml_scalar_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="cloud-config"):
            build_guest_userdata(
                "just a string",
                username="devops",
                pubkey="ssh-ed25519 AAAA",
                password_hash=None,
            )


class TestBuildGuestUserdataGuards:
    def test_non_list_users_raises(self) -> None:
        base = "#cloud-config\nusers: {oops: 1}\n"
        with pytest.raises(ValueError, match="must be a list"):
            build_guest_userdata(
                base, username="devops", pubkey="ssh-ed25519 AAAA t", password_hash=None
            )

    def test_duplicate_username_raises(self) -> None:
        base = "#cloud-config\nusers:\n  - name: devops\n"
        with pytest.raises(ValueError, match="already declares a user"):
            build_guest_userdata(
                base, username="devops", pubkey="ssh-ed25519 AAAA t", password_hash=None
            )


_PUB = "ssh-ed25519 AAAAC3Nza guest-key"
_DROPIN = "/etc/ssh/sshd_config.d/10-root-key-only.conf"

# Golden: the exact pre-root_ssh_key output for a fixed input. Must never change when
# root_ssh_key is False (default).
_GOLDEN_DEFAULT = """\
#cloud-config
ssh_pwauth: false
users:
- default
- groups:
  - sudo
  lock_passwd: false
  name: devops
  shell: /bin/bash
  ssh_authorized_keys:
  - ssh-ed25519 AAAAC3Nza guest-key
  sudo: ALL=(ALL) NOPASSWD:ALL
"""


def _parse(out: str) -> dict:
    assert out.startswith("#cloud-config\n")
    return yaml.safe_load(out.split("\n", 1)[1])


class TestRootSshKey:
    def test_false_path_is_byte_identical_golden(self) -> None:
        implicit = build_guest_userdata("", username="devops", pubkey=_PUB, password_hash=None)
        explicit = build_guest_userdata(
            "", username="devops", pubkey=_PUB, password_hash=None, root_ssh_key=False
        )
        assert implicit == _GOLDEN_DEFAULT
        assert explicit == _GOLDEN_DEFAULT

    def test_true_structure(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey=_PUB, password_hash="$6$x", root_ssh_key=True
        )
        cfg = _parse(out)
        assert cfg["disable_root"] is False
        assert cfg["ssh_pwauth"] is False
        root = next(u for u in cfg["users"] if isinstance(u, dict) and u["name"] == "root")
        assert root == {"name": "root", "ssh_authorized_keys": [_PUB]}
        assert "passwd" not in root and "lock_passwd" not in root
        assert [u["name"] for u in cfg["users"] if isinstance(u, dict)] == ["devops", "root"]
        assert cfg["chpasswd"]["users"] == [{"name": "devops", "password": "$6$x", "type": "hash"}]
        (wf,) = cfg["write_files"]
        assert wf["path"] == _DROPIN
        assert "PermitRootLogin prohibit-password" in wf["content"]
        assert "PasswordAuthentication no" in wf["content"]
        assert cfg["runcmd"].count(["systemctl", "restart", "ssh"]) == 1

    def test_root_key_is_exact_pubkey_without_command_prefix(self) -> None:
        out = build_guest_userdata(
            "", username="devops", pubkey=f"  {_PUB}\n", password_hash=None, root_ssh_key=True
        )
        cfg = _parse(out)
        root = next(u for u in cfg["users"] if isinstance(u, dict) and u["name"] == "root")
        assert root["ssh_authorized_keys"] == [_PUB]
        assert "command=" not in out
        assert "disable_root_opts" not in cfg

    def test_devops_block_unchanged_when_true(self) -> None:
        on = _parse(
            build_guest_userdata(
                "", username="devops", pubkey=_PUB, password_hash=None, root_ssh_key=True
            )
        )
        off = _parse(build_guest_userdata("", username="devops", pubkey=_PUB, password_hash=None))
        assert on["users"][:2] == off["users"]

    def test_base_write_files_and_runcmd_preserved(self) -> None:
        base = "write_files:\n- path: /etc/x\n  content: hi\nruncmd:\n- [echo, hi]\n"
        cfg = _parse(
            build_guest_userdata(
                base, username="devops", pubkey=_PUB, password_hash=None, root_ssh_key=True
            )
        )
        assert [w["path"] for w in cfg["write_files"]] == ["/etc/x", _DROPIN]
        assert cfg["runcmd"] == [["echo", "hi"], ["systemctl", "restart", "ssh"]]

    def test_base_root_user_rejected(self) -> None:
        with pytest.raises(ValueError, match="root"):
            build_guest_userdata(
                "users:\n- {name: root}\n",
                username="devops",
                pubkey=_PUB,
                password_hash=None,
                root_ssh_key=True,
            )

    def test_bad_write_files_or_runcmd_type_rejected(self) -> None:
        for base in ("write_files: x\n", "runcmd: x\n"):
            with pytest.raises(ValueError, match="must be a list"):
                build_guest_userdata(
                    base, username="devops", pubkey=_PUB, password_hash=None, root_ssh_key=True
                )


def test_base_chpasswd_is_merged_not_replaced() -> None:
    base = (
        "#cloud-config\n"
        "chpasswd:\n"
        "  expire: true\n"
        "  users:\n"
        "    - {name: ops, password: <ops-hash>, type: hash}\n"
        "    - {name: devops, password: stale, type: hash}\n"
    )
    out = build_guest_userdata(
        base, username="devops", pubkey="ssh-ed25519 AAAA k", password_hash="<new-hash>"
    )
    chpasswd = yaml.safe_load(out)["chpasswd"]
    assert chpasswd["expire"] is False
    assert chpasswd["users"] == [
        {"name": "ops", "password": "<ops-hash>", "type": "hash"},
        {"name": "devops", "password": "<new-hash>", "type": "hash"},
    ]
