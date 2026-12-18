"""Shared local configuration, credentials, and pinned model revisions."""

import functools
import json
import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path

MODEL = "qwen4-35b-a3b"
API_PORT = 18767
STUDIO_PORT = 18768
CONTEXT = 16384
STANDARD_BOT_CONTEXT = 32768
MAX_OUTPUT = 4096
DATA = Path(__file__).parent / "data"
MODEL_FILES = {
    "target": (
        "mlx-community/Qwen4-35B-A3B-4bit",
        "8f55c0174eea7d6ee46ccaefdc1b59b219800209",
    ),
    "draft": (
        "RadixArk/Qwen4-35B-A3B-Dflash2",
        "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7",
    ),
}


def desktop_engine() -> Path:
    """Locate the separately signed engine next to the frozen client host."""
    return Path(sys.executable).resolve().parent / "local-engine"


def state_dir() -> Path:
    """Return the private per-user data directory, creating it if necessary."""
    new_home = Path.home() / ".evoninfer"
    legacy_home = Path.home() / ".nanoagent"
    default = (
        legacy_home
        if not new_home.exists() and legacy_home.exists()
        else new_home
    )
    path = Path(
        os.environ.get(
            "EVONINFER_HOME", os.environ.get("NANOAGENT_HOME", default)
        )
    ).expanduser()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    mode = path.lstat()
    if (
        not stat.S_ISDIR(mode.st_mode)
        or mode.st_uid != os.getuid()
        or mode.st_mode & 0o077
    ):
        raise ValueError(
            f"State directory must be owned by you with mode 0700: {path}"
        )
    return path.resolve()


def local_secret(name: str) -> str:
    """Create a secret atomically, or read the existing owner-only file."""
    if name not in {"api.key", "studio.key", "prefix.key"}:
        raise ValueError("Unknown credential")
    path = state_dir() / name
    if not path.exists():
        fd, temp = tempfile.mkstemp(dir=path.parent)
        try:
            with os.fdopen(fd, "w") as out:
                out.write(secrets.token_urlsafe(36) + "\n")
            try:
                os.link(temp, path)
            except FileExistsError:
                pass
        finally:
            os.unlink(temp)
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd) as source:
        info = os.fstat(source.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_mode & 0o077
        ):
            raise ValueError(
                f"Credential must be an owner-only regular file: {name}"
            )
        return validate_secret(source.read(512).strip())


def replace_local_key(value: str) -> None:
    """Atomically replace the local owner credential without exposing it in logs."""
    value = validate_secret(value)
    if explicit_api_key() is not None:
        raise ValueError("The environment manages this API key")
    folder = state_dir()
    fd, temp = tempfile.mkstemp(dir=folder)
    try:
        with os.fdopen(fd, "w") as out:
            out.write(value + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, folder / "api.key")
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def validate_secret(value: str) -> str:
    """Require a printable bearer credential suitable for an HTTP header."""
    if (
        not 16 <= len(value) <= 256
        or not value.isascii()
        or any(not 33 <= ord(char) <= 126 for char in value)
    ):
        raise ValueError(
            "API key must contain 16 to 256 printable non-space ASCII characters"
        )
    return value


def explicit_api_key() -> str | None:
    """Read an operator-provided credential for the chosen endpoint."""
    return os.environ.get(
        "EVONINFER_API_KEY", os.environ.get("NANOATTENTION_API_KEY")
    )


def configured_api_url() -> str | None:
    """Read the new endpoint setting or its original environment alias."""
    return os.environ.get(
        "EVONINFER_API_URL", os.environ.get("NANOAGENT_API_URL")
    )


def api_key() -> str:
    """Resolve the API credential without placing it in browser assets."""
    specified = explicit_api_key()
    return (
        validate_secret(specified)
        if specified is not None
        else local_secret("api.key")
    )


def build_dir() -> Path:
    """Find build artifacts from an editable checkout or an explicit install."""
    return (
        Path(
            os.environ.get(
                "EVONINFER_BUILD",
                os.environ.get(
                    "NANOAGENT_BUILD",
                    Path(__file__).resolve().parents[2] / ".build",
                ),
            )
        )
        .expanduser()
        .resolve()
    )


def paged_dir(build):
    """Use the standalone source build in a checkout and the bundled reader in an app."""
    if build == Path(__file__).resolve().parents[2] / ".build":
        staged = build / "reader/libexec/llama"
        if (staged / "llama-server").is_file():
            return staged
    return build / "llama"


def native_library() -> Path:
    """Locate the in-process scheduling library produced by the Rust build."""
    ext = "dylib" if sys.platform == "darwin" else "so"
    return build_dir() / "fusion/release" / f"libnano_inferd_core.{ext}"


def model_path(role: str) -> Path:
    """Resolve one model; external model directories may be read-only."""
    default = state_dir() / "models" / MODEL_FILES[role][0].split("/")[-1]
    return (
        Path(os.environ.get(f"NANO_{role.upper()}_DIR", default))
        .expanduser()
        .resolve()
    )


@functools.lru_cache(maxsize=1)
def mac_catalog():
    """Read the bundled hardware and reader profiles without network access."""
    return json.loads((DATA / "mac-hardware.json").read_text())
