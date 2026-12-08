"""Shared local configuration, credentials, and pinned model revisions."""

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


def state_dir() -> Path:
    """Return the private per-user data directory, creating it if necessary."""
    path = Path(
        os.environ.get("NANOAGENT_HOME", Path.home() / ".nanoagent")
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
    if name not in {"api.key", "studio.key"}:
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


def api_key() -> str:
    """Resolve the API credential without placing it in browser assets."""
    if "NANOATTENTION_API_KEY" in os.environ:
        return validate_secret(os.environ["NANOATTENTION_API_KEY"])
    return local_secret("api.key")


def build_dir() -> Path:
    """Find build artifacts from an editable checkout or an explicit install."""
    return (
        Path(
            os.environ.get(
                "NANOAGENT_BUILD",
                Path(__file__).resolve().parents[2] / ".build",
            )
        )
        .expanduser()
        .resolve()
    )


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
