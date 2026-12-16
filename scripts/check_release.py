"""Validate tracked source, local references, notices and requirements."""

import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]


def main():
    """Fail on missing release inputs or accidental private artifacts."""
    files = (
        subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        .decode()
        .split("\0")
    )
    files = [Path(name) for name in files if name]
    if not files:
        raise SystemExit("No tracked source files to audit")
    seen = set(files)
    errors = []
    for rel in files:
        path = ROOT / rel
        blocked = {
            ".build",
            ".venv",
            "node_modules",
            "target",
            ".lake",
            ".zig-cache",
            "__pycache__",
            "models",
            "runtime",
            "dist",
        }
        if set(rel.parts) & blocked or rel.name.endswith(
            (".key", ".sqlite3", ".safetensors", ".gguf", ".pyc", ".dmg")
        ):
            errors.append(f"Excluded artifact is tracked: {rel}")
        if path.is_symlink() or path.stat().st_size > 10 * 1024**2:
            errors.append(
                f"Unexpected link or oversized source artifact: {rel}"
            )
        if rel.suffix in (
            ".py",
            ".rs",
            ".zig",
            ".js",
            ".md",
            ".json",
            ".yml",
            ".toml",
        ):
            raw = path.read_text(errors="replace")
            private_home = r"/(?:Users|home)/" + "[A-Za-z0-9_.-]+/"
            secret = re.compile(
                r"-----BEGIN (?:OPENSSH |RSA |EC )?" + "PRIVATE KEY-----"
            )
            if re.search(private_home, raw) or secret.search(raw):
                errors.append(
                    f"Review private path or credential marker: {rel}"
                )
            if rel.suffix == ".md" and rel.parts[0] not in (
                "native",
                "LICENSES",
            ):
                for target in re.findall(r"\]\(([^()\s]+)\)", raw):
                    if ":" in target or target.startswith("#"):
                        continue
                    linked = (
                        path.parent / unquote(target.split("#")[0])
                    ).resolve()
                    if not linked.is_relative_to(ROOT) or not linked.exists():
                        errors.append(
                            f"Broken local reference in {rel}: {target}"
                        )
    data = ROOT / "src/evoninfer/data"
    manifest = json.loads((data / "manifest.json").read_text())
    actual = {
        str(p.relative_to(data)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in data.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    if manifest != actual:
        errors.append("Dataset manifest differs from package contents")
    brand = ROOT / "src/evoninfer/static/brand.png"
    web_icon = ROOT / "website/public/assets/evonwork.png"
    if brand.read_bytes() != web_icon.read_bytes():
        errors.append(
            "App and website icons differ. Run scripts/build_mac_icons.sh."
        )
    for required in (
        "desktop/evonwork.png",
        "desktop/src-tauri/icons/icon.icns",
        "desktop/src-tauri/icons/icon.png",
        "src/evoninfer/static/brand.png",
        "website/public/assets/evonwork.png",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY_NOTICES.md",
        "project/STATUS.md",
        "docs/product-report.md",
        "docs/technical-report.md",
        "docs/architecture.md",
        "SECURITY.md",
        "desktop/src-tauri/Cargo.lock",
        "uv.lock",
    ):
        if Path(required) not in seen:
            errors.append("Missing tracked release file: " + required)
    board = (ROOT / "project/STATUS.md").read_text()
    ids = re.findall(r"^\| ((?:NANO|EVO)-\d{3}) \|", board, re.M)
    if len(ids) != len(set(ids)) or len(ids) < 10:
        errors.append("Requirement IDs are missing or duplicated")
    if errors:
        raise SystemExit("\n".join(errors))
    print(
        f"Audited {len(files)} tracked files, {len(ids)} board items and {len(manifest)} fixture hashes."
    )


if __name__ == "__main__":
    main()
