"""Compile matched Qwen4 sparse prefill workers without replacing the app."""

import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / ".build" / "qsa-32k"


def select_long_prefill(text):
    """Keep tail, decode and small verification launches on the standard kernel."""
    launch = (
        'try gpu.dispatch(self.ctx, "mk_qsa_attn_sparse_prefill_gqa8_fast", &.{'
    )
    grid = "}, &ap, @as(usize, rows) * a.kv_heads * 256, 256);"
    if text.count(launch) != 1:
        raise ValueError("Sparse prefill dispatch changed")
    begin = text.index(launch)
    end = text.index("return;", begin)
    scope = text[begin:end]
    if scope.count(grid) != 1:
        raise ValueError("Sparse prefill grid changed")
    replacement = """const wide_prompt = rows >= 128;
            const width: usize = if (wide_prompt) 128 else 256;
            const kernel: [:0]const u8 = if (wide_prompt) "mk_qsa_attn_sparse_prefill_4s_mma" else "mk_qsa_attn_sparse_prefill_gqa8_fast";
            try gpu.dispatch(self.ctx, kernel, &.{"""
    scope = scope.replace(launch, replacement).replace(
        grid, "}, &ap, @as(usize, rows) * a.kv_heads * width, width);"
    )
    return text[:begin] + scope + text[end:]


def main():
    """Build both variants with identical tools and linked fusion code."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as work:
        tree = Path(work) / "nanoattention"
        shutil.copytree(
            ROOT / "native/nanoattention",
            tree,
            ignore=shutil.ignore_patterns(".zig-cache", "zig-out", ".lake"),
        )
        source = tree / "src/mega/exec.zig"
        original = source.read_text()
        for name, body in (
            ("control", original),
            ("mma4", select_long_prefill(original)),
        ):
            dest = OUTPUT / name
            dest.mkdir(exist_ok=True)
            fusion = dest / "fusion"
            if not fusion.exists():
                fusion.symlink_to(
                    ROOT / ".build/fusion", target_is_directory=True
                )
            source.write_text(body)
            subprocess.run(
                [
                    "zig",
                    "build",
                    "nano",
                    "-Doptimize=ReleaseFast",
                    f"-Dinferd-core={fusion}/release/libnano_inferd_core.a",
                    "--prefix",
                    str(dest / "native"),
                ],
                cwd=tree,
                check=True,
            )


if __name__ == "__main__":
    main()
