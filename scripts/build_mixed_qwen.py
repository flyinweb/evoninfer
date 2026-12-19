"""Build disposable layer and expert calibration arms from pinned Qwen4 GGUF files."""

import argparse
import ctypes
import json
import re
import struct
import tempfile
from pathlib import Path

from check_agent_32k import require
from perf_journal import ROOT, sha

from evoninfer import config, model_files, paged_model

DEST = ROOT / ".build/mixed"
GATE = re.compile(r"blk\.(\d+)\.ffn_(gate|up)_exps\.weight")
DOWN = re.compile(r"blk\.(\d+)\.ffn_down_exps\.weight")
SHARED = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_shexp\.weight")


def policy(name, expert, *, residual=False):
    """Keep the FP32 router, attention, later routed layers and MTP unchanged."""
    down = DOWN.fullmatch(name)
    if residual and down and (layer := int(down[1])) < 40:
        return "IQ2_XS" if layer < 24 else "IQ2_S" if layer < 32 else "IQ3_XXS"
    if name == "output.weight":
        return "Q5_K"
    shared = SHARED.fullmatch(name)
    if shared and int(shared[1]) < 40:
        return "Q8_0"
    gate = GATE.fullmatch(name)
    if gate and int(gate[1]) < 8:
        return "IQ2_XXS"
    if gate and int(gate[1]) < 24 and expert:
        return "refit"
    return None


def verified(variant, root):
    """Reject a different revision before parsing tensor metadata or calling C."""
    item = model_files.catalog()[variant]
    paths = []
    for f in item["files"]:
        path = root / f["path"]
        require(
            path.stat().st_size == f["size"]
            and "sha256:" + sha(path) == f["digest"],
            "Unexpected donor bytes",
        )
        paths.append(path)
    return paths


def decode(lib, packed, kind):
    """Decode only independent, contiguous blocks of verified quantized tensors."""
    import numpy as np

    sizes = {"IQ1_S": 50, "Q4_K": 144, "Q5_K": 176, "IQ4_XS": 136, "Q6_K": 210}
    require(
        packed.dtype == np.uint8 and packed.shape[-1] == sizes[kind],
        "Unsafe block layout",
    )
    buf = np.ascontiguousarray(packed)
    output = np.empty((*buf.shape[:-1], 256), np.float32)
    fn = getattr(lib, "dequantize_row_" + kind.lower().replace("_k", "_K"))
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    fn.restype = None
    fn(buf.ctypes.data, output.ctypes.data, output.size)
    return output


def refit(lib, base, reference):
    """Retune scales on the highest-error eighth of experts without changing IQ1 codes."""
    import numpy as np

    require(
        base.tensor_type.name == "IQ1_S"
        and tuple(base.shape) == (2048, 512, 256),
        "Unexpected IQ1 layout",
    )
    low = base.data.reshape(256, 4096, 50).copy()
    high = reference.data.reshape(256, 4096, -1)
    kind = reference.tensor_type.name
    x = decode(lib, low[:, ::64], "IQ1_S")
    y = decode(lib, high[:, ::64], kind)
    axis = (1, 2)
    err = np.sum((x - y) ** 2, axis=axis) / np.maximum(
        np.sum(y * y, axis=axis), 1e-20
    )
    ids = np.argsort(-err, kind="stable")[:32]
    changed = 0
    before = after = 0.0
    for i in ids:
        x = decode(lib, low[i], "IQ1_S")
        y = decode(lib, high[i], kind)
        scales = low[i, :, :2].view("<f2").reshape(-1)
        denom = np.sum(x * x, axis=1)
        ratio = np.sum(x * y, axis=1) / np.maximum(denom, 1e-20)
        original = scales.copy()
        scales[:] = (
            original.astype(np.float32) * np.clip(ratio, 0.97, 1.03)
        ).astype("<f2")
        z = decode(lib, low[i], "IQ1_S")
        old = np.sum((x - y) ** 2, axis=1)
        new = np.sum((z - y) ** 2, axis=1)
        require(np.isfinite(new).all(), "Nonfinite candidate")
        scales[new >= old] = original[new >= old]
        changed += int(np.count_nonzero(scales != original))
        before += float(old.sum(dtype=np.float64))
        after += float(np.minimum(new, old).sum(dtype=np.float64))
    require(0 < after < before and changed > 0, "No measurable weight fit")
    return low, dict(
        ids=ids.tolist(),
        changed_blocks=changed,
        sse_before=before,
        sse_after=after,
    )


def build(name):
    """Write a fresh shard and manifest without editing any installed snapshot."""
    from gguf import GGUFReader

    require(name in ("layer", "expert", "residual"), "Unknown pack")
    residual = name == "residual"
    expert = name in ("expert", "residual")
    root = config.state_dir() / "models/snapshots/unsloth/Qwen4-35B-A3B-GGUF"
    sources = {}
    for variant in (paged_model.VARIANT, paged_model.BALANCED):
        sources[variant] = verified(
            variant, root / model_files.catalog()[variant]["revision"]
        )
    if expert:
        sources["GGUF UD-Q4_K_M"] = verified(
            "GGUF UD-Q4_K_M", ROOT / ".build/iq1-lab/gguf32"
        )
    base_path, ngram = sources[paged_model.VARIANT]
    base = GGUFReader(base_path)
    donor = {
        t.name: t for t in GGUFReader(sources[paged_model.BALANCED][0]).tensors
    }
    reference = {}
    if expert:
        reference = {
            t.name: t for t in GGUFReader(sources["GGUF UD-Q4_K_M"][0]).tensors
        }
        lib = ctypes.CDLL(
            str(ROOT / ".build/reader/libexec/llama/libggml-base.1.2.0.dylib")
        )
    recipe = dict(
        arm=name,
        sources={k: model_files.catalog()[k]["files"] for k in sources},
        promoted={},
        refits={},
    )
    DEST.mkdir(parents=True, exist_ok=True)
    require(not (DEST / name).exists(), "Refusing to replace a pack")
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        folder = Path(tmp)
        pack = folder / "evon-00001-of-00002.gguf"
        header = bytearray(base.data[: base.data_offset])
        with pack.open("xb") as out:
            out.write(header)
            for t in base.tensors:
                mode = policy(t.name, expert, residual=residual)
                source = t
                if mode == "refit":
                    ref = reference[t.name]
                    require(
                        tuple(ref.shape) == tuple(t.shape), "Reference shape"
                    )
                    data, info = refit(lib, t, ref)
                    recipe["refits"][t.name] = info
                elif mode:
                    source = donor[t.name]
                    require(
                        source.tensor_type.name == mode
                        and tuple(source.shape) == tuple(t.shape),
                        "Donor mismatch",
                    )
                    recipe["promoted"][t.name] = mode
                    data = source.data
                else:
                    data = t.data
                out.write(bytes(-out.tell() % base.alignment))
                pos = t.field.offset + sum(
                    part.nbytes for part in t.field.parts[:4]
                )
                require(
                    struct.unpack_from("<IQ", header, pos)
                    == (int(t.tensor_type), t.data_offset - base.data_offset),
                    "GGUF descriptor mismatch",
                )
                struct.pack_into(
                    "<IQ",
                    header,
                    pos,
                    int(source.tensor_type),
                    out.tell() - base.data_offset,
                )
                require(
                    out.write(memoryview(data).cast("B")) == source.n_bytes,
                    "Short write",
                )
            out.seek(0)
            out.write(header)
        require(
            len(recipe["promoted"]) == (177 if residual else 137)
            and len(recipe["refits"]) == (32 if expert else 0),
            "Incomplete mixed pack",
        )
        reread = GGUFReader(pack)
        require(
            len(reread.tensors) == len(base.tensors)
            and all(
                a.name == b.name
                and tuple(a.shape) == tuple(b.shape)
                and b.tensor_type.name
                == recipe["promoted"].get(a.name, a.tensor_type.name)
                for a, b in zip(base.tensors, reread.tensors, strict=True)
            ),
            "Round trip failed",
        )
        (folder / "evon-00002-of-00002.gguf").symlink_to(ngram)
        recipe.update(bytes=pack.stat().st_size, sha256=sha(pack))
        (folder / "recipe.json").write_text(
            json.dumps(recipe, indent=2, allow_nan=False) + "\n"
        )
        folder.rename(DEST / name)
        print(name, recipe["bytes"], recipe["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("layer", "expert", "residual"))
    build(parser.parse_args().arm)
