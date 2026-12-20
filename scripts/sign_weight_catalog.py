"""Sign an immutable public model index with an external release key."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

from evoninfer import weight_channels as channels


def main():
    """Sign and verify the index before writing it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--key", required=True, type=Path)
    args = parser.parse_args()
    catalog = json.loads(args.source.read_bytes())
    signature = subprocess.check_output(
        ["/usr/bin/openssl", "dgst", "-sha256", "-sign", str(args.key)],
        input=channels.canonical(catalog),
    )
    raw = (
        channels.canonical(
            dict(
                catalog=catalog, signature=base64.b64encode(signature).decode()
            )
        )
        + b"\n"
    )
    channels.verified(raw)
    if args.output.exists():
        channels._advance(channels.verified(args.output.read_bytes()), catalog)
    args.output.write_bytes(raw)


if __name__ == "__main__":
    main()
