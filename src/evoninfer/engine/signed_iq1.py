"""Admit signed IQ1 revisions without modifying the frozen stock decoder."""

import fcntl
import hashlib
import os
from contextlib import ExitStack
from pathlib import Path

from evoninfer import (
    frozen_import as installer,
)
from evoninfer import (
    frozen_pack as pack,
)
from evoninfer import (
    frozen_reader,
    weight_channels,
    weight_install,
)
from evoninfer.engine.gguf import GgufBackend, Worker


class SignedIQ1(GgufBackend):
    """Revalidate the installed shards before every new worker."""

    def worker(self):
        """Share one admitted worker across requests until it exits."""

        with self.lock:
            if not self.native or self.native.process.poll() is not None:
                if self.native:
                    self.native.close()

                def spawn(model):
                    return Worker(
                        self.binary,
                        model,
                        self.context,
                        self.reader,
                        expert_mib=self.expert_mib,
                        fused=self.fused,
                        join_tail=self.join_tail,
                        compact=self.compact,
                        first_launch=self.worker_starts == 0,
                        snapshots=self.store is not None,
                        limit=self.limit,
                    )

                self.native = admit(
                    self.model.parent, spawn, self.weight_release
                )
                self.worker_starts += 1
            return self.native


def admit(destination, factory, release):
    """Return a ready private worker or close it before any request is admitted.

    The factory takes the first GGUF path and owns constructor failure cleanup.
    The caller owns an admitted worker. Repeat the checks after every restart.
    """
    path = Path(destination).absolute()
    item = weight_channels.entry(release)
    if path.name != release:
        raise ValueError("Unexpected model release directory.")
    expected = weight_channels.contract(item)
    if expected == (pack.EXPERT, pack.NGRAM):
        return frozen_reader.start(path, factory)
    manifest = weight_install.manifest(item)
    with ExitStack() as stack:
        parent = stack.enter_context(installer._directory(path.parent))
        fcntl.flock(parent, fcntl.LOCK_SH | fcntl.LOCK_NB)
        folder = stack.enter_context(installer._directory(path))
        info = os.fstat(folder)
        if info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("Expected a private IQ1 installation.")
        marker = installer.MARKER
        files = {
            marker: frozen_reader._open(stack, folder, marker, len(manifest))
        }
        if os.pread(files[marker][0], len(manifest), 0) != manifest:
            raise ValueError("Invalid IQ1 installation manifest.")
        for name, (size, digest) in (
            (pack.FIRST, expected[0]),
            (pack.SECOND, expected[1]),
        ):
            fd, stamp = frozen_reader._open(stack, folder, name, size)
            files[name] = (fd, stamp)
            with os.fdopen(fd, "rb", closefd=False) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise ValueError(
                        "IQ1 verification failed. Reinstall the model in a new folder."
                    )

        def unchanged():
            if (
                not os.path.samestat(os.fstat(parent), path.parent.lstat())
                or frozen_reader._stamp(path.lstat())
                != frozen_reader._stamp(info)
                or set(os.listdir(folder)) != set(files)
                or any(
                    frozen_reader._stamp(os.fstat(fd)) != stamp
                    or frozen_reader._stamp((path / name).lstat()) != stamp
                    for name, (fd, stamp) in files.items()
                )
            ):
                raise OSError("IQ1 installation changed during reader startup.")

        unchanged()
        worker = factory(path / pack.FIRST)
        try:
            worker.ready()
            process = worker.process
            if process.poll() is not None:
                raise OSError("IQ1 reader stopped during startup.")
            required = {
                files[name][1][:2] for name in (pack.FIRST, pack.SECOND)
            }
            if not required.issubset(frozen_reader._mapped(process.pid)):
                raise OSError("IQ1 reader did not map both verified shards.")
            unchanged()
            if process.poll() is not None:
                raise OSError("IQ1 reader stopped during verification.")
            return worker
        except BaseException:
            worker.close()
            raise
