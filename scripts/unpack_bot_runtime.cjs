// The locked SDK's single executable exposes its production file tree as
// Node SEA assets. Materialize that tree so macOS can sign each native addon.
'use strict';

const fs = require('node:fs');
const path = require('node:path');
const sea = require('node:sea');
const { brotliDecompressSync } = require('node:zlib');

const destination = process.env.EVONWORK_RUNTIME_DESTINATION;
const manifest = JSON.parse(sea.getAsset('__pkg_manifest__', 'utf8'));
const archive = Buffer.from(sea.getRawAsset('__pkg_archive__'));
if (
  !destination ||
  !sea.isSea() ||
  process.version !== 'v24.22.2' ||
  manifest.entrypoint !== '/snapshot/node/runtime-bootstrap.mjs' ||
  manifest.compression !== 2 ||
  Object.keys(manifest.symlinks).length !== 0
) {
  throw new Error('Unexpected EvonBot SDK archive layout');
}
for (const [key, [offset, size]] of Object.entries(manifest.offsets)) {
  const parts = key.split('/');
  if (
    parts.shift() !== '' ||
    parts.shift() !== 'node' ||
    parts.some((part) => !part || part === '.' || part === '..') ||
    !Number.isSafeInteger(offset) ||
    offset < 0 ||
    !Number.isSafeInteger(size) ||
    size < 0 ||
    offset + size > archive.length
  ) {
    throw new Error('Invalid SDK file entry: ' + key);
  }
  const file = path.join(destination, 'node', ...parts);
  const bytes = brotliDecompressSync(archive.subarray(offset, offset + size));
  if (bytes.length !== manifest.stats[key].size)
    throw new Error('Invalid SDK file size: ' + key);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const executable =
    bytes.toString('ascii', 0, 2) === '#!' ||
    (bytes.length >= 16 &&
      bytes.readUInt32LE(0) === 0xfeedfacf &&
      bytes.readUInt32LE(12) === 2);
  fs.writeFileSync(file, bytes, {
    flag: 'wx',
    mode: executable ? 0o755 : 0o644,
  });
}
