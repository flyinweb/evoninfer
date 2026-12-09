# NANO-023 · Public macOS distribution and hosted verification

**Priority** P1 · **Owner** Release · **Milestone** Distribution

The [source repository](https://github.com/flyinweb/evoninfer) is public and accepts [private vulnerability reports](../../SECURITY.md#reporting). The local app uses an ad-hoc signature. Distributing a signed installer requires maintainer-owned credentials, a release tag and independent installation evidence.

**Acceptance.** Hosted CI passes on the selected commit, private reporting is configured, the signed and notarized image installs on a clean supported Mac, and the published checksum matches that artifact. The maintainer approves the actual publication.

**December 9 artifact inspection.** The arm64 desktop image targets macOS 13.0. The prebuilt worker targets macOS 26.6.2. Record the OS build, chip, unified memory, cold load, tool round trip and peak footprint when adding another local inference configuration. [Current support matrix](../../docs/compatibility.md)

The individual checksums for the local DMG and engine archive matched on December 9. The aggregate checksum file contained older hashes for both. The local source ZIP and Python wheel also predated the live-streaming module. Regenerate the distribution set and its aggregate checksums from the same release revision before publishing.
