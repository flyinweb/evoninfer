"""Screen public evidence and remove machine-local preset paths from native startup logs."""

import re

_HOME = re.compile(r"/(?:Users|home)/" + r"[A-Za-z0-9_.-]+/")
_KEY = re.compile(r"-----BEGIN (?:OPENSSH |RSA |EC )?" + "PRIVATE KEY-----")
_PRESET = re.compile(r"(, preset=)/.+?(?=, \d+ ops,)")


def private_material(text):
    """Match the private markers excluded from the source distribution."""
    return bool(_HOME.search(text) or _KEY.search(text))


def public_native_diagnostic(line):
    """Keep model and resource diagnostics while removing an absolute preset filename."""
    if line.startswith("nano: "):
        return _PRESET.sub(r"\g<1><local preset>", line, count=1)
    return line
