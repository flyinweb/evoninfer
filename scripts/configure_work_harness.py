"""Integrate EvonWork's plugin catalog with the pinned Harness distribution."""

import json
import shutil
from pathlib import Path

DESKTOP = Path(__file__).resolve().parents[1] / "desktop"


def replace(path, old, new, *, count=1):
    """Require the expected pinned integration point before writing a resource."""
    source = path.read_text()
    if source.count(old) != count:
        raise ValueError(
            f"Unsupported Harness integration point in {path.name}"
        )
    path.write_text(source.replace(old, new))


def configure(modules):
    """Install ordinary-session tools while retaining the upstream consent owner."""
    upstream = modules / "@deepseek-ai"
    # Direct HTTP fetch has no Work origin approval. Use the pinned
    # package's own switch so it cannot be selected or dispatched instead
    # of Browser use, even in an older workspace or a disabled plugin.
    for profile in (
        "dsh-base/cordis.patch.yml",
        "dsh-web-app/presets/standard.patch.yml",
        "dsh-web-app/presets/ptc.patch.yml",
        "dsh-web-app/presets/cordis.patch.yml",
    ):
        replace(upstream / profile, "fetch: true", "fetch: false")
    browser_name = "@evoninfer/work-browser"
    anchor = upstream / "dsh/package.json"
    data = json.loads(anchor.read_bytes())
    data["dependencies"][browser_name] = "1.1.0"
    anchor.write_text(json.dumps(data, indent=2) + "\n")
    catalog = upstream / "dsh-official-bundles/lib/index.js"
    replace(
        catalog,
        "const OPTIONAL_BUNDLES = [",
        f'const OPTIONAL_BUNDLES = [\n\t"{browser_name}",',
    )
    boot = upstream / "dsh-app-boot/lib/index.js"
    shutil.copyfile(
        DESKTOP / "work-profile.js", boot.with_name("work-profile.js")
    )
    replace(
        boot,
        "import { INSTALLATION_OWNED_PROFILE_TUPLES,",
        'import { initializeWorkPlugins } from "./work-profile.js";\n'
        "import { INSTALLATION_OWNED_PROFILE_TUPLES,",
    )
    replace(
        boot,
        "\tremoveLinkProjections(dir);\n\tnormalizeShippedProfile(name,",
        '\tif (name === "web" && process.platform === "darwin") {\n'
        "\t\tconst manifest = readProfileManifest(binName, dir);\n"
        '\t\tconst updated = initializeWorkPlugins(manifest, process.env.EVONWORK_BROWSER_AVAILABLE === "1", process.env.EVONWORK_COMPUTER_AVAILABLE === "1");\n'
        "\t\tif (updated !== manifest) writeProfileManifest(dir, updated);\n"
        "\t}\n\tremoveLinkProjections(dir);\n\tnormalizeShippedProfile(name,",
    )
    # Read historical Browser selections through the normal Work preset. Session
    # records are append-only and may be open in another client.
    presets = upstream / "dsh-agent-preset-registry/lib/index.js"
    old = "const wanted = id ?? this.defaultId;"
    replace(
        presets,
        old,
        'const wanted = id === "evon-browser" ? "evon-essentials" : id ?? this.defaultId;',
        count=2,
    )
    replace(
        presets,
        "return this.config.selectedDefault.get() ?? this.config.default;",
        "const selected = this.config.selectedDefault.get() ?? this.config.default;\n"
        '\t\t\treturn selected === "evon-browser" ? "evon-essentials" : selected;',
    )
    # Use the upstream executor after it has constructed its application grants,
    # cancellation and permission service. The native helper stays signed.
    cua = upstream / "dsh-cua/lib/index.js"
    shutil.copyfile(
        DESKTOP / "work-computer.js", cua.with_name("work-computer.js")
    )
    replace(
        cua,
        'import { createScope } from "@deepseek-ai/dsh-scope";',
        'import { createScope } from "@deepseek-ai/dsh-scope";\n'
        'import { registerWorkComputer } from "./work-computer.js";',
    )
    replace(
        cua,
        "if (config.agentPreset === false) register(ctx);",
        "registerWorkComputer(ctx, tool);\n\t\tif (config.agentPreset === false) register(ctx);",
    )
    locale = upstream / "dsh-cua-bundle/locale/en.json"
    data = json.loads(locale.read_bytes())
    data["meta"]["description"] = (
        "Use a Mac app or a signed-in browser from a Work conversation. "
        "Review macOS permissions and access to each application here."
    )
    locale.write_text(json.dumps(data, indent=2) + "\n")
    panel = upstream / "dsh-cua/lib/client.js"
    replace(
        panel,
        "(0,react_jsx_runtime.jsx)(DefaultPresetSetting,{...props}),(0,react_jsx_runtime.jsx)(PersistentPtcSetting,{...props}),",
        "",
    )
    replace(
        panel,
        "Before using it, switch to PTC mode and grant",
        "To use a Mac app from this conversation, grant",
    )
    listing = upstream / "dsh-client-ui-plugin-manager/lib/client.js"
    replace(
        listing,
        "const EXTENSION_BUNDLES=[",
        f"const EXTENSION_BUNDLES=[`{browser_name}`,`@deepseek-ai/dsh-cua-bundle`,",
    )
    replace(
        listing,
        "`@deepseek-ai/dsh-experimental-inspector-profile`,`@deepseek-ai/dsh-cua-bundle`,",
        "`@deepseek-ai/dsh-experimental-inspector-profile`,",
    )
