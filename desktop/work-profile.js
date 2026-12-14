const browser = '@evoninfer/work-browser';
const computer = '@deepseek-ai/dsh-cua-bundle';

/** Install the Work defaults once. Later plugin switches remain authoritative. */
export function initializeWorkPlugins(manifest, browserAvailable) {
  const initialized = manifest.evonWork?.pluginsInitialized === true;
  const offerBrowser = browserAvailable && !manifest.evonWork?.browserOffered;
  if (initialized && !offerBrowser) return manifest;
  const profile = manifest.dsh.profile;
  const bundles = new Set(profile.bundles);
  if (offerBrowser) bundles.add(browser);
  if (!initialized) bundles.add(computer);
  return {
    ...manifest,
    evonWork: {
      ...manifest.evonWork,
      pluginsInitialized: true,
      browserOffered:
        offerBrowser || manifest.evonWork?.browserOffered === true,
    },
    dsh: { ...manifest.dsh, profile: { ...profile, bundles: [...bundles] } },
  };
}
