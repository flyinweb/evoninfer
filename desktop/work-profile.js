const browser = '@evoninfer/work-browser';
const computer = '@deepseek-ai/dsh-cua-bundle';

/** Install the Work defaults once. Later plugin switches remain authoritative. */
export function initializeWorkPlugins(
  manifest,
  browserAvailable,
  computerAvailable,
) {
  const initialized = manifest.evonWork?.pluginsInitialized === true;
  const offerBrowser = browserAvailable && !manifest.evonWork?.browserOffered;
  const offerComputer =
    computerAvailable && !manifest.evonWork?.computerOffered;
  if (initialized && !offerBrowser && !offerComputer) return manifest;
  const profile = manifest.dsh.profile;
  const bundles = new Set(profile.bundles);
  if (offerBrowser) bundles.add(browser);
  if (offerComputer) bundles.add(computer);
  return {
    ...manifest,
    evonWork: {
      ...manifest.evonWork,
      pluginsInitialized: true,
      computerOffered:
        offerComputer || manifest.evonWork?.computerOffered === true,
      browserOffered:
        offerBrowser || manifest.evonWork?.browserOffered === true,
    },
    dsh: { ...manifest.dsh, profile: { ...profile, bundles: [...bundles] } },
  };
}
