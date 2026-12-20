// Keep provenance across pi-ai's conversion of checkpoint messages to plain text.
import { createHash } from 'node:crypto';

export function apply(ctx, { compaction, projectCheckpoints = false } = {}) {
  // Preset-local groups own separate compaction engines. Keep the preset's
  // complete plugin list and any existing per-model overrides intact.
  if (compaction) {
    ctx.on('internal/config', (fiber, next) => {
      const raw = next();
      if (fiber.entry?.options.name !== '@deepseek-ai/dsh-compaction-basic' ||
          fiber.parent?.fiber?.entry === fiber.entry) return raw;
      const policies = raw?.modelPolicies ?? [];
      if (policies.some(p => p.provider === compaction.provider &&
          p.model === compaction.model)) return raw;
      return { ...raw, modelPolicies: [...policies, compaction] };
    });
  }

  ctx.on('llm-pi-ai/request-headers', (request, initial, next) => {
    const headers = next();
    if (
      request.provider !== 'evoninfer' ||
      request.model !== 'qwen4-35b-a3b' ||
      !/^http:\/\/127\.0\.0\.1:\d+\/_model\/v1\/?$/.test(request.baseURL)
    ) return headers;

    if (request.purpose === 'compaction') {
      headers.set('X-EvonWork-Compaction', '1');
    }
    if (!projectCheckpoints) return headers;
    const session = request.sessionId && ctx.get('sessions')?.get(request.sessionId);
    if (!session) return headers;
    const marks = [];
    for (const message of session.deriveMessages()) {
      if (
        message.role !== 'user' ||
        message.source?.kind !== 'compact-checkpoint' ||
        !message.content.every(block => block.type === 'text')
      ) continue;
      const text = message.content.map(block => block.text).join('');
      marks.push(createHash('sha256').update(text).digest('hex'));
    }
    // Only a bounded set of digests travels over the private loopback hop.
    if (marks.length) headers.set('X-EvonWork-Checkpoints', marks.slice(-8).join(','));
    return headers;
  });
}
