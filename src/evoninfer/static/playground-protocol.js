// Build reproducible requests and decode the OpenAI wire formats used by Studio.
const schema = {
  name: 'read_ci_run',
  description:
    'Read a CI run by ticket. The Playground fixture contains Q-104.',
  parameters: {
    type: 'object',
    properties: { ticket: { type: 'string' } },
    required: ['ticket'],
    additionalProperties: false,
  },
};
export const examples = {
  agent: {
    label: 'Agent tool',
    icon: 'agent',
    prompt:
      'Read CI run Q-104 with read_ci_run. Report its status and receipt.',
  },
  code: {
    label: 'Code',
    icon: 'code',
    prompt:
      'Write a Python function that finds the first repeated item in a list. Include two small tests.',
  },
  math: {
    label: 'GSM8K',
    icon: 'math',
  },
};
export function newSession() {
  return {
    mode: 'compose',
    endpoint: 'chat/completions',
    inspector: 'request',
    prompt: '',
    system: '',
    model: '',
    limit: 512,
    effort: 'off',
    stream: true,
    trace: true,
    format: 'text',
    outputSchema: JSON.stringify(
      {
        type: 'object',
        properties: { status: { type: 'string' }, receipt: { type: 'string' } },
        required: ['status', 'receipt'],
        additionalProperties: false,
      },
      null,
      2,
    ),
    agent: false,
    user: 'studio-' + crypto.randomUUID(),
    history: [],
    raw: '',
    runs: [],
    selected: 0,
    busy: false,
    controller: null,
    options: false,
    revision: 0,
    follow: true,
  };
}
const savedOptions = [
  'endpoint',
  'system',
  'model',
  'limit',
  'effort',
  'stream',
  'trace',
  'format',
  'outputSchema',
  'agent',
];
export function replyMessage(r) {
  return {
    role: 'assistant',
    content: r.text,
    ...(r.calls.length ? { tool_calls: r.calls } : {}),
  };
}
export function conversation(p) {
  return {
    user: p.user,
    options: Object.fromEntries(savedOptions.map((key) => [key, p[key]])),
    turns: p.runs.map((r) => ({
      seq: r.seq,
      input: r.input,
      prompt: r.input ? undefined : r.prompt,
      text: r.text,
      calls: r.calls.filter(Boolean).map(({ id, type, function: fn }) => ({
        id,
        type,
        function: { name: fn.name, arguments: fn.arguments },
      })),
      state: r.done ? r.state : 'Interrupted',
      error: r.error,
      committed: !!r.committed,
      usage: r.usage,
      finish: r.finish,
      elapsed: r.elapsed,
    })),
  };
}
export function restoreConversation(record) {
  const p = newSession();
  p.revision = record.revision;
  const data = record.session;
  if (!data) return p;
  p.user = data.user;
  for (const key of savedOptions)
    if (Object.hasOwn(data.options, key)) p[key] = data.options[key];
  p.runs = data.turns.map((r) => ({ ...r, done: true }));
  for (const r of [...p.runs].reverse())
    if (r.input && r.committed) p.history.push(r.input, replyMessage(r));
  return p;
}
export function debugPrompt(body) {
  if (typeof body.input === 'string') return body.input;
  const items = body.messages ?? body.input;
  if (Array.isArray(items)) {
    const last = items.at(-1);
    if (typeof last?.content === 'string') return last.content;
    if (Array.isArray(last?.content))
      return (
        last.content.map((part) => part?.text || '').join('') ||
        'Custom API request'
      );
  }
  return 'Custom API request';
}
function answerFormat(p, observation) {
  if (p.format !== 'json_schema' && p.format !== 'json_object') return {};
  // Tool selection and answer constraints belong to different requests.
  const choice = p.agent ? { tool_choice: 'none' } : {};
  let contract;
  if (p.format === 'json_schema') {
    let root;
    try {
      root = JSON.parse(p.outputSchema);
    } catch {
      throw Error('Check the JSON syntax in Output schema.');
    }
    if (root?.type !== 'object' || root.additionalProperties !== false)
      throw Error(
        'Output schema needs an object with additionalProperties set to false.',
      );
    contract = { name: 'playground_result', strict: true, schema: root };
  }
  if (p.agent && !observation) return {};
  if (p.endpoint === 'chat/completions')
    return {
      ...choice,
      response_format: {
        type: p.format,
        ...(contract ? { json_schema: contract } : {}),
      },
    };
  return { ...choice, text: { format: { type: p.format, ...contract } } };
}
export function makeBody(p, model, observation = false, external = false) {
  if (p.mode === 'json' && !observation) {
    const obj = JSON.parse(p.raw);
    if (!obj || typeof obj !== 'object' || Array.isArray(obj))
      throw Error('The request body must be a JSON object.');
    return obj;
  }
  const turns = [...p.history];
  if (!observation) turns.push({ role: 'user', content: p.prompt });
  const base = {
    model,
    stream: p.stream,
    user: p.user,
    temperature: 0,
    ...answerFormat(p, observation),
  };
  if (p.endpoint === 'chat/completions') {
    const messages = p.system.trim()
      ? [{ role: 'system', content: p.system }, ...turns]
      : turns;
    return {
      ...base,
      messages,
      max_completion_tokens: p.limit,
      ...(!external || p.effort !== 'off'
        ? { reasoning_effort: p.effort }
        : {}),
      ...(p.stream ? { stream_options: { include_usage: true } } : {}),
      ...(p.agent ? { tools: [{ type: 'function', function: schema }] } : {}),
    };
  }
  const input = turns.flatMap((m) => {
    if (m.role === 'tool')
      return [
        {
          type: 'function_call_output',
          call_id: m.tool_call_id,
          output: m.content,
        },
      ];
    const items =
      m.content || !m.tool_calls?.length
        ? [{ role: m.role, content: m.content || '' }]
        : [];
    for (const call of m.tool_calls || [])
      items.push({ type: 'function_call', call_id: call.id, ...call.function });
    return items;
  });
  return {
    ...base,
    input,
    store: false,
    max_output_tokens: p.limit,
    ...(!external || p.effort !== 'off'
      ? { reasoning: { effort: p.effort === 'off' ? 'none' : p.effort } }
      : {}),
    ...(p.system.trim() ? { instructions: p.system } : {}),
    ...(p.agent ? { tools: [{ type: 'function', ...schema }] } : {}),
  };
}
export function curlCommand(url, endpoint, body, trace) {
  const quote = (s) => "'" + s.replaceAll("'", "'\\''") + "'";
  return [
    'curl --no-buffer --request POST ' + quote(url + '/' + endpoint),
    '  --header "Authorization: Bearer ${EVONINFER_API_KEY}"',
    "  --header 'Content-Type: application/json'",
    "  --header 'X-Evoninfer-Trace: " + (trace ? 'on' : 'off') + "'",
    '  --data-binary ' + quote(JSON.stringify(body, null, 2)),
  ].join(' ' + String.fromCharCode(92, 10));
}
function setMessage(run, message) {
  if (!message) return;
  run.text = message.content ?? '';
  run.reasoning = message.reasoning_content || '';
  run.calls = message.tool_calls || [];
}
function setResponse(run, obj) {
  run.text = (obj.output || [])
    .filter((i) => i.type === 'message')
    .flatMap((i) => i.content || [])
    .map((p) => p.text ?? p.refusal ?? '')
    .join('');
  run.calls = (obj.output || [])
    .filter((i) => i.type === 'function_call')
    .map((i) => ({
      id: i.call_id,
      type: 'function',
      function: { name: i.name, arguments: i.arguments },
    }));
  run.usage = obj.usage;
  run.finish = obj.incomplete_details?.reason || obj.status;
}
export function readJSON(run, obj) {
  if (obj.error) throw Error(obj.error.message || 'Inference failed.');
  if (run.endpoint === 'responses') {
    setResponse(run, obj);
    return;
  }
  const choice = obj.choices?.[0];
  if (!choice) throw Error('Missing completion choice.');
  setMessage(run, choice.message);
  run.finish = choice.finish_reason;
  run.usage = obj.usage;
}
function processEvent(run, text) {
  const value = text
    .split(/\r?\n/)
    .filter((s) => s.startsWith('data:'))
    .map((s) => s.slice(5).replace(/^ /, ''))
    .join('\n');
  if (!value) return;
  if (value === '[DONE]') {
    run.terminal = true;
    return;
  }
  const obj = JSON.parse(value);
  if (obj.error || obj.type === 'error' || obj.type === 'response.failed')
    throw Error(
      obj.error?.message || obj.response?.error?.message || 'Inference failed.',
    );
  if (run.endpoint === 'responses') {
    if (obj.type === 'response.output_text.delta') run.text += obj.delta;
    if (obj.type === 'response.reasoning_summary_text.delta')
      run.reasoning += obj.delta;
    if (
      obj.type === 'response.output_item.added' &&
      obj.item?.type === 'function_call'
    ) {
      run.calls.push({
        id: obj.item.call_id,
        itemId: obj.item.id,
        type: 'function',
        function: { name: obj.item.name, arguments: obj.item.arguments || '' },
      });
    }
    if (obj.type === 'response.function_call_arguments.delta') {
      const call = run.calls.find((c) => c.itemId === obj.item_id);
      if (call) call.function.arguments += obj.delta;
    }
    if (
      obj.type === 'response.completed' ||
      obj.type === 'response.incomplete'
    ) {
      setResponse(run, obj.response);
      run.terminal = true;
    }
    return;
  }
  const choice = obj.choices?.[0],
    d = choice?.delta;
  if (d?.content) run.text += d.content;
  if (d?.reasoning_content) run.reasoning += d.reasoning_content;
  for (const part of d?.tool_calls || []) {
    const i = part.index ?? 0;
    if (!Number.isSafeInteger(i) || i < 0 || i > 255)
      throw Error('Invalid function-call index.');
    const call = (run.calls[i] ??= {
      id: '',
      type: 'function',
      function: { name: '', arguments: '' },
    });
    if (part.id) call.id = part.id;
    call.function.name += part.function?.name || '';
    call.function.arguments += part.function?.arguments || '';
  }
  if (choice?.finish_reason) run.finish = choice.finish_reason;
  if (obj.usage) run.usage = obj.usage;
}
export async function receive(run, response, refresh) {
  run.status = response.status;
  run.id = response.headers.get('X-Request-ID');
  run.recorded = response.headers.get('X-Evoninfer-Trace') === 'on';
  run.contentType = response.headers.get('Content-Type')?.split(';')[0];
  if (!response.ok || run.contentType !== 'text/event-stream') {
    const text = await response.text();
    run.wire = text;
    let obj;
    try {
      obj = JSON.parse(text);
      if (text.length <= 262144) run.formatted = JSON.stringify(obj, null, 2);
    } catch {
      throw Error('Invalid JSON response (HTTP ' + response.status + ').');
    }
    if (!response.ok)
      throw Error(obj.error?.message || 'HTTP ' + response.status);
    readJSON(run, obj);
    return;
  }
  const reader = response.body.getReader(),
    decoder = new TextDecoder();
  let pending = '';
  try {
    while (true) {
      const { value, done } = await reader.read();
      const text = decoder.decode(value, { stream: !done });
      run.wire += text;
      pending += text;
      let split;
      while ((split = /\r?\n\r?\n/.exec(pending))) {
        processEvent(run, pending.slice(0, split.index));
        pending = pending.slice(split.index + split[0].length);
      }
      refresh();
      if (done) break;
    }
    if (pending.trim()) processEvent(run, pending);
    if (!run.terminal)
      throw Error('The stream ended before its completion event.');
  } finally {
    reader.releaseLock();
  }
}
export function fixtureFor(run) {
  if (!run || run.error || run.calls.length !== 1) return null;
  const c = run.calls[0];
  if (!c?.id || c.function.name !== 'read_ci_run') return null;
  try {
    const a = JSON.parse(c.function.arguments);
    if (Object.keys(a).length === 1 && a.ticket === 'Q-104')
      return {
        role: 'tool',
        tool_call_id: c.id,
        name: 'read_ci_run',
        content: JSON.stringify({ status: 'passed', receipt: 'ev-104-cedar' }),
      };
  } catch {}
  return null;
}
