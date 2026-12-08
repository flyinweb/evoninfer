import { html } from './ui.js';

// Render the common text and code constructs in model replies. All model text
// passes through the same escaping tag as the rest of Studio.
function inline(text) {
  return text.split(/(\*\*[^\n]+?\*\*|`[^`\n]+`)/g).map((part) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4)
      return html`<strong>${part.slice(2, -2)}</strong>`;
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2)
      return html`<code>${part.slice(1, -1)}</code>`;
    return part;
  });
}
export function formattedAnswer(text) {
  const lines = text.split(/\r?\n/),
    blocks = [];
  let i = 0;
  const fence = /^\s*```([^\s`]*)\s*$/,
    list = /^\s*([-*]|\d+[.)])\s+(.+)$/,
    heading = /^#{1,6}\s+(.+)$/;
  while (i < lines.length) {
    const line = lines[i++];
    if (!line.trim()) continue;
    let match = line.match(fence);
    if (match) {
      const body = [];
      while (i < lines.length && !/^\s*```\s*$/.test(lines[i]))
        body.push(lines[i++]);
      if (i < lines.length) i++;
      blocks.push(
        html`<div class="pg-codeblock">
          ${match[1] ? html`<div>${match[1]}</div>` : ''}
          <pre><code>${body.join('\n')}</code></pre>
        </div>`,
      );
      continue;
    }
    match = line.match(heading);
    if (match) {
      blocks.push(html`<h3>${inline(match[1])}</h3>`);
      continue;
    }
    match = line.match(list);
    if (match) {
      const ordered = /^\d/.test(match[1]),
        first = ordered ? Number.parseInt(match[1], 10) : 1;
      const items = [html`<li>${inline(match[2])}</li>`];
      while (i < lines.length) {
        const next = lines[i].match(list);
        if (!next || /^\d/.test(next[1]) !== ordered) break;
        i++;
        items.push(html`<li>${inline(next[2])}</li>`);
      }
      blocks.push(
        ordered
          ? html`<ol start="${first}">
              ${items}
            </ol>`
          : html`<ul>
              ${items}
            </ul>`,
      );
      continue;
    }
    const paragraph = [line];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !fence.test(lines[i]) &&
      !list.test(lines[i]) &&
      !heading.test(lines[i])
    )
      paragraph.push(lines[i++]);
    blocks.push(html`<p>${inline(paragraph.join('\n'))}</p>`);
  }
  return html`${blocks}`;
}
