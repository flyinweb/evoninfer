'use strict';

const draft = document.querySelector('#feedback-draft');
const copy = document.querySelector('#copy-feedback');
const status = document.querySelector('#copy-result');
copy.hidden = false;
copy.addEventListener('click', async () => {
  try {
    await navigator.clipboard.writeText(draft.value);
    status.textContent = 'Draft copied.';
  } catch {
    draft.focus();
    draft.select();
    status.textContent = 'Draft selected. Use your device’s Copy command.';
  }
});
draft.addEventListener('input', () => {
  status.textContent = '';
});
