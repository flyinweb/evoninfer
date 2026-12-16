(() => {
  const root = document.getElementById('mac-matrix');
  if (!root) return;
  const get = (id) => root.querySelector('#mm-' + id);
  const chip = get('chip');
  const memory = get('memory');
  const profiles = [...root.querySelectorAll('[data-mm-row]')];
  let plans;

  function update() {
    const plan = plans.find((p) => p.ram === Number(memory.value));
    const device = chip.value + ' · ' + plan.ram + ' GB';
    const exact = chip.value === 'M2 Max' && plan.ram === 96;
    get('package').textContent = plan.weights;
    get('cap').textContent = plan.cap + ' GiB';
    get('storage').textContent = plan.size + ' GiB';
    get('context').textContent = plan.context.toLocaleString('en-US');
    get('path').textContent = plan.engine + ' · Apple GPU family ' + plan.family +
      ' · ' + (plan.ram - plan.cap) + ' GiB left for macOS and apps';
    get('spec').href = plan.reference;
    get('status').textContent = exact
      ? 'We tested this configuration with a 38-core GPU. The matching profile is highlighted below.'
      : 'No on-device result for ' + device + ' yet. The highlighted row uses these weights on our M2 Max. Limits and context can differ.';
    for (const row of profiles) {
      const active = row.dataset.mmRow === plan.profile;
      row.classList.toggle('is-selected', active);
      if (active) row.setAttribute('aria-current', 'true');
      else row.removeAttribute('aria-current');
    }
  }

  function chooseChip() {
    const prior = Number(memory.value);
    plans = JSON.parse(chip.selectedOptions[0].dataset.plans);
    memory.replaceChildren(...plans.map(({ ram }) => new Option(ram + ' GB', ram)));
    const match = plans.find((p) => p.ram === prior);
    memory.value = String(match ? prior : chip.value === 'M2 Max' ? 96 : plans[0].ram);
    update();
  }

  chip.addEventListener('change', chooseChip);
  memory.addEventListener('change', update);
  chooseChip();
  root.querySelector('.mm-picker').hidden = false;
})();
