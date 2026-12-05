'use strict';
const get = id => document.getElementById(id);
let stream;
async function request(path, options) {
  const response = await fetch(path, options);
  const value = await response.json();
  if (!response.ok) throw new Error(value.detail || '请求失败');
  return value;
}
async function history() {
  const values = await request('/runs');
  const target = get('runs'); target.replaceChildren();
  for (const row of values) {
    const container = document.createElement('p');
    container.append(document.createTextNode(row.id + ' — ' + row.state + ' '));
    const report = document.createElement('a');
    report.href = '/runs/' + encodeURIComponent(row.id) + '/report';
    report.textContent = '查看报告'; report.target = '_blank'; report.rel = 'noopener';
    container.append(report);
    for (const action of ['events', 'cancel', 'resume']) {
      const button = document.createElement('button');
      button.textContent = {events:'查看事件',cancel:'取消',resume:'恢复'}[action];
      button.addEventListener('click', async () => {
        try {
          if (action === 'events') observe(row.id);
          else { await request('/runs/' + encodeURIComponent(row.id) + '/' + action, {method:'POST'}); await history(); }
        } catch (error) { get('message').textContent = error.message; }
      });
      container.append(button);
    }
    target.append(container);
  }
}
function observe(id) {
  if (stream) stream.close();
  get('events').textContent = '';
  stream = new EventSource('/runs/' + encodeURIComponent(id) + '/events');
  stream.onmessage = event => { get('events').textContent += JSON.stringify(JSON.parse(event.data)) + '\n'; };
  stream.addEventListener('done', () => { stream.close(); history().catch(showError); });
  stream.onerror = () => { stream.close(); };
}
function showError(error) { get('message').textContent = error.message; }
get('launch').addEventListener('click', async () => {
  try {
    const config = JSON.parse(get('config').value); config.task = get('task').value;
    const job = await request('/runs', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(config)});
    get('message').textContent = '已提交本地任务 ' + job.id; observe(job.id); await history();
  } catch (error) { showError(error); }
});
get('refresh').addEventListener('click', () => history().catch(showError));
get('methods').addEventListener('click', async () => {
  try { get('catalog').textContent = JSON.stringify(await request('/methods'), null, 2); } catch (error) { showError(error); }
});
history().catch(showError);
