// agentteams console. One plain module, no build step. It polls the local API (console/server.py) and draws two pages:
// the list of runs, and one run as a card per unit (a team, or the independent agents of a task). A drawer shows a
// team's forum or one agent. Nothing here parses agent logs: the API returns what the page draws.
const $ = (id) => document.getElementById(id);
const NS = 'http://www.w3.org/2000/svg';
const RM = matchMedia('(prefers-reduced-motion: reduce)').matches;
const POLL_MS = 5000;
const GOING = ['starting', 'live', 'stopping'];   // a runner is driving the run
const WATCH = [...GOING, 'stalled'];             // worth polling: a stalled run may only have a late heartbeat
// The agents' own forum dialect: tags they put in titles. Shown as chips.
const TAGS = { WIN: 'up', NEW: 'up', BEST: 'up', LOSS: 'down', WORSE: 'down', CLAIM: 'claim', CLAIMED: 'claim',
  BANKED: 'bank', BANK: 'bank', FRONTIER: 'bank', DEAD: 'dead', CLOSED: 'dead', FALSIFIED: 'dead' };
const STATE_WORD = { think: 'thinking', tool: 'running', text: 'writing', eval: 'judging', post: 'posting',
  read: 'reading', work: 'working', done: '' };

const S = { runs: null, sources: [], runId: '', run: null, error: '', forum: {}, bodies: new Map(), open: new Set(),
  q: '', tag: '', shown: 80, panel: null, unit: null, agent: null, member: null };

// ---------------------------------------------------------------- helpers
const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const num = (name) => /(\d+)$/.exec(String(name))?.[1] ?? String(name).slice(0, 2);
const score = (v) => (v == null ? '—' : Math.abs(v) < 10 ? v.toFixed(3) : Math.abs(v) < 10000 ? v.toFixed(2) : v.toFixed(0));
const two = (n) => String(n).padStart(2, '0');
const hhmm = (s) => { s = Math.max(0, s || 0); return `${two(Math.floor(s / 3600))}:${two(Math.floor((s % 3600) / 60))}`; };
const hrs = (s) => `${+((s || 0) / 3600).toFixed(2)} h`;
const day = (iso) => (iso ? new Date(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric' }) : '—');
const svg = (tag, attrs = {}, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
const going = (r) => !!r && GOING.includes(r.status);
const watched = (r) => !!r && WATCH.includes(r.status);
const chip = (status) => ({ live: '<span class="status live">Live</span>', starting: '<span class="status">Starting</span>',
  stopping: '<span class="status">Stopping</span>', stalled: '<span class="status bad">No heartbeat</span>',
  error: '<span class="status bad">Failed</span>', finished: '<span class="status">Finished</span>' }[status] || `<span class="status bad">${esc(status)}</span>`);
const qs = (o) => new URLSearchParams(o).toString();
const value = (m) => m.final ?? m.best;   // an agent's score: its grade once it has one, else its own best submission
const kindText = (r) => (r.kind === 'team'
  ? `teams of ${r.team_size ?? '?'} on ${r.channel === 'orchestrator' ? 'an orchestrator channel' : 'a forum'}`
  : 'independent agents');

async function api(path) {
  const r = await fetch(path);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.detail || `The console answered ${r.status}.`);
  return data;
}
let toastTimer;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.classList.add('on'); clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove('on'), 4500); }

// ---------------------------------------------------------------- the runs list
// One group per task; under it a table of its runs, running first, then newest. A group you close stays closed.
const closed = new Set();
try { JSON.parse(localStorage.getItem('agentteams.closed') || '[]').forEach((k) => closed.add(k)); } catch { /* storage blocked */ }
const keepClosed = () => { try { localStorage.setItem('agentteams.closed', JSON.stringify([...closed])); } catch { /* storage blocked */ } };

let runsReq = null;
function loadRuns() {
  runsReq = runsReq || api('/api/runs').then((d) => { S.runs = d.runs; S.sources = d.sources; S.error = ''; })
    .catch((e) => { S.error = e.message; }).finally(() => { runsReq = null; if (!S.runId) renderRuns(); });
  return runsReq;
}
function renderRuns() {
  const from = S.sources.map((s) => esc(s.where)).join(' and ') || 'your run stores';
  const notes = S.sources.filter((s) => s.problem).map((s) => `<p class="note">${esc(s.where)} could not be read: ${esc(s.problem)}</p>`).join('');
  if (!S.runs) { $('runSum').textContent = S.error || 'Reading the runs… A store with hundreds of runs takes a while the first time.'; $('runList').innerHTML = ''; return; }
  if (!S.runs.length) {
    $('runSum').innerHTML = `No runs in ${from} yet.`;
    $('runList').innerHTML = `${notes}<div class="empty">Start one with <code>agentteams launch &lt;task&gt; --agent opus --agents 4 --team forum --hours 1</code>. It appears here a few seconds later.</div>`;
    return;
  }
  const live = S.runs.filter(going).length;
  $('runSum').innerHTML = `${S.runs.length} run${S.runs.length === 1 ? '' : 's'} in ${from}${live ? `, ${live} running` : ''}. Click a run to open it.`;
  const groups = new Map();
  for (const r of S.runs) { const k = r.task || '(no task)'; if (!groups.has(k)) groups.set(k, []); groups.get(k).push(r); }
  $('runList').innerHTML = notes + [...groups].map(([task, rows]) => {
    const lower = rows[0].lower, scores = rows.map((r) => r.best).filter((v) => v != null);
    const best = scores.length ? (lower ? Math.min(...scores) : Math.max(...scores)) : null, n = rows.filter(going).length;
    return `<details class="tgroup" data-key="${esc(task)}"${closed.has(task) ? '' : ' open'}><summary><h2>${esc(task)}</h2>
      <p>${rows.length} run${rows.length === 1 ? '' : 's'} · best <b>${score(best)}</b>${lower ? ' · lower is better' : ''}</p>${n ? `<span class="status live">${n} live</span>` : ''}</summary>
      <table class="runs"><thead><tr><th>Run</th><th>Status</th><th class="r">Best</th><th class="r wide">Agents</th><th class="wide">Started</th><th class="r">Time</th></tr></thead><tbody>${rows.map((r) => {
        const at = `#run/${encodeURIComponent(r.id)}`;
        return `<tr data-href="${esc(at)}"><td><a href="${esc(at)}">${esc(r.name)}</a>
          <span class="rn">${esc(r.model || r.cli || 'agent')} · ${kindText(r)}${r.group ? ` · group ${esc(r.group)}` : ''}${S.sources.length > 1 ? ` · ${r.source === 'modal' ? 'on Modal' : 'on this machine'}` : ''}${r.tasks.length > 1 ? ` · ${r.tasks.length} tasks` : ''}</span></td>
          <td>${chip(r.status)}</td><td class="r num${r.best != null && r.best === best ? ' lead' : ''}">${score(r.best)}</td><td class="r num wide">${esc(r.agents ?? '—')}</td>
          <td class="wide" title="${esc(r.created_at)}">${day(r.created_at)}</td><td class="r num">${going(r) ? `${hrs(Math.min(r.elapsed_s, r.budget_s))} / ${hrs(r.budget_s)}` : hrs(r.budget_s)}</td></tr>`; }).join('')}
      </tbody></table></details>`;
  }).join('');
}
$('runList').addEventListener('toggle', (e) => {   // toggle does not bubble: listen in the capture phase
  const k = e.target.dataset?.key; if (k == null) return;
  if (e.target.open) closed.delete(k); else closed.add(k);
  keepClosed();
}, true);
$('runList').onclick = (e) => { const tr = e.target.closest('tr[data-href]'); if (tr && !e.target.closest('a')) location.hash = tr.dataset.href; };

// ---------------------------------------------------------------- one run
function openRun(id) {
  S.runId = id; S.run = null; S.error = ''; S.forum = {}; S.bodies = new Map(); S.open = new Set(); S.q = ''; S.tag = '';
  closeDrawer(); renderRun();
  return loadRun();
}
async function loadRun() {
  const id = S.runId;
  try { const run = await api(`/api/run?${qs({ id })}`); if (S.runId !== id) return; S.run = run; S.error = ''; }
  catch (e) { if (S.runId !== id) return; S.error = e.message; }
  renderRun();
  if (S.run) await loadForums();
  if (S.panel === 'agent') { renderAgent(); loadMember(); }
}
async function loadForums() {   // each forum team's post index; a later call asks only for the newer posts
  const id = S.runId, fresh = new Set();
  await Promise.all(S.run.units.filter((u) => u.channel === 'forum').map(async (u) => {
    const have = S.forum[u.id] || [];
    try {
      const { posts } = await api(`/api/forum?${qs({ id, team: u.id, since: have.length ? have[have.length - 1].id : '' })}`);
      if (S.runId !== id) return;
      const add = posts.filter((p) => !have.some((h) => h.id === p.id));
      if (have.length) add.forEach((p) => fresh.add(p.id));
      S.forum[u.id] = have.concat(add);
    } catch (e) { console.warn(e); S.forum[u.id] = have; }
  }));
  if (S.runId !== id) return;
  renderRun();
  if (S.panel === 'forum') renderForum(fresh);
}
const unitOf = (id) => S.run?.units.find((u) => u.id === id) || null;
const unitName = (u) => {
  if (u.kind !== 'team') return 'Independent agents';
  const teams = S.run.units.filter((x) => x.kind === 'team');
  return teams.length > 1 ? `Team ${two(teams.indexOf(u) + 1)}` : 'Team';
};
const sorted = (u) => [...u.members].sort((a, b) => {
  const x = value(a), y = value(b);
  return (x == null) - (y == null) || (S.run.lower ? x - y : y - x) || a.name.localeCompare(b.name, 'en', { numeric: true });
});

function renderRun() {
  const r = S.run;
  $('crumb').hidden = false; $('crumb').textContent = r?.name || S.runId.split(':').slice(1).join(':').split('/').pop();
  if (!r) {
    $('title').textContent = $('crumb').textContent; $('chip').innerHTML = ''; $('figs').innerHTML = '';
    $('summary').textContent = S.error || 'Loading the run…';
    $('units').innerHTML = S.error ? '' : '<div><span class="skel" style="width:40%"></span><span class="skel"></span><span class="skel" style="width:70%"></span></div>';
    return;
  }
  const live = going(r), posts = r.units.reduce((a, u) => a + Math.max(u.posts || 0, (S.forum[u.id] || []).length), 0);
  const cost = r.units.reduce((a, u) => a + u.members.reduce((b, m) => b + (m.cost || 0), 0), 0);
  $('title').textContent = r.name; $('chip').innerHTML = chip(r.status);
  $('summary').innerHTML = `${esc(r.tasks.join(', ') || 'no task')} · ${esc(r.model || r.cli || 'agent')}${r.model && r.cli ? ` with ${esc(r.cli)}` : ''} · ${kindText(r)} · ${hrs(r.budget_s)} per agent · ${esc(r.where)}${r.group ? `, group ${esc(r.group)}` : ''}`
    + (r.error ? `<br>${esc(r.error)}` : '') + (r.status === 'stalled' ? '<br>The runner has not written a heartbeat for 3 minutes. It may have died.' : '');
  $('figs').innerHTML = [
    [live ? 'Best so far' : r.graded ? 'Best graded' : 'Best', score(r.best) + (r.lower ? ' ↓' : '')],
    ['Agents', esc(r.agents ?? '—')],
    r.units.some((u) => u.channel === 'forum') ? ['Posts', posts.toLocaleString('en-US')] : null,
    live ? ['Time', `${hhmm(r.now_s)} of ${hhmm(r.budget_s)}`] : ['Started', day(r.created_at)],
    cost > 0 ? ['Cost', `$${cost.toFixed(2)}`] : null,
  ].filter(Boolean).map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  const top = Math.max(1e-9, ...r.units.flatMap((u) => [...u.curve.map((p) => Math.abs(p[1])), ...u.members.map((m) => Math.abs(value(m) ?? 0))]));
  const scroll = Object.fromEntries([...$('units').querySelectorAll('.unit')].map((n) => [n.dataset.unit, n.querySelector('.members')?.scrollTop || 0]));
  $('units').classList.toggle('one', r.units.length === 1);   // one unit gets the width: its members sit beside its curve
  $('units').innerHTML = r.units.map((u) => unitHTML(r, u, top, live)).join('')
    || `<div class="empty">${live ? 'No agent has started yet. Images may still be building.' : 'This run has no agents.'}</div>`;
  for (const n of $('units').querySelectorAll('.unit')) { const m = n.querySelector('.members'); if (m && scroll[n.dataset.unit]) m.scrollTop = scroll[n.dataset.unit]; }
}
function unitHTML(r, u, top, live) {
  const W = 300, H = 56, xs = (s) => (s / r.span_s) * W, ys = (v) => H - 2 - (Math.max(0, Math.abs(v)) / top) * (H - 6);
  let d = ''; u.curve.forEach(([t, v], i) => { d += i ? `H${xs(t).toFixed(1)}V${ys(v).toFixed(1)}` : `M${xs(t).toFixed(1)},${ys(v).toFixed(1)}`; });
  if (d) d += `H${xs(live ? Math.min(r.now_s, r.span_s) : r.span_s).toFixed(1)}`;
  const area = d ? `${d}V${H}H${xs(u.curve[0][0]).toFixed(1)}Z` : '';
  const lead = u.members.find((m) => m.id === u.leader), posts = S.forum[u.id], last = posts?.[posts.length - 1];
  const many = r.tasks.length > 1 && u.task ? ` · ${esc(u.task)}` : '';
  const forum = u.channel === 'forum' ? `<div class="u-forum"><p class="k">Latest post</p>${last
    ? `<p class="quote">${titleHTML(last.title)}</p><p class="quote-by">${esc(last.author)} at ${hhmm(last.t)}</p>`
    : `<p class="quote" style="color:var(--ink-3)">${!posts ? 'Loading the forum…' : live ? 'No posts yet. Agents usually post after their first scored submission.' : 'This team never posted.'}</p>`}
      <button class="textbtn" type="button" data-forum="${esc(u.id)}">Open the forum, ${Math.max(u.posts || 0, posts?.length || 0).toLocaleString('en-US')} posts</button></div>`
    : u.channel ? `<div class="u-forum"><p class="sub" style="margin:0">This team talks over ${u.channel === 'orchestrator' ? 'an orchestrator channel' : esc(u.channel)}. <code>agentteams results</code> downloads its messages.</p></div>` : '';
  return `<section class="unit" data-unit="${esc(u.id)}">
    <div class="u-best"><div class="row"><h2>${unitName(u)}</h2><p>${u.agents} agent${u.agents === 1 ? '' : 's'}${many}</p></div>
      <p class="k" style="margin:14px 0 0">${live ? 'Best so far' : u.graded ? 'Best graded' : 'Best'}</p><div class="big">${score(u.best)}</div>
      <svg class="spark" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="The best score over the run">
        <defs><pattern id="dp" width="4" height="4" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><circle cx="2" cy="2" r="0.95" fill="var(--accent)"/></pattern></defs>
        <path d="${area}" fill="url(#dp)"/><path d="${d}" fill="none" stroke="var(--ink)" stroke-width="1.25" vector-effect="non-scaling-stroke"/>
        ${live ? `<line x1="${xs(Math.min(r.now_s, r.span_s))}" x2="${xs(Math.min(r.now_s, r.span_s))}" y1="0" y2="${H}" stroke="var(--accent)" stroke-dasharray="2 3" vector-effect="non-scaling-stroke"/>` : ''}</svg></div>
    <div class="u-members"><div class="row" style="margin-bottom:10px"><p class="k" style="margin:0">${u.kind === 'team' ? 'Members' : 'Agents'}, by score</p><p>${lead ? `led by ${esc(lead.name)}` : ''}</p></div>
      <ol class="members${live ? ' live' : ''}">${sorted(u).map((m) => { const v = value(m), w = live ? STATE_WORD[m.now.state] ?? '' : '';
        return `<li class="${m.id === u.leader ? 'lead' : ''}"><button type="button" data-agent="${esc(m.id)}" title="Open ${esc(m.name)}"><span>${esc(m.name)}</span><span class="bar"><i style="width:${(100 * Math.abs(v ?? 0) / top).toFixed(1)}%"></i></span><span class="v">${m.status === 'error' ? 'failed' : score(v)}</span>${live ? `<span class="w">${esc(w)}</span>` : ''}</button></li>`; }).join('')}</ol></div>
    ${forum}</section>`;
}
$('units').addEventListener('click', (e) => {
  const unit = e.target.closest('.unit')?.dataset.unit; if (!unit) return;
  const f = e.target.closest('[data-forum]'); if (f) { openForum(unit); return; }
  const a = e.target.closest('[data-agent]'); if (a) openAgent(unit, a.dataset.agent);
});

// ---------------------------------------------------------------- the drawer: a team's forum, or one agent
function openDrawer(kind) { S.panel = kind; $('drawer').classList.add('on'); $('scrim').classList.add('on'); }
function closeDrawer() { S.panel = null; S.agent = null; S.member = null; $('drawer').classList.remove('on'); $('scrim').classList.remove('on'); }
$('scrim').onclick = closeDrawer;
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });

function titleTags(t) {
  const tags = [];
  String(t || '').replace(/\b[A-Z]{3,}\b/g, (w) => { if (TAGS[w] && tags.length < 3 && !tags.some((x) => x[0] === w)) tags.push([w, TAGS[w]]); return w; });
  return tags;
}
function titleHTML(t) { return titleTags(t).map(([w, c]) => `<span class="tag ${c}">${w}</span>`).join('') + esc(t); }
function md(src) {   // the small part of Markdown that agents use in posts
  const inline = (s) => esc(s).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  const out = []; let list = null, code = null, table = null;
  const flush = () => {
    if (list) { out.push(`<ul>${list.join('')}</ul>`); list = null; }
    if (table) { out.push(`<table>${table.map((r, i) => `<tr>${r.map((c) => `<${i ? 'td' : 'th'}>${inline(c)}</${i ? 'td' : 'th'}>`).join('')}</tr>`).join('')}</table>`); table = null; }
  };
  for (const ln of String(src || '').split('\n')) {
    if (ln.trim().startsWith('```')) { if (code === null) { flush(); code = []; } else { out.push(`<pre>${esc(code.join('\n'))}</pre>`); code = null; } continue; }
    if (code !== null) { code.push(ln); continue; }
    const row = ln.trim().match(/^\|(.*)\|$/);
    if (row) { if (!/^[\s|:-]+$/.test(row[1])) { if (list) flush(); (table = table || []).push(row[1].split('|').map((c) => c.trim())); } continue; }
    const li = ln.match(/^\s*(?:[-*]|\d+[.)])\s+(.*)/);
    if (li) { if (table) flush(); (list = list || []).push(`<li>${inline(li[1])}</li>`); continue; }
    flush();
    const h = ln.match(/^#{1,4}\s+(.*)/);
    if (h) out.push(`<h4>${inline(h[1])}</h4>`); else if (ln.trim()) out.push(`<p>${inline(ln)}</p>`);
  }
  flush();
  if (code) out.push(`<pre>${esc(code.join('\n'))}</pre>`);
  return out.join('');
}

function openForum(unit) {
  const u = unitOf(unit); if (!u) return;
  S.unit = unit; S.agent = null; openDrawer('forum');
  $('drawer').innerHTML = `
    <div class="d-head"><div><div class="d-name">Forum</div><div class="d-sub">${unitName(u)} · ${esc(S.run.name)}</div></div><button class="x" id="dx" aria-label="Close">×</button></div>
    <div class="f-tools"><input class="search" id="search" type="search" placeholder="Search posts" value="${esc(S.q)}" aria-label="Search posts">
      <div class="filters" id="filters">${[['', 'All'], ['up', 'Wins'], ['claim', 'Claims'], ['bank', 'Banked'], ['dead', 'Dead ends']]
        .map(([k, l]) => `<button type="button" class="fchip${S.tag === k ? ' on' : ''}" data-tag="${k}">${l}</button>`).join('')}</div>
      <div class="d-sub" id="forumCount"></div></div>
    <div class="posts" id="posts"></div>`;
  $('dx').onclick = closeDrawer;
  $('filters').onclick = (e) => { const b = e.target.closest('.fchip'); if (!b) return; S.tag = b.dataset.tag; S.shown = 80;
    for (const c of $('filters').children) c.classList.toggle('on', c === b); renderForum(); };
  $('search').oninput = (e) => { S.q = e.target.value.trim().toLowerCase(); S.shown = 80; renderForum(); };
  renderForum();
}
function renderForum(fresh) {
  const box = $('posts'), u = unitOf(S.unit); if (!box || !u) return;
  const all = S.forum[u.id] || [], body = (p) => S.bodies.get(`${u.id}/${p.id}`);
  const readers = {};   // who read each post, from each member's forum activity
  for (const m of u.members) for (const pid of m.read_ids || []) (readers[pid] = readers[pid] || []).push(m.name);
  let list = all.slice().reverse();
  if (S.tag) list = list.filter((p) => titleTags(p.title).some(([, c]) => c === S.tag));
  if (S.q) list = list.filter((p) => String(p.title).toLowerCase().includes(S.q) || String(body(p) || '').toLowerCase().includes(S.q));
  $('forumCount').textContent = S.q || S.tag ? `${list.length} of ${all.length} posts` : `${all.length} posts, newest first`;
  box.innerHTML = list.slice(0, S.shown).map((p) => {
    const rd = (readers[p.id] || []).filter((a) => a !== p.author), key = `${u.id}/${p.id}`;
    return `
    <article class="post${fresh?.has(p.id) ? ' new' : ''}${S.open.has(key) ? ' open' : ''}" data-p="${esc(p.id)}">
      <button class="who" type="button" data-author="${esc(p.author)}" title="Open ${esc(p.author)}">${esc(num(p.author))}</button>
      <div>
        <div class="meta"><b>${esc(p.author)}</b><span class="mono">${esc(p.id)}</span>${p.best_score != null ? `<span class="best-at" title="Its author's best when it posted">${score(p.best_score)}</span>` : ''}<span class="time">${hhmm(p.t)}</span></div>
        <div class="title">${titleHTML(p.title)}</div>
        ${rd.length ? `<div class="readers" title="Read by ${esc(rd.join(', '))}">read by ${rd.length}: ${rd.slice(0, 6).map((a) => esc(a)).join(' ')}${rd.length > 6 ? ' …' : ''}</div>` : ''}
        ${S.open.has(key) ? `<div class="body-md">${S.bodies.has(key) ? md(S.bodies.get(key)) : 'Loading…'}</div>` : ''}
      </div>
    </article>`; }).join('')
    + (list.length > S.shown ? `<button class="btn more" type="button" id="more">Show ${Math.min(80, list.length - S.shown)} older posts</button>` : '')
    || `<div class="empty">${all.length ? 'No post matches.' : going(S.run) ? 'No posts yet. Agents usually post after their first scored submission.' : 'This team never posted.'}</div>`;
}
async function togglePost(pid) {
  const unit = S.unit, key = `${unit}/${pid}`;
  if (S.open.has(key)) { S.open.delete(key); renderForum(); return; }
  S.open.add(key); renderForum();
  if (!S.bodies.has(key)) {
    try { const p = await api(`/api/post?${qs({ id: S.runId, team: unit, pid })}`); S.bodies.set(key, p.body || ''); }
    catch { S.bodies.set(key, '(This post could not be loaded.)'); }
    if (S.panel === 'forum' && S.unit === unit) renderForum();
  }
}
function showPost(pid) {   // open the forum on one post
  const unit = S.unit, all = S.forum[unit] || [];
  S.q = ''; S.tag = ''; openForum(unit);
  S.shown = Math.max(S.shown, all.length - all.findIndex((p) => p.id === pid) + 10);
  if (!S.open.has(`${unit}/${pid}`)) togglePost(pid); else renderForum();
  const node = [...document.querySelectorAll('.post')].find((n) => n.dataset.p === pid);
  if (node) { node.scrollIntoView({ block: 'center', behavior: RM ? 'auto' : 'smooth' }); node.classList.remove('flash'); void node.offsetWidth; node.classList.add('flash'); }
}
$('drawer').addEventListener('click', (e) => {
  const who = e.target.closest('[data-author]');
  if (who) { e.stopPropagation(); const m = unitOf(S.unit)?.members.find((x) => x.name === who.dataset.author); if (m) openAgent(S.unit, m.id); return; }
  const go = e.target.closest('[data-goto]'); if (go) { showPost(go.dataset.goto); return; }
  if (e.target.id === 'more') { S.shown += 80; renderForum(); return; }
  const p = e.target.closest('.post'); if (p) togglePost(p.dataset.p);
});

// one agent: what it is doing, its numbers, every submission, its latest steps and a timeline
function openAgent(unit, trial) {
  if (!unitOf(unit)?.members.some((m) => m.id === trial)) return;
  S.unit = unit; S.agent = trial; S.member = null; openDrawer('agent'); renderAgent();
  return loadMember();
}
async function loadMember() {
  const trial = S.agent; if (!trial) return;
  try { const m = await api(`/api/agent?${qs({ id: S.runId, trial })}`); if (S.agent === trial) { S.member = m; renderAgent(); } }
  catch (e) { console.warn(e); toast(e.message); }
}
const CM = { l: 58, r: 14, t: 12, b: 30, w: 640 };
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  return [1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * p).find((x) => x >= v);
}
function axes(g, span, lo, hi, h) {
  const X = (t) => CM.l + (t / span) * (CM.w - CM.l - CM.r), Y = (v) => h - CM.b - ((v - lo) / (hi - lo)) * (h - CM.t - CM.b);
  for (let i = 0; i <= 4; i++) {
    const v = lo + ((hi - lo) * i) / 4, y = Y(v);
    svg('line', { x1: CM.l, x2: CM.w - CM.r, y1: y, y2: y, class: 'grid' }, g);
    svg('text', { x: CM.l - 8, y: y + 5, 'text-anchor': 'end' }, g).textContent = hi - lo < 10 ? +v.toFixed(2) : Math.round(v);
  }
  const hours = span / 3600, step = hours <= 0.5 ? 0.1 : hours <= 2 ? 0.5 : hours <= 6 ? 1 : hours <= 24 ? 2 : 12;
  for (let hr = 0; hr <= hours + 1e-9; hr += step) svg('text', { x: X(hr * 3600), y: h - 8, 'text-anchor': 'middle' }, g).textContent = `${+hr.toFixed(1)}h`;
  return { X, Y };
}
function steps(curve, X, Y, tEnd) {
  if (!curve.length) return '';
  let p = `M${X(curve[0][0]).toFixed(1)},${Y(curve[0][1]).toFixed(1)}`;
  for (const [t, v] of curve.slice(1)) p += `H${X(t).toFixed(1)}V${Y(v).toFixed(1)}`;
  return `${p}H${X(Math.max(tEnd, curve[curve.length - 1][0])).toFixed(1)}`;
}
function renderAgent() {
  const r = S.run, u = unitOf(S.unit), m = u?.members.find((x) => x.id === S.agent); if (!r || !u || !m) return;
  const ranked = u.members.map(value).filter((v) => v != null).sort((a, b) => (r.lower ? a - b : b - a));
  const mine = value(m), rank = mine == null ? '—' : `${ranked.indexOf(mine) + 1}/${u.members.length}`;
  const det = S.member, live = going(r), byId = Object.fromEntries((S.forum[u.id] || []).map((p) => [p.id, p]));
  const nowDetail = m.now.detail ? `<code>${esc(m.now.detail)}</code>` : m.now.state === 'eval' ? `<code>submitted at ${hhmm(m.now.since)}</code>`
    : m.now.post && byId[m.now.post] ? `<code>${esc(m.now.post)}: ${esc(byId[m.now.post].title)}</code>` : '';
  let stepsHTML = '<div class="empty">Loading…</div>', timeHTML = '';
  if (det) {
    stepsHTML = !det.log ? `<div class="empty">This agent's log is too large to show here, or it is missing. Read it with <code>agentteams logs ${esc(r.group ? `${r.group}/${r.name}` : r.name)} --agent ${esc(m.name)}</code>.</div>`
      : det.steps.length ? det.steps.map((s) => s.k === 'tool'
        ? `<div class="step"><span class="k${s.running && live ? ' run' : ''}">${esc(s.name)}</span><span class="x2"><code>${esc(s.text)}</code></span></div>`
        : `<div class="step say"><span class="k">says</span><span class="x2">${esc(s.text)}</span></div>`).join('')
        : '<div class="empty">No steps recorded for this agent.</div>';
    const ev = [
      ...det.submissions.map((s) => ({ t: s.t, i: s.valid ? 'k-ok' : 'k-bad', h: s.valid ? `Scored <b class="mono">${score(s.score)}</b> <span class="n">${esc(s.note)}</span>` : `Submission failed <span class="n">${esc(s.note)}</span>` })),
      ...det.activity.filter((a) => a.cmd === 'post').map((a) => ({ t: a.t, i: 'k-post', h: `Posted <a data-goto="${esc(a.post)}">${esc(a.post)}</a> ${esc(byId[a.post]?.title || '')}` })),
      ...det.activity.filter((a) => a.cmd === 'read' && byId[a.post]).map((a) => ({ t: a.t, i: 'k-read', h: `Read <a data-goto="${esc(a.post)}">${esc(a.post)}</a> <span class="n">by ${esc(byId[a.post].author)}: ${esc(byId[a.post].title)}</span>` })),
    ].sort((a, b) => b.t - a.t).slice(0, 60);
    timeHTML = ev.map((x) => `<div class="ev"><span class="t">${hhmm(x.t)}</span><i class="i ${x.i}"></i><span>${x.h}</span></div>`).join('');
  }
  const last = u.kind === 'team' ? ['Posts · reads', `${m.posts}<small> · ${m.reads}</small>`] : ['Cost', m.cost != null ? `$${m.cost.toFixed(2)}` : '—'];
  $('drawer').innerHTML = `
    <div class="d-head"><span class="who big">${esc(num(m.name))}</span>
      <div><div class="d-name">${esc(m.name)}</div><div class="d-sub">${unitName(u)} · ${esc(r.name)}</div></div>
      <button class="x" id="dx" aria-label="Close">×</button></div>
    <div class="d-body">
      ${!live || m.now.state === 'done' ? '' : `<div class="now"><div class="l">${m.now.state === 'eval' ? '<span class="status">Judging</span>' : '<span class="status live">Live</span>'} ${esc(m.now.label)}</div>${nowDetail}</div>`}
      <div class="stats">
        <div class="stat"><div class="k">${m.final != null ? 'Graded' : 'Best'}</div><div class="v">${m.status === 'error' ? 'failed' : score(mine)}</div></div>
        <div class="stat"><div class="k">Rank</div><div class="v">${rank}</div></div>
        <div class="stat"><div class="k">Submissions</div><div class="v">${m.valid}<small>/${m.submissions}</small></div></div>
        <div class="stat"><div class="k">${last[0]}</div><div class="v">${last[1]}</div></div>
      </div>
      <div><p class="label">Every submission: a dot per score, a cross per failure</p><svg class="chart" id="dchart" viewBox="0 0 640 200" role="img" aria-label="${esc(m.name)}'s submissions over the run"></svg></div>
      <div><p class="label">Latest steps</p><div class="steps">${stepsHTML}</div></div>
      ${timeHTML ? `<div><p class="label">Timeline</p><div class="timeline">${timeHTML}</div></div>` : ''}
    </div>`;
  $('dx').onclick = closeDrawer;
  if (det) {
    const g = $('dchart'), scores = det.submissions.filter((s) => s.valid).map((s) => s.score);
    const low = Math.min(0, ...scores), hi = niceMax(Math.max(0, ...scores)), lo = low < 0 ? -niceMax(-low) : 0;
    const { X, Y } = axes(g, r.span_s, lo, hi, 200);
    for (const s of det.submissions) {
      if (s.valid) svg('circle', { cx: X(s.t), cy: Y(s.score), r: 3.2, fill: 'var(--ink)', opacity: 0.75 }, g);
      else { const x = X(s.t), y = 200 - CM.b - 5; svg('path', { d: `M${x - 3},${y - 3}L${x + 3},${y + 3}M${x + 3},${y - 3}L${x - 3},${y + 3}`, stroke: 'var(--ink-3)', 'stroke-width': 1.3 }, g); }
    }
    if (m.curve.length) svg('path', { d: steps(m.curve, X, Y, live ? Math.min(r.now_s, r.span_s) : r.span_s), fill: 'none', stroke: 'var(--accent)', 'stroke-width': 2.4 }, g);
  }
}

// ---------------------------------------------------------------- pages and polling
function route() {
  const h = location.hash.slice(1), isRun = h.startsWith('run/');
  $('runsPage').hidden = isRun; $('runPage').hidden = !isRun;
  if (isRun) {
    const id = decodeURIComponent(h.slice(4));
    if (id !== S.runId) openRun(id);
  } else {
    S.runId = ''; S.run = null; closeDrawer(); $('crumb').hidden = true;
    renderRuns(); loadRuns();
  }
}
addEventListener('hashchange', route);
setInterval(() => {
  if (document.hidden) return;
  if (!S.runId) loadRuns();
  else if (watched(S.run) || S.error) loadRun();
}, POLL_MS);
route();
