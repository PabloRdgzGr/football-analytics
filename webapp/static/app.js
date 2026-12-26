/* Football Analytics · interfaz web (vanilla JS + D3) */

// Colores: se leen de las variables CSS del tema activo (claro u oscuro), así los gráficos
// cambian con el botón de tema. C.bg es la superficie sobre la que se dibuja (las tarjetas).
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const C_VARS = { bg: "--panel", page: "--bg", panel: "--panel", line: "--line", text: "--text", muted: "--muted",
  accent: "--viz", viz2: "--viz-2", good: "--good", bad: "--bad", avg: "--pct-avg", warn: "--warn", strong: "--line-strong" };
const C = new Proxy({}, { get: (_, k) => cssVar(C_VARS[k] || `--${String(k)}`) });
const GROUP_VARS = { "Ataque": "--attack", "Creación": "--create", "Posesión": "--create", "Defensa": "--defend" };
const GROUP_COLORS = new Proxy({}, { get: (_, k) => cssVar(GROUP_VARS[k] || "--muted") });
const OUTCOME = { "Goal": "Gol", "Saved": "Parada", "Off T": "Fuera", "Blocked": "Bloqueado", "Post": "Al poste",
  "Wayward": "Desviado", "Saved Off Target": "Parada (fuera)", "Saved to Post": "Parada al poste" };
const BODY = { "Right Foot": "Pie derecho", "Left Foot": "Pie izquierdo", "Head": "Cabeza", "Other": "Otra parte" };
const ASSIST = { none: "Sin asistencia", pass: "Pase", cross: "Centro", through_ball: "Pase filtrado",
  cutback: "Pase atrás", set_piece: "Balón parado" };

d3.timeFormatDefaultLocale({
  dateTime: "%A, %e de %B de %Y, %X", date: "%d/%m/%Y", time: "%H:%M:%S", periods: ["AM", "PM"],
  days: ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"],
  shortDays: ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"],
  months: ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
  shortMonths: ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"],
});

const state = { meta: null, player: null, shots: [], xgSource: "xg_model", heatKind: "touches", heatView: "density" };

// ---------- utilidades ----------
const $ = (sel) => document.querySelector(sel);
const fmt = (v, d = 1) => (v == null ? "–" : Number(v).toFixed(d).replace(".", ","));
const api = async (path, opts) => {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json()).detail || r.statusText);
  return r.json();
};
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const tip = $("#tooltip");
function showTip(html, ev) {
  tip.innerHTML = html;
  tip.hidden = false;
  const pad = 14, w = tip.offsetWidth, h = tip.offsetHeight;
  let x = ev.clientX + pad, y = ev.clientY + pad;
  if (x + w > innerWidth) x = ev.clientX - w - pad;
  if (y + h > innerHeight) y = ev.clientY - h - pad;
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}
const hideTip = () => { tip.hidden = true; };

// ---------- pestañas ----------
const TAB_OF = { team: "teams", match: "teams", players: "player", role: "player" };
const cmp = { a: null, b: null };   // vistas sin pestaña propia
function setView(view) {
  const tab = TAB_OF[view] || view;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.view === tab));
  document.querySelectorAll(".view").forEach((v) => { v.hidden = v.id !== `view-${view}`; });
  if (view === "ranking") loadRanking();
  if (view === "xg") initSimulator();
  if (view === "teams") loadTable();
  if (view === "compare" && !cmp.a) $("#cmp-a").focus();
}
document.querySelectorAll(".tab").forEach((t) => t.addEventListener("click", () => {
  if (t.dataset.view === "player") location.hash = "#/jugadores";   // la pestaña abre el selector de posición
  else if (t.dataset.view === "scouting") location.hash = state.lastScouting || "#/scouting";
  else setView(t.dataset.view);
}));

// ---------- competición de las listas y filtros de contexto ----------
// La competición elegida arriba decide qué LISTAS se ven (destacados, ranking, equipos).
// El análisis (ficha, similares, comparador) sigue siendo entre ligas.
const SCOPE_KEY = "fa-scope";
state.scope = (() => { try { return localStorage.getItem(SCOPE_KEY); } catch { return null; } })() || "LaLiga 15/16";
state.q = new URLSearchParams();
state.simScope = "same";
const scopeLabel = (v) => (state.meta?.scope_groups?.[v]) || v;
function setScope(v) {
  state.scope = v;
  try { localStorage.setItem(SCOPE_KEY, v); } catch { /* sin almacenamiento: solo esta visita */ }
  $("#league-filter").value = v;
}
const CTX_KEYS = ["campo", "rival", "fase", "ref"];
function ctxQS(extra = "") {
  const p = new URLSearchParams();
  CTX_KEYS.forEach((k) => { const v = state.q.get(k); if (v) p.set(k, v); });
  const str = p.toString();
  return str ? `?${str}${extra ? `&${extra}` : ""}` : (extra ? `?${extra}` : "");
}
function setCtx(key, value) {
  const p = new URLSearchParams(state.q);
  if (value) p.set(key, value); else p.delete(key);
  const str = p.toString();
  location.hash = location.hash.split("?")[0] + (str ? `?${str}` : "");
}
const ctxGroup = (label, html) => `<div class="ctx-group"><span>${label}</span>${html}</div>`;
function ctxSeg(key, options, current) {
  return `<div class="toggle" data-key="${key}">${options.map(([v, l]) =>
    `<button data-v="${v}" class="${current === v ? "active" : ""}">${l}</button>`).join("")}</div>`;
}
// Barra de filtros: competición (si jugó en varias), campo, rival, fase y con quién se compara
function renderCtxBar(el, info, opts = {}) {
  const f = info.filters || {}, ref = state.q.get("ref") || "grupo";
  let html = "";
  if (opts.comps && opts.comps.length > 1) {
    html += ctxGroup("Competición", `<div class="comp-chips">${opts.comps.map((c) =>
      `<a class="comp-chip ${c.player_id === opts.current ? "active" : ""}" href="#/jugador/${c.player_id}${ctxQS()}">${escapeHtml(shortLeague(c.competition))}</a>`).join("")}</div>`);
  }
  if (info.is_league) {
    html += ctxGroup("Campo", ctxSeg("campo", [["", "Todos"], ["local", "Local"], ["visitante", "Visitante"]], f.campo || ""));
    html += ctxGroup("Rival", ctxSeg("rival", [["", "Todos"], ["alta", "Zona alta"], ["media", "Zona media"], ["baja", "Zona baja"]], f.rival || ""));
  } else {
    html += ctxGroup("Fase", ctxSeg("fase", [["", "Todas"], ["grupos", "Grupos"], ["eliminatorias", "Eliminatorias"]], f.fase || ""));
    html += ctxGroup("Rival", ctxSeg("rival", [["", "Todos"], ["alta", "De cuartos o más"], ["resto", "Resto"]], f.rival || ""));
  }
  html += ctxGroup("Comparar con", ctxSeg("ref", [["grupo", info.is_league ? "Las 4 ligas" : "Los 3 torneos"],
    ["liga", info.is_league ? "Su liga" : "Su torneo"]], ref));
  if (opts.status) html += `<div class="ctx-status ${opts.warn ? "warn" : ""}">${opts.status}</div>`;
  el.innerHTML = html;
  el.querySelectorAll(".toggle[data-key]").forEach((t) => t.addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    setCtx(t.dataset.key, t.dataset.key === "ref" && b.dataset.v === "grupo" ? "" : b.dataset.v);
  }));
  el.querySelector(".reset")?.addEventListener("click", () => { location.hash = location.hash.split("?")[0]; });
}
function ctxStatus(info, group) {
  const n = (v) => Math.round(v).toLocaleString("es-ES");
  const reset = `<button class="reset">Quitar filtros</button>`;
  if (!info.active) {
    return info.reference_mode === "league"
      ? `Temporada completa · percentiles solo frente a su competición ${reset}` : "";
  }
  if (!info.eligible && info.reason === "pool") {
    return `Solo hay ${info.pool_size} jugadores de su posición para comparar ${escapeHtml(info.label || "en su competición")} `
      + `(hacen falta ${info.min_pool}): se ven sus valores, pero no sus percentiles. ${reset}`;
  }
  if (!info.eligible) {
    return `Muestra insuficiente ${escapeHtml(info.label)}: ${n(info.minutes)} min (mínimo ${n(info.min_minutes)}). `
      + `Se ven sus valores, pero no sus percentiles. ${reset}`;
  }
  return `Solo partidos <b>${escapeHtml(info.label)}</b>: ${n(info.minutes)} min en ${info.matches} partidos `
    + `(de ${n(info.season_minutes)} en ${info.season_matches} de la temporada) · percentiles frente a otros ${group} `
    + `en ese mismo contexto (mínimo ${n(info.min_minutes)} min) ${reset}`;
}

// ---------- buscador con autocompletado ----------
const input = $("#search"), list = $("#suggestions"), leagueFilter = $("#league-filter");
let activeIdx = -1, results = [];

const runSearch = debounce(async () => {
  const q = input.value.trim();
  if (!q) { list.hidden = true; return; }
  results = await api(`/api/jugadores?q=${encodeURIComponent(q)}&liga=${encodeURIComponent(leagueFilter.value)}&limit=10`);
  activeIdx = -1;
  list.innerHTML = results.length
    ? results.map((p, i) => `<li data-i="${i}"><span class="who">${escapeHtml(p.player)}</span>
        <span class="where">${escapeHtml(p.team)} · ${escapeHtml(p.competition.replace(" 15/16", ""))}</span></li>`).join("")
    : `<li class="where">Sin resultados (solo jugadores con ≥900 min en liga o ≥270 en torneos)</li>`;
  list.hidden = false;
}, 140);

input.addEventListener("input", runSearch);
leagueFilter.addEventListener("change", () => { setScope(leagueFilter.value); route(); });
input.addEventListener("keydown", (e) => {
  const items = [...list.querySelectorAll("li[data-i]")];
  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
    e.preventDefault();
    activeIdx = (activeIdx + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((li, i) => li.classList.toggle("active", i === activeIdx));
  } else if (e.key === "Enter" && results.length) {
    pick(results[Math.max(activeIdx, 0)].player_id);
  } else if (e.key === "Escape") { list.hidden = true; }
});
list.addEventListener("mousedown", (e) => {
  const li = e.target.closest("li[data-i]");
  if (li) pick(results[+li.dataset.i].player_id);
});
input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; }, 150));

function pick(id) {
  list.hidden = true;
  input.value = "";
  input.blur();
  setView("player");
  location.hash = `#/jugador/${id}${ctxQS()}`;
}

// ---------- jugadores: elegir posición ----------
const ROLE_ZONE = {   // zona del campo que se resalta en cada tarjeta (x0, x1, y0, y1)
  delantero: [80, 120, 0, 80], medio: [40, 80, 0, 80], defensa: [0, 40, 0, 80], portero: [0, 18, 18, 62],
};
function rolePitch(role) {
  const [x0, x1, y0, y1] = ROLE_ZONE[role];
  return `<svg viewBox="-2 -2 124 84" aria-hidden="true">
    <rect x="0" y="0" width="120" height="80" rx="2" fill="${C.bg}" stroke="${C.line}"/>
    <rect x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" fill="${C.accent}" opacity=".22"/>
    <g fill="none" stroke="${C.line}" stroke-width=".8">
      <line x1="60" y1="0" x2="60" y2="80"/><circle cx="60" cy="40" r="10"/>
      <rect x="0" y="18" width="18" height="44"/><rect x="102" y="18" width="18" height="44"/>
      <rect x="0" y="30" width="6" height="20"/><rect x="114" y="30" width="6" height="20"/>
    </g></svg>`;
}

async function loadRoles() {
  state.roles = state.roles || await api("/api/roles");
  $("#role-tiles").innerHTML = state.roles.map((r) => `
    <button class="role-tile" data-role="${r.key}">
      ${rolePitch(r.key)}
      <h2>${escapeHtml(r.label)}</h2>
      <p>${escapeHtml(r.description)}</p>
      <span class="go"><span>${r.players.toLocaleString("es-ES")} jugadores · ${escapeHtml(r.groups.join(", ").toLowerCase())}</span><b>Ver →</b></span>
    </button>`).join("");
  document.querySelectorAll(".role-tile").forEach((b) =>
    b.addEventListener("click", () => { location.hash = `#/jugadores/${b.dataset.role}`; }));
}

const roleUi = { role: null, results: [], idx: -1 };
async function loadRole(role) {
  state.roles = state.roles || await api("/api/roles");
  const r = state.roles.find((x) => x.key === role);
  if (!r) { location.hash = "#/jugadores"; return; }
  roleUi.role = role;
  document.title = `${r.label}s · Football Analytics`;
  $("#role-crumb").textContent = r.label;
  $("#role-title").textContent = r.label === "Medio" ? "Medios" : `${r.label}s`;
  $("#role-desc").textContent = `${r.description} ${r.players.toLocaleString("es-ES")} jugadores (${r.groups.join(", ").toLowerCase()}).`;
  $("#role-q").value = "";
  $("#role-q").placeholder = `Busca un ${r.label.toLowerCase()}…`;
  await loadFeatured();
}
async function loadFeatured() {
  const lg = state.scope;
  $("#role-featured-sub").textContent = `${scopeLabel(lg)} · media de los percentiles de su radar`;
  const rows = await api(`/api/roles/${roleUi.role}/destacados?limit=18&liga=${encodeURIComponent(lg)}`);
  $("#role-featured").innerHTML = rows.map((p) => `
    <div class="feat" data-id="${p.player_id}">
      <span class="who">${escapeHtml(p.player)}</span>
      <span class="score" style="color:${pctColor(p.score)}">${p.score}</span>
      <span class="where">${escapeHtml(p.team)} · ${escapeHtml(p.position)} · ${escapeHtml(p.competition.replace(" 15/16", ""))}</span>
    </div>`).join("") || `<p class="muted">Sin jugadores en esta competición.</p>`;
  document.querySelectorAll("#role-featured .feat").forEach((el) =>
    el.addEventListener("click", () => { location.hash = `#/jugador/${el.dataset.id}`; }));
}
const roleSearch = debounce(async () => {
  const q = $("#role-q").value.trim(), ul = $("#role-suggestions");
  if (!q) { ul.hidden = true; return; }
  roleUi.results = await api(`/api/jugadores?q=${encodeURIComponent(q)}&rol=${roleUi.role}&liga=${encodeURIComponent(state.scope)}&limit=10`);
  roleUi.idx = -1;
  ul.innerHTML = roleUi.results.length
    ? roleUi.results.map((p, i) => `<li data-i="${i}"><span class="who">${escapeHtml(p.player)}</span>
        <span class="where">${escapeHtml(p.team)} · ${escapeHtml(p.position)} · ${escapeHtml(p.competition.replace(" 15/16", ""))}</span></li>`).join("")
    : `<li class="where">Ningún jugador de esta posición con ese nombre</li>`;
  ul.hidden = false;
}, 140);
$("#role-q").addEventListener("input", roleSearch);
$("#role-q").addEventListener("keydown", (e) => {
  const ul = $("#role-suggestions"), items = [...ul.querySelectorAll("li[data-i]")];
  if ((e.key === "ArrowDown" || e.key === "ArrowUp") && items.length) {
    e.preventDefault();
    roleUi.idx = (roleUi.idx + (e.key === "ArrowDown" ? 1 : -1) + items.length) % items.length;
    items.forEach((li, i) => li.classList.toggle("active", i === roleUi.idx));
  } else if (e.key === "Enter" && roleUi.results.length) {
    location.hash = `#/jugador/${roleUi.results[Math.max(roleUi.idx, 0)].player_id}`;
  } else if (e.key === "Escape") { ul.hidden = true; }
});
$("#role-suggestions").addEventListener("mousedown", (e) => {
  const li = e.target.closest("li[data-i]");
  if (li) location.hash = `#/jugador/${roleUi.results[+li.dataset.i].player_id}`;
});
$("#role-q").addEventListener("blur", () => setTimeout(() => { $("#role-suggestions").hidden = true; }, 150));

// ---------- métricas en contexto ----------
// Color por percentil: élite / por encima / en la media / por debajo. Estilo = gris (no es mejor ni peor).
function pctColor(p, style = false) {
  if (style) return cssVar("--pct-style");
  return cssVar(p >= 90 ? "--pct-elite" : p >= 65 ? "--pct-above" : p >= 35 ? "--pct-avg" : "--pct-below");
}
const SIGNED = new Set(["goals_minus_xg_p90", "shot_placement_p90", "goals_prevented_p90"]);
function ctxValue(m, v = m.value) {
  if (v == null) return "–";
  if (m.unit === "%") return `${fmt(v, 1)}<small>%</small>`;
  if (m.unit === "yardas") return `${fmt(v, 1)}<small>yd</small>`;
  const txt = fmt(v, 2);
  return `${SIGNED.has(m.key) && v > 0 ? "+" : ""}${txt}<small>${m.unit}</small>`;
}
function heightPitch(h, avg) {
  // campo visto de lado: su altura media (línea verde) frente a la media de su posición (discontinua)
  const X = (x) => x * 2.5;
  return `<svg viewBox="-4 -14 308 120" style="width:100%;height:auto;display:block">
    <rect x="0" y="0" width="300" height="100" rx="3" fill="${C.bg}" stroke="${C.line}"/>
    <g fill="none" stroke="${C.line}"><line x1="150" y1="0" x2="150" y2="100"/><circle cx="150" cy="50" r="15"/>
      <rect x="0" y="22.5" width="45" height="55"/><rect x="255" y="22.5" width="45" height="55"/></g>
    <rect x="0" y="0" width="${X(h)}" height="100" fill="${C.accent}" opacity=".08"/>
    <line x1="${X(avg)}" y1="0" x2="${X(avg)}" y2="100" stroke="${C.muted}" stroke-dasharray="4 3" stroke-width="1.5"/>
    <line x1="${X(h)}" y1="0" x2="${X(h)}" y2="100" stroke="${C.accent}" stroke-width="3"/>
    <text x="${X(h)}" y="-4" fill="${C.accent}" font-size="11" text-anchor="middle">${fmt(h, 1)} yd</text>
    <text x="4" y="94" fill="${C.muted}" font-size="10">su portería</text>
    <text x="296" y="94" fill="${C.muted}" font-size="10" text-anchor="end">ataque →</text>
  </svg>`;
}
const infoIcon = (text) => `<span class="info" tabindex="0" title="${escapeHtml(text)}" aria-label="${escapeHtml(text)}">i</span>`;
const plain = (html) => html.replace(/<\/?small>/g, " ").replace(/\s+/g, " ").trim();
// flecha frente a su temporada completa (verde = mejor, naranja = peor; en "menos es mejor" se invierte)
function deltaBadge(m) {
  if (m.season_value == null || m.value == null || m.style) return "";
  if (SIGNED.has(m.key)) {                 // valores que rondan el 0: diferencia absoluta, no %
    const d = m.value - m.season_value;
    if (Math.abs(d) < 0.02) return "";
    const better = (d > 0) !== m.lower_is_better;
    return `<span class="delta ${better ? "up" : "down"}" title="Frente a su temporada completa">${d > 0 ? "▲" : "▼"}${fmt(Math.abs(d), 2)}</span>`;
  }
  const base = Math.abs(m.season_value) || 1e-9, rel = (m.value - m.season_value) / base;
  if (Math.abs(rel) < 0.05) return "";
  const better = (rel > 0) !== m.lower_is_better;
  return `<span class="delta ${better ? "up" : "down"}" title="Frente a su temporada completa">${rel > 0 ? "▲" : "▼"}${Math.round(Math.abs(rel) * 100)}%</span>`;
}

function drawContext(pr, p) {
  const active = pr.context?.active;
  $("#ctx-title").textContent = `Métricas en contexto · ${pr.role_label}`;
  $("#ctx-sub").innerHTML = `Frente a ${pr.pool_size} ${escapeHtml(pr.position_group.toLowerCase())} · ${escapeHtml(pr.reference)}`
    + (active ? ` · ${escapeHtml(pr.context.label)}` : "")
    + infoIcon("La barra es su percentil frente a su posición (máximo 99). * = ajustada por posesión. ↓ = menos es mejor."
      + (active ? " ▲▼ = diferencia con su temporada completa." : ""));
  const tc = pr.team_context;
  $("#ctx-cards").innerHTML = pr.cards.map((c) => {
    const rows = c.metrics.map((m) => `
      <div class="ctx-row" title="${m.percentile == null ? "Sin percentil: muestra insuficiente en este contexto" : m.style ? "Métrica de estilo: describe cómo juega, no es mejor ni peor" : `Percentil ${m.percentile}: mejor que el ${m.percentile} % de su posición`}">
        <span class="lab">${escapeHtml(m.label)}${m.lower_is_better ? " <small>↓</small>" : ""}</span>
        <span class="val">${ctxValue(m)}${active ? deltaBadge(m) : ""}</span>
        <div class="bar"><div class="track"><div style="width:${m.percentile == null ? 0 : Math.max(m.percentile, 2)}%;background:${pctColor(m.percentile ?? 0, m.style)}"></div></div>
          <span class="p">${m.percentile == null ? "–" : m.style ? "estilo" : m.percentile}</span></div>
        <span class="sub">media de su posición ${plain(ctxValue(m, m.avg))}${active ? ` · temporada ${plain(ctxValue(m, m.season_value))}` : ""}${m.detail ? ` · ${m.detail}` : ""}</span>
      </div>`).join("");
    let extra = "";
    if (c.metrics.some((m) => m.key === "def_height")) {
      extra = heightPitch(pr.def_height, pr.def_height_avg) +
        `<p class="q" style="margin:0">Altura media (en yardas desde su portería) de sus entradas, intercepciones, recuperaciones, bloqueos y despejes. La línea discontinua es la media de su posición.</p>`;
    }
    if (/Presi/.test(c.title) && tc.ppda != null) {
      extra += `<div class="foot-note">Contexto de equipo: <b>${escapeHtml(tc.team)}</b> concede <b>${fmt(tc.ppda, 1)}</b> pases por acción defensiva (PPDA; mediana de la competición ${fmt(tc.ppda_league, 1)}, menos = presiona más) con un <b>${fmt(tc.possession, 0)} %</b> de posesión.</div>`;
    }
    return `<div class="ctx"><h3>${escapeHtml(c.title)}</h3><p class="q">${escapeHtml(c.question)}</p>${rows}${extra}</div>`;
  }).join("") + `<div class="ctx-legend" style="grid-column:1/-1">
      <span><i style="background:${pctColor(95)}"></i>Élite (≥90)</span><span><i style="background:${pctColor(70)}"></i>Por encima (65–89)</span>
      <span><i style="background:${pctColor(50)}"></i>En la media (35–64)</span><span><i style="background:${pctColor(10)}"></i>Por debajo (&lt;35)</span>
      <span><i style="background:${pctColor(0, true)}"></i>Estilo</span></div>`;
}

// ---------- ficha de jugador ----------
async function loadPlayer(id) {
  const q = ctxQS();
  const [p, shots, profile] = await Promise.all([
    api(`/api/jugadores/${id}${q}`), api(`/api/jugadores/${id}/tiros${q}`), api(`/api/jugadores/${id}/perfil${q}`),
  ]);
  state.player = p;
  state.shots = shots;
  document.title = `${p.player} · Football Analytics`;
  $("#p-name").textContent = p.player;
  $("#p-crumb-role").textContent = profile.role_label;
  $("#p-crumb-role").href = `#/jugadores/${profile.role}`;
  $("#p-crumb-name").textContent = p.player;
  const c = p.context;
  $("#p-meta").innerHTML = `<a class="link" href="${teamHash(p.team, p.competition)}">${escapeHtml(p.team)}</a> · ${escapeHtml(p.competition)} · ${escapeHtml(p.position)} · ${Math.round(c.season_minutes).toLocaleString("es-ES")} min en ${c.season_matches} partidos`;
  renderCtxBar($("#p-ctx"), c, { comps: p.other_competitions, current: p.player_id,
    status: ctxStatus(c, p.position_group.toLowerCase()), warn: c.active && !c.eligible });
  const adjusted = p.percentiles.some((m) => m.metric.endsWith("*"));
  $("#radar-sub").innerHTML = `vs. ${p.pool_size} ${escapeHtml(p.position_group.toLowerCase())} · ${escapeHtml(p.reference)}${c.active ? ` · ${escapeHtml(c.label)}` : ""}`
    + infoIcon(`Valores por 90 minutos. Mínimo ${p.min_minutes} min. Percentil ajustado por fiabilidad: con pocos minutos se acerca a la media. El máximo es 99 (top 1 %).`
      + (adjusted ? " * = ajustada por posesión: como si el rival tuviera el balón el 50 %." : ""));
  $("#p-kpis").innerHTML = p.kpis.map((k) =>
    `<div class="kpi"><b>${typeof k.value === "string" || Number.isInteger(k.value) ? k.value : fmt(k.value)}</b><span>${escapeHtml(k.label)}</span></div>`).join("");
  $("#p-conclusion").textContent = p.conclusion;
  $("#p-download").href = `/api/jugadores/${p.player_id}/informe.pdf${q}`;
  $("#p-download-png").href = `/api/jugadores/${p.player_id}/informe.png${q}`;
  // en defensas y mediocentros el mapa de calor dice más que el de tiros: se sube arriba
  const attacking = ["Delanteros", "Extremos", "Mediapuntas"].includes(p.position_group);
  const [shotCard, heatCard] = [$("#card-shots"), $("#card-heat")];
  const [topGrid, bottomGrid] = document.querySelectorAll("#view-player .grid");
  if (attacking) { topGrid.appendChild(shotCard); bottomGrid.prepend(heatCard); }
  else { topGrid.appendChild(heatCard); bottomGrid.prepend(shotCard); }
  drawRadar(p.percentiles);
  drawContext(profile, p);
  drawShotMap();
  drawCumulative();
  loadSimilar();
  drawHeat();
}

function drawRadar(pcts) {
  if (pcts.some((d) => d.percentile == null)) {
    $("#radar").innerHTML = `<div class="radar-empty">Muestra insuficiente en este contexto para calcular percentiles.<br>
      Sus valores por 90 están en las métricas en contexto y en el informe.</div>`;
    return;
  }
  const W = 700, H = 600, cx = W / 2, cy = H / 2 + 6, r0 = 46, R = 210;
  const n = pcts.length, step = (2 * Math.PI) / n;
  const rad = (p) => r0 + (R - r0) * (p / 100);
  const root = d3.select("#radar").html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`)
    .attr("role", "img").attr("aria-label", "Radar de percentiles");
  const g = root.append("g").attr("transform", `translate(${cx},${cy})`);

  // anillos de referencia
  [25, 50, 75, 100].forEach((p) => g.append("circle").attr("r", rad(p)).attr("fill", "none")
    .attr("stroke", C.line).attr("stroke-width", p === 100 ? 1.2 : 0.8).attr("stroke-dasharray", p === 100 ? null : "3 4"));

  const arc = d3.arc().padAngle(0.012).cornerRadius(3);
  const slices = g.selectAll("g.slice").data(pcts).join("g").attr("class", "slice");
  slices.append("path") // fondo (percentil 100)
    .attr("d", (d, i) => arc({ innerRadius: r0, outerRadius: R, startAngle: i * step, endAngle: (i + 1) * step }))
    .attr("fill", (d) => GROUP_COLORS[d.group]).attr("opacity", 0.1);
  slices.append("path") // valor
    .attr("fill", (d) => GROUP_COLORS[d.group])
    .attr("d", (d, i) => arc({ innerRadius: r0, outerRadius: r0, startAngle: i * step, endAngle: (i + 1) * step }))
    .transition().duration(700).delay((d, i) => i * 35)
    .attrTween("d", (d, i) => {
      const interp = d3.interpolate(r0, rad(d.percentile));
      return (t) => arc({ innerRadius: r0, outerRadius: interp(t), startAngle: i * step, endAngle: (i + 1) * step });
    });

  // etiquetas de métrica
  slices.append("text")
    .attr("x", (d, i) => Math.sin((i + 0.5) * step) * (R + 30))
    .attr("y", (d, i) => -Math.cos((i + 0.5) * step) * (R + 30))
    .attr("text-anchor", (d, i) => { const s = Math.sin((i + 0.5) * step); return Math.abs(s) < 0.2 ? "middle" : s > 0 ? "start" : "end"; })
    .attr("dominant-baseline", "middle").attr("fill", C.muted).attr("font-size", 14).text((d) => d.metric);

  // valor del percentil
  const badge = slices.append("g").attr("transform", (d, i) => {
    const r = Math.max(rad(d.percentile), r0 + 22) - 4;
    return `translate(${Math.sin((i + 0.5) * step) * r},${-Math.cos((i + 0.5) * step) * r})`;
  });
  badge.append("rect").attr("x", -16).attr("y", -11).attr("width", 32).attr("height", 22).attr("rx", 6).attr("fill", C.text);
  badge.append("text").attr("text-anchor", "middle").attr("dominant-baseline", "central")
    .attr("fill", C.bg).attr("font-size", 13).attr("font-weight", 700).text((d) => d.percentile);

  // zonas de hover más grandes que la marca
  slices.append("path")
    .attr("d", (d, i) => arc({ innerRadius: r0, outerRadius: R + 50, startAngle: i * step, endAngle: (i + 1) * step }))
    .attr("fill", "transparent")
    .on("mousemove", (ev, d) => showTip(
      `<b>${d.metric}</b><br>${d.unit === "%" ? fmt(d.value, 1) + " %" : fmt(d.value, 2) + " por 90"}${state.player?.context?.active ? ` <span class="t-muted">(temporada ${d.unit === "%" ? fmt(d.season_value, 1) + " %" : fmt(d.season_value, 2)})</span>` : ""}<br>
      <span class="t-muted">Percentil ${d.percentile} · ${d.group}${d.lower_is_better ? " · menos es mejor" : ""}${d.metric.endsWith("*") ? "<br>Ajustada por posesión: como si el rival tuviera el balón el 50 %" : ""}</span>`, ev))
    .on("mouseleave", hideTip);

  g.append("circle").attr("r", r0 - 4).attr("fill", C.panel);

  const groups = [...new Set(pcts.map((d) => d.group))];
  $("#radar-legend").innerHTML = groups
    .map((gname) => `<span><i style="background:${GROUP_COLORS[gname]}"></i>${gname}</span>`).join("");
}

// campo vertical (media parte) con coordenadas StatsBomb
function drawPitch(container, { xMin = 60, k = 8, pad = 14 } = {}) {
  const top = pad + 3 * k;   // hueco para dibujar la portería
  const W = 80 * k + pad * 2, H = (120 - xMin) * k + pad + top;
  const svg = d3.select(container).html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const px = (x, y) => [pad + y * k, top + (120 - x) * k];
  const g = svg.append("g").attr("fill", "none").attr("stroke", C.line).attr("stroke-width", 1.5);
  const rect = (x0, x1, y0, y1) => {
    const [a, b] = px(x1, y0), [c, d] = px(x0, y1);
    g.append("rect").attr("x", a).attr("y", b).attr("width", c - a).attr("height", d - b);
  };
  rect(xMin, 120, 0, 80);
  rect(102, 120, 18, 62);
  rect(114, 120, 30, 50);
  const [gx0, gy] = px(120, 36), [gx1] = px(120, 44);
  g.append("rect").attr("x", gx0).attr("y", gy - 2.2 * k).attr("width", gx1 - gx0).attr("height", 2.2 * k);
  const [sx, sy] = px(108, 40);
  g.append("circle").attr("cx", sx).attr("cy", sy).attr("r", 2.5).attr("fill", C.line);
  const arcD = d3.arc()({ innerRadius: 10 * k, outerRadius: 10 * k, startAngle: Math.PI - 0.927, endAngle: Math.PI + 0.927 });
  g.append("path").attr("d", arcD).attr("transform", `translate(${sx},${sy})`);
  if (xMin <= 60) {
    const [cx, cy] = px(60, 40);
    g.append("path").attr("d", d3.arc()({ innerRadius: 10 * k, outerRadius: 10 * k, startAngle: -Math.PI / 2, endAngle: Math.PI / 2 }))
      .attr("transform", `translate(${cx},${cy})`);
  }
  const inv = (sx, sy) => [120 - (sy - top) / k, (sx - pad) / k];  // pantalla → StatsBomb
  return { svg, px, k, inv };
}

function drawShotMap() {
  const X_MIN = 84;
  const { svg, px } = drawPitch("#shotmap", { xMin: X_MIN, k: 9 });
  const src = state.xgSource;
  const r = (xg) => 3 + Math.sqrt(xg) * 26;
  const shots = [...state.shots].sort((a, b) => a.is_goal - b.is_goal);
  svg.append("g").selectAll("circle").data(shots).join("circle")
    .attr("cx", (d) => px(Math.max(d.x, X_MIN + 0.8), d.y)[0])
    .attr("cy", (d) => px(Math.max(d.x, X_MIN + 0.8), d.y)[1])
    .attr("r", 0)
    .attr("fill", (d) => (d.is_goal ? C.accent : "transparent"))
    .attr("fill-opacity", (d) => (d.is_goal ? 0.95 : 0))
    .attr("stroke", (d) => (d.is_goal ? C.bg : C.muted))
    .attr("stroke-width", (d) => (d.is_goal ? 2 : 1.4))
    .style("cursor", "pointer")
    .on("mousemove", function (ev, d) {
      d3.select(this).attr("stroke", C.text).attr("stroke-width", 2.5);
      showTip(`<b>${OUTCOME[d.outcome] || d.outcome}</b> · min ${d.minute}<br>
        vs ${escapeHtml(d.opponent)} <span class="t-muted">(${d.date})</span><br>
        xG propio <b>${fmt(d.xg_model, 2)}</b> · StatsBomb <b>${fmt(d.xg, 2)}</b><br>
        <span class="t-muted">${BODY[d.body_part] || d.body_part} · ${ASSIST[d.assist_type]} · ${d.defenders_in_cone} defensores tapando</span>`, ev);
    })
    .on("mouseleave", function (ev, d) {
      d3.select(this).attr("stroke", d.is_goal ? C.bg : C.muted).attr("stroke-width", d.is_goal ? 2 : 1.4);
      hideTip();
    })
    .transition().duration(500).delay((d, i) => i * 3)
    .attr("r", (d) => r(d[src]));
  svg.append("text").attr("x", 20).attr("y", px(X_MIN, 0)[1] - 8).attr("fill", C.muted).attr("font-size", 12)
    .text(`${shots.length} tiros · ${shots.filter((s) => s.is_goal).length} goles`);
}

function drawCumulative() {
  // un punto por partido en el que tiró: goles y xG (propio) acumulados
  const byDate = d3.rollups(state.shots, (v) => ({ goals: d3.sum(v, (d) => d.is_goal), xg: d3.sum(v, (d) => d.xg_model) }), (d) => d.date)
    .sort((a, b) => d3.ascending(a[0], b[0]));
  let g = 0, x = 0;
  const pts = byDate.map(([date, v]) => ({ date: new Date(date), goals: (g += v.goals), xg: (x += v.xg) }));
  const root = d3.select("#cumulative").html("");
  if (pts.length < 2) { root.append("p").attr("class", "muted").text("No hay suficientes tiros."); return; }

  const W = 620, H = 210, m = { t: 10, r: 70, b: 26, l: 34 };
  const svg = root.append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const xs = d3.scaleTime().domain(d3.extent(pts, (d) => d.date)).range([m.l, W - m.r]);
  const ys = d3.scaleLinear().domain([0, d3.max(pts, (d) => Math.max(d.goals, d.xg)) * 1.08]).nice().range([H - m.b, m.t]);
  svg.append("g").attr("transform", `translate(0,${H - m.b})`)
    .call(d3.axisBottom(xs).ticks(6).tickFormat(d3.timeFormat("%b")).tickSizeOuter(0))
    .call((a) => a.selectAll("text").attr("fill", C.muted).attr("font-size", 11)).call((a) => a.selectAll("line,path").attr("stroke", C.line));
  svg.append("g").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(ys).ticks(4).tickSize(-(W - m.l - m.r)))
    .call((a) => a.select(".domain").remove()).call((a) => a.selectAll("line").attr("stroke", C.line).attr("stroke-dasharray", "2 4"))
    .call((a) => a.selectAll("text").attr("fill", C.muted).attr("font-size", 11));

  const series = [
    { key: "goals", label: "Goles", color: C.accent },
    { key: "xg", label: "xG", color: C.viz2 },
  ];
  const line = (k) => d3.line().curve(d3.curveStepAfter).x((d) => xs(d.date)).y((d) => ys(d[k]));
  series.forEach((s) => {
    svg.append("path").datum(pts).attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2).attr("d", line(s.key));
    const last = pts[pts.length - 1];
    svg.append("text").attr("x", W - m.r + 8).attr("y", ys(last[s.key])).attr("dominant-baseline", "middle")
      .attr("fill", C.text).attr("font-size", 12).text(`${s.label} ${fmt(last[s.key], s.key === "xg" ? 1 : 0)}`);
    svg.append("circle").attr("cx", W - m.r).attr("cy", ys(last[s.key])).attr("r", 4).attr("fill", s.color);
  });
  // separar etiquetas si se solapan
  const labels = svg.selectAll("text").filter(function () { return +this.getAttribute("x") === W - m.r + 8; }).nodes();
  if (labels.length === 2 && Math.abs(+labels[0].getAttribute("y") - +labels[1].getAttribute("y")) < 14) {
    const [a, b] = labels, ya = +a.getAttribute("y"), yb = +b.getAttribute("y"), mid = (ya + yb) / 2;
    a.setAttribute("y", ya <= yb ? mid - 8 : mid + 8);
    b.setAttribute("y", ya <= yb ? mid + 8 : mid - 8);
  }

  // cruceta + tooltip
  const cross = svg.append("line").attr("y1", m.t).attr("y2", H - m.b).attr("stroke", C.muted).attr("stroke-dasharray", "3 3").attr("opacity", 0);
  svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", W - m.l - m.r).attr("height", H - m.t - m.b).attr("fill", "transparent")
    .on("mousemove", (ev) => {
      const [mx] = d3.pointer(ev);
      const i = d3.bisector((d) => d.date).center(pts, xs.invert(mx));
      const d = pts[i];
      cross.attr("x1", xs(d.date)).attr("x2", xs(d.date)).attr("opacity", 1);
      showTip(`<b>${d3.timeFormat("%d/%m/%Y")(d.date)}</b><br>Goles acumulados <b>${d.goals}</b><br>xG acumulado <b>${fmt(d.xg, 1)}</b><br>
        <span class="t-muted">Diferencia ${d.goals - d.xg >= 0 ? "+" : ""}${fmt(d.goals - d.xg, 1)}</span>`, ev);
    })
    .on("mouseleave", () => { cross.attr("opacity", 0); hideTip(); });
}

document.querySelectorAll("#xg-source button").forEach((b) => b.addEventListener("click", () => {
  state.xgSource = b.dataset.src;
  function drawCumulative() {
  // un punto por partido en el que tiró: goles y xG (propio) acumulados
  const byDate = d3.rollups(state.shots, (v) => ({ goals: d3.sum(v, (d) => d.is_goal), xg: d3.sum(v, (d) => d.xg_model) }), (d) => d.date)
    .sort((a, b) => d3.ascending(a[0], b[0]));
  let g = 0, x = 0;
  const pts = byDate.map(([date, v]) => ({ date: new Date(date), goals: (g += v.goals), xg: (x += v.xg) }));
  const root = d3.select("#cumulative").html("");
  if (pts.length < 2) { root.append("p").attr("class", "muted").text("No hay suficientes tiros."); return; }

  const W = 620, H = 210, m = { t: 10, r: 70, b: 26, l: 34 };
  const svg = root.append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const xs = d3.scaleTime().domain(d3.extent(pts, (d) => d.date)).range([m.l, W - m.r]);
  const ys = d3.scaleLinear().domain([0, d3.max(pts, (d) => Math.max(d.goals, d.xg)) * 1.08]).nice().range([H - m.b, m.t]);
  svg.append("g").attr("transform", `translate(0,${H - m.b})`)
    .call(d3.axisBottom(xs).ticks(6).tickFormat(d3.timeFormat("%b")).tickSizeOuter(0))
    .call((a) => a.selectAll("text").attr("fill", C.muted).attr("font-size", 11)).call((a) => a.selectAll("line,path").attr("stroke", C.line));
  svg.append("g").attr("transform", `translate(${m.l},0)`)
    .call(d3.axisLeft(ys).ticks(4).tickSize(-(W - m.l - m.r)))
    .call((a) => a.select(".domain").remove()).call((a) => a.selectAll("line").attr("stroke", C.line).attr("stroke-dasharray", "2 4"))
    .call((a) => a.selectAll("text").attr("fill", C.muted).attr("font-size", 11));

  const series = [
    { key: "goals", label: "Goles", color: C.accent },
    { key: "xg", label: "xG", color: C.viz2 },
  ];
  const line = (k) => d3.line().curve(d3.curveStepAfter).x((d) => xs(d.date)).y((d) => ys(d[k]));
  series.forEach((s) => {
    svg.append("path").datum(pts).attr("fill", "none").attr("stroke", s.color).attr("stroke-width", 2).attr("d", line(s.key));
    const last = pts[pts.length - 1];
    svg.append("text").attr("x", W - m.r + 8).attr("y", ys(last[s.key])).attr("dominant-baseline", "middle")
      .attr("fill", C.text).attr("font-size", 12).text(`${s.label} ${fmt(last[s.key], s.key === "xg" ? 1 : 0)}`);
    svg.append("circle").attr("cx", W - m.r).attr("cy", ys(last[s.key])).attr("r", 4).attr("fill", s.color);
  });
  // separar etiquetas si se solapan
  const labels = svg.selectAll("text").filter(function () { return +this.getAttribute("x") === W - m.r + 8; }).nodes();
  if (labels.length === 2 && Math.abs(+labels[0].getAttribute("y") - +labels[1].getAttribute("y")) < 14) {
    const [a, b] = labels, ya = +a.getAttribute("y"), yb = +b.getAttribute("y"), mid = (ya + yb) / 2;
    a.setAttribute("y", ya <= yb ? mid - 8 : mid + 8);
    b.setAttribute("y", ya <= yb ? mid + 8 : mid - 8);
  }

  // cruceta + tooltip
  const cross = svg.append("line").attr("y1", m.t).attr("y2", H - m.b).attr("stroke", C.muted).attr("stroke-dasharray", "3 3").attr("opacity", 0);
  svg.append("rect").attr("x", m.l).attr("y", m.t).attr("width", W - m.l - m.r).attr("height", H - m.t - m.b).attr("fill", "transparent")
    .on("mousemove", (ev) => {
      const [mx] = d3.pointer(ev);
      const i = d3.bisector((d) => d.date).center(pts, xs.invert(mx));
      const d = pts[i];
      cross.attr("x1", xs(d.date)).attr("x2", xs(d.date)).attr("opacity", 1);
      showTip(`<b>${d3.timeFormat("%d/%m/%Y")(d.date)}</b><br>Goles acumulados <b>${d.goals}</b><br>xG acumulado <b>${fmt(d.xg, 1)}</b><br>
        <span class="t-muted">Diferencia ${d.goals - d.xg >= 0 ? "+" : ""}${fmt(d.goals - d.xg, 1)}</span>`, ev);
    })
    .on("mouseleave", () => { cross.attr("opacity", 0); hideTip(); });
}

document.querySelectorAll("#xg-source button").forEach((x) => x.classList.toggle("active", x === b));
  d3.select("#shotmap").selectAll("circle").filter((d) => d && d.x !== undefined)
    .transition().duration(400).attr("r", (d) => 3 + Math.sqrt(d[state.xgSource]) * 26);
}));

// Similares: por defecto, perfiles del mismo tipo de muestra (liga con liga, torneo con torneo)
async function loadSimilar() {
  const p = state.player, league = p.competition.endsWith("15/16");
  const [same, other] = league ? ["Ligas", "Selecciones"] : ["Selecciones", "Ligas"];
  const btns = $("#sim-scope").querySelectorAll("button");
  btns[0].textContent = same; btns[1].textContent = other;
  btns.forEach((b) => b.classList.toggle("active", b.dataset.scope === state.simScope));
  const items = await api(`/api/jugadores/${p.player_id}/similares?n=8&ambito=${state.simScope}`);
  drawSimilar(items, state.simScope === "other" ? `${other}: muestras más cortas, el parecido pesa menos` : "");
}
$("#sim-scope").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b || !state.player) return;
  state.simScope = b.dataset.scope;
  loadSimilar();
});
function drawSimilar(items, note = "") {
  const n = (v) => Math.round(v).toLocaleString("es-ES");
  $("#similar").innerHTML = (note ? `<p class="muted small" style="grid-column:1/-1;margin:0">${note}</p>` : "") + (items.map((s) => `
    <div class="sim" data-id="${s.player_id}" title="Parecido del perfil: ${fmt(s.similarity_raw, 0)} % · ajustado por la fiabilidad de su muestra: ${fmt(s.similarity, 0)} %">
      <span class="score">${fmt(s.similarity, 0)}%</span>
      <div class="who">${escapeHtml(s.player)}</div>
      <div class="where">${escapeHtml(s.team)} · ${escapeHtml(s.competition.replace(" 15/16", ""))} · ${n(s.minutes)} min<span class="rel ${s.reliability}">fiabilidad ${s.reliability}</span></div>
      <div class="bar"><div style="width:${Math.max(s.similarity, 0)}%"></div></div>
    </div>`).join("") || `<p class="muted">No hay perfiles parecidos con muestra suficiente.</p>`);
  document.querySelectorAll(".sim").forEach((el) => el.addEventListener("click", () => {
    location.hash = `#/jugador/${el.dataset.id}`;
    scrollTo({ top: 0, behavior: "smooth" });
  }));
}

// ---------- mapa de calor (campo completo, ataque hacia la derecha) ----------
function drawFullPitch(container, k = 6, pad = 12) {
  const W = 120 * k + pad * 2, H = 80 * k + pad * 2;
  const svg = d3.select(container).html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const px = (x, y) => [pad + x * k, pad + y * k];
  const clipId = `pitch-clip-${++drawFullPitch.n}`;   // id único: puede haber varios campos en la página
  svg.append("clipPath").attr("id", clipId).append("rect").attr("x", pad).attr("y", pad).attr("width", 120 * k).attr("height", 80 * k);
  const heat = svg.append("g").attr("clip-path", `url(#${clipId})`);
  const lines = svg.append("g").attr("fill", "none").attr("stroke", C.line).attr("stroke-width", 1.5);
  const rect = (x0, y0, x1, y1) => { const [a, b] = px(x0, y0), [c, d] = px(x1, y1); lines.append("rect").attr("x", a).attr("y", b).attr("width", c - a).attr("height", d - b); };
  rect(0, 0, 120, 80); rect(0, 18, 18, 62); rect(102, 18, 120, 62); rect(0, 30, 6, 50); rect(114, 30, 120, 50);
  const [mx0, my0] = px(60, 0), [, my1] = px(60, 80);
  lines.append("line").attr("x1", mx0).attr("x2", mx0).attr("y1", my0).attr("y2", my1);
  const [cx, cy] = px(60, 40);
  lines.append("circle").attr("cx", cx).attr("cy", cy).attr("r", 10 * k);
  const arrows = svg.append("g");
  svg.append("text").attr("x", W - pad - 8).attr("y", pad + 18).attr("text-anchor", "end")
    .attr("fill", C.muted).attr("font-size", 13).text("Ataque →");
  return { svg, px, k, heat, arrows, W, H };
}

drawFullPitch.n = 0;

const HEAT_SUB = {
  touches: "Toques de balón: pases, recepciones, conducciones, tiros, regates…",
  defensive: "Presiones, entradas, intercepciones, recuperaciones, bloqueos, despejes y faltas",
  pass: "Pases completados que acercan el balón a portería al menos un 25 %",
  carry: "Conducciones que acercan el balón al menos 10 yardas a portería",
};

async function drawHeat() {
  const id = state.player.player_id, kind = state.heatKind;
  $("#heat-sub").textContent = HEAT_SUB[kind];
  const P = drawFullPitch("#heatmap");
  $("#heat-view").hidden = kind === "pass" || kind === "carry";
  if (kind === "pass" || kind === "carry") {
    const acts = await api(`/api/jugadores/${id}/progresivos${ctxQS(`tipo=${kind}`)}`);
    const color = kind === "pass" ? C.accent : C.viz2;
    P.svg.append("defs").append("marker").attr("id", `arrow-${kind}`).attr("viewBox", "0 0 10 10").attr("refX", 8).attr("refY", 5)
      .attr("markerWidth", 5).attr("markerHeight", 5).attr("orient", "auto-start-reverse")
      .append("path").attr("d", "M0,0L10,5L0,10Z").attr("fill", color);
    P.arrows.selectAll("line").data(acts).join("line")
      .attr("x1", (d) => P.px(d.x, d.y)[0]).attr("y1", (d) => P.px(d.x, d.y)[1])
      .attr("x2", (d) => P.px(d.end_x, d.end_y)[0]).attr("y2", (d) => P.px(d.end_x, d.end_y)[1])
      .attr("stroke", color).attr("stroke-width", 1.6).attr("stroke-opacity", acts.length > 150 ? 0.35 : 0.6)
      .attr("marker-end", `url(#arrow-${kind})`);
    const ends = [0, 0, 0];
    acts.forEach((a) => { ends[a.end_x < 40 ? 0 : a.end_x < 80 ? 1 : 2] += 1; });
    drawHeatStats(acts.length, ends, null, kind === "pass" ? "pases progresivos" : "conducciones progresivas", "Dónde terminan");
    return;
  }
  const h = await api(`/api/jugadores/${id}/mapa-calor${ctxQS(`tipo=${kind}`)}`);
  if (!h.density) {   // servidor de una versión anterior
    P.svg.append("text").attr("x", P.W / 2).attr("y", P.H / 2).attr("text-anchor", "middle").attr("fill", C.text)
      .attr("font-size", 16).text("Reinicia el servidor (Ctrl+C y python run.py) para ver el mapa nuevo");
    return;
  }
  if (state.heatView === "zones") drawZones(P, h); else drawDensity(P, h);
  drawHeatStats(h.total, h.thirds, h.lanes, kind === "touches" ? "toques" : "acciones defensivas", "Por tercios del campo");
}

// Densidad: el servidor ya la suaviza (filtro gaussiano de scipy, σ = 4 yardas);
// aquí solo se trazan curvas de nivel (como un mapa topográfico).
function drawDensity(P, h) {
  const values = h.density.flat();
  const levels = d3.range(0.2, 1.0001, 0.1);  // por debajo del 20 % del máximo no se pinta
  const contours = d3.contours().size([h.nx, h.ny]).thresholds(levels)(values);
  const color = d3.interpolateRgbBasis(["--heat-1", "--heat-2", "--heat-3", "--heat-4"].map(cssVar));
  const scale = h.cell * P.k;
  const path = d3.geoPath(d3.geoIdentity().scale(scale).translate([P.px(0, 0)[0], P.px(0, 0)[1]]));
  P.heat.selectAll("path").data(contours).join("path")
    .attr("d", path)
    .attr("fill", (d) => color((d.value - 0.2) / 0.8))
    .attr("fill-opacity", (d) => 0.35 + 0.6 * ((d.value - 0.2) / 0.8))
    .attr("stroke", C.bg).attr("stroke-opacity", 0.35).attr("stroke-width", 0.6);
  // tooltip: densidad relativa en el punto
  P.svg.append("rect").attr("x", P.px(0, 0)[0]).attr("y", P.px(0, 0)[1])
    .attr("width", 120 * P.k).attr("height", 80 * P.k).attr("fill", "transparent")
    .on("mousemove", (ev) => {
      const [mx, my] = d3.pointer(ev);
      const gx = Math.floor((mx - P.px(0, 0)[0]) / scale), gy = Math.floor((my - P.px(0, 0)[1]) / scale);
      const v = h.density[gy]?.[gx] ?? 0;
      showTip(`Intensidad <b>${Math.round(v * 100)} %</b> del máximo<br><span class="t-muted">Densidad suavizada (σ = 4 yardas)</span>`, ev);
    })
    .on("mouseleave", hideTip);
}

// Zonas de juego de posición: 6 alturas x 5 carriles, con el % de acciones en cada una
function drawZones(P, h) {
  const max = d3.max(h.zones, (z) => z.pct) || 1;
  const g = P.heat.selectAll("g.zone").data(h.zones).join("g").attr("class", "zone");
  g.append("rect")
    .attr("x", (z) => P.px(z.x0, z.y0)[0] + 1).attr("y", (z) => P.px(z.x0, z.y0)[1] + 1)
    .attr("width", (z) => (z.x1 - z.x0) * P.k - 2).attr("height", (z) => (z.y1 - z.y0) * P.k - 2)
    .attr("rx", 4).attr("fill", C.accent).attr("fill-opacity", (z) => 0.04 + 0.86 * Math.pow(z.pct / max, 0.9));
  g.append("text")
    .attr("x", (z) => P.px((z.x0 + z.x1) / 2, 0)[0]).attr("y", (z) => P.px(0, (z.y0 + z.y1) / 2)[1])
    .attr("text-anchor", "middle").attr("dominant-baseline", "central").attr("font-size", 13).attr("font-weight", 700)
    .attr("fill", (z) => (z.pct / max > 0.55 ? C.bg : C.text))
    .text((z) => (z.pct >= 0.5 ? `${Math.round(z.pct)}%` : ""));
  g.on("mousemove", (ev, z) => showTip(`<b>${fmt(z.pct, 1)} %</b> de sus acciones<br><span class="t-muted">${z.n} acciones en esta zona</span>`, ev))
    .on("mouseleave", hideTip);
}

document.querySelectorAll("#heat-view button").forEach((b) => b.addEventListener("click", () => {
  state.heatView = b.dataset.view;
  document.querySelectorAll("#heat-view button").forEach((x) => x.classList.toggle("active", x === b));
  drawHeat();
}));

function drawHeatStats(total, thirds, lanes, noun, title) {
  const bar = (vals, labels) => {
    const sum = d3.sum(vals) || 1;
    return `<div class="split">${vals.map((v) => `<div style="flex:${Math.max(v / sum, 0.06)};opacity:${0.45 + 0.55 * (v / sum)}">${Math.round(v / sum * 100)}%</div>`).join("")}</div>
      <div class="split-labels">${labels.map((l) => `<span>${l}</span>`).join("")}</div>`;
  };
  $("#heat-stats").innerHTML = `
    <div><h4>${title} · ${total.toLocaleString("es-ES")} ${noun}</h4>${bar(thirds, ["Defensivo", "Medio", "Ataque"])}</div>
    ${lanes ? `<div><h4>Por carriles</h4>${bar(lanes, ["Banda izq.", "Centro", "Banda der."])}</div>` : ""}`;
}

document.querySelectorAll("#heat-kind button").forEach((b) => b.addEventListener("click", () => {
  state.heatKind = b.dataset.kind;
  document.querySelectorAll("#heat-kind button").forEach((x) => x.classList.toggle("active", x === b));
  drawHeat();
}));

// ---------- ranking ----------
async function loadRanking() {
  const metric = $("#rk-metric").value, group = $("#rk-group").value, league = state.scope;
  $("#rk-sub").textContent = `${scopeLabel(league)} · mínimo 900 min en liga y 270 en torneos`;
  const rows = await api(`/api/ranking?metrica=${metric}&grupo=${encodeURIComponent(group)}&liga=${encodeURIComponent(league)}&limit=25`);
  const meta = state.meta.metrics.find((m) => m.key === metric);
  const color = GROUP_COLORS[meta.group];
  $("#rk-unit").textContent = meta.unit === "%" ? "%" : "Por 90";
  $("#rk-body").innerHTML = rows.map((r, i) => `
    <tr data-id="${r.player_id}">
      <td class="muted">${i + 1}</td><td><b>${escapeHtml(r.player)}</b></td><td>${escapeHtml(r.team)}</td>
      <td class="muted">${escapeHtml(r.competition.replace(" 15/16", ""))}</td><td class="muted">${escapeHtml(r.position)}</td>
      <td class="num">${Math.round(r.minutes).toLocaleString("es-ES")}</td><td class="num"><b>${fmt(r.value, meta.unit === "%" ? 1 : 2)}</b></td>
      <td><div class="pct"><div class="track"><div style="width:${r.percentile}%;background:${color}"></div></div>${r.percentile}</div></td>
    </tr>`).join("");
  document.querySelectorAll("#rk-body tr").forEach((tr) => tr.addEventListener("click", () => pick(tr.dataset.id)));
}
["#rk-metric", "#rk-group"].forEach((s) => $(s).addEventListener("change", loadRanking));

// ---------- simulador de xG ----------
const sim = { x: 108, y: 40, ready: false };

function initSimulator() {
  if (sim.ready) return;
  sim.ready = true;
  const { svg, px, inv } = drawPitch("#xg-pitch", { xMin: 84, k: 9 });
  sim.svg = svg; sim.px = px;
  sim.layer = svg.append("g");
  svg.on("click", (ev) => {
    const [x, y] = inv(...d3.pointer(ev));
    if (x < 84 || x > 120 || y < 0 || y > 80) return;
    sim.x = Math.round(x * 2) / 2; sim.y = Math.round(y * 2) / 2;
    updateSimulator();
  });
  updateSimulator();
}

function formParams() {
  const form = $("#xg-form");
  if (form.elements.one_on_one.checked) { form.elements.defenders_in_cone.value = 0; form.elements.defenders_close.value = 0; }
  const f = new FormData(form);
  return {
    x: sim.x, y: sim.y,
    defenders_in_cone: +f.get("defenders_in_cone"), defenders_close: +f.get("defenders_close"),
    gk_dist_to_goal: +f.get("gk_dist_to_goal"), assist_type: f.get("assist_type"),
    is_header: f.has("is_header"), first_time: f.has("first_time"), one_on_one: f.has("one_on_one"),
  };
}

function drawSimShot(p) {
  const { px, layer } = sim;
  layer.html("");
  const s = px(p.x, p.y), l = px(120, 36), r = px(120, 44);
  layer.append("path").attr("d", `M${s}L${l}L${r}Z`).attr("fill", C.accent).attr("opacity", 0.12);
  // defensores dibujados dentro del cono (ilustrativo)
  for (let i = 0; i < p.defenders_in_cone; i++) {
    const t = 0.3 + 0.5 * (i / Math.max(p.defenders_in_cone, 1));
    const off = (i % 2 ? 1 : -1) * Math.ceil(i / 2) * 1.2;
    const [dx, dy] = px(p.x + (120 - p.x) * t, p.y + (40 - p.y) * t + off);
    layer.append("circle").attr("cx", dx).attr("cy", dy).attr("r", 7).attr("fill", C.muted).attr("stroke", C.bg).attr("stroke-width", 2);
  }
  // portero en la línea entre el centro de la portería y el balón (igual que en el modelo)
  const dist = Math.hypot(120 - p.x, 40 - p.y) || 1, t = Math.min(Math.max(p.gk_dist_to_goal, 0.6), dist - 1) / dist;
  const [gx, gy] = px(120 + (p.x - 120) * t, 40 + (p.y - 40) * t);
  layer.append("circle").attr("cx", gx).attr("cy", gy).attr("r", 8).attr("fill", C.viz2).attr("stroke", C.bg).attr("stroke-width", 2);
  layer.append("circle").attr("cx", s[0]).attr("cy", s[1]).attr("r", 9).attr("fill", C.text).attr("stroke", C.bg).attr("stroke-width", 2);
}

const updateSimulator = debounce(async () => {
  const p = formParams();
  $("#o-cone").textContent = p.defenders_in_cone;
  $("#o-close").textContent = p.defenders_close;
  $("#o-gk").textContent = fmt(p.gk_dist_to_goal, 1);
  drawSimShot(p);
  const res = await api("/api/xg", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(p) });
  $("#xg-value").textContent = fmt(res.xg, 2);
  $("#xg-bar-fill").style.width = `${Math.min(res.xg * 100, 100)}%`;
  drawExplanation(res.explanation);
  $("#xg-geo").innerHTML = `Distancia ${fmt(res.distance)} yardas · ángulo de tiro ${fmt(res.angle_deg, 0)}° · marcaría ${fmt(res.xg * 100, 0)} de cada 100`
    + res.notes.map((n) => `<br><span class="note">ⓘ ${escapeHtml(n)}</span>`).join("");
  // controles coherentes con el escenario
  const form = $("#xg-form");
  ["defenders_in_cone", "defenders_close"].forEach((n) => { form.elements[n].disabled = p.one_on_one; });
  form.elements.gk_dist_to_goal.max = Math.min(12, Math.max(res.gk_max, 0));
}, 90);
$("#xg-form").addEventListener("input", updateSimulator);

// Cascada SHAP: del tiro medio al xG de este tiro, variable a variable
function drawExplanation(e) {
  let cum = e.base;
  const rows = e.steps.map((s) => { const r = { ...s, from: cum, to: cum + s.delta }; cum += s.delta; return r; });
  const max = Math.max(e.base, ...rows.map((r) => Math.max(r.from, r.to)), e.xg) * 1.05;
  const pctX = (v) => (v / max) * 100;
  const bar = (from, to, col) => `<div style="left:${pctX(Math.min(from, to))}%;width:${Math.max(pctX(Math.abs(to - from)), 0.6)}%;background:${col}"></div>`;
  const sign = (d) => `${d >= 0 ? "+" : "−"}${fmt(Math.abs(d), 2)}`;
  $("#xg-explain").innerHTML =
    `<div class="wf"><span class="name">Tiro medio</span><div class="track">${bar(0, e.base, C.avg)}</div><span class="d">${fmt(e.base, 2)}</span></div>` +
    rows.map((r) => `<div class="wf"><span class="name">${escapeHtml(r.label)}${r.value ? `<small>${escapeHtml(r.value)}</small>` : ""}</span>
      <div class="track">${bar(r.from, r.to, r.delta >= 0 ? C.accent : cssVar("--pct-below"))}</div>
      <span class="d" style="color:${r.delta >= 0 ? C.accent : cssVar("--pct-below")}">${sign(r.delta)}</span></div>`).join("") +
    `<div class="wf total"><span class="name"><b>xG de este tiro</b></span><div class="track">${bar(0, e.xg, C.accent)}</div><span class="d" style="color:${C.accent}">${fmt(e.xg, 2)}</span></div>`;
}

// ======================================================================
// EQUIPOS Y PARTIDOS
// ======================================================================
// colores de local/visitante: se leen al dibujar (cambian con el tema)
const teamHash = (team, league) => `#/equipo/${encodeURIComponent(league)}/${encodeURIComponent(team)}`;
const shortLeague = (l) => l.replace(" 15/16", "");
const resClass = (gf, ga) => (gf > ga ? "w" : gf === ga ? "d" : "l");

async function loadTable() {
  const sel = $("#tb-league");
  if (!sel.options.length) {
    state.meta.leagues.forEach((l) => sel.add(new Option(l, l)));
    sel.addEventListener("change", () => { setScope(sel.value); loadTable(); });
  }
  // la clasificación es de una competición: si arriba hay un grupo, se usa la primera del grupo
  const leagues = state.meta.leagues;
  sel.value = leagues.includes(state.scope) ? state.scope
    : state.scope === "selecciones" ? leagues.find((l) => !l.endsWith("15/16")) : leagues[0];
  const league = sel.value;
  const rows = await api(`/api/clasificacion?liga=${encodeURIComponent(league)}`);
  const maxDiff = d3.max(rows, (r) => Math.abs(r.pts - r.xpts)) || 1;
  $("#tb-body").innerHTML = rows.map((r) => {
    const d = r.pts - r.xpts, w = Math.abs(d) / maxDiff * 50;
    const bar = d >= 0 ? `left:50%;width:${w}%;background:${C.accent}` : `left:${50 - w}%;width:${w}%;background:${C.bad}`;
    return `<tr data-team="${escapeHtml(r.team)}">
      <td class="muted">${r.pos}</td><td><b>${escapeHtml(r.team)}</b></td><td class="num">${r.pj}</td><td class="num"><b>${r.pts}</b></td>
      <td class="num">${r.gf}</td><td class="num">${r.ga}</td><td class="num">${fmt(r.xg)}</td><td class="num">${fmt(r.xga)}</td>
      <td class="num">${fmt(r.xpts)} <span class="muted">(${r.xpos}º)</span></td>
      <td><div class="diff"><div class="bar"><div style="${bar}"></div></div>${d >= 0 ? "+" : ""}${fmt(d)}</div></td>
      <td class="num">${fmt(r.possession)} %</td></tr>`;
  }).join("");
  document.querySelectorAll("#tb-body tr").forEach((tr) =>
    tr.addEventListener("click", () => { location.hash = teamHash(tr.dataset.team, league); }));
}

async function loadTeam(team, league) {
  const t = await api(`/api/equipo?nombre=${encodeURIComponent(team)}&liga=${encodeURIComponent(league)}`);
  document.title = `${t.team} · Football Analytics`;
  $("#t-name").textContent = t.team;
  $("#t-meta").textContent = `${t.competition} · ${t.table.pos}º de ${t.n_teams} · ${t.table.pts} puntos (${t.table.gf}-${t.table.ga})`;
  const k = t.table;
  const kpis = [
    [`${k.pts}`, "Puntos reales"], [fmt(k.xpts), `Puntos esperados (${k.xpos}º)`],
    [fmt(k.xg / k.pj, 2), "xG por partido"], [fmt(k.xga / k.pj, 2), "xG en contra / partido"],
    [`${fmt(k.possession, 0)} %`, "Posesión"],
  ];
  $("#t-kpis").innerHTML = kpis.map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("");
  drawStyle(t.style);
  drawLanes(t.entries);
  drawTrend(t.games);
  $("#t-games").innerHTML = t.games.map((g) => `<tr data-id="${g.match_id}">
      <td class="muted">${g.week}</td><td>${escapeHtml(g.opponent)}</td><td class="muted">${g.venue === "Local" ? "(L)" : "(V)"}</td>
      <td class="num"><span class="res ${resClass(g.gf, g.ga)}">${g.gf}-${g.ga}</span></td>
      <td class="num">${fmt(g.xg_for, 2)}</td><td class="num">${fmt(g.xg_against, 2)}</td><td class="num">${fmt(g.xpts, 2)}</td></tr>`).join("");
  document.querySelectorAll("#t-games tr").forEach((tr) =>
    tr.addEventListener("click", () => { location.hash = `#/partido/${tr.dataset.id}`; }));
  $("#t-squad").innerHTML = t.squad.map((p) => `<tr data-id="${p.player_id}">
      <td><b>${escapeHtml(p.player)}</b></td><td class="muted">${escapeHtml(p.position)}</td>
      <td class="num">${Math.round(p.minutes)}</td><td class="num">${p.goals}</td><td class="num">${fmt(p.npxg)}</td><td class="num">${fmt(p.xa)}</td></tr>`).join("");
  document.querySelectorAll("#t-squad tr").forEach((tr) =>
    tr.addEventListener("click", () => { location.hash = `#/jugador/${tr.dataset.id}`; }));
}

function drawStyle(style) {
  const unit = (s, v) => (s.unit === "%" ? `${fmt(v, 1)} %` : s.unit === "yd" ? `${fmt(v, 1)} yd` : fmt(v, 2));
  $("#t-style").innerHTML = style.map((s) => `
    <div class="sb-row" data-tip="${escapeHtml(s.label)}">
      <span>${escapeHtml(s.label)}${s.lower_is_better ? ' <span class="muted">↓</span>' : ""}</span>
      <div class="sb-track"><div class="fill" style="width:${s.percentile}%;opacity:${0.35 + 0.65 * s.percentile / 100}"></div>
        <div class="avg" style="left:50%"></div></div>
      <span class="sb-val">${unit(s, s.value)}<small>media ${unit(s, s.league_avg)}</small></span>
    </div>`).join("");
  document.querySelectorAll("#t-style .sb-row").forEach((el, i) => {
    const s = style[i];
    el.addEventListener("mousemove", (ev) => showTip(`<b>${s.label}</b>: percentil ${s.percentile}${s.lower_is_better ? "<br><span class='t-muted'>menos es mejor (más presión / menos ocasiones concedidas)</span>" : ""}`, ev));
    el.addEventListener("mouseleave", hideTip);
  });
}

function drawLanes(e) {
  const { svg, px } = drawPitch("#t-lanes", { xMin: 60, k: 6 });
  const total = e.left + e.centre + e.right || 1;
  const lanes = [["left", 0, 26.7], ["centre", 26.7, 53.3], ["right", 53.3, 80]];
  lanes.forEach(([key, y0, y1]) => {
    const pct = e[key] / total, [x0, top] = px(116, y0), [x1, bottom] = px(80, y1);
    svg.append("rect").attr("x", x0 + 3).attr("y", top).attr("width", x1 - x0 - 6).attr("height", bottom - top)
      .attr("rx", 6).attr("fill", C.accent).attr("fill-opacity", 0.1 + 0.7 * pct);
    const [cx] = px(98, (y0 + y1) / 2);
    svg.append("text").attr("x", cx).attr("y", (top + bottom) / 2).attr("text-anchor", "middle").attr("dominant-baseline", "central")
      .attr("font-size", 26).attr("font-weight", 700).attr("fill", pct > 0.45 ? C.bg : C.text).text(`${Math.round(pct * 100)}%`);
    const [, ay] = px(76, 0);   // flecha de entrada desde el centro del campo
    svg.append("path").attr("d", `M${cx},${ay - 14} l-11,16 h22 z`).attr("fill", C.accent).attr("opacity", 0.35 + pct);
  });
  const [lx, ly] = px(80, 0);
  svg.append("text").attr("x", lx + 6).attr("y", ly + 18).attr("fill", C.muted).attr("font-size", 12).text("Banda izq.");
  const [rx] = px(80, 80);
  svg.append("text").attr("x", rx - 6).attr("y", ly + 18).attr("text-anchor", "end").attr("fill", C.muted).attr("font-size", 12).text("Banda der.");
}

function drawTrend(games) {
  const W = 1240, H = 230, m = { t: 14, r: 110, b: 28, l: 40 };
  const roll = (key) => games.map((g, i) => d3.mean(games.slice(Math.max(0, i - 4), i + 1), (d) => d[key]));
  const xf = roll("xg_for"), xa = roll("xg_against");
  const svg = d3.select("#t-trend").html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const x = d3.scaleLinear().domain([1, games.length]).range([m.l, W - m.r]);
  const y = d3.scaleLinear().domain([0, d3.max([...xf, ...xa]) * 1.15]).nice().range([H - m.b, m.t]);
  svg.append("g").attr("transform", `translate(0,${H - m.b})`).call(d3.axisBottom(x).ticks(10).tickFormat((d) => `J${d}`).tickSizeOuter(0))
    .call((a) => a.selectAll("text").attr("fill", C.muted)).call((a) => a.selectAll("line,path").attr("stroke", C.line));
  svg.append("g").attr("transform", `translate(${m.l},0)`).call(d3.axisLeft(y).ticks(4).tickSize(-(W - m.l - m.r)))
    .call((a) => a.select(".domain").remove()).call((a) => a.selectAll("line").attr("stroke", C.line).attr("stroke-dasharray", "2 4"))
    .call((a) => a.selectAll("text").attr("fill", C.muted));
  // zona entre las dos curvas: verde si genera más de lo que concede
  const area = d3.area().x((d, i) => x(i + 1)).y0((d, i) => y(xa[i])).y1((d, i) => y(xf[i])).curve(d3.curveMonotoneX);
  svg.append("path").datum(games).attr("d", area).attr("fill", C.accent).attr("opacity", 0.08);
  [[xf, C.accent, "xG a favor"], [xa, C.viz2, "xG en contra"]].forEach(([vals, col, lab]) => {
    svg.append("path").datum(vals).attr("fill", "none").attr("stroke", col).attr("stroke-width", 2.2)
      .attr("d", d3.line().x((d, i) => x(i + 1)).y((d) => y(d)).curve(d3.curveMonotoneX));
    svg.append("text").attr("x", W - m.r + 8).attr("y", y(vals[vals.length - 1])).attr("dominant-baseline", "middle")
      .attr("fill", C.text).attr("font-size", 12.5).text(lab);
  });
  const rc = { w: C.good, d: C.avg, l: C.bad };
  svg.append("g").selectAll("circle").data(games).join("circle").attr("cx", (d, i) => x(i + 1)).attr("cy", H - m.b - 7).attr("r", 4.5)
    .attr("fill", (d) => rc[resClass(d.gf, d.ga)]).style("cursor", "pointer")
    .on("mousemove", (ev, d) => showTip(`<b>J${d.week}</b> vs ${escapeHtml(d.opponent)} (${d.venue})<br>${d.gf}-${d.ga} · xG ${fmt(d.xg_for, 2)} – ${fmt(d.xg_against, 2)}`, ev))
    .on("mouseleave", hideTip).on("click", (ev, d) => { location.hash = `#/partido/${d.match_id}`; });
}

async function loadMatch(id) {
  const m = await api(`/api/partidos/${id}`);
  const H = m.home, A = m.away;
  document.title = `${H.team} ${H.goals}-${A.goals} ${A.team} · Football Analytics`;
  const pct = (v) => Math.round(v * 100);
  $("#m-score").innerHTML = `
    <div class="tm"><a class="link" href="${teamHash(H.team, m.competition)}">${escapeHtml(H.team)}</a><div class="xg">xG ${fmt(H.xg, 2)} · xPts ${fmt(H.xpts, 2)}</div></div>
    <div class="sc">${H.goals} - ${A.goals}</div>
    <div class="tm"><a class="link" href="${teamHash(A.team, m.competition)}">${escapeHtml(A.team)}</a><div class="xg">xG ${fmt(A.xg, 2)} · xPts ${fmt(A.xpts, 2)}</div></div>
    <div class="prob" title="Probabilidades según la calidad de las ocasiones">
      <div style="flex:${H.p_win};background:${C.accent}">${pct(H.p_win)}%</div>
      <div style="flex:${m.p_draw};background:${C.avg}">${pct(m.p_draw)}%</div>
      <div style="flex:${A.p_win};background:${C.viz2}">${pct(A.p_win)}%</div></div>
    <div class="meta">Probabilidad de victoria local · empate · visitante según la calidad de las ocasiones ·
      ${escapeHtml(m.competition)} · Jornada ${m.week} · ${m.date}${m.stadium ? " · " + escapeHtml(m.stadium) : ""}</div>`;
  drawRace(m);
  drawMatchShots(m);
  drawMatchStats(m);
  drawNetwork("#m-net-home", m.networks[H.team], H.team, C.accent);
  drawNetwork("#m-net-away", m.networks[A.team], A.team, C.viz2);
}

function drawRace(m) {
  const W = 620, H = 300, mg = { t: 14, r: 90, b: 30, l: 36 };
  const svg = d3.select("#m-race").html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const end = Math.max(90, d3.max(m.shots, (s) => s.minute) || 90) + 2;
  const series = [[m.home.team, C.accent], [m.away.team, C.viz2]].map(([team, col]) => {
    let c = 0;
    const pts = [{ minute: 0, xg: 0 }];
    m.shots.filter((s) => s.team === team).forEach((s) => { c += s.xg_model; pts.push({ ...s, xg: c }); });
    pts.push({ minute: end, xg: c });
    return { team, col, pts };
  });
  const x = d3.scaleLinear().domain([0, end]).range([mg.l, W - mg.r]);
  const y = d3.scaleLinear().domain([0, Math.max(1, d3.max(series, (s) => s.pts[s.pts.length - 1].xg)) * 1.12]).nice().range([H - mg.b, mg.t]);
  svg.append("g").attr("transform", `translate(0,${H - mg.b})`).call(d3.axisBottom(x).tickValues([0, 15, 30, 45, 60, 75, 90]).tickFormat((d) => `${d}'`).tickSizeOuter(0))
    .call((a) => a.selectAll("text").attr("fill", C.muted)).call((a) => a.selectAll("line,path").attr("stroke", C.line));
  svg.append("g").attr("transform", `translate(${mg.l},0)`).call(d3.axisLeft(y).ticks(5).tickSize(-(W - mg.l - mg.r)))
    .call((a) => a.select(".domain").remove()).call((a) => a.selectAll("line").attr("stroke", C.line).attr("stroke-dasharray", "2 4"))
    .call((a) => a.selectAll("text").attr("fill", C.muted));
  svg.append("line").attr("x1", x(45)).attr("x2", x(45)).attr("y1", mg.t).attr("y2", H - mg.b).attr("stroke", C.line).attr("stroke-dasharray", "4 4");
  series.forEach((s) => {
    svg.append("path").datum(s.pts).attr("fill", "none").attr("stroke", s.col).attr("stroke-width", 2.4)
      .attr("d", d3.line().curve(d3.curveStepAfter).x((d) => x(d.minute)).y((d) => y(d.xg)));
    const last = s.pts[s.pts.length - 1];
    svg.append("text").attr("x", W - mg.r + 8).attr("y", y(last.xg)).attr("dominant-baseline", "middle").attr("fill", C.text)
      .attr("font-size", 12.5).text(`${s.team.split(" ")[0]} ${fmt(last.xg, 2)}`);
    svg.append("g").selectAll("circle").data(s.pts.filter((d) => d.is_goal)).join("circle")
      .attr("cx", (d) => x(d.minute)).attr("cy", (d) => y(d.xg)).attr("r", 7).attr("fill", s.col).attr("stroke", C.bg).attr("stroke-width", 2)
      .on("mousemove", (ev, d) => showTip(`<b>Gol · ${escapeHtml(d.player)}</b> · ${d.minute}'<br>xG del tiro ${fmt(d.xg_model, 2)}`, ev))
      .on("mouseleave", hideTip);
  });
}

function drawMatchShots(m) {
  // campo completo: el local ataca hacia la derecha y el visitante hacia la izquierda
  const P = drawFullPitch("#m-shots", 5);
  P.svg.selectAll("text").filter(function () { return this.textContent === "Ataque →"; }).remove();
  const r = (xg) => 3 + Math.sqrt(xg) * 20;
  const pos = (s) => (s.team === m.home.team ? P.px(s.x, s.y) : P.px(120 - s.x, 80 - s.y));
  P.svg.append("g").selectAll("circle").data([...m.shots].sort((a, b) => a.is_goal - b.is_goal)).join("circle")
    .attr("cx", (s) => pos(s)[0]).attr("cy", (s) => pos(s)[1]).attr("r", (s) => r(s.xg_model))
    .attr("fill", (s) => (s.is_goal ? (s.team === m.home.team ? C.accent : C.viz2) : "transparent"))
    .attr("stroke", (s) => (s.team === m.home.team ? C.accent : C.viz2)).attr("stroke-width", 1.6)
    .attr("fill-opacity", 0.95).style("cursor", "pointer")
    .on("mousemove", (ev, s) => showTip(`<b>${escapeHtml(s.player)}</b> · ${s.minute}'<br>${OUTCOME[s.outcome] || s.outcome} · xG ${fmt(s.xg_model, 2)}
      <br><span class="t-muted">${BODY[s.body_part] || s.body_part}${s.shot_type === "Penalty" ? " · penalti" : ""}</span>`, ev))
    .on("mouseleave", hideTip);
  $("#m-shots-sub").innerHTML = `Tamaño = xG · relleno = gol · <span style="color:${C.accent}">● ${escapeHtml(m.home.team)} →</span> &nbsp; <span style="color:${C.viz2}">← ${escapeHtml(m.away.team)} ●</span>`;
}

function drawMatchStats(m) {
  const rows = [
    ["xG", "xg", 2], ["Tiros", "shots", 0], ["Posesión (%)", "possession", 1], ["Pases", "passes", 0],
    ["% de pase", "pass_pct", 1], ["Field tilt (%)", "field_tilt", 1], ["PPDA (menos = más presión)", "ppda", 1, true],
    ["Verticalidad (%)", "directness", 1], ["Presiones", "pressures", 0], ["Centros", "crosses", 0],
  ];
  $("#m-stats").innerHTML = rows.map(([lab, key, d, lowerBetter]) => {
    const a = m.home[key] ?? 0, b = m.away[key] ?? 0, tot = a + b || 1;
    const better = lowerBetter ? (a < b ? "h" : "a") : (a > b ? "h" : "a");
    return `<div class="ms-row"><span class="l" style="color:${better === "h" ? C.accent : C.text}">${fmt(a, d)}</span>
      <div class="ms-bar left"><div style="width:${a / tot * 100}%;background:${C.accent}"></div></div>
      <span class="lab">${lab}</span>
      <div class="ms-bar"><div style="width:${b / tot * 100}%;background:${C.viz2}"></div></div>
      <span class="r" style="color:${better === "a" ? C.viz2 : C.text}">${fmt(b, d)}</span></div>`;
  }).join("");
}

function drawNetwork(sel, net, team, col) {
  const P = drawFullPitch(sel, 5);
  const nodes = new Map(net.nodes.map((n) => [n.player_id, n]));
  const edges = net.edges.filter((e) => e.n >= 3 && nodes.has(e.a) && nodes.has(e.b));
  const maxN = d3.max(edges, (e) => e.n) || 1, maxT = d3.max(net.nodes, (n) => n.touches) || 1;
  P.svg.append("g").selectAll("line").data(edges).join("line")
    .attr("x1", (e) => P.px(nodes.get(e.a).x, nodes.get(e.a).y)[0]).attr("y1", (e) => P.px(nodes.get(e.a).x, nodes.get(e.a).y)[1])
    .attr("x2", (e) => P.px(nodes.get(e.b).x, nodes.get(e.b).y)[0]).attr("y2", (e) => P.px(nodes.get(e.b).x, nodes.get(e.b).y)[1])
    .attr("stroke", col).attr("stroke-linecap", "round")
    .attr("stroke-width", (e) => 1 + 7 * (e.n / maxN)).attr("stroke-opacity", (e) => 0.2 + 0.6 * (e.n / maxN))
    .on("mousemove", (ev, e) => showTip(`${escapeHtml(nodes.get(e.a).player)} ↔ ${escapeHtml(nodes.get(e.b).player)}<br><b>${e.n}</b> pases`, ev))
    .on("mouseleave", hideTip);
  const g = P.svg.append("g").selectAll("g").data(net.nodes).join("g")
    .attr("transform", (n) => `translate(${P.px(n.x, n.y)})`).style("cursor", (n) => (n.uid ? "pointer" : "default"))
    .on("click", (ev, n) => { if (n.uid) location.hash = `#/jugador/${n.uid}`; })
    .on("mousemove", (ev, n) => showTip(`<b>${escapeHtml(n.player)}</b><br>${n.touches} pases y recepciones`, ev)).on("mouseleave", hideTip);
  g.append("circle").attr("r", (n) => 9 + 9 * Math.sqrt(n.touches / maxT)).attr("fill", C.panel).attr("stroke", col).attr("stroke-width", 2.5);
  g.append("text").attr("text-anchor", "middle").attr("dominant-baseline", "central").attr("fill", C.text)
    .attr("font-size", 12).attr("font-weight", 700).text((n) => n.jersey ?? "");
  const until = d3.min(net.nodes, (n) => n.until_minute);
  d3.select(sel).insert("p", ":first-child").attr("class", "net-title")
    .html(`<span style="color:${col}">●</span> ${escapeHtml(team)} <span class="muted" style="font-weight:400">· hasta el min ${until}</span>`);
}

// ======================================================================
// COMPARADOR
// ======================================================================
// color del jugador B del comparador: C.viz2 (naranja), se lee al dibujar

function makePicker(input, onPick) {
  const list = input.parentElement.querySelector(".suggestions");
  let res = [];
  const run = debounce(async () => {
    const q = input.value.trim();
    if (!q) { list.hidden = true; return; }
    res = await api(`/api/jugadores?q=${encodeURIComponent(q)}&limit=8`);
    list.innerHTML = res.map((p, i) => `<li data-i="${i}"><span class="who">${escapeHtml(p.player)}</span>
      <span class="where">${escapeHtml(p.team)} · ${escapeHtml(shortLeague(p.competition))}</span></li>`).join("") || `<li class="where">Sin resultados</li>`;
    list.hidden = false;
  }, 140);
  input.addEventListener("input", run);
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && res.length) { list.hidden = true; onPick(res[0]); } });
  list.addEventListener("mousedown", (e) => {
    const li = e.target.closest("li[data-i]");
    if (li) { list.hidden = true; onPick(res[+li.dataset.i]); }
  });
  input.addEventListener("blur", () => setTimeout(() => { list.hidden = true; }, 150));
}
makePicker($("#cmp-a"), (p) => { location.hash = `#/comparar/${p.player_id}/${cmp.b ?? ""}${ctxQS()}`; });
makePicker($("#cmp-b"), (p) => { location.hash = `#/comparar/${cmp.a ?? ""}/${p.player_id}${ctxQS()}`; });
$("#p-compare").addEventListener("click", () => { location.hash = `#/comparar/${state.player.player_id}/${ctxQS()}`; });

const simLabel = (v) => (v >= 70 ? "perfiles muy parecidos" : v >= 40 ? "perfiles parecidos" : v >= 0 ? "perfiles algo distintos" : "perfiles opuestos");

async function loadCompare() {
  $("#cmp-result").hidden = !(cmp.a && cmp.b);
  if (!cmp.a || !cmp.b) {
    if (cmp.a) {
      const p = await api(`/api/jugadores/${cmp.a}`);
      $("#cmp-a").value = p.player; $("#cmp-b").value = ""; $("#cmp-b").focus();
    }
    return;
  }
  const q = ctxQS();
  const r = await api(`/api/comparar?a=${cmp.a}&b=${cmp.b}${q ? `&${q.slice(1)}` : ""}`);
  $("#cmp-a").value = r.a.player; $("#cmp-b").value = r.b.player;
  const n = (v) => Math.round(v).toLocaleString("es-ES");
  const ctxInfo = { ...(r.context || {}), is_league: r.a.competition.endsWith("15/16") };
  const lowA = !r.a.eligible, lowB = !r.b.eligible;
  let status = r.context?.active
    ? `Solo partidos <b>${escapeHtml(r.context.label)}</b> para los dos: ${escapeHtml(r.a.player)} ${n(r.a.minutes)} min · ${escapeHtml(r.b.player)} ${n(r.b.minutes)} min. Cada percentil es frente a jugadores de su posición en ese mismo contexto. <button class="reset">Quitar filtros</button>`
    : (r.context?.reference_mode === "league" ? `Percentiles solo frente a la competición de cada uno. <button class="reset">Quitar filtros</button>` : "");
  if (lowA || lowB) status += `<br>Muestra insuficiente para ${[lowA && r.a.player, lowB && r.b.player].filter(Boolean).map(escapeHtml).join(" y ")}: se ven los valores, pero sin percentil.`;
  renderCtxBar($("#cmp-ctx"), ctxInfo, { status, warn: lowA || lowB });
  if (r.error) { $("#cmp-result").hidden = true; return; }
  document.title = `${r.a.player} vs ${r.b.player} · Football Analytics`;
  const card = (p, side, wins) => `<div class="cmp-card ${side}"><h2><a class="link" href="#/jugador/${p.player_id}">${escapeHtml(p.player)}</a></h2>
    <div class="muted">${escapeHtml(p.team)} · ${escapeHtml(shortLeague(p.competition))} · ${escapeHtml(p.position)} · ${n(p.minutes)} min</div>
    ${wins == null ? "" : `<div class="wins">Mejor en <b>${wins}</b> de ${r.metrics.length} métricas</div>`}</div>`;
  $("#cmp-head").innerHTML = card(r.a, "a", r.wins.a) +
    (r.similarity == null ? `<div class="sim-badge"><b>–</b><span>sin percentiles<br>para los dos</span></div>`
      : `<div class="sim-badge"><b>${fmt(r.similarity, 0)}</b><span>parecido de perfil<br>(${simLabel(r.similarity)})</span></div>`) + card(r.b, "b", r.wins.b);
  $("#cmp-note").innerHTML = (r.same_group
    ? "Las 12 métricas de su posición · cada percentil es frente al grupo de referencia de cada jugador (su liga y posición, o los torneos de selecciones), así que se pueden comparar jugadores de ligas distintas."
    : `Posiciones distintas: se usan las métricas de ${escapeHtml(r.a.position_group.toLowerCase())} (jugador A). Cada percentil sigue siendo frente a su propia posición, así que compáralo con cautela.`)
    + (r.warning ? `<div class="cmp-warning">${escapeHtml(r.warning)}</div>` : "");
  drawCompareRadar(r);
  $("#cmp-table").innerHTML = r.metrics.map((m) => {
    const fv = (v) => (m.unit === "%" ? `${fmt(v, 1)}%` : fmt(v, 2));
    const aw = (m.a_pct ?? -1) > (m.b_pct ?? -1) && m.a_pct != null, bw = (m.b_pct ?? -1) > (m.a_pct ?? -1) && m.b_pct != null;
    return `<div class="ct-row" title="${m.lower_is_better ? "menos es mejor" : ""}">
      <span class="va ${aw ? "win" : "muted"}">${fv(m.a_value)}</span>
      <div class="ct-bar left"><div style="width:${m.a_pct ?? 0}%;background:${C.accent};opacity:${aw ? 1 : 0.45}"></div></div>
      <span class="lab">${escapeHtml(m.label)}${m.lower_is_better ? " ↓" : ""}</span>
      <div class="ct-bar"><div style="width:${m.b_pct ?? 0}%;background:${C.viz2};opacity:${bw ? 1 : 0.45}"></div></div>
      <span class="${bw ? "win" : "muted"}">${fv(m.b_value)}</span></div>`;
  }).join("");
}

function drawCompareRadar(r) {
  const W = 760, H = 600, cx = W / 2, cy = H / 2 + 4, R = 215, n = r.metrics.length;
  const ang = (i) => (i / n) * 2 * Math.PI;
  const pt = (i, p) => [cx + Math.sin(ang(i)) * R * p / 100, cy - Math.cos(ang(i)) * R * p / 100];
  const svg = d3.select("#cmp-radar").html("").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  [25, 50, 75, 100].forEach((p) => svg.append("polygon")
    .attr("points", d3.range(n).map((i) => pt(i, p).join(",")).join(" "))
    .attr("fill", "none").attr("stroke", C.line).attr("stroke-dasharray", p === 100 ? null : "3 4"));
  d3.range(n).forEach((i) => {
    const [x, y] = pt(i, 100);
    svg.append("line").attr("x1", cx).attr("y1", cy).attr("x2", x).attr("y2", y).attr("stroke", C.line);
    const [lx, ly] = pt(i, 118), s = Math.sin(ang(i));
    const m = r.metrics[i];
    svg.append("text").attr("x", lx).attr("y", ly).attr("dominant-baseline", "middle").attr("font-size", 13)
      .attr("text-anchor", Math.abs(s) < 0.2 ? "middle" : s > 0 ? "start" : "end")
      .attr("fill", GROUP_COLORS[m.group]).text(m.label);
  });
  [["a", C.accent], ["b", C.viz2]].forEach(([k, col]) => {
    if (r.metrics.some((m) => m[`${k}_pct`] == null)) return;      // sin percentiles: no se dibuja
    const pts = r.metrics.map((m, i) => pt(i, m[`${k}_pct`]));
    svg.append("polygon").attr("points", pts.map((p) => p.join(",")).join(" "))
      .attr("fill", col).attr("fill-opacity", 0.16).attr("stroke", col).attr("stroke-width", 2.4).attr("stroke-linejoin", "round");
    svg.append("g").selectAll("circle").data(r.metrics).join("circle")
      .attr("cx", (m, i) => pts[i][0]).attr("cy", (m, i) => pts[i][1]).attr("r", 5.5)
      .attr("fill", col).attr("stroke", C.bg).attr("stroke-width", 2)
      .on("mousemove", (ev, m) => showTip(`<b>${escapeHtml(r[k].player)}</b><br>${m.label}: ${m.unit === "%" ? fmt(m[`${k}_value`], 1) + " %" : fmt(m[`${k}_value`], 2) + " por 90"}
        <br><span class="t-muted">Percentil ${m[`${k}_pct`]}</span>`, ev))
      .on("mouseleave", hideTip);
  });
}

// ---------- scouting: buscador de perfiles ----------
// Todo el estado vive en la URL (#/scouting?pos=Laterales&c=crosses_p90:80&min=900&campo=local),
// así una búsqueda se puede compartir o guardar en favoritos.
const GROUPS_ORDER = ["Delanteros", "Extremos", "Mediapuntas", "Centrocampistas", "Laterales", "Centrales", "Porteros"];
function scoutState() {
  return {
    pos: (state.q.get("pos") || "").split(",").filter((g) => GROUPS_ORDER.includes(g)),
    crit: state.q.getAll("c").map((x) => { const [k, v] = x.split(":"); return { key: k, min: Math.min(99, Math.max(0, +v || 0)) }; })
      .filter((c) => state.metricByKey[c.key]),
    min: +(state.q.get("min") || 0),
  };
}
function goScout(st) {
  const p = new URLSearchParams();
  if (st.pos.length) p.set("pos", st.pos.join(","));
  st.crit.forEach((c) => p.append("c", `${c.key}:${c.min}`));
  if (st.min) p.set("min", st.min);
  CTX_KEYS.forEach((k) => { const v = state.q.get(k); if (v) p.set(k, v); });
  const str = p.toString();
  location.hash = `#/scouting${str ? `?${str}` : ""}`;
}
function scRow(x, i, near) {
  const n = (v) => Math.round(v).toLocaleString("es-ES");
  const chips = x.criteria.map((c) => `<span class="crit-chip ${c.ok ? "" : "fail"}" style="border-left-color:${pctColor(c.percentile)}"
      title="${escapeHtml(c.label)}: ${c.unit === "%" ? `${fmt(c.value, 1)} %` : `${fmt(c.value, 2)} por 90`} · percentil ${c.percentile} (mínimo ${c.min})${c.lower_is_better ? " · menos es mejor" : ""}">${escapeHtml(c.label)} <b>${c.percentile}</b>${c.ok ? "" : ` / ${c.min}`}</span>`).join("");
  return `<div class="sc-row" data-id="${x.player_id}"><span class="rk">${near ? "·" : i + 1}</span>
    <div><div class="who">${escapeHtml(x.player)}</div>
      <div class="where">${escapeHtml(x.team)} · ${escapeHtml(shortLeague(x.competition))} · ${escapeHtml(x.position)} · ${n(x.minutes)} min<span class="rel ${x.reliability}">fiabilidad ${x.reliability}</span></div></div>
    <span class="score" style="color:${x.score == null ? C.text : pctColor(x.score)}">${x.score == null ? "" : fmt(x.score, 0)}<small>${x.score == null ? "" : "media"}</small></span>
    ${chips ? `<div class="crits">${chips}</div>` : ""}</div>`;
}
async function loadScouting() {
  state.presets = state.presets || await api("/api/scouting/plantillas");
  state.metricByKey = state.metricByKey || Object.fromEntries(state.meta.metrics.map((m) => [m.key, m]));
  state.lastScouting = location.hash;
  document.title = "Scouting · Football Analytics";
  const st = scoutState();
  const builder = $(".scout-builder"), keepScroll = builder.scrollTop;   // el panel no salta al redibujarse

  // plantillas (resaltada la que coincide con la búsqueda actual)
  const same = (p) => p.groups.join() === st.pos.join() && p.criteria.length === st.crit.length
    && p.criteria.every((c) => st.crit.some((x) => x.key === c.key && x.min === c.min));
  $("#sc-presets").innerHTML = state.presets.map((p) =>
    `<button class="chip-btn ${same(p) ? "active" : ""}" data-k="${p.key}" title="${escapeHtml(p.description)}">${escapeHtml(p.label)}</button>`).join("");
  $("#sc-presets").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const p = state.presets.find((x) => x.key === b.dataset.k);
    goScout({ pos: p.groups, crit: p.criteria.map((c) => ({ key: c.key, min: c.min })), min: st.min || 900 });
  };
  // posición (varias a la vez)
  $("#sc-pos").innerHTML = GROUPS_ORDER.map((g) =>
    `<button class="chip-btn ${st.pos.includes(g) ? "active" : ""}" data-g="${g}">${g}</button>`).join("");
  $("#sc-pos").onclick = (e) => {
    const b = e.target.closest("button");
    if (!b) return;
    const g = b.dataset.g;
    goScout({ ...st, pos: st.pos.includes(g) ? st.pos.filter((x) => x !== g) : GROUPS_ORDER.filter((x) => x === g || st.pos.includes(x)) });
  };
  // condiciones
  const opts = state.meta.metrics.slice().sort((a, b) => a.label.localeCompare(b.label, "es"));
  const optHtml = (sel) => opts.map((m) => `<option value="${m.key}" ${m.key === sel ? "selected" : ""}>${escapeHtml(m.label.replace("*", " (ajust. posesión)"))}${m.lower_is_better ? " ↓" : ""}</option>`).join("");
  $("#sc-criteria").innerHTML = st.crit.map((c, i) => `<div class="crit-row" data-i="${i}">
      <select aria-label="Métrica">${optHtml(c.key)}</select><button class="crit-x" title="Quitar condición">×</button>
      <div class="crit-range"><span>percentil ≥</span><input type="range" min="0" max="95" step="5" value="${c.min}" aria-label="Percentil mínimo"><b>${c.min}</b></div>
    </div>`).join("") || `<p class="muted small">Sin condiciones todavía.</p>`;
  $("#sc-criteria").querySelectorAll(".crit-row").forEach((row) => {
    const i = +row.dataset.i, range = row.querySelector("input");
    row.querySelector("select").onchange = (e) => goScout({ ...st, crit: st.crit.map((c, j) => (j === i ? { ...c, key: e.target.value } : c)) });
    row.querySelector(".crit-x").onclick = () => goScout({ ...st, crit: st.crit.filter((_, j) => j !== i) });
    range.oninput = () => { row.querySelector("b").textContent = range.value; };
    range.onchange = () => goScout({ ...st, crit: st.crit.map((c, j) => (j === i ? { ...c, min: +range.value } : c)) });
  });
  $("#sc-add").onclick = () => {
    // sugiere una métrica de la plantilla de radar de la primera posición elegida que aún no se use
    const used = new Set(st.crit.map((c) => c.key));
    const pool = st.pos.length ? (state.radarKeys?.[st.pos[0]] || []) : [];
    const key = pool.find((k) => !used.has(k)) || opts.find((m) => !used.has(m.key)).key;
    goScout({ ...st, crit: [...st.crit, { key, min: 70 }] });
  };
  // minutos
  const minLabel = (v) => (+v ? `${(+v).toLocaleString("es-ES")} min` : "el de su competición");
  $("#sc-min").value = st.min; $("#sc-min-v").textContent = minLabel(st.min);
  $("#sc-min").oninput = () => { $("#sc-min-v").textContent = minLabel($("#sc-min").value); };
  $("#sc-min").onchange = () => goScout({ ...st, min: +$("#sc-min").value });
  // competición (selector de arriba) y contexto
  const tournament = state.scope === "selecciones" || (state.meta.leagues.includes(state.scope) && !state.scope.endsWith("15/16"));
  $("#sc-scope").textContent = `${scopeLabel(state.scope)} · se cambia en el selector de arriba`;
  const filters = Object.fromEntries(["campo", "rival", "fase"].map((k) => [k, state.q.get(k)]).filter(([, v]) => v));
  renderCtxBar($("#sc-ctx"), { is_league: !tournament, filters });
  builder.scrollTop = keepScroll;

  if (!st.crit.length && !st.pos.length) {
    $("#sc-title").textContent = "Elige una plantilla o añade condiciones";
    $("#sc-sub").textContent = "Por ejemplo: laterales con percentil ≥80 en centros y ≥70 en duelos en el suelo.";
    $("#sc-results").innerHTML = ""; $("#sc-near-wrap").hidden = true;
    return;
  }
  const p = new URLSearchParams();
  if (st.pos.length) p.set("pos", st.pos.join(","));
  st.crit.forEach((c) => p.append("c", `${c.key}:${c.min}`));
  p.set("min_minutos", st.min); p.set("liga", state.scope); p.set("limit", 60);
  CTX_KEYS.forEach((k) => { const v = state.q.get(k); if (v) p.set(k, v); });
  const r = await api(`/api/scouting?${p}`);
  const nc = st.crit.length;
  $("#sc-title").textContent = nc
    ? `${r.total} ${r.total === 1 ? "jugador cumple" : "jugadores cumplen"} ${nc === 1 ? "la condición" : `las ${nc} condiciones`}`
    : `${r.total} jugadores`;
  $("#sc-sub").textContent = `${r.scope_label} · ${st.pos.join(", ") || "todas las posiciones"} · de ${r.searched} con minutos suficientes`
    + (r.context.active ? ` · solo partidos ${r.context.label}` : "")
    + (nc ? " · ordenados por la media de sus percentiles en las condiciones" : " · ordenados por minutos");
  $("#sc-results").innerHTML = r.results.map((x, i) => scRow(x, i, false)).join("")
    || `<p class="sc-empty">Nadie cumple todas las condiciones. Prueba a bajar algún percentil${r.near.length ? " o mira los que se quedan cerca" : ""}.</p>`;
  $("#sc-near-wrap").hidden = !r.near.length;
  $("#sc-near").innerHTML = r.near.map((x, i) => scRow(x, i, true)).join("");
  document.querySelectorAll("#view-scouting .sc-row").forEach((el) => el.addEventListener("click", () => {
    location.hash = `#/jugador/${el.dataset.id}${ctxQS()}`;
  }));
}

// ---------- tema claro / oscuro ----------
$("#theme-btn").addEventListener("click", () => {
  const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("fa-theme", next); } catch { /* sin almacenamiento: solo esta visita */ }
  route();                                  // redibuja los gráficos con los colores del tema
});

// ---------- arranque ----------
async function route() {
  const [h, qs] = location.hash.split("?");
  state.q = new URLSearchParams(qs || "");
  // Solo se vuelve arriba al cambiar de página; cambiar un filtro o una condición
  // (misma página, distinto ?...) mantiene la posición.
  const samePage = h === state.lastPath;
  state.lastPath = h;
  let m;
  if ((m = h.match(/#\/jugador\/(\d+)/))) { setView("player"); await loadPlayer(+m[1]); }
  else if ((m = h.match(/#\/jugadores\/(\w+)/))) { setView("role"); await loadRole(m[1]); }
  else if (h === "" || h === "#" || h.startsWith("#/jugadores")) { setView("players"); document.title = "Football Analytics"; await loadRoles(); }
  else if ((m = h.match(/#\/equipo\/([^/]+)\/(.+)/))) { setView("team"); await loadTeam(decodeURIComponent(m[2]), decodeURIComponent(m[1])); }
  else if ((m = h.match(/#\/partido\/(\d+)/))) { setView("match"); await loadMatch(+m[1]); }
  else if (h.startsWith("#/scouting")) { setView("scouting"); await loadScouting(); }
  else if ((m = h.match(/#\/comparar\/(\d*)\/?(\d*)/))) {
    setView("compare");
    cmp.a = m[1] ? +m[1] : null; cmp.b = m[2] ? +m[2] : null;
    await loadCompare();
  }
  if (!samePage) scrollTo({ top: 0 });
}
window.addEventListener("hashchange", route);

(async function init() {
  state.meta = await api("/api/meta");
  state.radarKeys = state.meta.templates;
  // Si la página y el servidor son de versiones distintas (servidor sin reiniciar
  // o página antigua en caché), se avisa en lugar de mostrar gráficos vacíos.
  const pageVersion = document.querySelector('meta[name="app-version"]')?.content;
  if (pageVersion && state.meta.version && pageVersion !== state.meta.version) {
    document.body.insertAdjacentHTML("afterbegin", `<div class="update-banner">Hay una versión nueva de la web.
      <button onclick="location.reload()">Recargar</button></div>`);
  }
  // competición de las listas: ligas y selecciones por separado (nunca mezcladas)
  const ligas = state.meta.leagues.filter((l) => l.endsWith("15/16"));
  const torneos = state.meta.leagues.filter((l) => !l.endsWith("15/16"));
  const og1 = document.createElement("optgroup"); og1.label = "Ligas 15/16";
  ligas.forEach((l) => og1.append(new Option(l, l)));
  og1.append(new Option("Las 4 ligas juntas", "ligas"));
  const og2 = document.createElement("optgroup"); og2.label = "Selecciones";
  torneos.forEach((l) => og2.append(new Option(l, l)));
  og2.append(new Option("Los 3 torneos juntos", "selecciones"));
  leagueFilter.append(og1, og2);
  if (![...state.meta.leagues, "ligas", "selecciones"].includes(state.scope)) state.scope = "LaLiga 15/16";
  leagueFilter.value = state.scope;
  state.meta.groups.forEach((g) => $("#rk-group").add(new Option(g, g)));
  state.meta.metrics.forEach((m) => $("#rk-metric").add(
    new Option(`${m.label.replace("*", "")}${m.unit === "%" ? "" : " por 90"}${m.label.endsWith("*") ? " (ajust. posesión)" : ""}${m.lower_is_better ? " (menos es mejor)" : ""}`, m.key)));
  route();   // sin ruta: selector de posición
})();
