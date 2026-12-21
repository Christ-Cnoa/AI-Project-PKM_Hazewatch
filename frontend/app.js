/* HazeWatch AI — dashboard frontend (Leaflet.js) */
const API = window.HAZEWATCH_API || ""; // same origin as the FastAPI server
const COLORS = ["#22d39a", "#ffd23f", "#ff7a1a", "#ff2d55"];
const NAMES = ["Rendah", "Sedang", "Tinggi", "Siaga Darurat"];
const DAYS_ID = ["Min", "Sen", "Sel", "Rab", "Kam", "Jum", "Sab"];
const FEAT_ICON = {
  temp_max: "🌡",
  rh_min: "💧",
  precip: "🌧",
  wind_max: "🌬",
  precip_7d: "☔",
  dry_days: "☀",
  hotspots_25km: "🔥",
};
const GRID_STEP = 0.6;
const MAX_ANIMATED_HOTSPOTS = 400;

let FEATURES = {};
let grids = {}; // day -> grid response
let currentDay = 0;
let hotspots = [];
let selected = null;
let playTimer = null;

const $ = (s) => document.querySelector(s);
const fmt = (v, d = 0) =>
  Number(v).toLocaleString("id-ID", {
    maximumFractionDigits: d,
    minimumFractionDigits: d,
  });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function api(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
function loading(on, text = "Memuat data…") {
  $("#loading-text").textContent = text;
  $("#loading").hidden = !on;
}
function dayDate(d) {
  const dt = new Date();
  dt.setDate(dt.getDate() + d);
  return dt;
}

/* Animated number */
function countUp(el, to, { dec = 0, suffix = "", dur = 900 } = {}) {
  const from = parseFloat(el.dataset.v || "0") || 0;
  el.dataset.v = to;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / dur);
    const e = 1 - Math.pow(1 - k, 3);
    el.textContent = fmt(from + (to - from) * e, dec) + suffix;
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* Clock */
function tick() {
  const t = new Date().toLocaleTimeString("id-ID", {
    timeZone: "Asia/Jakarta",
    hour12: false,
  });
  $("#clock").textContent = t.replace(/\./g, ":");
}
setInterval(tick, 1000);
tick();

/* ------------------------------------------------------------------ map */
const map = L.map("map", {
  zoomControl: true,
  minZoom: 5,
  zoomSnap: 0.25,
}).setView([-1.2, 113.5], 6);
L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution:
    "&copy; OpenStreetMap | Cuaca: Open-Meteo | Titik panas: NASA FIRMS",
  maxZoom: 13,
  className: "dark-tiles",
}).addTo(map);
map.createPane("heat").style.zIndex = 350;
map.getPane("heat").classList.add("leaflet-heat-pane");
map.createPane("labels").style.zIndex = 420;
map.getPane("labels").style.pointerEvents = "none";
map.zoomControl.setPosition("bottomright");

const heatRenderer = L.canvas({ pane: "heat", padding: 0.5 });
const heatLayer = L.layerGroup().addTo(map); // blurred glow
const hitLayer = L.layerGroup().addTo(map); // invisible cells for hover/click
const hotLayer = L.layerGroup().addTo(map);
let marker = null;

map.on("click", (e) => selectLocation(e.latlng.lat, e.latlng.lng));

/* Keep the heat glow smooth at every zoom: blur ~ half a grid cell in screen pixels */
function updateHeatBlur() {
  const c = map.getCenter();
  const a = map.latLngToContainerPoint([c.lat, c.lng]);
  const b = map.latLngToContainerPoint([c.lat, c.lng + GRID_STEP]);
  const px = Math.abs(b.x - a.x);
  map.getPane("heat").style.filter =
    `blur(${Math.max(8, Math.min(70, px * 0.45)).toFixed(0)}px) saturate(1.3)`;
}
map.on("zoomend", updateHeatBlur);

function cellBounds(c) {
  const h = GRID_STEP / 2;
  return [
    [c.lat - h, c.lon - h],
    [c.lat + h, c.lon + h],
  ];
}

function drawGrid() {
  heatLayer.clearLayers();
  hitLayer.clearLayers();
  const g = grids[currentDay];
  if (!g || !$("#tg-grid").checked) return;
  for (const c of g.cells) {
    L.rectangle(cellBounds(c), {
      renderer: heatRenderer,
      stroke: false,
      interactive: false,
      fillColor: c.color,
      fillOpacity: 0.35 + 0.5 * (c.risk_index / 100),
    }).addTo(heatLayer);
    const hit = L.rectangle(cellBounds(c), {
      stroke: false,
      fillOpacity: 0,
      fillColor: "#fff",
    });
    hit.on("mouseover", () =>
      hit.setStyle({
        stroke: true,
        color: "#ffffff",
        weight: 1,
        opacity: 0.6,
        dashArray: "3 3",
      }),
    );
    hit.on("mouseout", () => hit.setStyle({ stroke: false }));
    hit.bindTooltip(
      `<div class="tt-title" style="color:${c.color}">${c.name} · ${fmt(c.risk_index)}</div>` +
        `<div class="tt-row">${fmt(c.features.temp_max, 1)}°C · RH ${fmt(c.features.rh_min)}% · ${fmt(c.features.wind_max)} km/j</div>` +
        `<div class="tt-row">hujan 7h ${fmt(c.features.precip_7d, 1)} mm · 🔥 ${c.features.hotspots_25km}</div>`,
      { sticky: true, direction: "top", offset: [0, -8] },
    );
    hit.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      selectLocation(c.lat, c.lon);
    });
    hit.addTo(hitLayer);
  }
}

function updateHud() {
  const g = grids[currentDay];
  if (!g) return;
  const n = g.cells.length || 1;
  const high = g.cells.filter((c) => c.level >= 2).length;
  const avg = g.cells.reduce((s, c) => s + c.risk_index, 0) / n;
  const maxLvl = Math.max(...g.cells.map((c) => c.level));
  countUp($("#st-high"), (high / n) * 100, { suffix: "%" });
  countUp($("#st-avg"), avg, { dec: 1 });
  const m = $("#st-max");
  m.textContent = NAMES[maxLvl];
  m.style.color = COLORS[maxLvl];
  m.style.textShadow = `0 0 16px ${COLORS[maxLvl]}88`;
}

async function loadGrid(day) {
  if (!grids[day]) {
    const g = await api(`/api/risk-grid?day=${day}`);
    if (g.data_mode.weather === "demo" && (await loadGridsViaBrowser()))
      return grids[day];
    grids[day] = g;
  }
  return grids[day];
}

/* ---- Browser fallback: when the server is rate-limited by Open-Meteo (shared hosting IP),
   this visitor's browser downloads the weather and the server only runs the model. ---- */
const WX_URL = "https://api.open-meteo.com/v1/forecast";
const WX_TTL = 3 * 3600 * 1000;
let STATUS = null;
let browserGrids = null;

async function browserWeather(points) {
  const out = [];
  for (let i = 0; i < points.length; i += 100) {
    const part = points.slice(i, i + 100);
    const q = new URLSearchParams({
      latitude: part.map((p) => p[0].toFixed(3)).join(","),
      longitude: part.map((p) => p[1].toFixed(3)).join(","),
      ...STATUS.weather_query,
    });
    const r = await fetch(`${WX_URL}?${q}`);
    if (!r.ok) throw new Error(`Open-Meteo ${r.status} ${await r.text()}`);
    out.push(...[await r.json()].flat().map((d) => d.daily));
  }
  return out;
}

const postJSON = (path, body) =>
  api(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

async function gridWeatherCached() {
  const day = new Date(Date.now() + 7 * 3600e3).toISOString().slice(0, 10); // WIB date
  const key = "hazewatch-wx";
  try {
    const c = JSON.parse(localStorage.getItem(key));
    if (
      c &&
      c.day === day &&
      Date.now() - c.t < WX_TTL &&
      c.daily.length === STATUS.grid.length
    )
      return c.daily;
  } catch (e) {}
  const daily = await browserWeather(STATUS.grid);
  try {
    localStorage.setItem(key, JSON.stringify({ day, t: Date.now(), daily }));
  } catch (e) {}
  return daily;
}

function loadGridsViaBrowser() {
  if (!STATUS || STATUS.demo_forced) return Promise.resolve(false);
  // one shared attempt, so parallel day requests do not download the same weather 7 times
  browserGrids ??= (async () => {
    try {
      const daily = await gridWeatherCached();
      const res = await postJSON("/api/risk-grid/client", { daily });
      res.days.forEach((g) => (grids[g.day] = g));
      return true;
    } catch (e) {
      console.warn("Cuaca lewat browser gagal:", e);
      return false;
    }
  })();
  return browserGrids;
}

async function showDay(day) {
  currentDay = day;
  const dt = dayDate(day);
  $("#day-label").textContent =
    day === 0
      ? "Hari ini · " +
        dt.toLocaleDateString("id-ID", { day: "numeric", month: "short" })
      : `${DAYS_ID[dt.getDay()]}, ${dt.toLocaleDateString("id-ID", { day: "numeric", month: "short" })} · H+${day}`;
  document
    .querySelectorAll(".day")
    .forEach((b) => b.classList.toggle("active", +b.dataset.day === day));
  if (!grids[day]) loading(true, "Menghitung peta risiko…");
  try {
    await loadGrid(day);
    drawGrid();
    updateHud();
    renderSummary();
    setModeChip("#chip-weather", "Cuaca", grids[day].data_mode.weather);
  } catch (e) {
    console.error(e);
    loading(true, "Gagal memuat peta risiko");
    await sleep(2000);
  } finally {
    loading(false);
  }
}

function buildDays() {
  $("#days").innerHTML = Array.from({ length: 7 }, (_, d) => {
    const dt = dayDate(d);
    return `<button class="day" data-day="${d}"><b>${dt.getDate()}</b>${d === 0 ? "Kini" : DAYS_ID[dt.getDay()]}<span class="tick"></span></button>`;
  }).join("");
  document.querySelectorAll(".day").forEach((b) =>
    b.addEventListener("click", () => {
      stopPlay();
      showDay(+b.dataset.day);
    }),
  );
}

/* colour the small tick under each day with that day's worst level (after preload) */
function paintDayTicks() {
  document.querySelectorAll(".day").forEach((b) => {
    const g = grids[+b.dataset.day];
    if (!g) return;
    const lvl = Math.max(...g.cells.map((c) => c.level));
    const t = b.querySelector(".tick");
    t.style.background = COLORS[lvl];
    t.style.boxShadow = `0 0 6px ${COLORS[lvl]}`;
  });
}

async function preloadAll() {
  await Promise.all(
    Array.from({ length: 7 }, (_, d) => loadGrid(d).catch(() => null)),
  );
  paintDayTicks();
}

function stopPlay() {
  clearInterval(playTimer);
  playTimer = null;
  $("#play").classList.remove("playing");
}
$("#play").addEventListener("click", async () => {
  if (playTimer) return stopPlay();
  $("#play").classList.add("playing");
  await preloadAll();
  let d = currentDay;
  playTimer = setInterval(() => {
    d = (d + 1) % 7;
    showDay(d);
  }, 1300);
});

async function loadHotspots() {
  try {
    const d = await api("/api/hotspots?days=2");
    hotspots = d.hotspots;
    hotLayer.clearLayers();
    const animated = hotspots.length <= MAX_ANIMATED_HOTSPOTS;
    for (const h of hotspots) {
      const popup =
        `<div class="tt-title" style="color:#ff8a3d">🔥 Titik panas</div>` +
        `<div class="tt-row">${h.date} ${h.time ? h.time.padStart(4, "0").replace(/(\d\d)(\d\d)/, "$1:$2") + " UTC" : ""}</div>` +
        `<div class="tt-row">keyakinan ${h.confidence ?? "-"} · FRP ${h.frp ?? "-"} MW · ${h.satellite ?? "-"}</div>`;
      const m = animated
        ? L.marker([h.lat, h.lon], {
            keyboard: false,
            icon: L.divIcon({
              className: "",
              iconSize: [14, 14],
              html: `<div class="fire" style="--d:${(Math.random() * 2.2).toFixed(2)}s"></div>`,
            }),
          })
        : L.circleMarker([h.lat, h.lon], {
            radius: 3,
            stroke: false,
            fillColor: "#ff5a1a",
            fillOpacity: 0.9,
          });
      m.bindPopup(popup).addTo(hotLayer);
    }
    if (!$("#tg-hot").checked) map.removeLayer(hotLayer);
    countUp($("#st-hot"), d.count);
    setModeChip("#chip-firms", "FIRMS", d.mode);
    $("#hot-info").innerHTML =
      d.mode === "live"
        ? `<b style="color:#fff">${fmt(d.count)}</b> titik panas terdeteksi satelit (${d.source}) dalam ${d.days * 24} jam terakhir di Kalimantan.`
        : `<b style="color:#fff">${fmt(d.count)}</b> titik panas <b style="color:var(--r1)">DATA DEMO</b>. Isi <code>FIRMS_MAP_KEY</code> di file .env untuk memakai data satelit NASA FIRMS asli.`;
  } catch (e) {
    console.error(e);
  }
}

function setModeChip(sel, label, mode) {
  const el = $(sel);
  el.className = "chip " + (mode === "live" ? "live" : "demo");
  el.textContent = `${label} · ${mode === "live" ? "LIVE" : "DEMO"}`;
  el.title =
    mode === "live"
      ? "Data langsung dari API"
      : "API tidak tersedia — memakai data simulasi";
}

/* ------------------------------------------------------------------ gauge */
const ARC_LEN = Math.PI * 80;
function gaugeSVG(id) {
  return `<svg viewBox="0 0 200 122">
    <defs>
      <linearGradient id="gg-${id}" x1="0" x2="1">
        <stop offset="0" stop-color="${COLORS[0]}"/><stop offset=".38" stop-color="${COLORS[1]}"/>
        <stop offset=".7" stop-color="${COLORS[2]}"/><stop offset="1" stop-color="${COLORS[3]}"/>
      </linearGradient>
      <filter id="gl-${id}" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="3.5"/></filter>
    </defs>
    <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="rgba(255,255,255,.07)" stroke-width="12" stroke-linecap="round"/>
    ${Array.from({ length: 11 }, (_, i) => {
      const a = Math.PI * (1 - i / 10),
        r1 = 64,
        r2 = i % 5 === 0 ? 56 : 60;
      return `<line x1="${100 + r1 * Math.cos(a)}" y1="${100 - r1 * Math.sin(a)}" x2="${100 + r2 * Math.cos(a)}" y2="${100 - r2 * Math.sin(a)}" stroke="rgba(255,255,255,.25)" stroke-width="1.2"/>`;
    }).join("")}
    <path class="arc-fill" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#gg-${id})" stroke-width="12" stroke-linecap="round" filter="url(#gl-${id})" opacity=".7"
      stroke-dasharray="${ARC_LEN}" stroke-dashoffset="${ARC_LEN}"/>
    <path class="arc-fill" d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#gg-${id})" stroke-width="12" stroke-linecap="round"
      stroke-dasharray="${ARC_LEN}" stroke-dashoffset="${ARC_LEN}"/>
    <g class="needle" style="transform: rotate(-90deg)">
      <circle cx="100" cy="20" r="9" fill="#fff" opacity=".18"/>
      <circle cx="100" cy="20" r="5.5" fill="#fff" style="filter:drop-shadow(0 0 4px #fff)"/>
    </g>
    <text class="gauge-num" x="100" y="94" text-anchor="middle">0</text>
    <text class="gauge-sub" x="100" y="117" text-anchor="middle">INDEKS RISIKO</text>
  </svg>`;
}
function setGauge(el, index) {
  if (!el.firstChild) el.innerHTML = gaugeSVG(el.id);
  el.querySelectorAll(".arc-fill").forEach(
    (p) => (p.style.strokeDashoffset = ARC_LEN * (1 - index / 100)),
  );
  el.querySelector(".needle").style.transform =
    `rotate(${-90 + (180 * index) / 100}deg)`;
  const num = el.querySelector(".gauge-num");
  const from = parseFloat(num.dataset.v || "0");
  num.dataset.v = index;
  const t0 = performance.now();
  const step = (t) => {
    const k = Math.min(1, (t - t0) / 1000),
      e = 1 - Math.pow(1 - k, 3);
    num.textContent = Math.round(from + (index - from) * e);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
function setRiskCard(card, level) {
  card.style.setProperty("--c", COLORS[level]);
  card.classList.toggle("lvl3", level === 3);
}

/* ------------------------------------------------------------------ location */
const targetIcon = L.divIcon({
  className: "",
  html: '<div class="target"><i></i><i></i><b></b></div>',
  iconSize: [44, 44],
});

async function selectLocation(lat, lon, fly = false) {
  selected = { lat, lon };
  switchTab("lokasi");
  if (marker) marker.setLatLng([lat, lon]);
  else
    marker = L.marker([lat, lon], {
      icon: targetIcon,
      interactive: false,
    }).addTo(map);
  if (fly) map.flyTo([lat, lon], 8, { duration: 1.2 });
  $("#loc-empty").hidden = true;
  $("#loc-result").hidden = false;
  $("#risk-name").textContent = "Memindai…";
  $("#risk-conf").textContent = "Open-Meteo + NASA FIRMS";
  try {
    let d = await api(
      `/api/predict?lat=${lat.toFixed(4)}&lon=${lon.toFixed(4)}`,
    );
    if (d.data_mode.weather === "demo" && STATUS && !STATUS.demo_forced) {
      try {
        const [daily] = await browserWeather([[lat, lon]]);
        d = await postJSON("/api/predict/client", { lat, lon, daily });
      } catch (e) {
        console.warn("Cuaca lewat browser gagal:", e);
      }
    }
    renderLocation(d);
  } catch (e) {
    $("#risk-name").textContent = "Gagal";
    $("#risk-conf").textContent = e.message;
  }
}

function renderLocation(d) {
  const t = d.today;
  $("#loc-coords").textContent =
    `${fmt(d.location.lat, 3)}°, ${fmt(d.location.lon, 3)}°`;
  $("#loc-warn").textContent = d.location.in_kalimantan
    ? ""
    : "⚠ Di luar Kalimantan — model dilatih untuk Kalimantan.";
  setRiskCard($("#gauge-card"), t.level);
  setGauge($("#gauge"), t.risk_index);
  $("#risk-name").textContent = t.name;
  $("#risk-conf").textContent = `keyakinan ${fmt(t.confidence * 100)}%`;
  $("#proba").innerHTML = probaBars(t.probabilities);
  growBars("#proba");

  $("#feat").innerHTML = Object.entries(t.features)
    .map(([k, v]) => {
      const info = FEATURES[k] || { label: k, unit: "" };
      const dec = ["temp_max", "precip", "precip_7d", "wind_max"].includes(k)
        ? 1
        : 0;
      return `<div class="feat ${k === "hotspots_25km" ? "wide" : ""}"><span class="ic">${FEAT_ICON[k] || ""}</span>
      <div><div class="k">${info.label}</div><div class="v">${fmt(v, dec)}<small>${info.unit}</small></div></div></div>`;
    })
    .join("");

  $("#forecast").innerHTML = d.forecast
    .map((f, i) => {
      const dt = new Date(f.date + "T00:00:00");
      return `<div class="fc-col" title="${f.name} · ${fmt(f.features.temp_max, 1)}°C · hujan ${fmt(f.features.precip, 1)} mm">
      <div class="fc-val">${fmt(f.risk_index)}</div>
      <div class="fc-track"><div class="fc-bar" data-h="${Math.max(4, f.risk_index)}%"
        style="height:0;background:linear-gradient(180deg, ${f.color}, ${f.color}33);box-shadow:0 0 14px ${f.color}66"></div></div>
      <div class="fc-day">${i === 0 ? "Kini" : DAYS_ID[dt.getDay()]}<small>${dt.getDate()}/${dt.getMonth() + 1}</small></div></div>`;
    })
    .join("");
  document.querySelectorAll(".fc-bar").forEach((b, i) => {
    b.style.transitionDelay = `${i * 60}ms`;
    void b.offsetHeight; // commit height:0 so the bar grows
    b.style.height = b.dataset.h;
  });

  const worst = d.forecast.reduce(
    (a, b) => (b.level > a.level ? b : a),
    d.forecast[0],
  );
  const adv = $("#advice");
  adv.style.setProperty("--c", t.color);
  adv.innerHTML = advice(t.level, worst, d);
}

function growBars(sel) {
  document.querySelectorAll(`${sel} .bar > div`).forEach((b) => {
    void b.offsetWidth;
    b.style.width = b.dataset.w;
  });
}

function probaBars(p) {
  return NAMES.map((n, i) => {
    const v = p[n] ?? 0;
    return `<div class="bar-row"><span>${n}</span><div class="bar"><div data-w="${v * 100}%" style="width:0;background:${COLORS[i]};box-shadow:0 0 10px ${COLORS[i]}"></div></div><span class="pct">${fmt(v * 100)}%</span></div>`;
  }).join("");
}

function advice(level, worst, d) {
  const hs = d.today.features.hotspots_25km;
  const msgs = [
    "Kondisi relatif aman. Lahan gambut masih cukup basah. Tetap pantau perkembangan cuaca.",
    "Waspada. Gambut mulai mengering. Hindari pembakaran lahan dan periksa sumber air (sekat kanal, embung).",
    "Risiko tinggi. Gambut kering dan mudah terbakar. Larang pembakaran, siagakan regu pemadam (MPA/Manggala Agni) dan lakukan patroli.",
    "SIAGA DARURAT. Potensi kebakaran besar dan kabut asap. Kerahkan patroli & pemadaman dini, koordinasi dengan BPBD, siapkan masker untuk warga.",
  ];
  let s = `<b>Rekomendasi</b><br>${msgs[level]}`;
  if (hs > 0)
    s += `<br>🔥 <b>${hs}</b> titik panas terdeteksi satelit dalam radius 25 km (48 jam terakhir).`;
  if (worst.level > level)
    s += `<br>📈 Risiko diprakirakan naik ke <b>${worst.name}</b> pada ${worst.date}.`;
  return s;
}

/* ------------------------------------------------------------------ summary */
function donutSVG(s, total) {
  const r = 52,
    C = 2 * Math.PI * r;
  let off = 0;
  const segs = NAMES.map((n, i) => {
    const len = ((s[n] ?? 0) / total) * C;
    const seg = `<circle cx="70" cy="70" r="${r}" fill="none" stroke="${COLORS[i]}" stroke-width="14"
      stroke-dasharray="${Math.max(0, len - 2)} ${C}" stroke-dashoffset="${-off}" transform="rotate(-90 70 70)"
      style="filter:drop-shadow(0 0 5px ${COLORS[i]}88)"/>`;
    off += len;
    return len > 0 ? seg : "";
  }).join("");
  const high = (((s[NAMES[2]] ?? 0) + (s[NAMES[3]] ?? 0)) / total) * 100;
  return `<svg viewBox="0 0 140 140"><circle cx="70" cy="70" r="${r}" fill="none" stroke="rgba(255,255,255,.05)" stroke-width="14"/>${segs}
    <text class="donut-center" x="70" y="74" text-anchor="middle">${fmt(high)}%</text>
    <text class="donut-sub" x="70" y="92" text-anchor="middle">≥ TINGGI</text></svg>`;
}

function renderSummary() {
  const g = grids[currentDay];
  if (!g) return;
  const s = g.summary;
  const total = Object.values(s).reduce((a, b) => a + b, 0) || 1;
  $("#sum-date").textContent = g.date || "";
  $("#donut").innerHTML = donutSVG(s, total);
  $("#sum-cards").innerHTML = NAMES.map(
    (n, i) =>
      `<div class="sum-item"><i style="background:${COLORS[i]};color:${COLORS[i]}"></i>${n}<span class="n">${s[n] ?? 0}</span><span class="p">${fmt(((s[n] ?? 0) / total) * 100)}%</span></div>`,
  ).join("");
  const top = [...g.cells]
    .sort((a, b) => b.risk_index - a.risk_index)
    .slice(0, 8);
  $("#top-list").innerHTML = top
    .map(
      (c) =>
        `<li data-lat="${c.lat}" data-lon="${c.lon}"><span class="coords">${fmt(c.lat, 2)}°, ${fmt(c.lon, 2)}°</span>
     <span class="pill" style="background:${c.color}22;color:${c.color};border:1px solid ${c.color}66">${c.name} · ${fmt(c.risk_index)}</span></li>`,
    )
    .join("");
  document
    .querySelectorAll("#top-list li")
    .forEach((li) =>
      li.addEventListener("click", () =>
        selectLocation(+li.dataset.lat, +li.dataset.lon, true),
      ),
    );
}

/* ------------------------------------------------------------------ simulation */
const SIM_FIELDS = [
  ["temp_max", "🌡 Suhu maksimum", 25, 40, 0.5, "°C"],
  ["rh_min", "💧 Kelembapan minimum", 20, 100, 1, "%"],
  ["precip", "🌧 Curah hujan hari ini", 0, 60, 0.5, "mm"],
  ["wind_max", "🌬 Kecepatan angin maks", 0, 45, 1, "km/j"],
  ["precip_7d", "☔ Akumulasi hujan 7 hari", 0, 250, 1, "mm"],
  ["dry_days", "☀ Hari kering berturut-turut", 0, 60, 1, "hari"],
  ["hotspots_25km", "🔥 Titik panas radius 25 km", 0, 60, 1, "titik"],
];
const PRESETS = {
  wet: {
    temp_max: 30,
    rh_min: 78,
    precip: 12,
    wind_max: 12,
    precip_7d: 95,
    dry_days: 0,
    hotspots_25km: 0,
  },
  normal: {
    temp_max: 33,
    rh_min: 58,
    precip: 0,
    wind_max: 18,
    precip_7d: 14,
    dry_days: 5,
    hotspots_25km: 2,
  },
  elnino: {
    temp_max: 35.5,
    rh_min: 42,
    precip: 0,
    wind_max: 24,
    precip_7d: 1,
    dry_days: 28,
    hotspots_25km: 18,
  },
};

function buildSim() {
  $("#sim-form").innerHTML = SIM_FIELDS.map(
    ([k, label, min, max, step, unit]) =>
      `<label><div class="row"><span>${label}</span><b><span id="sv-${k}"></span> ${unit}</b></div>
     <input type="range" name="${k}" min="${min}" max="${max}" step="${step}" /></label>`,
  ).join("");
  setSim(PRESETS.normal);
  let timer;
  $("#sim-form").addEventListener("input", () => {
    updateSimLabels();
    clearTimeout(timer);
    timer = setTimeout(runSim, 120);
  });
  document
    .querySelectorAll("[data-preset]")
    .forEach((b) =>
      b.addEventListener("click", () => setSim(PRESETS[b.dataset.preset])),
    );
}
function setSim(v) {
  for (const [k] of SIM_FIELDS) $(`#sim-form [name=${k}]`).value = v[k];
  updateSimLabels();
  runSim();
}
function updateSimLabels() {
  for (const [k] of SIM_FIELDS) {
    const inp = $(`#sim-form [name=${k}]`);
    $(`#sv-${k}`).textContent = inp.value;
    const pct = ((inp.value - inp.min) / (inp.max - inp.min)) * 100;
    inp.style.background = `linear-gradient(90deg, var(--accent) ${pct}%, #232b38 ${pct}%)`;
  }
}
async function runSim() {
  const body = {};
  for (const [k] of SIM_FIELDS)
    body[k] = Number($(`#sim-form [name=${k}]`).value);
  try {
    const r = await api("/api/predict/manual", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    setRiskCard($("#sim-card"), r.level);
    setGauge($("#sim-gauge"), r.risk_index);
    $("#sim-name").textContent = r.name;
    $("#sim-conf").textContent = `keyakinan ${fmt(r.confidence * 100)}%`;
    $("#sim-proba").innerHTML = probaBars(r.probabilities);
    growBars("#sim-proba");
  } catch (e) {
    $("#sim-name").textContent = "Gagal";
    $("#sim-conf").textContent = e.message;
  }
}

/* ------------------------------------------------------------------ model tab */
async function renderModel() {
  const m = await api("/api/model");
  const fi = m.feature_importance || [];
  const maxI = Math.max(...fi.map((f) => f.importance), 0.01);
  const cm = m.confusion_matrix || [];
  const cmMax = Math.max(...cm.flat(), 1);
  const short = (n) => n.replace("Siaga Darurat", "Siaga");
  $("#model-info").innerHTML = `
    <div class="metric-row">
      <div class="metric"><div class="n glow">${fmt(m.accuracy * 100, 1)}%</div><div class="t">Akurasi data uji</div></div>
      <div class="metric"><div class="n">${fmt(m.f1_macro * 100, 1)}%</div><div class="t">F1-score makro</div></div>
      <div class="metric"><div class="n">${fmt(m.train_size)}</div><div class="t">Data latih · 80%</div></div>
      <div class="metric"><div class="n">${fmt(m.test_size)}</div><div class="t">Data uji · 20%</div></div>
    </div>
    <h3>Feature importance</h3>
    <div class="bars">${fi
      .map(
        (
          f,
        ) => `<div class="bar-row"><span>${FEAT_ICON[f.feature] || ""} ${(FEATURES[f.feature] || {}).label || f.feature}</span>
      <div class="bar"><div style="width:${(f.importance / maxI) * 100}%;background:linear-gradient(90deg,#1aa6c4,var(--cyan));box-shadow:0 0 10px rgba(56,225,255,.5)"></div></div>
      <span class="pct">${fmt(f.importance * 100, 1)}%</span></div>`,
      )
      .join("")}</div>
    <h3>Confusion matrix</h3>
    <div class="cm">
      <div class="h">aktual ↓</div>${NAMES.map((n) => `<div class="h">${short(n)}</div>`).join("")}
      ${cm
        .map(
          (row, i) =>
            `<div class="h" style="text-align:left;color:${COLORS[i]}">${short(NAMES[i])}</div>${row
              .map((v, j) => {
                const a = v / cmMax,
                  col = i === j ? "56,225,255" : "255,45,85";
                return `<div style="background:rgba(${col},${(0.06 + a * 0.55).toFixed(2)});${i === j ? "font-weight:700;color:#fff" : "color:var(--muted)"}">${v}</div>`;
              })
              .join("")}`,
        )
        .join("")}
    </div>
    <h3>Detail</h3>
    <p class="small muted mono" style="font-size:11px">${m.model}<br>dataset: ${m.dataset} · ${fmt(m.rows_used)} baris<br>scikit-learn ${m.sklearn_version} · ${m.trained_at}</p>
    ${
      m.synthetic
        ? `<div class="warn-box"><b>Catatan:</b> model ini dilatih dengan data sintetis (simulasi iklim Kalimantan).
      Untuk hasil penelitian, bangun dataset asli dengan <code>python -m ml.build_real_dataset</code> lalu latih ulang dengan <code>python -m ml.train_model</code>.</div>`
        : ""
    }`;
}

/* ------------------------------------------------------------------ ui wiring */
function moveInk() {
  const a = $(".tab.active"),
    ink = $("#tab-ink");
  ink.style.left = a.offsetLeft + 10 + "px";
  ink.style.width = a.offsetWidth - 20 + "px";
}
function switchTab(name) {
  document
    .querySelectorAll(".tab")
    .forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  document
    .querySelectorAll(".tab-body")
    .forEach((b) => b.classList.toggle("active", b.id === "tab-" + name));
  moveInk();
}
document
  .querySelectorAll(".tab")
  .forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));
window.addEventListener("resize", moveInk);
document
  .querySelectorAll(".quick button")
  .forEach((b) =>
    b.addEventListener("click", () =>
      selectLocation(+b.dataset.lat, +b.dataset.lon, true),
    ),
  );
$("#loc-refresh").addEventListener(
  "click",
  () => selected && selectLocation(selected.lat, selected.lon),
);
$("#tg-grid").addEventListener("change", drawGrid);
$("#tg-hot").addEventListener("change", (e) =>
  e.target.checked ? hotLayer.addTo(map) : map.removeLayer(hotLayer),
);

(async function init() {
  moveInk();
  buildDays();
  try {
    const st = await api("/api/status");
    STATUS = st;
    FEATURES = st.features;
    const m = st.model;
    $("#chip-model").textContent =
      `RF · ${fmt(m.accuracy * 100, 1)}%${m.synthetic_training_data ? " · sintetis" : ""}`;
    const ring = st.kalimantan_outline;
    L.polygon(ring, {
      color: "#38e1ff",
      weight: 6,
      opacity: 0.12,
      fill: false,
      interactive: false,
    }).addTo(map);
    const outline = L.polygon(ring, {
      color: "#38e1ff",
      weight: 1.2,
      opacity: 0.7,
      dashArray: "2 5",
      fill: false,
      interactive: false,
    }).addTo(map);
    map.fitBounds(outline.getBounds(), { padding: [30, 30] });
    updateHeatBlur();
  } catch (e) {
    loading(
      true,
      "Server backend tidak dapat dihubungi. Jalankan: uvicorn backend.main:app",
    );
    return;
  }
  buildSim();
  renderModel();
  await Promise.all([showDay(0), loadHotspots()]);
  preloadAll();
  // Deep links: ?lat=-2.2&lon=113.9 selects a location, ?tab=model opens a tab, ?day=3 picks a forecast day
  const q = new URLSearchParams(location.search);
  if (q.has("day")) showDay(Math.min(6, Math.max(0, +q.get("day"))));
  if (q.has("lat") && q.has("lon"))
    selectLocation(+q.get("lat"), +q.get("lon"), true);
  if (q.has("tab")) switchTab(q.get("tab"));
})();
