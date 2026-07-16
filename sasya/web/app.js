/* ============================================================================
   Sasya dashboard logic. Same-origin calls to the FastAPI backend.
   Endpoints: /health /catalog /scan/status /scan /advisory /ndvi/tile /chat
              /outcomes /retrain
   ============================================================================ */
// API base: same-origin by default (FastAPI serves the UI at /ui). When the dashboard
// is hosted separately from the backend (e.g. static frontend on Vercel), set
// window.SASYA_API_BASE in config.js to the deployed backend URL.
const API = ((typeof window !== "undefined" && window.SASYA_API_BASE) || "").replace(/\/+$/, "");
let ndviChart = null, riskRadar = null, econChart = null, map = null, marker = null, ndviLayer = null, ndviLegend = null;
let lastSub = null, lastEcon = null;
let catalogCache = [], leafFile = null, lastField = null;
let chatSession = null, chatBusy = false, chatHistory = [];

const $ = (id) => document.getElementById(id);
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const escapeHtml = (s) => { const d = document.createElement("div"); d.textContent = s == null ? "" : s; return d.innerHTML; };

/* Markdown-lite for bot replies. XSS-safe: HTML is escaped FIRST, then only a
   fixed set of tags is added. Supports bold, italic, inline code, headings and
   bullet/numbered lists. */
function mdInline(s) {
  return s
    .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>");
}
function renderMarkdown(text) {
  const lines = escapeHtml(text).split(/\r?\n/);
  let html = "", listType = null, buf = [];
  const flushPara = () => { if (buf.length) { html += "<p>" + mdInline(buf.join(" ")) + "</p>"; buf = []; } };
  const closeList = () => { if (listType) { html += "</" + listType + ">"; listType = null; } };
  for (const raw of lines) {
    const line = raw.trim();
    const head = line.match(/^#{1,6}\s+(.*)/);
    const bullet = line.match(/^[-*•]\s+(.*)/);
    const num = line.match(/^\d+[.)]\s+(.*)/);
    if (head) { flushPara(); closeList(); html += "<p><strong>" + mdInline(head[1]) + "</strong></p>"; }
    else if (bullet) { flushPara(); if (listType !== "ul") { closeList(); html += "<ul>"; listType = "ul"; } html += "<li>" + mdInline(bullet[1]) + "</li>"; }
    else if (num) { flushPara(); if (listType !== "ol") { closeList(); html += "<ol>"; listType = "ol"; } html += "<li>" + mdInline(num[1]) + "</li>"; }
    else if (line === "") { flushPara(); closeList(); }
    else { closeList(); buf.push(line); }
  }
  flushPara(); closeList();
  return html || mdInline(escapeHtml(text));
}

/* read an HSL token triplet from CSS and return a usable color string */
function tok(name, alpha) {
  const raw = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return alpha == null ? `hsl(${raw})` : `hsl(${raw} / ${alpha})`;
}
function barColor(v) { return v >= 66 ? tok("--data-bad") : v >= 33 ? tok("--data-warn") : tok("--data-good"); }

function toast(msg) {
  let t = document.querySelector(".toast");
  if (!t) { t = document.createElement("div"); t.className = "toast"; document.body.appendChild(t); }
  t.textContent = msg; t.classList.add("show");
  clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove("show"), 2800);
}

/* top loading bar + inline button spinner + number count-up */
function loadBar(on) { const b = $("loadBar"); if (b) b.classList.toggle("active", on); }
function btnSpin(btn, text) { btn.dataset.html = btn.innerHTML; btn.innerHTML = '<span class="spin"></span>' + text; btn.disabled = true; }
function btnRestore(btn) { if (btn.dataset.html != null) { btn.innerHTML = btn.dataset.html; delete btn.dataset.html; } btn.disabled = false; }
function countUp(el, to, dur, dec) {
  if (!el) return;
  dec = dec || 0;
  const reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) { el.textContent = dec ? to.toFixed(dec) : Math.round(to); return; }
  const from = parseFloat(el.textContent) || 0, start = performance.now(); dur = dur || 1000;
  (function step(now) {
    const p = Math.min(1, (now - start) / dur), e = 1 - Math.pow(1 - p, 3);
    const val = from + (to - from) * e;
    el.textContent = dec ? val.toFixed(dec) : Math.round(val);
    if (p < 1) requestAnimationFrame(step);
  })(performance.now());
}
function animateKpis() {
  document.querySelectorAll(".dash-kpis [data-count]").forEach((el) =>
    countUp(el, parseFloat(el.dataset.count), 1200, parseInt(el.dataset.dec || "0", 10)));
}

async function api(path, opts) {
  const res = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...opts });
  if (!res.ok) throw new Error(`${res.status}: ${await res.text()}`);
  return res.json();
}

/* ---------- init ---------- */
async function init() {
  bindTheme();
  initMap();
  try {
    const h = await api("/health");
    $("apiStatus").className = "app-status is-online";
    $("apiStatus").innerHTML = `<span class="live-dot"></span> online · ${h.products_loaded} products`;
    const kp = $("kpiProducts"); if (kp && h.products_loaded) kp.dataset.count = h.products_loaded;
  } catch (e) {
    $("apiStatus").className = "app-status is-offline";
    $("apiStatus").innerHTML = `<span class="live-dot"></span> offline`;
  }
  await loadCatalog();
  bindEvents();
  restoreChat();
  entrancePanels();
  animateKpis();
}

/* Progressive-enhancement entrance: WAAPI with fill:'none' means the panel's
   resting style (fully visible) always wins. If motion is disabled or the
   animation is throttled, panels simply show, never hide. */
function entrancePanels() {
  if (!document.documentElement.classList.contains("gsap-ready")) return;
  if (typeof Element.prototype.animate !== "function") return;
  const panels = document.querySelectorAll(".d-reveal");
  if (!("IntersectionObserver" in window)) return;
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e, i) => {
      if (!e.isIntersecting) return;
      io.unobserve(e.target);
      e.target.animate(
        [{ opacity: 0, transform: "translateY(16px)" }, { opacity: 1, transform: "none" }],
        { duration: 550, easing: "cubic-bezier(.16,1,.3,1)", fill: "none" }
      );
    });
  }, { threshold: 0.06 });
  panels.forEach((p) => io.observe(p));
}

function bindTheme() {
  const t = $("themeToggle");
  if (!t) return;
  t.addEventListener("click", () => {
    const root = document.documentElement;
    const next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
    root.setAttribute("data-theme", next);
    try { localStorage.setItem("sasya-theme", next); } catch (e) {}
    // re-theme the charts if present
    if (ndviChart) { recolorChart(); ndviChart.update(); }
    if (lastSub) drawRiskRadar(lastSub);
    if (lastEcon) drawEconChart(lastEcon);
  });
}

async function loadCatalog() {
  const data = await api("/catalog");
  catalogCache = data.products;
  const crops = [...new Set(data.products.flatMap((p) => p.suitable_crops))].sort();
  $("crop").innerHTML = crops.map((c) => `<option value="${c}">${cap(c)}</option>`).join("");
  $("crop").value = crops.includes("rice") ? "rice" : crops[0];
  $("oProduct").innerHTML = data.products.map((p) => `<option value="${p.product_id}">${p.name}</option>`).join("");
}

/* ---------- map ---------- */
function initMap() {
  map = L.map("map", { zoomControl: true }).setView([30.9, 75.85], 6);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 18, attribution: "© OpenStreetMap" }).addTo(map);
  marker = L.marker([30.9, 75.85], { draggable: true }).addTo(map);
  marker.on("dragend", () => { const ll = marker.getLatLng(); $("lat").value = ll.lat.toFixed(4); $("lon").value = ll.lng.toFixed(4); });
  map.on("click", (e) => { marker.setLatLng(e.latlng); $("lat").value = e.latlng.lat.toFixed(4); $("lon").value = e.latlng.lng.toFixed(4); });
  setTimeout(() => map.invalidateSize(), 300);
}

async function loadNdviTile(lat, lon) {
  try {
    const t = await api(`/ndvi/tile?lat=${lat}&lon=${lon}`);
    if (!t.available) return;
    if (ndviLayer) map.removeLayer(ndviLayer);
    ndviLayer = L.tileLayer(t.tile_url, { opacity: 0.72, attribution: "Sentinel-2 NDVI · GEE" }).addTo(map);
    map.setView([lat, lon], 13);
    if (!ndviLegend) {
      ndviLegend = L.control({ position: "bottomright" });
      ndviLegend.onAdd = function () {
        const div = L.DomUtil.create("div", "ndvi-legend");
        div.innerHTML = '<b>NDVI</b><div class="grad"></div><div class="lbls"><span>low</span><span>high</span></div>';
        return div;
      };
      ndviLegend.addTo(map);
    }
    toast("Live Sentinel-2 NDVI overlay loaded");
  } catch (e) { /* tiles are a bonus layer */ }
}

/* ---------- events ---------- */
function bindEvents() {
  $("analyzeBtn").addEventListener("click", analyse);
  $("logBtn").addEventListener("click", logOutcome);
  $("retrainBtn").addEventListener("click", retrain);
  $("seedBtn").addEventListener("click", seedDemo);
  $("scanBtn").addEventListener("click", scanLeaf);
  $("leafFile").addEventListener("change", onLeafSelected);
  initScan();
  $("chatToggle").addEventListener("click", () => toggleChat());
  $("chatClose").addEventListener("click", () => toggleChat(false));
  $("chatClear").addEventListener("click", clearChat);
  $("chatSend").addEventListener("click", sendChat);
  $("chatText").addEventListener("keydown", (e) => { if (e.key === "Enter") sendChat(); });
  $("chatText").addEventListener("input", updateSendState);
  wireSuggest();
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleChat(false); });
}

/* ---------- leaf scan ---------- */
async function initScan() {
  try {
    const s = await api("/scan/status");
    const badge = $("scanBadge");
    if (s.disease_cv_available) {
      const nice = s.backend === "efficientnet_b4" ? "EfficientNet-B4" : (s.backend || "model");
      badge.className = "badge badge-learned"; badge.textContent = nice + " ready";
    } else {
      badge.className = "badge badge-prior"; badge.textContent = "not enabled";
      $("fileLabel").textContent = "Disease CV disabled on this deployment";
    }
  } catch (e) { /* ignore */ }
}

function onLeafSelected(e) {
  leafFile = e.target.files[0];
  if (!leafFile) return;
  $("fileLabel").textContent = leafFile.name;
  const prev = $("leafPreview");
  prev.src = URL.createObjectURL(leafFile);
  prev.classList.remove("hidden");
  $("scanBtn").disabled = false;
}

async function scanLeaf() {
  if (!leafFile) return;
  const btn = $("scanBtn"); btnSpin(btn, "Detecting"); loadBar(true);
  try {
    const fd = new FormData();
    fd.append("file", leafFile);
    fd.append("crop", $("crop").value);
    fd.append("region", $("region").value);
    fd.append("growth_stage", $("stage").value);
    const res = await fetch(API + "/scan", { method: "POST", body: fd });
    const data = await res.json();
    if (data.available === false) { $("scanResult").innerHTML = `<div class="empty">${escapeHtml(data.message)}</div>`; return; }
    if (data.error) { $("scanResult").innerHTML = `<div class="empty">${escapeHtml(data.error)}</div>`; return; }
    renderScan(data);
    if (data.recommendations) renderRecs(data.recommendations);
    toast("Disease detected: " + data.disease);
  } catch (e) { toast("Scan error: " + e.message); }
  finally { btnRestore(btn); loadBar(false); }
}

function renderScan(d) {
  const cls = d.is_healthy ? "healthy" : "diseased";
  const top = (d.top_predictions || []).map(
    (t) => `<div style="font-size:12px;color:hsl(var(--muted-foreground));margin-top:3px">${escapeHtml(t.class.replace(/_/g, " "))} · ${(t.prob * 100).toFixed(1)}%</div>`).join("");
  const heatmap = d.heatmap_base64
    ? `<div class="heatwrap"><img class="heatmap" src="${d.heatmap_base64}" alt="Grad-CAM heatmap of the scanned leaf"/><div class="heatcap">Grad-CAM: brighter regions are what the model used to decide.</div></div>`
    : "";
  const barCol = d.is_healthy ? tok("--data-good") : tok("--data-bad");
  const chips = d.detected_problems.length
    ? d.detected_problems.map((p) => `<span class="chip chip-primary">${escapeHtml(p.replace(/_/g, " "))}</span>`).join("")
    : `<span class="chip" style="color:hsl(var(--data-good))">healthy</span>`;
  $("scanResult").innerHTML = `
    <div class="scanverdict ${cls}">
      <div class="dcrop">${escapeHtml(d.crop)}</div>
      <div class="dname">${escapeHtml(d.disease)}</div>
      <div class="conf">confidence
        <div class="bar"><span style="width:${d.confidence * 100}%;background:${barCol}"></span></div>
        ${(d.confidence * 100).toFixed(0)}%</div>
      <div class="chips">${chips}</div>
      ${heatmap}
      <div style="margin-top:10px">${top}</div>
    </div>`;
}

/* ---------- analyse (Track 1 + 2 + advisory + economics) ---------- */
async function analyse() {
  const btn = $("analyzeBtn"); btnSpin(btn, "Analysing"); loadBar(true);
  markStep(2);
  try {
    const body = {
      lat: parseFloat($("lat").value), lon: parseFloat($("lon").value),
      crop: $("crop").value, region: $("region").value,
      growth_stage: $("stage").value, language: $("language").value,
    };
    const data = await api("/advisory", { method: "POST", body: JSON.stringify(body) });
    renderRisk(data.risk);
    renderRecs(data.recommendations); markStep(3);
    renderAdvisory(data.advisory);
    renderEconomics(data.economics); markStep(4); markStep(5);
    lastField = { lat: body.lat, lon: body.lon, crop: body.crop, region: body.region };
    updateChatContext();
    loadNdviTile(body.lat, body.lon);
    toast("Analysis complete");
  } catch (e) { toast("Error: " + e.message); }
  finally { btnRestore(btn); loadBar(false); }
}

function markStep(n) {
  document.querySelectorAll(".wstep").forEach((s, i) => s.classList.toggle("active", i < n));
}

function renderRisk(r) {
  $("riskEmpty").classList.add("hidden");
  $("riskContent").classList.remove("hidden");
  const score = r.composite_risk_score;
  countUp($("riskScore"), Math.round(score), 1100);
  const g = $("riskGauge");
  g.style.setProperty("--p", score);
  g.style.setProperty("--gcolor", barColor(score));
  const band = $("riskBand");
  band.textContent = r.risk_band; band.className = "gaugeband band-" + r.risk_band;

  const sub = r.sub_scores;
  $("subScores").innerHTML = Object.entries(sub).map(([k, v]) => `
    <div class="subscore">
      <div class="lbl"><span>${k.replace(/_/g, " ")}</span><b>${v.score}</b></div>
      <div class="track"><span class="fill" style="width:0;background:${barColor(v.score)}" data-w="${v.score}"></span></div>
    </div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll("#subScores .fill").forEach(f => f.style.width = f.dataset.w + "%"));
  lastSub = sub; drawRiskRadar(sub);

  $("warnings").innerHTML = (r.early_warnings || []).map((w) => `<li>${escapeHtml(w)}</li>`).join("");
  $("problemChips").innerHTML = r.detected_problems.length
    ? r.detected_problems.map((p) => `<span class="chip chip-primary">${escapeHtml(p.replace(/_/g, " "))}</span>`).join("")
    : `<span class="chip" style="color:hsl(var(--data-good))">no issues detected</span>`;

  const ndvi = r.signals.ndvi;
  drawNdvi(ndvi.series || [], ndvi.dates || null, ndvi.ndmi_series || null);
}

function chartTheme() {
  return { tick: tok("--muted-foreground"), grid: tok("--border"), good: tok("--data-good"), info: tok("--data-info") };
}
function recolorChart() {
  if (!ndviChart) return;
  const th = chartTheme();
  ndviChart.data.datasets[0].borderColor = th.good;
  ndviChart.data.datasets[0].backgroundColor = tok("--data-good", 0.14);
  if (ndviChart.data.datasets[1]) ndviChart.data.datasets[1].borderColor = th.info;
  ndviChart.options.scales.y.ticks.color = th.tick;
  ndviChart.options.scales.x.ticks.color = th.tick;
  ndviChart.options.scales.y.grid.color = th.grid;
  ndviChart.options.scales.x.grid.color = th.grid;
  ndviChart.options.plugins.legend.labels.color = th.tick;
}
function drawNdvi(series, dates, ndmiSeries) {
  const ctx = $("ndviChart").getContext("2d");
  const th = chartTheme();
  const labels = dates && dates.length === series.length ? dates : series.map((_, i) => `T-${series.length - 1 - i}`);
  if (ndviChart) ndviChart.destroy();
  const datasets = [{
    label: "NDVI (greenness)", data: series, borderColor: th.good,
    backgroundColor: tok("--data-good", 0.14), fill: true, tension: 0.35, pointRadius: 2,
  }];
  if (ndmiSeries && ndmiSeries.length === series.length) {
    datasets.push({
      label: "NDMI (moisture)", data: ndmiSeries, borderColor: th.info,
      backgroundColor: "transparent", borderDash: [5, 4], fill: false, tension: 0.35, pointRadius: 2, spanGaps: true,
    });
  }
  ndviChart = new Chart(ctx, {
    type: "line", data: { labels, datasets },
    options: {
      interaction: { mode: "index", intersect: false },
      plugins: { legend: { labels: { color: th.tick, boxWidth: 12, font: { size: 10 } } } },
      scales: {
        y: { min: -0.2, max: 1, ticks: { color: th.tick }, grid: { color: th.grid } },
        x: { ticks: { color: th.tick, maxTicksLimit: 8, maxRotation: 0, autoSkip: true }, grid: { color: th.grid } },
      },
    },
  });
}

function renderRecs(recs) {
  $("recEmpty").classList.add("hidden");
  const list = recs.recommendations || [];
  if (!list.length) { $("recList").innerHTML = `<div class="empty">No product matched all constraints. Adjust inputs.</div>`; return; }
  $("recList").innerHTML = list.map((r, i) => `
    <div class="rec">
      <div class="rank">#${i + 1}</div>
      <div class="type">${escapeHtml(r.type)}</div>
      <div class="name">${escapeHtml(r.name)}
        <span class="badge ${r.efficacy_source === "learned" ? "badge-learned" : "badge-prior"}">${escapeHtml(r.efficacy_source)}</span>
      </div>
      <div class="addresses">${r.addresses.map((a) => `<span class="tag2">${escapeHtml(a.replace(/_/g, " "))}</span>`).join("")}</div>
      <ul class="reasons">${r.explanation.map((e) => `<li>${escapeHtml(e)}</li>`).join("")}</ul>
      <div class="conf">confidence
        <div class="bar"><span style="width:${r.confidence * 100}%;background:${tok("--data-good")}"></span></div>
        ${(r.confidence * 100).toFixed(0)}%</div>
    </div>`).join("");
}

function renderAdvisory(a) {
  const box = $("advisoryBox");
  box.classList.remove("empty");
  box.innerHTML = `<span class="src">via ${escapeHtml(a.source)} · ${escapeHtml(a.language)}</span>${escapeHtml(a.text)}`;
}

function renderEconomics(e) {
  if (!e) return;
  $("econEmpty").classList.add("hidden");
  $("econContent").classList.remove("hidden");
  const inr = (n) => "₹" + Number(n).toLocaleString("en-IN");
  $("econNet").textContent = inr(e.economics.net_profit);
  $("econRoi").textContent = e.economics.roi_percent + "%";
  $("econWithout").textContent = e.yield.without_biological_t;
  $("econWith").textContent = e.yield.with_biological_t;
  const bio = e.attribution.biological_gain_t, risk = e.attribution.risk_loss_recoverable_t;
  const tot = (bio + risk) || 1;
  $("attrBio").style.width = (bio / tot * 100) + "%";
  $("attrRisk").style.width = (risk / tot * 100) + "%";
  $("attrBioT").textContent = bio;
  $("attrRiskT").textContent = risk;
  $("econNote").textContent = e.note || "";
  lastEcon = e; drawEconChart(e);
}

/* ---------- risk radar + economics bar (theme-aware) ---------- */
function drawRiskRadar(sub) {
  const el = $("riskRadar"); if (!el || typeof Chart === "undefined") return;
  const th = chartTheme();
  const labels = Object.keys(sub).map((k) => k.replace(/_/g, " "));
  const data = Object.values(sub).map((v) => v.score);
  if (riskRadar) riskRadar.destroy();
  riskRadar = new Chart(el.getContext("2d"), {
    type: "radar",
    data: { labels, datasets: [{
      label: "Risk", data,
      borderColor: tok("--primary"), backgroundColor: tok("--primary", 0.18),
      pointBackgroundColor: tok("--primary"), borderWidth: 2, pointRadius: 3,
    }] },
    options: {
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => c.parsed.r + " / 100" } } },
      scales: { r: {
        min: 0, max: 100, ticks: { display: false, stepSize: 25 },
        angleLines: { color: th.grid }, grid: { color: th.grid },
        pointLabels: { color: th.tick, font: { size: 11 } },
      } },
    },
  });
}
function drawEconChart(e) {
  const el = $("econChart"); if (!el || typeof Chart === "undefined") return;
  const th = chartTheme();
  if (econChart) econChart.destroy();
  econChart = new Chart(el.getContext("2d"), {
    type: "bar",
    data: { labels: ["Without biological", "With biological"], datasets: [{
      label: "Yield (t)", data: [e.yield.without_biological_t, e.yield.with_biological_t],
      backgroundColor: [tok("--muted-foreground", 0.45), tok("--data-good")],
      borderRadius: 8, maxBarThickness: 76,
    }] },
    options: {
      plugins: { legend: { display: false }, tooltip: { callbacks: { label: (c) => c.parsed.y + " t/ha" } } },
      scales: {
        y: { beginAtZero: true, ticks: { color: th.tick }, grid: { color: th.grid } },
        x: { ticks: { color: th.tick }, grid: { display: false } },
      },
    },
  });
}

/* ---------- chat assistant ---------- */
function toggleChat(open) {
  const panel = $("chatPanel");
  const willOpen = open === undefined ? !panel.classList.contains("open") : open;
  panel.classList.toggle("open", willOpen);
  document.body.classList.toggle("chat-open", willOpen);
  panel.setAttribute("aria-hidden", willOpen ? "false" : "true");
  const t = $("chatToggle"); if (t) t.setAttribute("aria-expanded", willOpen ? "true" : "false");
  if (willOpen) setTimeout(() => $("chatText").focus(), 120);
}

function addMsg(text, who, source) {
  const b = $("chatBody");
  const wrap = document.createElement("div");
  wrap.className = "chat-msg " + who;
  if (who === "bot") {
    const av = document.createElement("span"); av.className = "msg-av";
    av.innerHTML = '<img src="assets/sasya-mark.png" alt="">';
    wrap.appendChild(av);
  }
  const col = document.createElement("div"); col.className = "msg-col";
  const bubble = document.createElement("div"); bubble.className = "bubble";
  if (who === "bot") bubble.innerHTML = renderMarkdown(text); else bubble.textContent = text;
  col.appendChild(bubble);
  if (who === "bot" && source) {
    const s = source === "gemini" ? "Sasya AI · Gemini" : (source === "rule-based" ? "offline reply" : "");
    if (s) { const sl = document.createElement("div"); sl.className = "msg-src"; sl.textContent = s; col.appendChild(sl); }
  }
  wrap.appendChild(col);
  b.appendChild(wrap); b.scrollTop = b.scrollHeight;
  return wrap;
}

function addTyping() {
  const b = $("chatBody");
  const wrap = document.createElement("div"); wrap.className = "chat-msg bot";
  wrap.innerHTML = '<span class="msg-av"><img src="assets/sasya-mark.png" alt=""></span><div class="msg-col"><div class="bubble"><span class="typing-dots"><i></i><i></i><i></i></span></div></div>';
  b.appendChild(wrap); b.scrollTop = b.scrollHeight;
  return wrap;
}

function hideSuggest() { const s = $("chatSuggest"); if (s) s.remove(); }
function updateSendState() { const s = $("chatSend"); if (s) s.disabled = chatBusy || !$("chatText").value.trim(); }

/* ---- persistence (survives refresh) ---- */
function saveChat() {
  try {
    localStorage.setItem("sasya-chat", JSON.stringify(chatHistory.slice(-40)));
    if (chatSession) localStorage.setItem("sasya-chat-session", chatSession);
  } catch (e) {}
}
function pushHistory(who, text, source) { chatHistory.push({ who, text, source: source || null }); saveChat(); }
function restoreChat() {
  let raw = null, sess = null;
  try { raw = localStorage.getItem("sasya-chat"); sess = localStorage.getItem("sasya-chat-session"); } catch (e) {}
  if (!raw) return false;
  let arr; try { arr = JSON.parse(raw); } catch (e) { return false; }
  if (!Array.isArray(arr) || !arr.length) return false;
  chatHistory = arr; chatSession = sess || null;
  const b = $("chatBody"); b.innerHTML = "";
  arr.forEach((m) => addMsg(m.text, m.who, m.source));
  return true;
}

function wireSuggest() {
  document.querySelectorAll("#chatSuggest .sug").forEach((btn) =>
    btn.addEventListener("click", () => { $("chatText").value = btn.textContent; sendChat(); }));
}

function clearChat() {
  chatSession = null; chatHistory = [];
  try { localStorage.removeItem("sasya-chat"); localStorage.removeItem("sasya-chat-session"); } catch (e) {}
  const b = $("chatBody"); b.innerHTML = "";
  addMsg("Namaste. Ask me about biological products for your crop: diseases, pests, stress or soil. I will use your current field if you have analysed one.", "bot");
  const sug = document.createElement("div"); sug.className = "chat-suggest"; sug.id = "chatSuggest";
  ["Which biological for leaf blight?", "Best product for sandy loam soil?", "When should I apply it?"].forEach((q) => {
    const btn = document.createElement("button"); btn.className = "sug"; btn.type = "button"; btn.textContent = q;
    sug.appendChild(btn);
  });
  b.appendChild(sug);
  wireSuggest(); updateSendState();
}

function updateChatContext() {
  const el = $("chatStatusText");
  if (el && lastField) el.textContent = "Field: " + cap(lastField.crop) + " · " + cap(lastField.region);
}

async function sendChat() {
  const input = $("chatText"); const msg = input.value.trim();
  if (!msg || chatBusy) return;
  hideSuggest();
  chatBusy = true; input.value = ""; updateSendState();
  addMsg(msg, "user"); pushHistory("user", msg);
  const typing = addTyping();
  try {
    const body = {
      message: msg, session_id: chatSession, language: $("language").value,
      crop: (lastField && lastField.crop) || $("crop").value,
      region: (lastField && lastField.region) || $("region").value,
    };
    if (lastField) { body.lat = lastField.lat; body.lon = lastField.lon; }
    const r = await api("/chat", { method: "POST", body: JSON.stringify(body) });
    chatSession = r.session_id; typing.remove();
    addMsg(r.reply, "bot", r.source); pushHistory("bot", r.reply, r.source);
  } catch (e) { typing.remove(); const m = "Sorry, something went wrong: " + e.message; addMsg(m, "bot"); pushHistory("bot", m); }
  finally { chatBusy = false; updateSendState(); input.focus(); }
}

/* ---------- Track 3 ---------- */
async function logOutcome() {
  try {
    const body = {
      field_id: $("oField").value, product_id: $("oProduct").value,
      success_rating: parseFloat($("oRating").value),
      crop: $("crop").value, region: $("region").value,
      yield_delta_pct: parseFloat($("oYield").value),
    };
    const res = await api("/outcomes", { method: "POST", body: JSON.stringify(body) });
    toast(`Outcome #${res.outcome_id} logged`);
  } catch (e) { toast("Error: " + e.message); }
}

async function retrain() {
  const btn = $("retrainBtn"); btnSpin(btn, "Retraining"); loadBar(true);
  try {
    const res = await api("/retrain", { method: "POST" });
    const rows = res.changes.slice(0, 8).map((c) => `
      <tr><td>${escapeHtml(c.product_id)}</td><td>${c.prior_efficacy}</td><td>${c.learned_efficacy}</td>
      <td class="${c.delta >= 0 ? "delta-pos" : "delta-neg"}">${c.delta >= 0 ? "+" : ""}${c.delta}</td></tr>`).join("");
    $("learnResult").innerHTML = `
      <div style="font-size:13px;color:hsl(var(--muted-foreground))"><b style="color:hsl(var(--foreground))">Model v${res.model_version}</b> · ${res.num_outcomes_used} outcomes · ${res.num_products_updated} products updated</div>
      <table class="lifttable">
        <thead><tr><th>Product</th><th>Prior</th><th>Learned</th><th>Δ</th></tr></thead>
        <tbody>${rows || `<tr><td colspan="4">No changes yet. Log outcomes first.</td></tr>`}</tbody>
      </table>
      <p class="hint">Re-run "Analyse field" to see recommendations adapt to this feedback.</p>`;
    toast("Retrained, efficacy updated");
  } catch (e) { toast("Error: " + e.message); }
  finally { btnRestore(btn); loadBar(false); }
}

async function seedDemo() {
  const seeds = [
    ["F001", "BP-TRICHO-009", 0.95], ["F002", "BP-TRICHO-009", 0.9], ["F003", "BP-TRICHO-009", 0.92],
    ["F004", "BF-AZOSPIR-002", 0.4], ["F005", "BF-AZOSPIR-002", 0.35], ["F006", "BS-SILICON-015", 0.3],
  ];
  try {
    for (const [f, p, r] of seeds) {
      await api("/outcomes", { method: "POST", body: JSON.stringify({ field_id: f, product_id: p, success_rating: r, crop: $("crop").value, region: $("region").value }) });
    }
    toast(`Seeded ${seeds.length} demo outcomes. Now retrain.`);
  } catch (e) { toast("Error: " + e.message); }
}

init();
