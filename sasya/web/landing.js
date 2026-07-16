/* ============================================================================
   Sasya landing - GSAP + ScrollTrigger scroll-telling.
   Motion is motivated: hero entrance (feedback on load), sticky-stack loop
   (storytelling: the 3 stages revealed in sequence), scroll-reveals (hierarchy),
   count-ups + bar fills (feedback that numbers are real), nav solidify + scroll
   progress (orientation). All gated by prefers-reduced-motion and a fail-visible
   fallback: if GSAP does not load, .gsap-ready is removed so nothing stays hidden.
   ============================================================================ */
(function () {
  "use strict";
  var root = document.documentElement;
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var hasGSAP = typeof window.gsap !== "undefined";

  /* ---- theme toggle (persisted) ---- */
  var toggle = document.getElementById("themeToggle");
  if (toggle) {
    toggle.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "light" ? "dark" : "light";
      root.setAttribute("data-theme", next);
      try { localStorage.setItem("sasya-theme", next); } catch (e) {}
      if (window.ScrollTrigger) window.ScrollTrigger.refresh();
    });
  }

  /* ---- mobile drawer (burger toggles body.menu-open; CSS drives the animation) ---- */
  var burger = document.getElementById("navBurger");
  var overlay = document.getElementById("navOverlay");
  var drawer = document.getElementById("navDrawer");
  function setMenu(open) {
    document.body.classList.toggle("menu-open", open);
    if (burger) burger.setAttribute("aria-expanded", open ? "true" : "false");
  }
  if (burger) burger.addEventListener("click", function () { setMenu(!document.body.classList.contains("menu-open")); });
  if (overlay) overlay.addEventListener("click", function () { setMenu(false); });
  if (drawer) drawer.querySelectorAll("a").forEach(function (a) { a.addEventListener("click", function () { setMenu(false); }); });
  document.addEventListener("keydown", function (e) { if (e.key === "Escape") setMenu(false); });

  /* ---- hero boomerang video (vanilla port of BoomerangVideoBg). Display-only,
         so no pixel reads: it works even if the footage taints the canvas. Falls
         back to the CSS field scene if the video errors or never yields frames. ---- */
  (function initHeroVideo() {
    var wrap = document.getElementById("heroVideo");
    var video = document.getElementById("heroVid");
    var canvas = document.getElementById("heroCanvas");
    if (!wrap || !video || !canvas) return;
    var SRC = "https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260511_131941_d136af49-e243-493a-be14-6ff3f24e09e6.mp4";
    if (reduce) { wrap.classList.add("is-hidden"); return; } // reduced motion: keep the static scene

    var ctx = canvas.getContext("2d");
    var frames = [];
    var capturing = true, done = false, started = false, lastTime = -1;
    var MAX_WIDTH = 960, MAX_FRAMES = 240;

    function fail() { if (done) return; capturing = false; wrap.classList.add("is-hidden"); }
    var giveUp = setTimeout(function () { if (!started && frames.length === 0) fail(); }, 6000);

    function capture() {
      if (!capturing || video.readyState < 2 || video.currentTime === lastTime) return;
      lastTime = video.currentTime;
      var vw = video.videoWidth, vh = video.videoHeight;
      if (!vw || !vh) return;
      started = true; clearTimeout(giveUp);
      var scale = Math.min(1, MAX_WIDTH / vw);
      var w = Math.round(vw * scale), h = Math.round(vh * scale);
      var c = document.createElement("canvas"); c.width = w; c.height = h;
      var cx = c.getContext("2d"); if (!cx) return;
      try { cx.drawImage(video, 0, 0, w, h); } catch (e) { return; }
      frames.push(c);
      if (frames.length >= MAX_FRAMES) boomerang();
    }

    var hasVFC = typeof video.requestVideoFrameCallback === "function";
    var rafId = 0;
    function rafLoop() { capture(); if (capturing) rafId = requestAnimationFrame(rafLoop); }
    function vfcLoop() { capture(); if (capturing) video.requestVideoFrameCallback(vfcLoop); }

    function play() {
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
      if (hasVFC) video.requestVideoFrameCallback(vfcLoop); else rafId = requestAnimationFrame(rafLoop);
    }

    function boomerang() {
      if (done) return; done = true; capturing = false; cancelAnimationFrame(rafId);
      if (frames.length < 2) { // not enough frames: loop the native video instead
        video.loop = true; canvas.style.display = "none"; video.style.display = "block";
        video.play().catch(function () {});
        return;
      }
      canvas.width = frames[0].width; canvas.height = frames[0].height;
      video.style.display = "none"; canvas.style.display = "block";
      var index = 0, dir = 1, last = performance.now(), interval = 1000 / 30;
      (function render(now) {
        if (now - last >= interval) {
          last = now; ctx.drawImage(frames[index], 0, 0);
          index += dir;
          if (index >= frames.length - 1) { index = frames.length - 1; dir = -1; }
          else if (index <= 0) { index = 0; dir = 1; }
        }
        requestAnimationFrame(render);
      })(performance.now());
    }

    video.addEventListener("ended", boomerang);
    video.addEventListener("error", fail);
    video.addEventListener("loadedmetadata", play);
    video.src = SRC;
    if (video.readyState >= 1) play();
  })();

  /* ---- crop marquee (breadth list, duplicated for seamless loop) ---- */
  var crops = ["Rice", "Wheat", "Maize", "Chickpea", "Tomato", "Cotton", "Soybean",
               "Potato", "Grapes", "Sugarcane", "Lentil", "Mustard", "Groundnut", "Pigeon pea"];
  var mq = document.getElementById("cropMarquee");
  if (mq) {
    var leaf = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 4 13c0-6 8-9 16-9 0 8-3 16-9 16z"/><path d="M4 20c3-4 6-6 10-8"/></svg>';
    var one = crops.map(function (c) { return '<span class="marquee-item">' + leaf + c + "</span>"; }).join("");
    mq.innerHTML = one + one; // duplicate so translateX(-50%) is seamless
  }

  /* ---- tiny NDVI sparkline in the hero float (real inline path) ---- */
  var spark = document.getElementById("heroSpark");
  if (spark) {
    var pts = [0.42, 0.5, 0.47, 0.58, 0.55, 0.63, 0.6, 0.61];
    var w = 62, h = 26, min = 0.38, max = 0.66;
    var d = pts.map(function (v, i) {
      var x = (i / (pts.length - 1)) * w;
      var y = h - ((v - min) / (max - min)) * (h - 4) - 2;
      return (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
    }).join(" ");
    spark.innerHTML = '<path d="' + d + '" fill="none" stroke="hsl(var(--primary))" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>';
  }

  /* ---- nav solidify on scroll (no scroll listener; IntersectionObserver) ---- */
  var nav = document.getElementById("nav");
  var sentinel = document.createElement("div");
  sentinel.style.cssText = "position:absolute;top:8px;height:1px;width:1px;";
  document.body.appendChild(sentinel);
  if ("IntersectionObserver" in window && nav) {
    new IntersectionObserver(function (entries) {
      nav.classList.toggle("scrolled", !entries[0].isIntersecting);
    }, { threshold: 0 }).observe(sentinel);
  } else if (nav) {
    nav.classList.add("scrolled");
  }

  /* ---- FAIL-VISIBLE: if GSAP missing or reduced motion, show everything ---- */
  if (!hasGSAP || reduce) {
    root.classList.remove("gsap-ready");
    // still fill the demo bars so the loop visuals are not empty
    document.querySelectorAll(".viz-bar .fill").forEach(function (f) {
      f.style.width = (f.getAttribute("data-w") || 0) + "%";
    });
    document.querySelectorAll(".disease-shot[data-cam]").forEach(function (s) { s.classList.add("cam-on"); });
    return;
  }

  var gsap = window.gsap;
  gsap.registerPlugin(window.ScrollTrigger);
  var ST = window.ScrollTrigger;
  var EASE = "power3.out";

  /* Force-reveal fallback for a dead/throttled ticker: kill every ScrollTrigger
     (which pins reveals to an inline opacity:0 start), strip inline props so the
     CSS hidden state is the only thing left, then drop the class and fill demo
     visuals. gsap.set applies synchronously, so this works even with no ticker. */
  function forceReveal() {
    try {
      if (window.ScrollTrigger) window.ScrollTrigger.getAll().forEach(function (t) { t.kill(); });
      window.gsap.globalTimeline.clear();
      window.gsap.set(".reveal, .loop-panel > *", { clearProps: "all" });
    } catch (e) {}
    root.classList.remove("gsap-ready");
    document.querySelectorAll(".viz-bar .fill").forEach(function (f) { f.style.width = (f.getAttribute("data-w") || 0) + "%"; });
    document.querySelectorAll(".disease-shot[data-cam]").forEach(function (s) { s.classList.add("cam-on"); });
  }
  var watchdog = setTimeout(forceReveal, 2600);
  function tickerAlive() { clearTimeout(watchdog); }

  /* ---- scroll progress bar ---- */
  var bar = document.getElementById("scrollbar");
  if (bar) {
    gsap.to(bar, { scaleX: 1, ease: "none", scrollTrigger: { trigger: document.body, start: "top top", end: "bottom bottom", scrub: 0.3 } });
  }

  /* ---- hero entrance (feedback on load). Hidden state comes from CSS; we only
         animate toward visible with .to(), so a dead ticker can't strand it. ---- */
  var heroTl = gsap.timeline({ defaults: { ease: EASE, duration: 0.7 }, onStart: tickerAlive });
  heroTl
    .to(".hero-title.reveal", { opacity: 1, y: 0, duration: 0.95 })
    .to(".hero-sub.reveal", { opacity: 1, y: 0 }, "-=0.55")
    .to(".hero-corner-left.reveal", { opacity: 1, y: 0 }, "-=0.35")
    .to(".hero-corner-right.reveal", { opacity: 1, y: 0 }, "-=0.6")
    .to(".showcase .hero-visual.reveal", { opacity: 1, y: 0, duration: 0.9 }, "-=0.3");

  /* hero scanline sweep (storytelling: the model is scanning) */
  gsap.fromTo("#scanline", { top: "-34%" }, { top: "100%", duration: 2.4, ease: "power1.inOut", repeat: -1, repeatDelay: 1.6 });

  /* subtle parallax on the showcase scan card */
  gsap.to(".showcase .hero-visual", { yPercent: -6, ease: "none", scrollTrigger: { trigger: ".showcase", start: "top bottom", end: "top top", scrub: true } });

  /* ---- generic fade reveals for [data-anim="fade"] outside the hero ---- */
  gsap.utils.toArray('[data-anim="fade"]').forEach(function (el) {
    if (el.closest(".hero")) return;       // hero handled by timeline
    if (el.closest(".loop-panel")) return; // loop handled separately
    gsap.to(el, { opacity: 1, y: 0, duration: 0.7, ease: EASE, onStart: tickerAlive,
      scrollTrigger: { trigger: el, start: "top 86%", once: true } });
  });

  /* staggered rise groups (gaps, tiles, ps cards, prov, steps, stats) */
  [".gaps", ".bento", ".ps-grid", ".provenance", ".disease-steps", ".stat-row", ".perf-grid", ".partners-inner"].forEach(function (grp) {
    var container = document.querySelector(grp);
    if (!container) return;
    var items = container.querySelectorAll('[data-anim="rise"]');
    if (!items.length) return;
    gsap.to(items, { opacity: 1, y: 0, duration: 0.65, ease: EASE, stagger: 0.08, onStart: tickerAlive,
      scrollTrigger: { trigger: container, start: "top 82%", once: true } });
  });
  // lone rise items (cta band, etc.)
  gsap.utils.toArray('[data-anim="rise"]').forEach(function (el) {
    if (el.closest(".gaps,.bento,.ps-grid,.provenance,.disease-steps,.stat-row,.perf-grid,.partners-inner,.hero,.showcase,.loop-panel")) return;
    gsap.to(el, { opacity: 1, y: 0, duration: 0.7, ease: EASE, onStart: tickerAlive,
      scrollTrigger: { trigger: el, start: "top 85%", once: true } });
  });

  /* ---- loop stages as clean stacked reveals (no pin: pinning + CSS sticky
         together caused the ghosted overlap). Each panel rises + its contents
         stagger in as it enters. ---- */
  gsap.utils.toArray(".loop-stage").forEach(function (stage) {
    var panel = stage.querySelector(".loop-panel");
    if (!panel) return;
    gsap.to(panel, { opacity: 1, y: 0, duration: 0.7, ease: EASE, onStart: tickerAlive,
      scrollTrigger: { trigger: stage, start: "top 80%", once: true } });
    gsap.to(panel.children, { opacity: 1, y: 0, duration: 0.6, ease: EASE, stagger: 0.1,
      scrollTrigger: { trigger: stage, start: "top 74%", once: true } });
  });

  /* ---- bar fills inside loop (feedback: scores populate) ---- */
  gsap.utils.toArray(".viz-bar .fill").forEach(function (f) {
    gsap.to(f, { width: (f.getAttribute("data-w") || 0) + "%", duration: 1, ease: EASE,
      scrollTrigger: { trigger: f, start: "top 92%", once: true } });
  });

  /* ---- disease Grad-CAM overlay switches on as it enters ---- */
  gsap.utils.toArray(".disease-shot[data-cam]").forEach(function (shot) {
    ScrollTrigger.create({ trigger: shot, start: "top 75%", once: true,
      onEnter: function () { shot.classList.add("cam-on"); } });
  });

  /* ---- number count-ups (feedback: real metrics) ---- */
  gsap.utils.toArray("[data-count]").forEach(function (el) {
    var end = parseFloat(el.getAttribute("data-count"));
    var suffix = el.getAttribute("data-suffix") || "";
    var decimals = (String(end).split(".")[1] || "").length;
    var obj = { v: 0 };
    ScrollTrigger.create({ trigger: el, start: "top 90%", once: true, onEnter: function () {
      gsap.to(obj, { v: end, duration: 1.2, ease: "power2.out",
        onUpdate: function () { el.textContent = obj.v.toFixed(decimals) + suffix; } });
    }});
  });

  requestAnimationFrame(function () { ST.refresh(); });
})();
