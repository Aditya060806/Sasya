/* ============================================================================
   Boomerang video background - vanilla JS port (no React/Framer).
   Captures the first frames of a muted, autoplaying video into canvases, then
   plays them forward and backward in a seamless loop at 30fps. This gives a
   living background with no visible "seam" at the loop point.

   Robustness (this is a hero background, it must never break the page):
   - Memory bounded: caps captured frames and capture width.
   - Fail-visible: on any video error, missing CORS, or reduced-motion, the
     video/canvas are hidden and the CSS fallback scene behind stays visible.
   - crossOrigin="anonymous" so drawImage does not throw; the source must send
     Access-Control-Allow-Origin (CloudFront does when an Origin is present).
   Attach by adding class "bvb" and a data-video="URL" to a container element.
   ============================================================================ */
(function () {
  "use strict";

  var MAX_WIDTH = 640;   // downscale capture to bound memory
  var MAX_FRAMES = 96;   // ~3s at 30fps; enough for a gentle boomerang
  var FPS = 30;

  function fail(container, video, canvas) {
    container.classList.add("bvb-failed");
    if (video) video.style.display = "none";
    if (canvas) canvas.style.display = "none";
  }

  function initBoomerang(container) {
    var src = container.getAttribute("data-video");
    if (!src) return;

    var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var video = document.createElement("video");
    video.src = src;
    video.muted = true;
    video.defaultMuted = true;
    video.playsInline = true;
    video.setAttribute("playsinline", "");
    video.setAttribute("aria-hidden", "true");
    video.preload = "auto";
    video.crossOrigin = "anonymous";
    video.className = "bvb-video";

    var canvas = document.createElement("canvas");
    canvas.className = "bvb-canvas";
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.display = "none";

    container.appendChild(video);
    container.appendChild(canvas);
    container.classList.add("bvb-active");

    video.addEventListener("error", function () { fail(container, video, canvas); });

    /* Reduced motion: show a single static frame (no looping animation). */
    if (reduce) {
      video.loop = false;
      video.addEventListener("loadeddata", function () {
        try { video.pause(); } catch (e) {}
      });
      return;
    }

    var frames = [];
    var capturing = true;
    var lastTime = -1;
    var rafId = 0;
    var scratch = document.createElement("canvas");
    var sctx = scratch.getContext("2d");

    function captureFrame() {
      if (!capturing || video.readyState < 2) return;
      if (video.currentTime === lastTime) return;
      lastTime = video.currentTime;
      var vw = video.videoWidth, vh = video.videoHeight;
      if (!vw || !vh) return;
      var scale = Math.min(1, MAX_WIDTH / vw);
      var w = Math.round(vw * scale), h = Math.round(vh * scale);
      var c = document.createElement("canvas");
      c.width = w; c.height = h;
      var ctx = c.getContext("2d");
      if (!ctx) return;
      try { ctx.drawImage(video, 0, 0, w, h); } catch (e) { fail(container, video, canvas); capturing = false; return; }
      frames.push(c);
      if (frames.length >= MAX_FRAMES) finishCapture();
    }

    function finishCapture() {
      if (!capturing) return;
      capturing = false;
      cancelAnimationFrame(rafId);
      if (frames.length < 2) { fail(container, video, canvas); return; }
      startBoomerang();
    }

    var vfc = typeof video.requestVideoFrameCallback === "function";
    function vfcLoop() { captureFrame(); if (capturing) video.requestVideoFrameCallback(vfcLoop); }
    function rafLoop() { captureFrame(); if (capturing) rafId = requestAnimationFrame(rafLoop); }

    function onReady() {
      var p = video.play();
      if (p && p.catch) p.catch(function () { fail(container, video, canvas); });
      if (vfc) video.requestVideoFrameCallback(vfcLoop);
      else rafId = requestAnimationFrame(rafLoop);
    }

    video.addEventListener("loadedmetadata", onReady);
    video.addEventListener("ended", finishCapture);
    if (video.readyState >= 1) onReady();

    function startBoomerang() {
      var ctx = canvas.getContext("2d");
      if (!ctx) { fail(container, video, canvas); return; }
      canvas.width = frames[0].width;
      canvas.height = frames[0].height;
      video.style.display = "none";
      canvas.style.display = "block";
      container.classList.add("bvb-ready");

      var index = 0, dir = 1, last = performance.now(), interval = 1000 / FPS;
      function render(now) {
        if (now - last >= interval) {
          last = now;
          ctx.drawImage(frames[index], 0, 0);
          index += dir;
          if (index >= frames.length - 1) { index = frames.length - 1; dir = -1; }
          else if (index <= 0) { index = 0; dir = 1; }
        }
        requestAnimationFrame(render);
      }
      requestAnimationFrame(render);
    }
  }

  function boot() {
    var nodes = document.querySelectorAll(".bvb[data-video]");
    for (var i = 0; i < nodes.length; i++) initBoomerang(nodes[i]);
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();
})();
