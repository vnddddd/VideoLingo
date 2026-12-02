(() => {
  const CONTENT_PROTOCOL_VERSION = 3;
  if (window.__videolingoContentProtocolVersion === CONTENT_PROTOCOL_VERSION) {
    return;
  }
  window.__videolingoContentProtocolVersion = CONTENT_PROTOCOL_VERSION;

  const INSTANCE_ID = `${Date.now()}-${Math.random().toString(36).slice(2)}`;
  const SUPERSEDE_EVENT = "videolingo:supersede-content";
  const DUB_AUDIO_SELECTOR = 'audio[data-videolingo-dub-audio="1"]';

  // Subtitles sit this far above the bottom edge of the player. The player's
  // own control bar and YouTube's chrome differ in height between videos, so
  // this is user-adjustable at runtime with Alt+ArrowUp / Alt+ArrowDown and
  // remembered across page loads.
  const SUBTITLE_BOTTOM_BASE = 96;
  const SUBTITLE_OFFSET_STEP = 24;
  const SUBTITLE_OFFSET_MIN = -160;
  const SUBTITLE_OFFSET_MAX = 480;
  const SUBTITLE_OFFSET_KEY = "videolingo.subtitleOffset";

  const STATE = {
    active: true,
    jobId: null,
    audio: null,
    audioObjectUrl: null,
    cues: [],
    subtitleEl: null,
    timer: null,
    video: null,
    listeners: [],
    dubAudios: new Set(),
    overlayVersion: 0,
    originalVideoStates: new Map(),
    videoWaiting: false,
    lastVideoTime: null,
    lastVideoCheckMs: 0,
    videoStalledSinceMs: null,
    urlWatchTimer: null,
    urlWatchCleanups: [],
    resizeObserver: null,
    lastUrl: location.href,
    lastPlaySyncMs: 0,
    subtitleOffset: readSubtitleOffset(),
    lastPlayError: null
  };

  document.addEventListener(SUPERSEDE_EVENT, (event) => {
    if (event.detail?.instanceId && event.detail.instanceId !== INSTANCE_ID) {
      deactivateInstance();
    }
  });
  document.dispatchEvent(new CustomEvent(SUPERSEDE_EVENT, {
    detail: { instanceId: INSTANCE_ID }
  }));

  function pickPreferredVideo(candidates) {
    let fallback = null;
    for (const candidate of candidates) {
      if (!candidate || !candidate.isConnected) {
        continue;
      }
      if (!fallback) {
        fallback = candidate;
      }
      const rect = candidate.getBoundingClientRect();
      const visible = rect.width > 0 && rect.height > 0;
      if (visible && (!candidate.paused || candidate.currentSrc || candidate.readyState > 0)) {
        return candidate;
      }
    }
    for (const candidate of candidates) {
      if (!candidate || !candidate.isConnected) {
        continue;
      }
      const rect = candidate.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        return candidate;
      }
    }
    return fallback;
  }

  function findVideo() {
    // YouTube Shorts keeps adjacent reels in the DOM; target the active reel first.
    const activeShort = document.querySelector(
      "ytd-reel-video-renderer[is-active] video.html5-main-video, ytd-reel-video-renderer[is-active] video"
    );
    if (activeShort) {
      return activeShort;
    }
    // Bilibili pages also carry small hover-preview <video>s in the
    // recommendation list, so the main player has to be picked explicitly.
    return pickPreferredVideo(document.querySelectorAll("video.html5-main-video"))
      || pickPreferredVideo(document.querySelectorAll(".bpx-player-video-wrap video, .bpx-player-video-wrap bwp-video"))
      || pickPreferredVideo(document.querySelectorAll("video"));
  }

  function parseTime(value) {
    const match = String(value).trim().match(/^(\d+):(\d{2}):(\d{2})[,.](\d{1,3})$/);
    if (!match) {
      return 0;
    }
    const [, hh, mm, ss, ms] = match;
    return (
      Number(hh) * 3600 +
      Number(mm) * 60 +
      Number(ss) +
      Number(ms.padEnd(3, "0")) / 1000
    );
  }

  function parseSrt(text) {
    return text
      .replace(/\r/g, "")
      .trim()
      .split(/\n{2,}/)
      .map((block) => {
        const lines = block.split("\n").map((line) => line.trim()).filter(Boolean);
        const timeLineIndex = lines.findIndex((line) => line.includes("-->"));
        if (timeLineIndex < 0) {
          return null;
        }
        const [start, end] = lines[timeLineIndex].split("-->").map((part) => part.trim());
        return {
          start: parseTime(start),
          end: parseTime(end),
          text: lines.slice(timeLineIndex + 1).join("\n")
        };
      })
      .filter((cue) => cue && cue.text && cue.end > cue.start);
  }

  function readSubtitleOffset() {
    try {
      const raw = window.localStorage.getItem(SUBTITLE_OFFSET_KEY);
      const value = Number.parseInt(raw || "0", 10);
      if (!Number.isFinite(value)) {
        return 0;
      }
      return Math.min(SUBTITLE_OFFSET_MAX, Math.max(SUBTITLE_OFFSET_MIN, value));
    } catch (error) {
      return 0;
    }
  }

  function writeSubtitleOffset(value) {
    try {
      window.localStorage.setItem(SUBTITLE_OFFSET_KEY, String(value));
    } catch (error) {
      /* Private mode or storage disabled: the offset still applies this load. */
    }
  }

  function nudgeSubtitleOffset(delta) {
    const next = Math.min(
      SUBTITLE_OFFSET_MAX,
      Math.max(SUBTITLE_OFFSET_MIN, STATE.subtitleOffset + delta)
    );
    if (next === STATE.subtitleOffset) {
      return;
    }
    STATE.subtitleOffset = next;
    writeSubtitleOffset(next);
    updatePosition();
    showSubtitleHint(next);
  }

  // Brief confirmation near the player so the new height is obvious without
  // opening any UI. Reuses the subtitle element's styling conventions.
  let subtitleHintTimer = null;
  function showSubtitleHint(offset) {
    let hint = document.getElementById("videolingo-subtitle-hint");
    if (!hint) {
      hint = document.createElement("div");
      hint.id = "videolingo-subtitle-hint";
      hint.style.cssText = [
        "position: fixed",
        "right: 18px",
        "top: 18px",
        "z-index: 2147483647",
        "padding: 8px 14px",
        "border-radius: 8px",
        "background: rgba(0, 0, 0, 0.82)",
        "color: #fff",
        'font: 600 14px/1.3 Arial, "Microsoft YaHei", sans-serif',
        "pointer-events: none",
        "transition: opacity 0.2s ease",
        "opacity: 0"
      ].join(";");
    }
    attachToOverlayHost(hint);
    const arrow = offset === 0 ? "" : offset > 0 ? " (更高)" : " (更低)";
    hint.textContent = `字幕位置 ${offset >= 0 ? "+" : ""}${offset}px${arrow}`;
    hint.style.opacity = "1";
    if (subtitleHintTimer) {
      window.clearTimeout(subtitleHintTimer);
    }
    subtitleHintTimer = window.setTimeout(() => {
      hint.style.opacity = "0";
    }, 1200);
  }

  function ensureStyles() {
    if (document.getElementById("videolingo-overlay-style")) {
      return;
    }
    const style = document.createElement("style");
    style.id = "videolingo-overlay-style";
    style.textContent = `
      #videolingo-subtitle {
        position: fixed;
        left: 50%;
        bottom: 84px;
        transform: translateX(-50%);
        max-width: min(86vw, 980px);
        padding: 0 10px;
        color: #fff;
        font: 800 56px/1.18 Arial, "Microsoft YaHei", "PingFang SC", sans-serif;
        letter-spacing: 0;
        text-align: center;
        white-space: pre-line;
        -webkit-text-stroke: 2.6px rgba(0, 0, 0, 0.96);
        paint-order: stroke fill;
        text-shadow:
          0 2px 2px rgba(0, 0, 0, 0.95),
          2px 0 2px rgba(0, 0, 0, 0.95),
          -2px 0 2px rgba(0, 0, 0, 0.95),
          0 -2px 2px rgba(0, 0, 0, 0.95),
          0 4px 8px rgba(0, 0, 0, 0.8);
        pointer-events: none;
        z-index: 2147483646;
        display: none;
      }
      @media (max-width: 680px) {
        #videolingo-subtitle {
          max-width: 94vw;
          font-size: 34px;
          -webkit-text-stroke-width: 1.8px;
          bottom: 68px;
        }
      }
    `;
    document.documentElement.appendChild(style);
  }

  function ensureOverlay() {
    ensureStyles();
    if (!STATE.subtitleEl) {
      STATE.subtitleEl = document.createElement("div");
      STATE.subtitleEl.id = "videolingo-subtitle";
      document.body.appendChild(STATE.subtitleEl);
    }
  }

  function removeForeignDubAudios(currentAudio = null) {
    for (const audio of document.querySelectorAll(DUB_AUDIO_SELECTOR)) {
      if (audio === currentAudio) {
        continue;
      }
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
      audio.remove();
    }
  }

  function removeListeners() {
    for (const [target, event, handler, options] of STATE.listeners) {
      target.removeEventListener(event, handler, options);
    }
    STATE.listeners = [];
  }

  function addListener(target, event, handler, options) {
    target.addEventListener(event, handler, options);
    STATE.listeners.push([target, event, handler, options]);
  }

  function cueAt(time) {
    let low = 0;
    let high = STATE.cues.length - 1;
    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      const cue = STATE.cues[mid];
      if (time < cue.start) {
        high = mid - 1;
      } else if (time > cue.end) {
        low = mid + 1;
      } else {
        return cue;
      }
    }
    return null;
  }

  function updateSubtitle() {
    if (!STATE.video || !STATE.subtitleEl) {
      return;
    }
    const cue = cueAt(STATE.video.currentTime || 0);
    if (cue) {
      STATE.subtitleEl.textContent = cue.text;
      STATE.subtitleEl.style.display = "block";
    } else {
      STATE.subtitleEl.textContent = "";
      STATE.subtitleEl.style.display = "none";
    }
  }

  // Only the fullscreen element's subtree is painted while a page is in
  // fullscreen. Bilibili fullscreens its player container, so overlays hung
  // off <body> vanish; they have to live inside that container meanwhile.
  function overlayHost() {
    const fullscreen = document.fullscreenElement;
    return fullscreen && fullscreen.tagName !== "VIDEO" ? fullscreen : document.body;
  }

  function attachToOverlayHost(el) {
    const host = overlayHost();
    if (el && el.parentNode !== host) {
      host.appendChild(el);
    }
  }

  function updatePosition() {
    if (!STATE.video || !STATE.subtitleEl) {
      return;
    }
    attachToOverlayHost(STATE.subtitleEl);
    const rect = STATE.video.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) {
      return;
    }
    STATE.subtitleEl.style.left = `${rect.left + rect.width / 2}px`;
    STATE.subtitleEl.style.maxWidth = `${Math.max(220, rect.width * 0.9)}px`;
    // Distance from the viewport bottom up to the player's bottom edge, plus
    // the clearance for YouTube's control bar, plus the user's own offset.
    const clearance = Math.max(18, window.innerHeight - rect.bottom + SUBTITLE_BOTTOM_BASE);
    STATE.subtitleEl.style.bottom = `${clearance + STATE.subtitleOffset}px`;
  }

  function allVideoElements() {
    const videos = new Set(document.querySelectorAll("video"));
    if (STATE.video) {
      videos.add(STATE.video);
    }
    return Array.from(videos);
  }

  function resetVideoProgressWatch(video = STATE.video) {
    STATE.lastVideoTime = video ? video.currentTime || 0 : null;
    STATE.lastVideoCheckMs = performance.now();
    STATE.videoStalledSinceMs = null;
  }

  function isVideoTimeStalled(video) {
    const now = performance.now();
    const currentTime = video.currentTime || 0;
    if (STATE.lastVideoTime === null || !STATE.lastVideoCheckMs) {
      STATE.lastVideoTime = currentTime;
      STATE.lastVideoCheckMs = now;
      STATE.videoStalledSinceMs = null;
      return false;
    }

    if (Math.abs(currentTime - STATE.lastVideoTime) > 0.03) {
      STATE.lastVideoTime = currentTime;
      STATE.lastVideoCheckMs = now;
      STATE.videoStalledSinceMs = null;
      return false;
    }

    if (now - STATE.lastVideoCheckMs < 300) {
      return false;
    }

    if (STATE.videoStalledSinceMs === null) {
      STATE.videoStalledSinceMs = STATE.lastVideoCheckMs;
    }
    return now - STATE.videoStalledSinceMs >= 300;
  }

  function shouldPauseDubForVideo(video) {
    if (video.paused || video.ended || video.seeking) {
      return true;
    }
    // Only trust the waiting flag while the video really cannot feed frames.
    // The flag is set by `waiting`/`stalled` and cleared by `playing`/`canplay`;
    // those may have fired before activation attached its listeners, which left
    // the flag stuck on and muted the original while the dub stayed paused.
    if (STATE.videoWaiting) {
      const ready = video.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA;
      const advancing = !isVideoTimeStalled(video);
      if (ready && advancing) {
        STATE.videoWaiting = false;
      } else {
        return true;
      }
    }
    if (video.readyState < HTMLMediaElement.HAVE_FUTURE_DATA) {
      return true;
    }
    return isVideoTimeStalled(video);
  }

  function markVideoBuffering() {
    STATE.videoWaiting = true;
    pauseAllDubAudios();
  }

  function markVideoReady() {
    STATE.videoWaiting = false;
    resetVideoProgressWatch();
    syncAudio(false);
  }

  async function syncAudio(forcePlay = false, { scanDom = false } = {}) {
    if (!STATE.active) {
      return;
    }
    const video = STATE.video;
    const audio = STATE.audio;
    if (!video || !audio) {
      return;
    }
    if (!video.isConnected) {
      // Player DOM was replaced (e.g. SPA navigation or ad transition); tear down
      // the stale binding and ask the background worker to re-attach cleanly.
      stopCurrentOverlay({ restoreOriginal: false });
      requestPlaySync(true);
      return;
    }

    if (scanDom) {
      removeForeignDubAudios(audio);
      enforceOriginalMuted();
    } else if (!video.muted) {
      enforceOriginalMuted();
    }
    pauseOtherDubAudios(audio);
    const targetRate = video.playbackRate || 1;
    if (audio.playbackRate !== targetRate) {
      audio.playbackRate = targetRate;
    }

    if (shouldPauseDubForVideo(video)) {
      audio.currentTime = video.currentTime || 0;
      pauseAllDubAudios();
      return;
    }

    const drift = Math.abs((audio.currentTime || 0) - (video.currentTime || 0));
    if (drift > 0.18 || forcePlay) {
      audio.currentTime = video.currentTime || 0;
    }

    if (audio.paused || forcePlay) {
      try {
        await audio.play();
        STATE.lastPlayError = null;
        if (shouldPauseDubForVideo(video)) {
          audio.currentTime = video.currentTime || 0;
          pauseAllDubAudios();
        }
      } catch (error) {
        // The next play/sync tick will retry after a user gesture. Record the
        // reason so a silent overlay can be diagnosed instead of guessed at.
        STATE.lastPlayError = error && error.name ? error.name : String(error);
      }
    }
  }

  // Silencing the original must never touch `video.volume`, only `muted`.
  // Bilibili's player mirrors the <video> element's volume into
  // `bpx_player_profile.media.volume` in localStorage, the value every later
  // video restores as its starting volume. Forcing the element to 0 (and later
  // writing a snapshot back) corrupted that record, so new Bilibili videos
  // opened at whatever fraction was written instead of 100%.
  function enforceOriginalMuted() {
    for (const video of allVideoElements()) {
      if (!STATE.originalVideoStates.has(video)) {
        STATE.originalVideoStates.set(video, {
          muted: video.muted,
          defaultMuted: video.defaultMuted,
          hadMutedAttribute: video.hasAttribute("muted")
        });
      }
      if (!video.muted) {
        video.muted = true;
      }
      video.defaultMuted = true;
      video.setAttribute("muted", "");
    }
  }

  function restoreOriginalVideos() {
    for (const [video, state] of STATE.originalVideoStates.entries()) {
      try {
        video.muted = state.muted;
        video.defaultMuted = state.defaultMuted;
        if (state.hadMutedAttribute) {
          video.setAttribute("muted", "");
        } else {
          video.removeAttribute("muted");
        }
      } catch {
      }
    }
    STATE.originalVideoStates.clear();
  }

  function enforceOriginalMutedOnMediaEvent(event) {
    if (event.target && event.target.tagName === "VIDEO") {
      enforceOriginalMuted();
    }
  }

  function blockYoutubeVolumeKeys(event) {
    if (!STATE.audio) {
      return;
    }
    if (event.key === "ArrowUp" || event.key === "ArrowDown") {
      // Alt+arrows belong to the subtitle offset. This listener runs before
      // any other window keydown handler and swallows the event, so the
      // subtitle hotkey has to be handled right here, not in a second
      // listener (which stopImmediatePropagation would never let through).
      if (event.altKey && !event.ctrlKey && !event.metaKey) {
        const tag = event.target && event.target.tagName
          ? event.target.tagName.toLowerCase()
          : "";
        const typing = tag === "input" || tag === "textarea"
          || (event.target && event.target.isContentEditable);
        event.preventDefault();
        event.stopImmediatePropagation();
        if (!typing) {
          nudgeSubtitleOffset(
            event.key === "ArrowUp" ? SUBTITLE_OFFSET_STEP : -SUBTITLE_OFFSET_STEP
          );
        }
        return;
      }
      enforceOriginalMuted();
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }

  function pauseOtherDubAudios(currentAudio) {
    for (const audio of STATE.dubAudios) {
      if (audio !== currentAudio) {
        audio.pause();
      }
    }
  }

  function pauseAllDubAudios() {
    for (const audio of STATE.dubAudios) {
      audio.pause();
    }
  }

  function destroyAudio(audio) {
    if (!audio) {
      return;
    }
    audio.pause();
    audio.removeAttribute("src");
    audio.load();
    audio.remove();
    STATE.dubAudios.delete(audio);
  }

  function stopCurrentOverlay({ restoreOriginal = true } = {}) {
    STATE.overlayVersion += 1;
    removeListeners();
    if (STATE.resizeObserver) {
      STATE.resizeObserver.disconnect();
      STATE.resizeObserver = null;
    }
    if (STATE.timer) {
      clearInterval(STATE.timer);
      STATE.timer = null;
    }
    if (STATE.audio) {
      destroyAudio(STATE.audio);
      STATE.audio = null;
    }
    for (const audio of Array.from(STATE.dubAudios)) {
      destroyAudio(audio);
    }
    if (STATE.audioObjectUrl) {
      URL.revokeObjectURL(STATE.audioObjectUrl);
      STATE.audioObjectUrl = null;
    }
    if (restoreOriginal) {
      restoreOriginalVideos();
    }
    if (STATE.subtitleEl) {
      STATE.subtitleEl.textContent = "";
      STATE.subtitleEl.style.display = "none";
    }
    // The offset hint outlives a single overlay, so clear its timer here but
    // leave the element alone: the next activation reuses it.
    if (subtitleHintTimer) {
      window.clearTimeout(subtitleHintTimer);
      subtitleHintTimer = null;
    }
    STATE.jobId = null;
    STATE.cues = [];
    STATE.video = null;
    STATE.videoWaiting = false;
    resetVideoProgressWatch(null);
  }

  function deactivateInstance() {
    if (!STATE.active) {
      return;
    }
    STATE.active = false;
    if (STATE.urlWatchTimer) {
      clearInterval(STATE.urlWatchTimer);
      STATE.urlWatchTimer = null;
    }
    for (const cleanup of STATE.urlWatchCleanups) {
      try {
        cleanup();
      } catch {
      }
    }
    STATE.urlWatchCleanups = [];
    stopCurrentOverlay({ restoreOriginal: true });
    if (window.__videolingoContentProtocolVersion === CONTENT_PROTOCOL_VERSION) {
      delete window.__videolingoContentProtocolVersion;
    }
  }

  async function fetchBlobUrl(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`Failed to fetch audio: HTTP ${response.status}`);
    }
    const blob = await response.blob();
    return URL.createObjectURL(blob);
  }

  async function fetchText(url) {
    const response = await fetch(url, { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`Failed to fetch subtitles: HTTP ${response.status}`);
    }
    return response.text();
  }

  async function applyOverlay(message) {
    if (!STATE.active) {
      return;
    }
    const video = findVideo();
    if (!video) {
      throw new Error("No video element found");
    }

    if (STATE.jobId === message.jobId && STATE.audio && STATE.video === video) {
      updatePosition();
      updateSubtitle();
      await syncAudio(!video.paused);
      return;
    }

    stopCurrentOverlay({ restoreOriginal: false });
    const overlayVersion = STATE.overlayVersion;
    ensureOverlay();
    removeForeignDubAudios();

    STATE.jobId = message.jobId;
    STATE.video = video;
    let subtitleText;
    let audioObjectUrl;
    try {
      subtitleText = await fetchText(message.subtitleUrl);
      if (overlayVersion !== STATE.overlayVersion) {
        return;
      }
      audioObjectUrl = await fetchBlobUrl(message.audioUrl);
    } catch (error) {
      if (overlayVersion === STATE.overlayVersion) {
        STATE.jobId = null;
        STATE.video = null;
      }
      throw error;
    }
    if (overlayVersion !== STATE.overlayVersion) {
      URL.revokeObjectURL(audioObjectUrl);
      return;
    }

    STATE.cues = parseSrt(subtitleText);
    STATE.audioObjectUrl = audioObjectUrl;
    const audio = document.createElement("audio");
    audio.dataset.videolingoDubAudio = "1";
    audio.dataset.videolingoInstance = INSTANCE_ID;
    audio.src = audioObjectUrl;
    audio.style.display = "none";
    document.documentElement.appendChild(audio);
    STATE.dubAudios.add(audio);
    STATE.audio = audio;
    STATE.audio.preload = "auto";
    STATE.audio.volume = 1;
    STATE.audio.playbackRate = video.playbackRate || 1;
    resetVideoProgressWatch(video);

    enforceOriginalMuted();

    addListener(video, "play", markVideoReady);
    addListener(video, "pause", () => syncAudio(false));
    addListener(video, "seeking", () => {
      resetVideoProgressWatch();
      syncAudio(false);
    });
    addListener(video, "seeked", markVideoReady);
    addListener(video, "waiting", markVideoBuffering);
    addListener(video, "stalled", markVideoBuffering);
    addListener(video, "emptied", markVideoBuffering);
    addListener(video, "error", markVideoBuffering);
    addListener(video, "playing", markVideoReady);
    addListener(video, "canplay", markVideoReady);
    addListener(video, "canplaythrough", markVideoReady);
    addListener(video, "timeupdate", () => {
      if (STATE.videoWaiting || (STATE.audio && STATE.audio.paused && !video.paused)) {
        markVideoReady();
      }
    });
    addListener(video, "ratechange", () => syncAudio(false));
    addListener(video, "volumechange", enforceOriginalMuted);
    addListener(document, "play", enforceOriginalMutedOnMediaEvent, true);
    addListener(document, "playing", enforceOriginalMutedOnMediaEvent, true);
    addListener(document, "volumechange", enforceOriginalMutedOnMediaEvent, true);
    addListener(window, "resize", updatePosition);
    addListener(window, "scroll", updatePosition);
    addListener(document, "fullscreenchange", updatePosition);
    addListener(window, "keydown", blockYoutubeVolumeKeys, true);

    if (typeof ResizeObserver === "function") {
      STATE.resizeObserver = new ResizeObserver(updatePosition);
      STATE.resizeObserver.observe(video);
    }

    STATE.timer = setInterval(() => {
      updateSubtitle();
      syncAudio(false);
    }, 150);

    updatePosition();
    updateSubtitle();
    await syncAudio(!video.paused, { scanDom: true });
  }

  function currentOverlayState() {
    const video = findVideo();
    const hasCurrentAudio = Boolean(STATE.audio && STATE.dubAudios.has(STATE.audio));
    if (STATE.active && hasCurrentAudio) {
      removeForeignDubAudios(STATE.audio);
      enforceOriginalMuted();
      updatePosition();
      updateSubtitle();
    }
    return {
      ok: STATE.active,
      protocolVersion: CONTENT_PROTOCOL_VERSION,
      instanceId: INSTANCE_ID,
      jobId: STATE.jobId,
      hasAudio: hasCurrentAudio,
      sameVideo: Boolean(video && STATE.video === video)
    };
  }

  function notifyUrlChanged() {
    if (!STATE.active) {
      return;
    }
    if (STATE.lastUrl === location.href) {
      return;
    }
    STATE.lastUrl = location.href;
    stopCurrentOverlay();
    chrome.runtime.sendMessage({
      type: "VIDEOLINGO_URL_CHANGED",
      url: location.href
    }).catch(() => {});
  }

  function requestPlaySync(force = false) {
    if (!STATE.active || STATE.audio) {
      return;
    }
    const now = performance.now();
    if (!force && now - STATE.lastPlaySyncMs < 2000) {
      return;
    }
    STATE.lastPlaySyncMs = now;
    chrome.runtime.sendMessage({
      type: "VIDEOLINGO_VIDEO_PLAYING",
      url: location.href
    }).catch(() => {});
  }

  function handleDocumentMediaPlay(event) {
    if (!STATE.active || STATE.audio) {
      return;
    }
    if (event.target && event.target.tagName === "VIDEO") {
      requestPlaySync(false);
    }
  }

  function watchUrlChanges() {
    STATE.urlWatchTimer = setInterval(notifyUrlChanged, 1000);
    window.addEventListener("yt-navigate-finish", notifyUrlChanged);
    window.addEventListener("popstate", notifyUrlChanged);
    document.addEventListener("play", handleDocumentMediaPlay, true);
    document.addEventListener("playing", handleDocumentMediaPlay, true);
    STATE.urlWatchCleanups.push(() => {
      window.removeEventListener("yt-navigate-finish", notifyUrlChanged);
      window.removeEventListener("popstate", notifyUrlChanged);
      document.removeEventListener("play", handleDocumentMediaPlay, true);
      document.removeEventListener("playing", handleDocumentMediaPlay, true);
    });

    const originalPushState = history.pushState;
    const originalReplaceState = history.replaceState;
    const wrappedPushState = function pushState(...args) {
      const result = originalPushState.apply(this, args);
      setTimeout(notifyUrlChanged, 0);
      return result;
    };
    const wrappedReplaceState = function replaceState(...args) {
      const result = originalReplaceState.apply(this, args);
      setTimeout(notifyUrlChanged, 0);
      return result;
    };
    history.pushState = wrappedPushState;
    history.replaceState = wrappedReplaceState;
    STATE.urlWatchCleanups.push(() => {
      if (history.pushState === wrappedPushState) {
        history.pushState = originalPushState;
      }
      if (history.replaceState === wrappedReplaceState) {
        history.replaceState = originalReplaceState;
      }
    });
  }

  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    (async () => {
      if (message.type === "PING") {
        sendResponse({ ok: STATE.active, protocolVersion: CONTENT_PROTOCOL_VERSION, instanceId: INSTANCE_ID });
        return;
      }
      if (message.type === "VIDEOLINGO_APPLY_OVERLAY") {
        await applyOverlay(message);
        sendResponse({ ok: true });
        return;
      }
      if (message.type === "VIDEOLINGO_STOP_OVERLAY") {
        stopCurrentOverlay();
        sendResponse({ ok: true });
        return;
      }
      if (message.type === "VIDEOLINGO_GET_OVERLAY_STATE") {
        sendResponse(currentOverlayState());
        return;
      }
      sendResponse({ ok: false, error: "Unknown message type" });
    })().catch((error) => {
      sendResponse({ ok: false, error: error.message || String(error) });
    });
    return true;
  });

  watchUrlChanges();
  chrome.runtime.sendMessage({
    type: "VIDEOLINGO_URL_CHANGED",
    url: location.href,
    initial: true
  }).catch(() => {});
})();
