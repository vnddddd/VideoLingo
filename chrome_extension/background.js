const BRIDGE_ORIGIN = "http://127.0.0.1:8765";
const POLL_ALARM = "videolingo-poll";
const CONTENT_PROTOCOL_VERSION = 3;
const ACTIVE_POLL_INTERVAL_MS = 3000;
const TAB_PREFS_STORAGE_KEY = "videolingoTabDubPrefs";
const tabDubPrefs = new Map();
const watchedJobIds = new Set();
let activePollTimer = null;
let tabPrefsLoaded = null;

async function ensureTabPrefsLoaded() {
  if (!tabPrefsLoaded) {
    tabPrefsLoaded = (async () => {
      try {
        const store = chrome.storage?.session || chrome.storage?.local;
        if (!store) {
          return;
        }
        const items = await store.get(TAB_PREFS_STORAGE_KEY);
        const saved = items?.[TAB_PREFS_STORAGE_KEY];
        if (saved && typeof saved === "object") {
          for (const [key, pref] of Object.entries(saved)) {
            const tabId = Number(key);
            if (Number.isFinite(tabId) && pref && typeof pref === "object") {
              tabDubPrefs.set(tabId, pref);
            }
          }
        }
      } catch {
      }
    })();
  }
  return tabPrefsLoaded;
}

async function persistTabPrefs() {
  try {
    const store = chrome.storage?.session || chrome.storage?.local;
    if (!store) {
      return;
    }
    const serialized = {};
    for (const [tabId, pref] of tabDubPrefs.entries()) {
      serialized[String(tabId)] = pref;
    }
    await store.set({ [TAB_PREFS_STORAGE_KEY]: serialized });
  } catch {
  }
}

function isYouTubeHost(host) {
  return host === "youtu.be" || host === "youtube.com" || host.endsWith(".youtube.com");
}

function isBilibiliHost(host) {
  return host === "bilibili.com" || host.endsWith(".bilibili.com");
}

function isSupportedSiteUrl(url) {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return isYouTubeHost(host) || isBilibiliHost(host);
  } catch {
    return false;
  }
}

function bilibiliVideoIdFromUrl(parsed) {
  const match = parsed.pathname.match(/^\/video\/(BV[0-9A-Za-z]{10}|av\d+)/i);
  const bvid = match ? match[1] : parsed.searchParams.get("bvid") || "";
  if (!/^(BV[0-9A-Za-z]{10}|av\d+)$/i.test(bvid)) {
    return "";
  }
  const page = Number.parseInt(parsed.searchParams.get("p") || "1", 10);
  return page > 1 ? `${bvid}_p${page}` : bvid;
}

function videoIdFromUrl(url) {
  try {
    const parsed = new URL(url);
    const host = parsed.hostname.toLowerCase();
    if (isBilibiliHost(host)) {
      return bilibiliVideoIdFromUrl(parsed);
    }
    if (!isYouTubeHost(host)) {
      return "";
    }

    const parts = parsed.pathname.split("/").filter(Boolean);
    if (host === "youtu.be") {
      return parts[0] || "";
    }
    if (parsed.pathname === "/watch") {
      return parsed.searchParams.get("v") || "";
    }
    if (parts.length >= 2 && ["shorts", "embed", "live"].includes(parts[0])) {
      return parts[1] || "";
    }
  } catch {
    return "";
  }
  return "";
}

function isSupportedVideoUrl(url) {
  return Boolean(videoIdFromUrl(url));
}

async function clearTabPreference(tabId) {
  await ensureTabPrefsLoaded();
  if (tabDubPrefs.delete(tabId)) {
    await persistTabPrefs();
  }
}

async function isDubDisabledForTab(tabId, videoId) {
  await ensureTabPrefsLoaded();
  const pref = tabDubPrefs.get(tabId);
  if (!pref) {
    return false;
  }
  if (pref.videoId !== videoId) {
    tabDubPrefs.delete(tabId);
    await persistTabPrefs();
    return false;
  }
  return pref.disabled === true;
}

async function setDubDisabledForTab(tabId, videoId, disabled) {
  await ensureTabPrefsLoaded();
  if (disabled) {
    tabDubPrefs.set(tabId, { videoId, disabled: true });
    await persistTabPrefs();
    return;
  }
  const pref = tabDubPrefs.get(tabId);
  if (!pref || pref.videoId === videoId) {
    if (tabDubPrefs.delete(tabId)) {
      await persistTabPrefs();
    }
  }
}

async function activeTab() {
  const tabs = await chrome.tabs.query({ active: true, currentWindow: true });
  return tabs[0] || null;
}

async function getSiteCookies(pageUrl) {
  const urls = isBilibiliHost(new URL(pageUrl).hostname.toLowerCase())
    ? ["https://www.bilibili.com/"]
    : [
      "https://www.youtube.com/",
      "https://youtube.com/",
      "https://m.youtube.com/",
      "https://accounts.google.com/",
      "https://www.google.com/"
    ];
  const byKey = new Map();
  for (const url of urls) {
    const cookies = await chrome.cookies.getAll({ url });
    for (const cookie of cookies) {
      const key = `${cookie.domain}\n${cookie.path}\n${cookie.name}`;
      byKey.set(key, cookie);
    }
  }
  return Array.from(byKey.values());
}

async function lookupUrl(url) {
  const response = await fetch(`${BRIDGE_ORIGIN}/lookup?url=${encodeURIComponent(url)}`, {
    cache: "no-store"
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || `Bridge returned HTTP ${response.status}`);
  }
  return body;
}

async function fetchJob(jobId) {
  const response = await fetch(`${BRIDGE_ORIGIN}/jobs/${jobId}`, { cache: "no-store" });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || `Bridge returned HTTP ${response.status}`);
  }
  return body;
}

function absoluteOutputUrls(job) {
  if (!job || !job.outputs) {
    return null;
  }
  return {
    audioUrl: new URL(job.outputs.audio, BRIDGE_ORIGIN).href,
    subtitleUrl: new URL(job.outputs.subtitle, BRIDGE_ORIGIN).href,
    logUrl: new URL(job.outputs.log, BRIDGE_ORIGIN).href
  };
}

async function ensureContentScript(tabId) {
  try {
    const response = await chrome.tabs.sendMessage(tabId, { type: "PING" });
    if (response && response.ok && response.protocolVersion === CONTENT_PROTOCOL_VERSION) {
      return;
    }
    await chrome.tabs.sendMessage(tabId, { type: "VIDEOLINGO_STOP_OVERLAY" }).catch(() => {});
  } catch {
  }
  await chrome.scripting.executeScript({
    target: { tabId },
    files: ["content.js"]
  });
}

async function stopOverlayToTab(tabId) {
  await ensureContentScript(tabId);
  await chrome.tabs.sendMessage(tabId, { type: "VIDEOLINGO_STOP_OVERLAY" });
}

async function overlayStateForTab(tabId) {
  await ensureContentScript(tabId);
  try {
    return await chrome.tabs.sendMessage(tabId, { type: "VIDEOLINGO_GET_OVERLAY_STATE" });
  } catch {
    return null;
  }
}

async function applyOverlayToTab(tabId, job) {
  const urls = absoluteOutputUrls(job);
  if (!urls) {
    throw new Error("Job outputs are not ready");
  }
  await ensureContentScript(tabId);
  const state = await overlayStateForTab(tabId);
  if (state && state.ok && state.jobId === job.id && state.hasAudio && state.sameVideo) {
    return;
  }
  await chrome.tabs.sendMessage(tabId, {
    type: "VIDEOLINGO_APPLY_OVERLAY",
    jobId: job.id,
    ...urls
  });
}

async function syncMatchingTabsForJob(job) {
  if (!job || job.status !== "done" || !job.video_id) {
    return;
  }
  const tabs = await chrome.tabs.query({});
  await Promise.allSettled(
    tabs
      .filter((tab) => tab.id && tab.url && videoIdFromUrl(tab.url) === job.video_id)
      .map(async (tab) => {
        if (await isDubDisabledForTab(tab.id, job.video_id)) {
          await stopOverlayToTab(tab.id).catch(() => {});
        } else {
          await applyOverlayToTab(tab.id, job).catch(() => {});
        }
      })
  );
}

function scheduleActiveJobPoll() {
  if (activePollTimer || watchedJobIds.size === 0) {
    return;
  }
  activePollTimer = setTimeout(async () => {
    activePollTimer = null;
    for (const jobId of Array.from(watchedJobIds)) {
      try {
        const job = await fetchJob(jobId);
        if (!job || !["queued", "running"].includes(job.status)) {
          watchedJobIds.delete(jobId);
          if (job && job.status === "done") {
            await syncMatchingTabsForJob(job);
          }
        }
      } catch {
        // Keep watching until the bridge responds or the alarm takes over.
      }
    }
    if (watchedJobIds.size > 0) {
      scheduleActiveJobPoll();
    }
  }, ACTIVE_POLL_INTERVAL_MS);
}

function watchActiveJob(job) {
  if (job && job.id && ["queued", "running"].includes(job.status)) {
    watchedJobIds.add(job.id);
    scheduleActiveJobPoll();
  }
}

async function syncTabWithCache(tabId, url) {
  const videoId = url ? videoIdFromUrl(url) : "";
  if (!tabId || !url || !videoId) {
    if (tabId) {
      await clearTabPreference(tabId);
      await stopOverlayToTab(tabId).catch(() => {});
    }
    return null;
  }

  let lookup;
  try {
    lookup = await lookupUrl(url);
  } catch {
    return null;
  }

  const job = lookup.job || null;
  if (job && job.status === "done") {
    if (await isDubDisabledForTab(tabId, videoId)) {
      await stopOverlayToTab(tabId).catch(() => {});
    } else {
      await applyOverlayToTab(tabId, job).catch(() => {});
    }
  } else {
    watchActiveJob(job);
    await stopOverlayToTab(tabId).catch(() => {});
  }
  return job;
}

async function syncActiveVideoTabs() {
  // If Chrome restarted the MV3 service worker mid-job, resume fast polling
  // for whatever job the bridge is currently processing.
  try {
    const response = await fetch(`${BRIDGE_ORIGIN}/health`, { cache: "no-store" });
    if (response.ok) {
      const body = await response.json().catch(() => ({}));
      if (body?.active_job) {
        watchActiveJob(body.active_job);
      }
    }
  } catch {
  }

  const tabs = await chrome.tabs.query({ active: true });
  await Promise.allSettled(
    tabs
      .filter((tab) => tab.id && tab.url && isSupportedSiteUrl(tab.url))
      .map((tab) => syncTabWithCache(tab.id, tab.url))
  );
}

async function jobForTab(tab) {
  if (!tab || !tab.url || !isSupportedVideoUrl(tab.url)) {
    return null;
  }
  const lookup = await lookupUrl(tab.url);
  return lookup.job || null;
}

async function startCurrentTabJob(tabId) {
  const tab = tabId ? await chrome.tabs.get(tabId) : await activeTab();
  if (!tab || !tab.url || !isSupportedVideoUrl(tab.url)) {
    throw new Error("Open a YouTube or Bilibili video tab first");
  }

  const cookies = await getSiteCookies(tab.url);
  const response = await fetch(`${BRIDGE_ORIGIN}/jobs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      url: tab.url,
      title: tab.title || "",
      cookies
    })
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || `Bridge returned HTTP ${response.status}`);
  }

  const job = { ...body, tabId: tab.id, pageUrl: tab.url, pageTitle: tab.title || "" };
  await chrome.alarms.create(POLL_ALARM, { periodInMinutes: 1 });
  if (job.status === "done") {
    await setDubDisabledForTab(tab.id, videoIdFromUrl(tab.url), false);
    await applyOverlayToTab(tab.id, job).catch(() => {});
  } else {
    watchActiveJob(job);
    await stopOverlayToTab(tab.id).catch(() => {});
  }
  return job;
}

async function pollCurrentTab(tabId) {
  const tab = tabId ? await chrome.tabs.get(tabId) : await activeTab();
  if (!tab || !tab.url || !isSupportedVideoUrl(tab.url)) {
    return null;
  }
  let job = await jobForTab(tab);
  if (job && ["queued", "running"].includes(job.status)) {
    job = await fetchJob(job.id);
    watchActiveJob(job);
  }
  if (job && job.status === "done" && tab.id) {
    const videoId = videoIdFromUrl(tab.url);
    if (await isDubDisabledForTab(tab.id, videoId)) {
      await stopOverlayToTab(tab.id).catch(() => {});
    } else {
      await applyOverlayToTab(tab.id, job).catch(() => {});
    }
  }
  return job;
}

async function toggleCurrentDub(tabId) {
  const tab = tabId ? await chrome.tabs.get(tabId) : await activeTab();
  if (!tab || !tab.id || !tab.url || !isSupportedVideoUrl(tab.url)) {
    throw new Error("Open a YouTube or Bilibili video tab first");
  }
  const job = await jobForTab(tab);
  if (!job || job.status !== "done") {
    throw new Error("This video has no completed VideoLingo dub yet");
  }
  const videoId = videoIdFromUrl(tab.url);
  const disabled = await isDubDisabledForTab(tab.id, videoId);
  if (disabled) {
    await setDubDisabledForTab(tab.id, videoId, false);
    await applyOverlayToTab(tab.id, job);
    return { job, playbackMode: "dub" };
  }
  await setDubDisabledForTab(tab.id, videoId, true);
  await stopOverlayToTab(tab.id);
  return { job, playbackMode: "original" };
}

chrome.alarms.onAlarm.addListener((alarm) => {
  if (alarm.name === POLL_ALARM) {
    syncActiveVideoTabs().catch(() => {});
  }
});

chrome.tabs.onActivated.addListener(({ tabId }) => {
  chrome.tabs.get(tabId).then((tab) => {
    if (tab.url && isSupportedSiteUrl(tab.url)) {
      syncTabWithCache(tabId, tab.url).catch(() => {});
    }
  }).catch(() => {});
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  const url = changeInfo.url || tab.url || "";
  if (changeInfo.status === "loading") {
    clearTabPreference(tabId).catch(() => {});
  }
  if ((changeInfo.url || changeInfo.status === "complete") && isSupportedSiteUrl(url)) {
    syncTabWithCache(tabId, url).catch(() => {});
  }
});

chrome.tabs.onRemoved.addListener((tabId) => {
  clearTabPreference(tabId).catch(() => {});
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  (async () => {
    if (message.type === "VIDEOLINGO_URL_CHANGED") {
      const tabId = sender.tab?.id;
      if (tabId && message.url) {
        if (message.initial) {
          await clearTabPreference(tabId);
        }
        const job = await syncTabWithCache(tabId, message.url);
        sendResponse({ ok: true, job });
        return;
      }
      sendResponse({ ok: true, job: null });
      return;
    }
    if (message.type === "VIDEOLINGO_VIDEO_PLAYING") {
      const tabId = sender.tab?.id;
      const url = message.url || sender.tab?.url || "";
      const videoId = url ? videoIdFromUrl(url) : "";
      if (tabId && videoId) {
        const lookup = await lookupUrl(url).catch(() => null);
        const job = lookup?.job || null;
        if (job && job.status === "done") {
          if (!(await isDubDisabledForTab(tabId, videoId))) {
            await applyOverlayToTab(tabId, job).catch(() => {});
          }
        } else if (job) {
          watchActiveJob(job);
        }
        sendResponse({ ok: true, job });
        return;
      }
      sendResponse({ ok: true, job: null });
      return;
    }
    if (message.type === "VIDEOLINGO_GET_STATE") {
      const tab = await activeTab();
      let job = null;
      let playbackMode = "none";
      if (tab && tab.url && isSupportedVideoUrl(tab.url)) {
        job = await jobForTab(tab).catch(() => null);
        if (job && job.status === "done") {
          const disabled = await isDubDisabledForTab(tab.id, videoIdFromUrl(tab.url));
          playbackMode = disabled ? "original" : "dub";
          if (!disabled) {
            // Popup refresh() skips VIDEOLINGO_POLL once status flips to "done",
            // so make sure the tab actually has the overlay attached here.
            await applyOverlayToTab(tab.id, job).catch(() => {});
          }
        } else if (job) {
          watchActiveJob(job);
        }
      }
      sendResponse({ ok: true, tab, job, playbackMode });
      return;
    }
    if (message.type === "VIDEOLINGO_START_CURRENT_TAB") {
      const job = await startCurrentTabJob(message.tabId);
      sendResponse({ ok: true, job });
      return;
    }
    if (message.type === "VIDEOLINGO_POLL") {
      const job = await pollCurrentTab(message.tabId);
      sendResponse({ ok: true, job });
      return;
    }
    if (message.type === "VIDEOLINGO_TOGGLE_CURRENT_DUB") {
      const result = await toggleCurrentDub(message.tabId);
      sendResponse({ ok: true, ...result });
      return;
    }
    if (message.type === "VIDEOLINGO_CLEAR_JOB") {
      const tab = await activeTab();
      if (tab?.id) {
        await stopOverlayToTab(tab.id).catch(() => {});
      }
      sendResponse({ ok: true });
      return;
    }
    sendResponse({ ok: false, error: "Unknown message type" });
  })().catch((error) => {
    sendResponse({ ok: false, error: error.message || String(error) });
  });
  return true;
});

chrome.alarms.create(POLL_ALARM, { periodInMinutes: 1 }).catch(() => {});
