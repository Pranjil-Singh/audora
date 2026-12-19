(() => {
  "use strict";

  const state = {
    projects: [],
    voices: [],
    activeProjectId: null,
    activeProject: null,
    activeSummary: null,
    activeChapterIndex: 0,
    activeTab: "cast",
    isDirty: false,
    lineAudioStatus: {}, // lineId -> { audioUrl, cached }
    cueAudioUrls: {},    // cueId -> url
  };

  // DOM refs
  const el = {
    importForm: document.getElementById("import-form"),
    importFile: document.getElementById("import-file"),
    importName: document.getElementById("import-name"),
    importBtn: document.getElementById("import-btn"),
    importStatus: document.getElementById("import-status"),
    refreshProjectsBtn: document.getElementById("refresh-projects-btn"),
    projectsList: document.getElementById("projects-list"),

    emptyState: document.getElementById("empty-state"),
    workspace: document.getElementById("project-workspace"),
    projectTitle: document.getElementById("project-title"),
    projectAuthor: document.getElementById("project-author"),
    chapterSelect: document.getElementById("chapter-select"),
    dirtyBadge: document.getElementById("dirty-badge"),
    saveBtn: document.getElementById("save-btn"),
    renderBtn: document.getElementById("render-btn"),
    renderStatusBar: document.getElementById("render-status-bar"),
    renderStatusText: document.getElementById("render-status-text"),

    tabButtons: Array.from(document.querySelectorAll(".tab-btn")),
    tabPanels: {
      cast: document.getElementById("tab-cast"),
      script: document.getElementById("tab-script"),
      soundscape: document.getElementById("tab-soundscape"),
    },
    castCount: document.getElementById("cast-count"),
    linesCount: document.getElementById("lines-count"),
    cuesCount: document.getElementById("cues-count"),

    addCharacterBtn: document.getElementById("add-character-btn"),
    newCharForm: document.getElementById("new-character-form"),
    newCharId: document.getElementById("new-char-id"),
    newCharName: document.getElementById("new-char-name"),
    newCharGender: document.getElementById("new-char-gender"),
    newCharAge: document.getElementById("new-char-age"),
    cancelNewCharBtn: document.getElementById("cancel-new-char-btn"),
    castGrid: document.getElementById("cast-grid"),

    scriptList: document.getElementById("script-list"),
    addCueBtn: document.getElementById("add-cue-btn"),
    cuesList: document.getElementById("cues-list"),

    bottomPlayer: document.getElementById("bottom-player"),
    playerTitle: document.getElementById("player-title"),
    audiobookAudio: document.getElementById("audiobook-audio"),
    downloadMp3Link: document.getElementById("download-mp3-link"),
    toastContainer: document.getElementById("toast-container"),
  };

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showToast(message, type = "info") {
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    el.toastContainer.appendChild(toast);
    window.setTimeout(() => {
      toast.remove();
    }, 4500);
  }

  async function apiFetch(url, options = {}) {
    const response = await fetch(url, options);
    const contentType = response.headers.get("content-type") || "";
    let payload = null;
    if (contentType.includes("application/json")) {
      payload = await response.json();
    } else if (!response.ok) {
      payload = await response.text();
    }

    if (!response.ok) {
      const detail =
        payload && typeof payload === "object" && payload.detail
          ? payload.detail
          : typeof payload === "string" && payload
          ? payload
          : `Request failed with status ${response.status}`;
      throw new Error(detail);
    }
    return payload;
  }

  function setDirty(dirty) {
    state.isDirty = dirty;
    if (dirty) {
      el.dirtyBadge.textContent = "Unsaved changes";
      el.dirtyBadge.className = "status-badge dirty";
    } else {
      el.dirtyBadge.textContent = "Saved";
      el.dirtyBadge.className = "status-badge saved";
    }
  }

  function getActiveChapter() {
    if (!state.activeProject || !state.activeProject.chapters.length) {
      return null;
    }
    return state.activeProject.chapters[state.activeChapterIndex] || state.activeProject.chapters[0];
  }

  function setButtonBusy(button, isBusy, busyLabel, idleLabel) {
    button.disabled = isBusy;
    const labelEl = button.querySelector(".btn-label");
    const spinnerEl = button.querySelector(".spinner");
    if (labelEl) {
      labelEl.textContent = isBusy ? busyLabel : idleLabel;
    }
    if (spinnerEl) {
      spinnerEl.classList.toggle("hidden", !isBusy);
    }
  }

  function updateBottomPlayer(audiobookUrl = null) {
    if (!state.activeProject || !state.activeProjectId) {
      el.bottomPlayer.classList.add("hidden");
      return;
    }
    const summary = state.projects.find((p) => p.id === state.activeProjectId);
    const hasAudio = Boolean(audiobookUrl) || Boolean(summary && summary.has_audiobook);
    if (!hasAudio) {
      el.bottomPlayer.classList.add("hidden");
      return;
    }

    const url =
      audiobookUrl ||
      `/api/projects/${encodeURIComponent(state.activeProjectId)}/output/audiobook.mp3?t=${Date.now()}`;
    el.playerTitle.textContent = state.activeProject.title || state.activeProjectId;
    el.audiobookAudio.src = url;
    el.downloadMp3Link.href = `/api/projects/${encodeURIComponent(
      state.activeProjectId
    )}/output/audiobook.mp3`;
    el.downloadMp3Link.download = `${state.activeProjectId}-audiobook.mp3`;
    el.bottomPlayer.classList.remove("hidden");
  }

  function renderProjectsList() {
    if (!state.projects.length) {
      el.projectsList.innerHTML = `<p class="empty-hint">No projects yet. Import a book above.</p>`;
      return;
    }

    el.projectsList.innerHTML = state.projects
      .map((proj) => {
        const isActive = proj.id === state.activeProjectId;
        const audioBadge = proj.has_audiobook ? `<span class="mini-pill">Audio Ready</span>` : "";
        return `
          <button type="button" class="project-item ${isActive ? "active" : ""}" data-project-id="${escapeHtml(proj.id)}">
            <div class="project-item-title">
              <span>${escapeHtml(proj.title)}</span>
              ${audioBadge}
            </div>
            <div class="project-item-meta">
              ${escapeHtml(proj.author)} · ${proj.chapter_count} ch · ${proj.character_count} cast
            </div>
          </button>
        `;
      })
      .join("");

    el.projectsList.querySelectorAll(".project-item").forEach((btn) => {
      btn.addEventListener("click", () => {
        const projectId = btn.dataset.projectId;
        if (projectId) {
          loadProjectById(projectId);
        }
      });
    });
  }

  function buildVoiceOptionsHtml(selectedVoiceId) {
    if (!state.voices.length) {
      return `<option value="${escapeHtml(selectedVoiceId)}">${escapeHtml(selectedVoiceId)}</option>`;
    }

    const groups = new Map();
    for (const v of state.voices) {
      const groupLabel = `${v.gender.charAt(0).toUpperCase() + v.gender.slice(1)} (${v.language})`;
      if (!groups.has(groupLabel)) {
        groups.set(groupLabel, []);
      }
      groups.get(groupLabel).push(v);
    }

    let html = "";
    let foundSelected = false;
    for (const [label, items] of groups.entries()) {
      html += `<optgroup label="${escapeHtml(label)}">`;
      for (const v of items) {
        const selected = v.id === selectedVoiceId ? "selected" : "";
        if (selected) foundSelected = true;
        html += `<option value="${escapeHtml(v.id)}" ${selected}>${escapeHtml(v.name)} — ${escapeHtml(v.id)}</option>`;
      }
      html += `</optgroup>`;
    }

    if (!foundSelected && selectedVoiceId) {
      html = `<option value="${escapeHtml(selectedVoiceId)}" selected>${escapeHtml(selectedVoiceId)} (custom)</option>` + html;
    }
    return html;
  }

  function renderHeader() {
    const project = state.activeProject;
    if (!project) {
      el.emptyState.classList.remove("hidden");
      el.workspace.classList.add("hidden");
      return;
    }

    el.emptyState.classList.add("hidden");
    el.workspace.classList.remove("hidden");

    el.projectTitle.value = project.title || "";
    el.projectAuthor.value = project.author || "";

    el.chapterSelect.innerHTML = project.chapters
      .map(
        (ch, idx) =>
          `<option value="${idx}" ${idx === state.activeChapterIndex ? "selected" : ""}>Ch ${ch.index}: ${escapeHtml(ch.title)}</option>`
      )
      .join("");

    const chapter = getActiveChapter();
    el.castCount.textContent = String(Object.keys(project.characters || {}).length);
    el.linesCount.textContent = String(chapter ? chapter.lines.length : 0);
    el.cuesCount.textContent = String(chapter ? chapter.scene_cues.length : 0);
  }

  function renderCastTab() {
    const project = state.activeProject;
    if (!project) return;
    const entries = Object.values(project.characters || {});
    el.castCount.textContent = String(entries.length);

    if (!entries.length) {
      el.castGrid.innerHTML = `<p class="empty-hint">No characters yet.</p>`;
      return;
    }

    el.castGrid.innerHTML = entries
      .map((char) => {
        const voice = char.voice || { provider: "kokoro_onnx", voice_id: "af_heart", speed: 1.0, pitch: 0.0 };
        const speed = Number(voice.speed ?? 1.0).toFixed(2);
        const pitch = Number(voice.pitch ?? 0.0).toFixed(1);
        return `
          <article class="card char-card" data-char-id="${escapeHtml(char.id)}">
            <div class="char-card-head">
              <span class="id-badge">${escapeHtml(char.id)}</span>
              <span class="muted-note">${escapeHtml(voice.provider || "kokoro_onnx")}</span>
            </div>

            <label class="field">
              <span>Name</span>
              <input type="text" data-field="name" value="${escapeHtml(char.name)}" />
            </label>

            <div class="slider-row">
              <label class="field">
                <span>Gender</span>
                <input type="text" data-field="gender" value="${escapeHtml(char.gender)}" />
              </label>
              <label class="field">
                <span>Age Range</span>
                <input type="text" data-field="age_range" value="${escapeHtml(char.age_range)}" />
              </label>
            </div>

            <label class="field">
              <span>Personality</span>
              <textarea rows="2" data-field="personality">${escapeHtml(char.personality)}</textarea>
            </label>

            <label class="field">
              <span>Voice</span>
              <select data-field="voice_id">${buildVoiceOptionsHtml(voice.voice_id)}</select>
            </label>

            <div class="slider-row">
              <label class="field">
                <div class="range-label">
                  <span>Speed</span>
                  <span class="range-value" data-readout="speed">${speed}x</span>
                </div>
                <input type="range" min="0.5" max="2.0" step="0.05" data-field="speed" value="${speed}" />
              </label>

              <label class="field">
                <div class="range-label">
                  <span>Pitch</span>
                  <span class="range-value" data-readout="pitch">${Number(pitch) >= 0 ? "+" : ""}${pitch}</span>
                </div>
                <input type="range" min="-5.0" max="5.0" step="0.5" data-field="pitch" value="${pitch}" />
              </label>
            </div>
          </article>
        `;
      })
      .join("");

    el.castGrid.querySelectorAll(".char-card").forEach((card) => {
      const charId = card.dataset.charId;
      const charObj = project.characters[charId];
      if (!charObj) return;

      card.querySelectorAll("[data-field]").forEach((input) => {
        const field = input.dataset.field;
        const eventName = input.tagName === "SELECT" || input.type === "range" ? "input" : "input";

        input.addEventListener(eventName, () => {
          if (field === "name") {
            charObj.name = input.value;
            renderScriptTab();
          } else if (field === "gender") {
            charObj.gender = input.value;
          } else if (field === "age_range") {
            charObj.age_range = input.value;
          } else if (field === "personality") {
            charObj.personality = input.value;
          } else if (field === "voice_id") {
            charObj.voice.voice_id = input.value;
          } else if (field === "speed") {
            const val = parseFloat(input.value);
            charObj.voice.speed = val;
            card.querySelector('[data-readout="speed"]').textContent = `${val.toFixed(2)}x`;
          } else if (field === "pitch") {
            const val = parseFloat(input.value);
            charObj.voice.pitch = val;
            card.querySelector('[data-readout="pitch"]').textContent = `${val >= 0 ? "+" : ""}${val.toFixed(1)}`;
          }
          setDirty(true);
        });
      });
    });
  }

  function renderScriptTab() {
    const project = state.activeProject;
    const chapter = getActiveChapter();
    if (!project || !chapter) {
      el.scriptList.innerHTML = `<p class="empty-hint">No chapter selected.</p>`;
      return;
    }

    el.linesCount.textContent = String(chapter.lines.length);
    const charEntries = Object.values(project.characters || {});

    if (!chapter.lines.length) {
      el.scriptList.innerHTML = `<p class="empty-hint">This chapter has no lines.</p>`;
      return;
    }

    el.scriptList.innerHTML = chapter.lines
      .map((line) => {
        const speakerOptions = charEntries
          .map(
            (c) =>
              `<option value="${escapeHtml(c.id)}" ${c.id === line.speaker_id ? "selected" : ""}>${escapeHtml(c.name)} (${escapeHtml(c.id)})</option>`
          )
          .join("");

        const cachedMeta = state.lineAudioStatus[line.id];
        const existingUrl =
          (cachedMeta && cachedMeta.audioUrl) ||
          (line.audio_cache_key ? `/api/audio/cache/${encodeURIComponent(line.audio_cache_key)}.wav` : "");
        const cacheBadge = cachedMeta
          ? `<span class="cache-pill">${cachedMeta.cached ? "Cache hit" : "Synthesized"}</span>`
          : line.audio_cache_key
          ? `<span class="cache-pill">Cached</span>`
          : "";

        return `
          <article class="card line-card" data-line-id="${escapeHtml(line.id)}">
            <div class="line-top">
              <span class="id-badge">${escapeHtml(line.id)}</span>
              <label class="field">
                <span>Speaker</span>
                <select data-field="speaker_id">${speakerOptions}</select>
              </label>
              <label class="field">
                <span>Emotion</span>
                <input type="text" list="emotion-presets" data-field="emotion" value="${escapeHtml(line.emotion || "neutral")}" />
              </label>
              <label class="field">
                <span>Pause (ms)</span>
                <input class="line-pause-input" type="number" min="0" step="50" data-field="pause_after_ms" value="${Number(line.pause_after_ms ?? 350)}" />
              </label>
            </div>

            <textarea rows="2" data-field="text">${escapeHtml(line.text)}</textarea>

            <div class="line-bottom">
              <div class="line-audio-wrap">
                <button type="button" class="btn btn-secondary btn-sm synth-line-btn">
                  <span class="btn-label">Play / Synthesize</span>
                  <span class="spinner hidden" aria-hidden="true"></span>
                </button>
                ${cacheBadge}
                <audio class="line-audio ${existingUrl ? "" : "hidden"}" controls preload="none" ${existingUrl ? `src="${escapeHtml(existingUrl)}"` : ""}></audio>
              </div>
              <span class="norm-preview">${line.normalized_text && line.normalized_text !== line.text ? `TTS: ${escapeHtml(line.normalized_text)}` : ""}</span>
            </div>
          </article>
        `;
      })
      .join("");

    el.scriptList.querySelectorAll(".line-card").forEach((card, idx) => {
      const line = chapter.lines[idx];
      if (!line) return;

      card.querySelectorAll("[data-field]").forEach((input) => {
        const field = input.dataset.field;
        input.addEventListener("input", () => {
          if (field === "speaker_id") {
            line.speaker_id = input.value;
          } else if (field === "emotion") {
            line.emotion = input.value;
          } else if (field === "pause_after_ms") {
            const parsed = parseInt(input.value, 10);
            line.pause_after_ms = Number.isNaN(parsed) ? 0 : Math.max(0, parsed);
          } else if (field === "text") {
            line.text = input.value;
          }
          setDirty(true);
        });
      });

      const synthBtn = card.querySelector(".synth-line-btn");
      synthBtn.addEventListener("click", async () => {
        await handleSynthesizeLine(line, card, synthBtn);
      });
    });
  }

  function renderSoundscapeTab() {
    const chapter = getActiveChapter();
    if (!chapter) {
      el.cuesList.innerHTML = `<p class="empty-hint">No chapter selected.</p>`;
      return;
    }

    el.cuesCount.textContent = String(chapter.scene_cues.length);
    if (!chapter.scene_cues.length) {
      el.cuesList.innerHTML = `<p class="empty-hint">No scene cues in this chapter. Click "+ Add Cue" to create ambience or SFX.</p>`;
      return;
    }

    const buildLineOptions = (selectedId, allowNull) => {
      let opts = allowNull ? `<option value="" ${!selectedId ? "selected" : ""}>(End of chapter / natural)</option>` : "";
      for (const l of chapter.lines) {
        const snippet = l.text.length > 42 ? `${l.text.slice(0, 42)}...` : l.text;
        opts += `<option value="${escapeHtml(l.id)}" ${l.id === selectedId ? "selected" : ""}>${escapeHtml(l.id)} — ${escapeHtml(snippet)}</option>`;
      }
      return opts;
    };

    el.cuesList.innerHTML = chapter.scene_cues
      .map((cue) => {
        const vol = Number(cue.volume_db ?? -16);
        const hasAudio = Boolean(cue.asset_path);
        const previewUrl =
          state.cueAudioUrls[cue.id] ||
          (hasAudio && state.activeProjectId
            ? `/api/projects/${encodeURIComponent(state.activeProjectId)}/cues/${encodeURIComponent(cue.id)}/audio`
            : "");

        return `
          <article class="card cue-card" data-cue-id="${escapeHtml(cue.id)}">
            <div class="cue-header">
              <div style="display:flex;align-items:center;gap:8px;">
                <span class="id-badge">${escapeHtml(cue.id)}</span>
                <span class="muted-note">${cue.asset_path ? `Asset: ${escapeHtml(cue.asset_path.split(/[\\/]/).pop())}` : "Unresolved"}</span>
              </div>
              <button type="button" class="btn btn-danger btn-xs delete-cue-btn">Delete</button>
            </div>

            <div class="cue-grid">
              <label class="field">
                <span>Type</span>
                <select data-field="cue_type">
                  <option value="ambience" ${cue.cue_type === "ambience" ? "selected" : ""}>ambience</option>
                  <option value="sfx" ${cue.cue_type === "sfx" ? "selected" : ""}>sfx</option>
                  <option value="music" ${cue.cue_type === "music" ? "selected" : ""}>music</option>
                </select>
              </label>

              <label class="field">
                <span>Description</span>
                <input type="text" data-field="description" value="${escapeHtml(cue.description)}" placeholder="e.g. steady rain on window panes" />
              </label>

              <label class="field">
                <span>Start Line</span>
                <select data-field="start_line_id">${buildLineOptions(cue.start_line_id, false)}</select>
              </label>

              <label class="field">
                <span>End Line</span>
                <select data-field="end_line_id">${buildLineOptions(cue.end_line_id, true)}</select>
              </label>
            </div>

            <div class="cue-controls">
              <div class="cue-sliders">
                <label class="field cue-volume-field">
                  <div class="range-label">
                    <span>Volume (dB)</span>
                    <span class="range-value" data-readout="volume_db">${vol.toFixed(0)} dB</span>
                  </div>
                  <input type="range" min="-30" max="0" step="1" data-field="volume_db" value="${vol}" />
                </label>

                <label class="checkbox-field">
                  <input type="checkbox" data-field="loop" ${cue.loop ? "checked" : ""} />
                  <span>Loop</span>
                </label>
              </div>

              <div class="cue-actions">
                <button type="button" class="btn btn-secondary btn-sm resolve-cue-btn">
                  <span class="btn-label">Auto-Resolve</span>
                  <span class="spinner hidden" aria-hidden="true"></span>
                </button>
                <input type="file" class="hidden upload-cue-input" accept=".wav,.mp3,.ogg" />
                <button type="button" class="btn btn-ghost btn-sm upload-cue-btn">Upload Audio</button>
                <button type="button" class="btn btn-ghost btn-sm preview-cue-btn" ${hasAudio ? "" : "disabled"}>Preview</button>
                <audio class="cue-audio ${previewUrl ? "" : "hidden"}" controls preload="none" ${previewUrl ? `src="${escapeHtml(previewUrl)}"` : ""}></audio>
              </div>
            </div>
          </article>
        `;
      })
      .join("");

    el.cuesList.querySelectorAll(".cue-card").forEach((card, idx) => {
      const cue = chapter.scene_cues[idx];
      if (!cue) return;

      card.querySelectorAll("[data-field]").forEach((input) => {
        const field = input.dataset.field;
        input.addEventListener("input", () => {
          if (field === "cue_type") {
            cue.cue_type = input.value;
          } else if (field === "description") {
            cue.description = input.value;
          } else if (field === "start_line_id") {
            cue.start_line_id = input.value;
          } else if (field === "end_line_id") {
            cue.end_line_id = input.value || null;
          } else if (field === "volume_db") {
            const val = parseFloat(input.value);
            cue.volume_db = val;
            card.querySelector('[data-readout="volume_db"]').textContent = `${val.toFixed(0)} dB`;
          } else if (field === "loop") {
            cue.loop = input.checked;
          }
          setDirty(true);
        });
      });

      card.querySelector(".delete-cue-btn").addEventListener("click", () => {
        chapter.scene_cues.splice(idx, 1);
        setDirty(true);
        renderSoundscapeTab();
      });

      const resolveBtn = card.querySelector(".resolve-cue-btn");
      resolveBtn.addEventListener("click", async () => {
        await handleResolveCue(cue, card, resolveBtn);
      });

      const uploadInput = card.querySelector(".upload-cue-input");
      const uploadBtn = card.querySelector(".upload-cue-btn");
      uploadBtn.addEventListener("click", () => uploadInput.click());
      uploadInput.addEventListener("change", async () => {
        if (uploadInput.files && uploadInput.files[0]) {
          await handleUploadCue(cue, uploadInput.files[0], card);
          uploadInput.value = "";
        }
      });

      const previewBtn = card.querySelector(".preview-cue-btn");
      previewBtn.addEventListener("click", () => {
        const audioEl = card.querySelector(".cue-audio");
        const url = `/api/projects/${encodeURIComponent(state.activeProjectId)}/cues/${encodeURIComponent(cue.id)}/audio?t=${Date.now()}`;
        state.cueAudioUrls[cue.id] = url;
        audioEl.src = url;
        audioEl.classList.remove("hidden");
        audioEl.play().catch(() => {});
      });
    });
  }

  function renderAllTabs() {
    renderHeader();
    renderCastTab();
    renderScriptTab();
    renderSoundscapeTab();
    updateBottomPlayer();
  }

  async function saveActiveProject(silent = false) {
    if (!state.activeProjectId || !state.activeProject) return;
    const saved = await apiFetch(`/api/projects/${encodeURIComponent(state.activeProjectId)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(state.activeProject),
    });
    state.activeProject = saved;
    setDirty(false);
    renderAllTabs();
    await refreshProjects();
    if (!silent) {
      showToast("Project saved.", "success");
    }
  }

  async function handleSynthesizeLine(line, card, button) {
    if (!state.activeProjectId) return;
    setButtonBusy(button, true, "Synthesizing...", "Play / Synthesize");
    try {
      if (state.isDirty) {
        await saveActiveProject(true);
      }
      const res = await apiFetch(
        `/api/projects/${encodeURIComponent(state.activeProjectId)}/lines/${encodeURIComponent(line.id)}/synthesize`,
        { method: "POST" }
      );
      line.audio_cache_key = res.cache_key;
      const audioUrl = `${res.audio_url}?t=${Date.now()}`;
      state.lineAudioStatus[line.id] = { audioUrl, cached: res.cached };

      renderScriptTab();
      const updatedCard = el.scriptList.querySelector(`[data-line-id="${CSS.escape(line.id)}"]`);
      const audioEl = updatedCard ? updatedCard.querySelector(".line-audio") : null;
      if (audioEl) {
        audioEl.src = audioUrl;
        audioEl.classList.remove("hidden");
        audioEl.play().catch(() => {});
      }
      showToast(res.cached ? `Loaded ${line.id} from cache.` : `Synthesized ${line.id}.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setButtonBusy(button, false, "Synthesizing...", "Play / Synthesize");
    }
  }

  async function handleResolveCue(cue, card, button) {
    if (!state.activeProjectId) return;
    setButtonBusy(button, true, "Resolving...", "Auto-Resolve");
    try {
      if (state.isDirty) {
        await saveActiveProject(true);
      }
      const res = await apiFetch(
        `/api/projects/${encodeURIComponent(state.activeProjectId)}/cues/${encodeURIComponent(cue.id)}/resolve`,
        { method: "POST" }
      );
      cue.asset_path = res.asset_path;
      const audioUrl = `${res.audio_url}?t=${Date.now()}`;
      state.cueAudioUrls[cue.id] = audioUrl;
      renderSoundscapeTab();
      const updatedCard = el.cuesList.querySelector(`[data-cue-id="${CSS.escape(cue.id)}"]`);
      const audioEl = updatedCard ? updatedCard.querySelector(".cue-audio") : null;
      if (audioEl) {
        audioEl.src = audioUrl;
        audioEl.classList.remove("hidden");
        audioEl.play().catch(() => {});
      }
      showToast(`Resolved audio for ${cue.id}.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setButtonBusy(button, false, "Resolving...", "Auto-Resolve");
    }
  }

  async function handleUploadCue(cue, file, card) {
    if (!state.activeProjectId) return;
    try {
      if (state.isDirty) {
        await saveActiveProject(true);
      }
      const formData = new FormData();
      formData.append("file", file);
      const res = await apiFetch(
        `/api/projects/${encodeURIComponent(state.activeProjectId)}/cues/${encodeURIComponent(cue.id)}/upload`,
        { method: "POST", body: formData }
      );
      cue.asset_path = res.asset_path;
      state.cueAudioUrls[cue.id] = `${res.audio_url}?t=${Date.now()}`;
      renderSoundscapeTab();
      showToast(`Uploaded custom audio for ${cue.id}.`, "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function loadProjectById(projectId) {
    try {
      const project = await apiFetch(`/api/projects/${encodeURIComponent(projectId)}`);
      state.activeProjectId = projectId;
      state.activeProject = project;
      state.activeChapterIndex = 0;
      state.lineAudioStatus = {};
      state.cueAudioUrls = {};
      setDirty(false);
      renderProjectsList();
      renderAllTabs();
    } catch (err) {
      showToast(err.message, "error");
    }
  }

  async function refreshProjects() {
    try {
      state.projects = await apiFetch("/api/projects");
      renderProjectsList();
      updateBottomPlayer();
    } catch (err) {
      showToast(`Failed to load projects: ${err.message}`, "error");
    }
  }

  async function loadVoices() {
    try {
      state.voices = await apiFetch("/api/voices");
    } catch (err) {
      showToast(`Failed to load voices: ${err.message}`, "error");
    }
  }

  // Event Listeners
  el.importForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const file = el.importFile.files && el.importFile.files[0];
    if (!file) {
      showToast("Please select a .txt or .epub file.", "error");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);
    if (el.importName.value.trim()) {
      formData.append("project_name", el.importName.value.trim());
    }

    setButtonBusy(el.importBtn, true, "Analyzing...", "Import & Analyze");
    el.importStatus.classList.remove("hidden");
    try {
      const res = await apiFetch("/api/projects", { method: "POST", body: formData });
      el.importForm.reset();
      await refreshProjects();
      state.activeProjectId = res.id;
      state.activeProject = res.project;
      state.activeChapterIndex = 0;
      state.lineAudioStatus = {};
      state.cueAudioUrls = {};
      setDirty(false);
      renderProjectsList();
      renderAllTabs();
      showToast(`Imported "${res.project.title}"!`, "success");
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setButtonBusy(el.importBtn, false, "Analyzing...", "Import & Analyze");
      el.importStatus.classList.add("hidden");
    }
  });

  el.refreshProjectsBtn.addEventListener("click", refreshProjects);

  el.projectTitle.addEventListener("input", () => {
    if (!state.activeProject) return;
    state.activeProject.title = el.projectTitle.value;
    setDirty(true);
  });

  el.projectAuthor.addEventListener("input", () => {
    if (!state.activeProject) return;
    state.activeProject.author = el.projectAuthor.value;
    setDirty(true);
  });

  el.chapterSelect.addEventListener("change", () => {
    state.activeChapterIndex = parseInt(el.chapterSelect.value, 10) || 0;
    renderHeader();
    renderScriptTab();
    renderSoundscapeTab();
  });

  el.saveBtn.addEventListener("click", async () => {
    try {
      await saveActiveProject(false);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  el.renderBtn.addEventListener("click", async () => {
    if (!state.activeProjectId) return;
    setButtonBusy(el.renderBtn, true, "Rendering...", "Render Audiobook");
    el.renderStatusBar.classList.remove("hidden");
    el.renderStatusText.textContent = "Synthesizing voices, resolving cues, and mastering MP3 with FFmpeg...";
    try {
      if (state.isDirty) {
        await saveActiveProject(true);
      }
      const res = await apiFetch(
        `/api/projects/${encodeURIComponent(state.activeProjectId)}/render`,
        { method: "POST" }
      );
      await loadProjectById(state.activeProjectId);
      await refreshProjects();
      const cacheBustedUrl = `${res.audiobook_url}?t=${Date.now()}`;
      updateBottomPlayer(cacheBustedUrl);
      const stats = res.stats || {};
      showToast(
        `Rendered audiobook (${stats.synthesized ?? 0} synthesized, ${stats.cached ?? 0} cached).`,
        "success"
      );
    } catch (err) {
      showToast(err.message, "error");
    } finally {
      setButtonBusy(el.renderBtn, false, "Rendering...", "Render Audiobook");
      el.renderStatusBar.classList.add("hidden");
    }
  });

  el.tabButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const targetTab = btn.dataset.tab;
      state.activeTab = targetTab;
      el.tabButtons.forEach((b) => b.classList.toggle("active", b === btn));
      Object.entries(el.tabPanels).forEach(([key, panel]) => {
        const active = key === targetTab;
        panel.classList.toggle("active", active);
        panel.classList.toggle("hidden", !active);
      });
    });
  });

  el.addCharacterBtn.addEventListener("click", () => {
    el.newCharForm.classList.remove("hidden");
    el.newCharId.focus();
  });

  el.cancelNewCharBtn.addEventListener("click", () => {
    el.newCharForm.classList.add("hidden");
    el.newCharForm.reset();
  });

  el.newCharForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!state.activeProject) return;
    const rawId = el.newCharId.value.trim().toLowerCase().replace(/[^a-z0-9_]+/g, "_").replace(/^_+|_+$/g, "");
    if (!rawId) {
      showToast("Please provide a valid character ID.", "error");
      return;
    }
    if (state.activeProject.characters[rawId]) {
      showToast(`Character '${rawId}' already exists.`, "error");
      return;
    }

    const defaultVoice = state.voices[0] ? state.voices[0].id : "af_heart";
    state.activeProject.characters[rawId] = {
      id: rawId,
      name: el.newCharName.value.trim() || rawId,
      aliases: [],
      gender: el.newCharGender.value.trim() || "neutral",
      age_range: el.newCharAge.value.trim() || "adult",
      personality: "unspecified",
      voice: {
        provider: "kokoro_onnx",
        voice_id: defaultVoice,
        speed: 1.0,
        pitch: 0.0,
      },
    };
    el.newCharForm.classList.add("hidden");
    el.newCharForm.reset();
    setDirty(true);
    renderAllTabs();
    showToast(`Added character '${rawId}'.`, "success");
  });

  el.addCueBtn.addEventListener("click", () => {
    const chapter = getActiveChapter();
    if (!chapter) return;
    if (!chapter.lines.length) {
      showToast("Cannot add a cue to a chapter with no dialogue lines.", "error");
      return;
    }

    const existingNums = chapter.scene_cues.map((c) => {
      const match = c.id.match(/_c(\d+)$/);
      return match ? parseInt(match[1], 10) : 0;
    });
    const nextNum = (existingNums.length ? Math.max(...existingNums) : 0) + 1;
    const cueId = `ch${chapter.index}_c${String(nextNum).padStart(3, "0")}`;

    chapter.scene_cues.push({
      id: cueId,
      cue_type: "ambience",
      start_line_id: chapter.lines[0].id,
      end_line_id: chapter.lines[chapter.lines.length - 1].id,
      description: "gentle room tone",
      asset_path: null,
      volume_db: -16.0,
      loop: true,
    });
    setDirty(true);
    renderSoundscapeTab();
  });

  // Boot
  async function init() {
    await Promise.all([loadVoices(), refreshProjects()]);
    if (state.projects.length > 0 && !state.activeProjectId) {
      await loadProjectById(state.projects[0].id);
    }
  }

  init();
})();
