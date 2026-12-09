(function () {
  "use strict";

  const editor = document.getElementById("editor");
  const editorPanes = document.getElementById("editor-panes");
  const outputDisplay = document.getElementById("output-display");
  const inputLabel = document.getElementById("input-label");
  const inputMeta = document.getElementById("input-meta");
  const metaInfo = document.getElementById("meta-info");
  const inplaceMeta = document.getElementById("inplace-meta");
  const modelAlert = document.getElementById("model-alert");
  const alertDesc = document.getElementById("alert-desc");

  // Side model rail elements
  const overallBadge = document.getElementById("overall-badge");
  const statusText = document.getElementById("status-text");
  const overallBar = document.getElementById("overall-bar");
  const overallLabel = document.getElementById("overall-label");
  const overallPct = document.getElementById("overall-pct");
  const s1State = document.getElementById("s1-state");
  const s1Bar = document.getElementById("s1-bar");
  const s1Detail = document.getElementById("s1-detail");
  const s2State = document.getElementById("s2-state");
  const s2Bar = document.getElementById("s2-bar");
  const s2Detail = document.getElementById("s2-detail");
  const statVocab = document.getElementById("stat-vocab");
  const statLatency = document.getElementById("stat-latency");
  const statCache = document.getElementById("stat-cache");

  // Controls
  const modeCompareBtn = document.getElementById("mode-compare");
  const modeInplaceBtn = document.getElementById("mode-inplace");
  const btnFix = document.getElementById("btn-fix");
  const btnUndo = document.getElementById("btn-undo");
  const btnCopy = document.getElementById("btn-copy");
  const btnClear = document.getElementById("btn-clear");
  const btnHypotheses = document.getElementById("btn-hypotheses");
  const optAutofix = document.getElementById("opt-autofix");
  const optReranker = document.getElementById("opt-reranker");
  const optPitch = document.getElementById("opt-pitch");

  const changesBox = document.getElementById("changes-box");
  const changesList = document.getElementById("changes-list");
  const hypothesesBox = document.getElementById("hypotheses-box");
  const candidatesList = document.getElementById("candidates-list");
  const sampleButtons = document.getElementById("sample-buttons");
  const quickFileInput = document.getElementById("quick-file-input");
  const railFileInput = document.getElementById("rail-file-input");

  const kbdVisualizer = document.getElementById("kbd-visualizer");
  const kbdReadout = document.getElementById("kbd-readout");
  const shiftBtns = Array.from(document.querySelectorAll(".shift-btn"));

  let worker = null;
  let stage1Ready = false;
  let stage2Ready = false;
  let s1Progress = 0;
  let s2Progress = 0;
  let viewMode = "compare";
  let showHypotheses = false;
  let reqCounter = 0;
  let lastFixedValue = "";
  let lastOutputText = "";
  let debounceTimer = null;
  const undoStack = [];

  let activeKey = "f";
  let shiftPreview = 0;
  let highlightKeyFn = null;

  function fmtMB(bytes) {
    if (!bytes || bytes <= 0) return "0.0 MB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }

  function updateOverallProgress(labelText) {
    // Stage 1 accounts for 55%, Stage 2 accounts for 45%
    const pct = Math.min(100, Math.round(s1Progress * 0.55 + s2Progress * 0.45));
    overallBar.style.width = Math.max(4, pct) + "%";
    overallPct.textContent = pct + "%";
    if (labelText) overallLabel.textContent = labelText;
    if (pct >= 100) {
      overallBar.classList.add("done");
    } else {
      overallBar.classList.remove("done");
    }
  }

  function setBadge(state, label) {
    overallBadge.className = "state-badge " + state;
    statusText.textContent = label;
  }

  function updateWordCount() {
    const t = editor.value.trim();
    const n = t ? t.split(/\s+/).length : 0;
    inputMeta.textContent = n === 1 ? "1 word" : n + " words";
  }

  function setMetrics(text) {
    metaInfo.textContent = text;
    inplaceMeta.textContent = viewMode === "inplace" ? text : "";
  }

  function setViewMode(mode) {
    viewMode = mode;
    const isCompare = mode === "compare";
    editorPanes.classList.toggle("compare-mode", isCompare);
    editorPanes.classList.toggle("inplace-mode", !isCompare);
    modeCompareBtn.classList.toggle("active", isCompare);
    modeCompareBtn.setAttribute("aria-selected", String(isCompare));
    modeInplaceBtn.classList.toggle("active", !isCompare);
    modeInplaceBtn.setAttribute("aria-selected", String(!isCompare));
    inputLabel.textContent = isCompare ? "Raw input" : "Live editor";
    btnUndo.classList.toggle("hidden", isCompare);
    inplaceMeta.textContent = isCompare ? "" : metaInfo.textContent;
  }

  function renderOutput(lineTokens, fallbackText) {
    outputDisplay.innerHTML = "";
    if (!fallbackText.trim()) {
      const span = document.createElement("span");
      span.className = "placeholder";
      span.textContent = "Corrected text appears here with changed words marked.";
      outputDisplay.appendChild(span);
      return;
    }
    if (!lineTokens || lineTokens.length === 0) {
      outputDisplay.textContent = fallbackText;
      return;
    }

    for (let l = 0; l < lineTokens.length; l++) {
      if (l > 0) outputDisplay.appendChild(document.createTextNode("\n"));
      const segs = lineTokens[l];
      for (let s = 0; s < segs.length; s++) {
        if (s > 0) outputDisplay.appendChild(document.createTextNode(" "));
        const seg = segs[s];
        if (seg.changed) {
          const mark = document.createElement("span");
          mark.className = "out-changed";
          mark.textContent = seg.text;
          outputDisplay.appendChild(mark);
        } else {
          outputDisplay.appendChild(document.createTextNode(seg.text));
        }
      }
    }
  }

  function firstDiffChar(rawWord, fixedWord) {
    const a = rawWord.toLowerCase();
    const b = fixedWord.toLowerCase();
    const len = Math.min(a.length, b.length);
    for (let i = 0; i < len; i++) {
      if (a[i] !== b[i]) return b[i];
    }
    return b[0] || a[0] || "f";
  }

  function renderDiffs(diffs) {
    changesList.innerHTML = "";
    if (!diffs || diffs.length === 0) {
      changesBox.classList.add("hidden");
      return;
    }
    changesBox.classList.remove("hidden");
    for (let i = 0; i < diffs.length; i++) {
      const d = diffs[i];
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "diff-chip";
      chip.title = "Inspect key neighborhood on keyboard map";

      const oldSpan = document.createElement("span");
      oldSpan.className = "diff-old";
      oldSpan.textContent = d.from;

      const newSpan = document.createElement("span");
      newSpan.className = "diff-new";
      newSpan.textContent = d.to;

      chip.appendChild(oldSpan);
      chip.appendChild(document.createTextNode(" -> "));
      chip.appendChild(newSpan);

      const inspectChar = firstDiffChar(d.from, d.to);
      chip.addEventListener("mouseenter", function () {
        if (highlightKeyFn) highlightKeyFn(inspectChar);
      });
      chip.addEventListener("click", function () {
        if (highlightKeyFn) highlightKeyFn(inspectChar);
      });

      changesList.appendChild(chip);
    }
  }

  function renderTopK(topK) {
    candidatesList.innerHTML = "";
    if (!topK || topK.length === 0) {
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = "Top hypotheses are shown for single-line clauses up to 16 words.";
      candidatesList.appendChild(span);
      return;
    }
    for (let i = 0; i < topK.length; i++) {
      const row = document.createElement("div");
      row.className = "cand-row";

      const txt = document.createElement("span");
      txt.textContent = (i + 1) + ". " + topK[i].text;

      const sc = document.createElement("span");
      sc.className = "cand-score";
      sc.textContent = topK[i].score.toFixed(2);

      row.appendChild(txt);
      row.appendChild(sc);
      candidatesList.appendChild(row);
    }
  }

  function triggerCorrection(force = false) {
    if (!stage1Ready || !worker) return;
    const current = editor.value;
    if (!current.trim()) {
      lastOutputText = "";
      renderOutput([], "");
      renderDiffs([]);
      renderTopK([]);
      setMetrics("Ready");
      return;
    }
    if (!force && viewMode === "inplace" && current === lastFixedValue) return;

    const reqId = ++reqCounter;
    setMetrics("Running...");
    worker.postMessage({
      type: "correct",
      reqId,
      text: current,
      useNeural: optReranker.checked && stage2Ready,
      includeTopK: showHypotheses
    });
  }

  function restoreRawUndo() {
    if (undoStack.length === 0) return;
    const prev = undoStack.pop();
    clearTimeout(debounceTimer);
    editor.value = prev.text;
    editor.setSelectionRange(prev.start, prev.end);
    lastFixedValue = prev.text;
    updateWordCount();
    renderDiffs([]);
    setMetrics("Restored raw");
    btnUndo.disabled = undoStack.length === 0;
  }

  async function loadManualFiles(fileList) {
    const files = Array.from(fileList || []);
    let lmFile = null, bpeFile = null, onnxFile = null;
    for (const f of files) {
      const n = f.name.toLowerCase();
      if (n.endsWith(".gz") || n.includes("lm_pack")) lmFile = f;
      else if (n.endsWith(".onnx")) onnxFile = f;
      else if (n.endsWith(".json")) bpeFile = f;
    }
    if (!lmFile) {
      alertDesc.textContent = "Include lm_pack.json.gz in your selection.";
      return;
    }
    stage1Ready = false;
    stage2Ready = false;
    s1Progress = 10;
    s2Progress = 0;
    setBadge("loading", "Loading local");
    updateOverallProgress("Reading local bundle...");

    const lmBuf = await lmFile.arrayBuffer();
    const bpeBuf = bpeFile ? await bpeFile.arrayBuffer() : null;
    const onnxBuf = onnxFile ? await onnxFile.arrayBuffer() : null;
    const transfers = [lmBuf];
    if (bpeBuf) transfers.push(bpeBuf);
    if (onnxBuf) transfers.push(onnxBuf);

    worker.postMessage(
      { type: "init_buffers", lmBuf, bpeBuf, onnxBuf, xPitch: Number(optPitch.value) },
      transfers
    );
  }

  function startWorker() {
    setBadge("loading", "Downloading");
    s1State.textContent = "Downloading";
    s1State.className = "stage-state is-active";
    updateOverallProgress("Fetching Stage-1 language model...");

    worker = new Worker("engine-worker.js");
    worker.onmessage = function (event) {
      const msg = event.data;

      if (msg.type === "progress") {
        if (msg.stage === "s1") {
          if (msg.phase === "indexing") {
            s1Progress = 88;
            s1Bar.style.width = "88%";
            s1State.textContent = "Indexing";
            s1Detail.textContent = "Building 2D Radial Spatial Trie...";
            updateOverallProgress("Indexing vocabulary trie...");
          } else {
            const hasTotal = msg.total > 0 && msg.loaded <= msg.total;
            const p = hasTotal ? Math.round((msg.loaded / msg.total) * 80) : Math.min(75, Math.round((msg.loaded / (7.8 * 1024 * 1024)) * 75));
            s1Progress = Math.max(s1Progress, p);
            s1Bar.style.width = s1Progress + "%";
            s1State.textContent = msg.cached ? "Cached" : (hasTotal ? Math.round((msg.loaded / msg.total) * 100) + "%" : fmtMB(msg.loaded));
            s1Detail.textContent = msg.cached
              ? "Loaded from browser cache (" + fmtMB(msg.loaded) + ")"
              : (hasTotal ? fmtMB(msg.loaded) + " / " + fmtMB(msg.total) : fmtMB(msg.loaded) + " downloaded");
            updateOverallProgress("Downloading Stage-1 LM...");
          }
        } else if (msg.stage === "s2") {
          s2State.className = "stage-state is-active";
          if (msg.phase === "compiling") {
            s2Progress = 85;
            s2Bar.style.width = "85%";
            s2State.textContent = "Warming";
            s2Detail.textContent = "Initializing WASM ONNX session...";
            updateOverallProgress("Warming INT8 BPE reranker...");
          } else {
            const hasTotal = msg.total > 0 && msg.loaded <= msg.total;
            const p = hasTotal ? Math.round((msg.loaded / msg.total) * 78) : Math.min(75, Math.round((msg.loaded / (4.6 * 1024 * 1024)) * 75));
            s2Progress = Math.max(s2Progress, p);
            s2Bar.style.width = s2Progress + "%";
            s2State.textContent = msg.cached ? "Cached" : (hasTotal ? Math.round((msg.loaded / msg.total) * 100) + "%" : fmtMB(msg.loaded));
            s2Detail.textContent = msg.cached
              ? "Loaded from browser cache (" + fmtMB(msg.loaded) + ")"
              : (hasTotal ? fmtMB(msg.loaded) + " / " + fmtMB(msg.total) : fmtMB(msg.loaded) + " downloaded");
            updateOverallProgress("Stage 1 live - downloading BPE...");
          }
        }
      } else if (msg.type === "stage1_ready") {
        stage1Ready = true;
        s1Progress = 100;
        s1Bar.style.width = "100%";
        s1Bar.classList.add("done");
        s1State.textContent = "Ready";
        s1State.className = "stage-state is-ready";
        s1Detail.textContent = msg.info.vocabSize.toLocaleString() + " words, " + msg.info.trigramCount.toLocaleString() + " trigrams";
        statVocab.textContent = msg.info.vocabSize.toLocaleString();
        statCache.textContent = msg.info.cached ? "Browser cache" : "Downloaded";

        btnFix.disabled = false;
        modelAlert.classList.add("hidden");
        setBadge("partial", "Stage 1 live");
        setMetrics("Ready (Stage 1)");
        updateOverallProgress("Stage 1 ready - loading Stage 2...");

        if (editor.value.trim()) {
          triggerCorrection(true);
        }
      } else if (msg.type === "stage2_ready") {
        s2Progress = 100;
        s2Bar.style.width = "100%";
        if (msg.info.hasNeural) {
          stage2Ready = true;
          s2Bar.classList.add("done");
          s2State.textContent = "Active";
          s2State.className = "stage-state is-ready";
          s2Detail.textContent = "8,192 BPE subwords / INT8 WASM";
          optReranker.disabled = false;
          setBadge("ready", "Ready");
          updateOverallProgress("Full two-stage model active");
          if (msg.info.cached) statCache.textContent = "Browser cache";
          if (viewMode === "compare" && editor.value.trim()) {
            triggerCorrection(true);
          }
        } else {
          stage2Ready = false;
          s2State.textContent = "Off";
          s2State.className = "stage-state";
          s2Detail.textContent = msg.info.reason || "Stage 1 only";
          optReranker.checked = false;
          optReranker.disabled = true;
          setBadge("ready", "Stage 1 ready");
          updateOverallProgress("Running Stage-1 spatial engine");
        }
      } else if (msg.type === "pitch_updated") {
        setMetrics("Pitch " + msg.xPitch.toFixed(2) + "x");
        if (editor.value.trim()) triggerCorrection(true);
      } else if (msg.type === "result") {
        if (msg.reqId !== reqCounter) return;
        if (editor.value !== msg.rawText) return;

        lastOutputText = msg.fixedText;
        renderOutput(msg.lineTokens, msg.fixedText);

        if (viewMode === "inplace") {
          if (msg.fixedText !== msg.rawText) {
            undoStack.push({
              text: msg.rawText,
              start: editor.selectionStart,
              end: editor.selectionEnd
            });
            if (undoStack.length > 30) undoStack.shift();
            btnUndo.disabled = false;

            const trailingSpace = /\s+$/.exec(msg.rawText);
            const nextVal = msg.fixedText + (trailingSpace ? trailingSpace[0] : "");
            editor.value = nextVal;
            editor.setSelectionRange(nextVal.length, nextVal.length);
            lastFixedValue = nextVal;
            updateWordCount();
          } else {
            lastFixedValue = msg.rawText;
          }
        }

        const edits = msg.diffs.length === 1 ? "1 edit" : msg.diffs.length + " edits";
        const msStr = msg.ms.toFixed(1) + " ms";
        statLatency.textContent = msStr;
        setMetrics(msStr + " / " + edits);
        renderDiffs(msg.diffs);
        renderTopK(msg.topK);
      } else if (msg.type === "error") {
        if (!stage1Ready) {
          setBadge("error", "Missing files");
          s1State.textContent = "Not found";
          s1State.className = "stage-state";
          s1Detail.textContent = msg.message;
          overallLabel.textContent = "Place bundle files in ./model/";
          statCache.textContent = "Missing";
          modelAlert.classList.remove("hidden");
        } else {
          setMetrics("Error: " + msg.message);
        }
      }
    };

    worker.onerror = function (e) {
      setBadge("error", "Worker error");
      overallLabel.textContent = e.message || "Serve via HTTP, not file://";
    };

    // Start downloading immediately upon arrival
    worker.postMessage({
      type: "init_urls",
      basePath: "model",
      xPitch: Number(optPitch.value)
    });
  }

  function initKeyboardVisualizer() {
    const rows = [
      "1234567890-=",
      "qwertyuiop[]",
      "asdfghjkl;'",
      "zxcvbnm,./"
    ];
    const staggers = [0.0, 0.5, 0.75, 1.25];
    const keyCoords = new Map();
    const keyEls = new Map();

    const board = document.createElement("div");
    board.className = "kbd-board";

    for (let r = 0; r < rows.length; r++) {
      const rowEl = document.createElement("div");
      rowEl.className = "kbd-row";
      rowEl.style.paddingLeft = (staggers[r] * 48) + "px";

      for (let c = 0; c < rows[r].length; c++) {
        const ch = rows[r][c];
        keyCoords.set(ch, [c + staggers[r], r]);

        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "kbd-key";
        btn.setAttribute("data-key", ch);

        const label = document.createElement("span");
        label.textContent = ch;
        const costEl = document.createElement("span");
        costEl.className = "k-cost";

        btn.appendChild(label);
        btn.appendChild(costEl);
        rowEl.appendChild(btn);
        keyEls.set(ch, { btn, costEl });
      }
      board.appendChild(rowEl);
    }

    kbdVisualizer.innerHTML = "";
    kbdVisualizer.appendChild(board);

    function nearestKey(tx, ty, xPitch) {
      let bestCh = "f";
      let bestD = 1e9;
      for (const [ch, [kx, ky]] of keyCoords.entries()) {
        const dx = kx * xPitch - tx;
        const dy = ky - ty;
        const d = dx * dx + dy * dy;
        if (d < bestD) {
          bestD = d;
          bestCh = ch;
        }
      }
      return bestCh;
    }

    function highlight(targetCh) {
      const low = (targetCh || "").toLowerCase();
      if (!keyCoords.has(low)) return;
      activeKey = low;

      const xPitch = Number(optPitch.value) || 1.0;
      const [oxRaw, oy] = keyCoords.get(low);
      const ox = oxRaw * xPitch;
      const shiftedKey = shiftPreview !== 0 ? nearestKey(ox + shiftPreview * xPitch, oy, xPitch) : null;

      const r1 = [];
      const r2 = [];

      for (const [ch, [kxRaw, ky]] of keyCoords.entries()) {
        const { btn, costEl } = keyEls.get(ch);
        btn.classList.remove("is-center", "is-ring1", "is-ring2", "is-shifted");
        const d = Math.hypot(kxRaw * xPitch - ox, ky - oy);

        if (ch === low) {
          btn.classList.add("is-center");
          costEl.textContent = "0.00";
        } else if (shiftedKey && ch === shiftedKey) {
          btn.classList.add("is-shifted");
          costEl.textContent = (shiftPreview > 0 ? "+" : "") + shiftPreview;
        } else if (d <= 1.35) {
          const cost = 0.24 * d;
          btn.classList.add("is-ring1");
          costEl.textContent = cost.toFixed(2);
          r1.push([ch, cost]);
        } else if (d <= 2.32) {
          const cost = 0.32 + 0.34 * (d - 1.35);
          btn.classList.add("is-ring2");
          costEl.textContent = cost.toFixed(2);
          r2.push([ch, cost]);
        } else {
          costEl.textContent = "";
        }
      }

      r1.sort((a, b) => a[1] - b[1]);
      r2.sort((a, b) => a[1] - b[1]);
      const shiftStr = shiftedKey
        ? " | shift(" + (shiftPreview > 0 ? "+" : "") + shiftPreview + ") -> '" + shiftedKey + "'"
        : "";
      kbdReadout.textContent =
        "Key '" + low + "' | R1 [" + r1.map(x => x[0]).join(" ") + "] | R2 [" + r2.map(x => x[0]).join(" ") + "]" + shiftStr;
    }

    board.addEventListener("mouseover", function (e) {
      const k = e.target.closest(".kbd-key");
      if (k) highlight(k.getAttribute("data-key"));
    });
    board.addEventListener("click", function (e) {
      const k = e.target.closest(".kbd-key");
      if (k) highlight(k.getAttribute("data-key"));
    });

    highlightKeyFn = highlight;
    highlight("f");
  }

  modeCompareBtn.addEventListener("click", function () { setViewMode("compare"); });
  modeInplaceBtn.addEventListener("click", function () { setViewMode("inplace"); });

  editor.addEventListener("input", function (e) {
    updateWordCount();
    if (e.data && e.data.length === 1 && highlightKeyFn) {
      highlightKeyFn(e.data);
    }
    clearTimeout(debounceTimer);
    reqCounter++;
    if (!optAutofix.checked || !stage1Ready) return;
    debounceTimer = setTimeout(function () { triggerCorrection(false); }, 480);
  });

  editor.addEventListener("keydown", function (e) {
    if (e.ctrlKey && e.code === "Space") {
      e.preventDefault();
      clearTimeout(debounceTimer);
      triggerCorrection(true);
    } else if (
      viewMode === "inplace" &&
      (e.ctrlKey || e.metaKey) &&
      !e.shiftKey &&
      e.key.toLowerCase() === "z" &&
      undoStack.length > 0 &&
      editor.value === lastFixedValue
    ) {
      e.preventDefault();
      restoreRawUndo();
    }
  });

  btnFix.addEventListener("click", function () {
    clearTimeout(debounceTimer);
    triggerCorrection(true);
  });

  btnUndo.addEventListener("click", restoreRawUndo);

  btnCopy.addEventListener("click", async function () {
    const toCopy = viewMode === "compare" ? (lastOutputText || editor.value) : editor.value;
    if (!toCopy) return;
    try {
      await navigator.clipboard.writeText(toCopy);
      setMetrics("Copied");
    } catch (_) {
      const tmp = document.createElement("textarea");
      tmp.value = toCopy;
      document.body.appendChild(tmp);
      tmp.select();
      document.execCommand("copy");
      document.body.removeChild(tmp);
      setMetrics("Copied");
    }
  });

  btnClear.addEventListener("click", function () {
    clearTimeout(debounceTimer);
    reqCounter++;
    editor.value = "";
    lastFixedValue = "";
    lastOutputText = "";
    undoStack.length = 0;
    btnUndo.disabled = true;
    updateWordCount();
    renderOutput([], "");
    renderDiffs([]);
    renderTopK([]);
    setMetrics("Ready");
    editor.focus();
  });

  btnHypotheses.addEventListener("click", function () {
    showHypotheses = !showHypotheses;
    btnHypotheses.setAttribute("aria-expanded", String(showHypotheses));
    hypothesesBox.classList.toggle("hidden", !showHypotheses);
    if (showHypotheses && editor.value.trim() && stage1Ready) {
      triggerCorrection(true);
    }
  });

  optPitch.addEventListener("change", function () {
    if (highlightKeyFn) highlightKeyFn(activeKey);
    if (!worker || !stage1Ready) return;
    worker.postMessage({ type: "set_pitch", xPitch: Number(optPitch.value) });
  });

  optReranker.addEventListener("change", function () {
    if (editor.value.trim() && stage1Ready) triggerCorrection(true);
  });

  sampleButtons.addEventListener("click", function (e) {
    const btn = e.target.closest(".preset-btn");
    if (!btn) return;
    clearTimeout(debounceTimer);
    editor.value = btn.getAttribute("data-text") || "";
    lastFixedValue = "";
    updateWordCount();
    editor.focus();
    triggerCorrection(true);
  });

  shiftBtns.forEach(function (btn) {
    btn.addEventListener("click", function () {
      shiftPreview = Number(btn.getAttribute("data-shift")) || 0;
      shiftBtns.forEach(function (b) { b.classList.toggle("active", b === btn); });
      if (highlightKeyFn) highlightKeyFn(activeKey);
    });
  });

  quickFileInput.addEventListener("change", function () { loadManualFiles(quickFileInput.files); });
  railFileInput.addEventListener("change", function () { loadManualFiles(railFileInput.files); });

  setViewMode("compare");
  updateWordCount();
  initKeyboardVisualizer();
  startWorker();
})();
