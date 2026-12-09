(function () {
  "use strict";

  const editor = document.getElementById("editor");
  const editorPanes = document.getElementById("editor-panes");
  const outputDisplay = document.getElementById("output-display");
  const inputLabel = document.getElementById("input-label");
  const inputMeta = document.getElementById("input-meta");
  const metaInfo = document.getElementById("meta-info");
  const inplaceMeta = document.getElementById("inplace-meta");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");
  const modelAlert = document.getElementById("model-alert");
  const diagInfo = document.getElementById("diag-info");

  const modeCompareBtn = document.getElementById("mode-compare");
  const modeInplaceBtn = document.getElementById("mode-inplace");
  const btnFix = document.getElementById("btn-fix");
  const btnUndo = document.getElementById("btn-undo");
  const btnCopy = document.getElementById("btn-copy");
  const btnClear = document.getElementById("btn-clear");
  const undoHint = document.getElementById("undo-hint");

  const optAutofix = document.getElementById("opt-autofix");
  const optDelay = document.getElementById("opt-delay");
  const optReranker = document.getElementById("opt-reranker");
  const optPitch = document.getElementById("opt-pitch");

  const changesBox = document.getElementById("changes-box");
  const changesList = document.getElementById("changes-list");
  const candidatesPanel = document.getElementById("candidates-panel");
  const candidatesList = document.getElementById("candidates-list");
  const sampleButtons = document.getElementById("sample-buttons");

  const quickFileInput = document.getElementById("quick-file-input");
  const fileLm = document.getElementById("file-lm");
  const fileBpe = document.getElementById("file-bpe");
  const fileOnnx = document.getElementById("file-onnx");
  const btnLoadLocal = document.getElementById("btn-load-local");
  const loaderNote = document.getElementById("loader-note");

  const kbdVisualizer = document.getElementById("kbd-visualizer");
  const kbdReadout = document.getElementById("kbd-readout");

  let worker = null;
  let modelReady = false;
  let viewMode = "compare";
  let reqCounter = 0;
  let lastFixedValue = "";
  let lastOutputText = "";
  let debounceTimer = null;
  const undoStack = [];

  function setStatus(state, text) {
    statusDot.className = "dot " + state;
    statusText.textContent = text;
  }

  function updateWordCount() {
    const trimmed = editor.value.trim();
    const n = trimmed ? trimmed.split(/\s+/).length : 0;
    inputMeta.textContent = n === 1 ? "1 word" : n + " words";
  }

  function updateUndoButton() {
    btnUndo.disabled = undoStack.length === 0;
  }

  function setViewMode(mode) {
    viewMode = mode;
    const isCompare = mode === "compare";
    editorPanes.classList.toggle("compare-mode", isCompare);
    editorPanes.classList.toggle("inplace-mode", !isCompare);
    modeCompareBtn.classList.toggle("active", isCompare);
    modeInplaceBtn.classList.toggle("active", !isCompare);
    inputLabel.textContent = isCompare ? "Raw input" : "Live editor";
    btnUndo.classList.toggle("hidden", isCompare);
    undoHint.classList.toggle("hidden", isCompare);
    btnCopy.textContent = isCompare ? "Copy output" : "Copy text";
    if (!isCompare) {
      inplaceMeta.textContent = metaInfo.textContent;
    } else {
      inplaceMeta.textContent = "";
    }
  }

  function setMetrics(text) {
    metaInfo.textContent = text;
    if (viewMode === "inplace") {
      inplaceMeta.textContent = text;
    }
  }

  function renderOutputTokens(lineTokens, fallbackText) {
    outputDisplay.innerHTML = "";
    if (!fallbackText.trim()) {
      const span = document.createElement("span");
      span.className = "output-placeholder";
      span.textContent = "Corrected text will appear here.";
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

  function renderDiffs(diffs) {
    changesList.innerHTML = "";
    if (!diffs || diffs.length === 0) {
      changesBox.classList.add("hidden");
      return;
    }
    changesBox.classList.remove("hidden");
    for (let i = 0; i < diffs.length; i++) {
      const chip = document.createElement("span");
      chip.className = "diff-chip";

      const oldSpan = document.createElement("span");
      oldSpan.className = "diff-old";
      oldSpan.textContent = diffs[i].from;

      const newSpan = document.createElement("span");
      newSpan.className = "diff-new";
      newSpan.textContent = diffs[i].to;

      chip.appendChild(oldSpan);
      chip.appendChild(document.createTextNode(" -> "));
      chip.appendChild(newSpan);
      changesList.appendChild(chip);
    }
  }

  function renderTopK(topK) {
    candidatesList.innerHTML = "";
    if (!topK || topK.length === 0) {
      const p = document.createElement("p");
      p.className = "muted";
      p.textContent = "Top hypotheses are shown for single-line clauses up to 16 words.";
      candidatesList.appendChild(p);
      return;
    }
    for (let i = 0; i < topK.length; i++) {
      const row = document.createElement("div");
      row.className = "cand-row";

      const txt = document.createElement("span");
      txt.textContent = (i + 1) + ". " + topK[i].text;

      const sc = document.createElement("span");
      sc.className = "cand-score";
      sc.textContent = "score " + topK[i].score;

      row.appendChild(txt);
      row.appendChild(sc);
      candidatesList.appendChild(row);
    }
  }

  function triggerCorrection(force = false) {
    if (!modelReady || !worker) return;
    const current = editor.value;
    if (!current.trim()) {
      lastOutputText = "";
      renderOutputTokens([], "");
      renderDiffs([]);
      renderTopK([]);
      setMetrics("Waiting for input");
      return;
    }
    if (!force && viewMode === "inplace" && current === lastFixedValue) return;

    const reqId = ++reqCounter;
    setMetrics("Running...");
    worker.postMessage({
      type: "correct",
      reqId,
      text: current,
      useNeural: optReranker.checked,
      includeTopK: candidatesPanel.open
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
    setMetrics("Restored raw text");
    updateUndoButton();
  }

  async function sendLocalFiles(lmFile, bpeFile, onnxFile) {
    if (!lmFile) {
      loaderNote.textContent = "Select lm_pack.json.gz to initialize Stage 1.";
      return;
    }
    setStatus("loading", "Loading local bundle...");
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
    worker = new Worker("engine-worker.js");
    worker.onmessage = function (event) {
      const msg = event.data;

      if (msg.type === "ready") {
        modelReady = true;
        btnFix.disabled = false;
        modelAlert.classList.add("hidden");
        setStatus("ready", msg.info.mode);
        diagInfo.textContent =
          "Loaded: " + msg.info.vocabSize.toLocaleString() + " words | " +
          msg.info.bigramCount.toLocaleString() + " bigrams | " +
          msg.info.trigramCount.toLocaleString() + " trigrams | " +
          msg.info.mode;

        if (!msg.info.hasNeural) {
          optReranker.checked = false;
          optReranker.disabled = true;
        } else {
          optReranker.disabled = false;
        }
        loaderNote.textContent = "Bundle active.";
        if (editor.value.trim()) triggerCorrection(true);
      } else if (msg.type === "pitch_updated") {
        setMetrics("Layout pitch " + msg.xPitch.toFixed(2));
        if (editor.value.trim()) triggerCorrection(true);
      } else if (msg.type === "result") {
        if (msg.reqId !== reqCounter) return;
        if (editor.value !== msg.rawText) return;

        lastOutputText = msg.fixedText;
        renderOutputTokens(msg.lineTokens, msg.fixedText);

        if (viewMode === "inplace") {
          if (msg.fixedText !== msg.rawText) {
            undoStack.push({
              text: msg.rawText,
              start: editor.selectionStart,
              end: editor.selectionEnd
            });
            if (undoStack.length > 30) undoStack.shift();
            updateUndoButton();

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

        const editLabel = msg.diffs.length === 1 ? "1 edit" : msg.diffs.length + " edits";
        setMetrics(msg.ms.toFixed(1) + " ms · " + editLabel);
        renderDiffs(msg.diffs);
        renderTopK(msg.topK);
      } else if (msg.type === "error") {
        if (!modelReady) {
          setStatus("error", "Model files missing");
          modelAlert.classList.remove("hidden");
          diagInfo.textContent = "Model load failed: " + msg.message;
        } else {
          setMetrics("Error: " + msg.message);
        }
      }
    };

    worker.onerror = function (e) {
      setStatus("error", "Worker error");
      diagInfo.textContent = "Worker error: " + (e.message || "serve over HTTP, not file://");
    };

    worker.postMessage({
      type: "init_urls",
      basePath: "model",
      xPitch: Number(optPitch.value)
    });
  }

  // Interactive 2D Circular QWERTY Visualizer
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
        costEl.textContent = "";

        btn.appendChild(label);
        btn.appendChild(costEl);
        rowEl.appendChild(btn);
        keyEls.set(ch, { btn, costEl });
      }
      board.appendChild(rowEl);
    }

    kbdVisualizer.innerHTML = "";
    kbdVisualizer.appendChild(board);

    function highlightKey(targetCh) {
      const origin = keyCoords.get(targetCh);
      if (!origin) return;
      const [ox, oy] = origin;
      const r1 = [];
      const r2 = [];

      for (const [ch, [kx, ky]] of keyCoords.entries()) {
        const { btn, costEl } = keyEls.get(ch);
        btn.classList.remove("is-center", "is-ring1", "is-ring2");
        const d = Math.hypot(kx - ox, ky - oy);

        if (ch === targetCh) {
          btn.classList.add("is-center");
          costEl.textContent = "0.00";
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
      const r1Str = r1.map(x => x[0]).join(", ");
      const r2Str = r2.map(x => x[0]).join(", ");
      kbdReadout.innerHTML =
        "Key <strong>" + targetCh + "</strong>: Ring-1 [" + r1Str + "] &middot; Ring-2 [" + r2Str + "]";
    }

    board.addEventListener("mouseover", function (e) {
      const k = e.target.closest(".kbd-key");
      if (k) highlightKey(k.getAttribute("data-key"));
    });
    board.addEventListener("click", function (e) {
      const k = e.target.closest(".kbd-key");
      if (k) highlightKey(k.getAttribute("data-key"));
    });

    highlightKey("f");
  }

  // Event bindings
  modeCompareBtn.addEventListener("click", function () {
    setViewMode("compare");
  });
  modeInplaceBtn.addEventListener("click", function () {
    setViewMode("inplace");
  });

  editor.addEventListener("input", function () {
    updateWordCount();
    clearTimeout(debounceTimer);
    reqCounter++;
    if (!optAutofix.checked || !modelReady) return;
    const delay = Number(optDelay.value) || 550;
    debounceTimer = setTimeout(function () {
      triggerCorrection(false);
    }, delay);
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
      setMetrics("Copied to clipboard");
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
    updateWordCount();
    updateUndoButton();
    renderOutputTokens([], "");
    renderDiffs([]);
    renderTopK([]);
    setMetrics("Cleared");
    editor.focus();
  });

  optPitch.addEventListener("change", function () {
    if (!worker || !modelReady) return;
    worker.postMessage({ type: "set_pitch", xPitch: Number(optPitch.value) });
  });

  optReranker.addEventListener("change", function () {
    if (editor.value.trim() && modelReady) triggerCorrection(true);
  });

  candidatesPanel.addEventListener("toggle", function () {
    if (candidatesPanel.open && editor.value.trim() && modelReady) triggerCorrection(true);
  });

  sampleButtons.addEventListener("click", function (e) {
    const card = e.target.closest(".sample-card");
    if (!card) return;
    clearTimeout(debounceTimer);
    editor.value = card.getAttribute("data-text") || "";
    lastFixedValue = "";
    updateWordCount();
    editor.focus();
    triggerCorrection(true);
  });

  quickFileInput.addEventListener("change", function () {
    const files = Array.from(quickFileInput.files || []);
    let lmF = null, bpeF = null, onnxF = null;
    for (const f of files) {
      const n = f.name.toLowerCase();
      if (n.endsWith(".gz") || n.includes("lm_pack")) lmF = f;
      else if (n.endsWith(".onnx")) onnxF = f;
      else if (n.endsWith(".json")) bpeF = f;
    }
    sendLocalFiles(lmF, bpeF, onnxF);
  });

  btnLoadLocal.addEventListener("click", function () {
    sendLocalFiles(fileLm.files[0] || null, fileBpe.files[0] || null, fileOnnx.files[0] || null);
  });

  setViewMode("compare");
  updateWordCount();
  initKeyboardVisualizer();
  startWorker();
})();
