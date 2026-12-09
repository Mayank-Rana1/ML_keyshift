/* KeyShift Web Worker Runtime (v3.2+ Progressive Streaming + Cache API + Radial Trie + INT8 BPE) */
"use strict";

const ORT_CDN = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
const CACHE_NAME = "keyshift-bundle-v32";
const PAD_IDX = 0;
const BOS_IDX = 1;
const EOS_IDX = 2;
const UNK_IDX = 3;
const MAX_SEQ_LEN = 64;

const HINGLISH_SMS_FLOOR = [
  "nhi", "hn", "kr", "tm", "hm", "yr", "thik", "hu", "ye", "wo", "bhi", "abhi",
  "hii", "ok", "im", "bhai", "yaar", "kya", "hai", "hua", "kal", "aaj", "sab"
];

let ortLoaded = false;

function ensureOrtLoaded() {
  if (ortLoaded) return true;
  try {
    importScripts(ORT_CDN + "ort.min.js");
    if (typeof ort !== "undefined") {
      ort.env.wasm.wasmPaths = ORT_CDN;
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      ortLoaded = true;
    }
  } catch (_) {
    ortLoaded = false;
  }
  return ortLoaded;
}

async function fetchWithProgress(url, stageKey) {
  // 1. Try browser Cache API first for instant repeat visits
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        const buf = await cachedResp.arrayBuffer();
        self.postMessage({
          type: "progress",
          stage: stageKey,
          phase: "cached",
          loaded: buf.byteLength,
          total: buf.byteLength,
          cached: true
        });
        return { buffer: buf, cached: true };
      }
    } catch (_) {
      // Cache API unavailable or restricted; continue with network fetch
    }
  }

  // 2. Network fetch with streaming ReadableStream byte progress
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error("HTTP " + resp.status + " fetching " + url);
  }

  const contentLen = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || typeof resp.body.getReader !== "function") {
    const buf = await resp.arrayBuffer();
    self.postMessage({
      type: "progress",
      stage: stageKey,
      phase: "downloading",
      loaded: buf.byteLength,
      total: buf.byteLength,
      cached: false
    });
    return { buffer: buf, cached: false };
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  let lastEmit = 0;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    const now = performance.now();
    if (now - lastEmit >= 45) {
      lastEmit = now;
      self.postMessage({
        type: "progress",
        stage: stageKey,
        phase: "downloading",
        loaded,
        total: contentLen,
        cached: false
      });
    }
  }

  const combined = new Uint8Array(loaded);
  let offset = 0;
  for (let i = 0; i < chunks.length; i++) {
    combined.set(chunks[i], offset);
    offset += chunks[i].byteLength;
  }

  self.postMessage({
    type: "progress",
    stage: stageKey,
    phase: "downloaded",
    loaded,
    total: contentLen > loaded ? contentLen : loaded,
    cached: false
  });

  // Store raw bytes in Cache API for future instant page loads
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAME);
      await cache.put(url, new Response(combined.buffer.slice(0), {
        status: 200,
        headers: { "Content-Type": "application/octet-stream" }
      }));
    } catch (_) {
      // Ignore quota errors
    }
  }

  return { buffer: combined.buffer, cached: false };
}

async function decodeGzipJson(arrayBuffer) {
  const bytes = new Uint8Array(arrayBuffer);
  if (bytes.length >= 2 && bytes[0] === 0x1f && bytes[1] === 0x8b) {
    if (typeof DecompressionStream === "undefined") {
      throw new Error("Browser does not support DecompressionStream('gzip').");
    }
    const ds = new DecompressionStream("gzip");
    const stream = new Blob([bytes]).stream().pipeThrough(ds);
    const text = await new Response(stream).text();
    return JSON.parse(text);
  }
  return JSON.parse(new TextDecoder("utf-8").decode(bytes));
}

class KeyboardLayout {
  constructor(xPitch = 1.0, yPitch = 1.0, ring1Radius = 1.35, ring2Radius = 2.32) {
    const rows = [
      "1234567890-=",
      "qwertyuiop[]",
      "asdfghjkl;'",
      "zxcvbnm,./"
    ];
    const rowStagger = [0.0, 0.5, 0.75, 1.25];
    this.leftHand = new Set("12345qwertasdfgzxcvb");
    this.rightHand = new Set("67890-=yuiop[]hjkl;'nm,./");
    this.spaceMissKeys = new Set("bnvm");

    this.keyXY = new Map();
    this.keyList = [];
    for (let r = 0; r < rows.length; r++) {
      const row = rows[r];
      for (let c = 0; c < row.length; c++) {
        const ch = row[c];
        const x = (c + rowStagger[r]) * xPitch;
        const y = r * yPitch;
        this.keyXY.set(ch, [x, y]);
        this.keyList.push([ch, x, y]);
      }
    }

    this.ring1 = new Map();
    this.circle = new Map();
    this.ring1Set = new Map();

    for (const [c1, x1, y1] of this.keyList) {
      const r1List = [];
      const fullC = [];
      const r1Set = new Set();
      for (const [c2, x2, y2] of this.keyList) {
        const d = Math.hypot(x1 - x2, y1 - y2);
        if (d <= ring2Radius) {
          const cost = d === 0.0
            ? 0.0
            : (d <= ring1Radius ? 0.24 * d : 0.32 + 0.34 * (d - ring1Radius));
          fullC.push([c2, cost]);
          if (d <= ring1Radius) {
            r1List.push([c2, cost]);
            if (c1 !== c2) r1Set.add(c2);
          }
        }
      }
      r1List.sort((a, b) => a[1] - b[1]);
      fullC.sort((a, b) => a[1] - b[1]);
      this.ring1.set(c1, r1List);
      this.circle.set(c1, fullC);
      this.ring1Set.set(c1, r1Set);
    }

    this.shiftStates = [
      { key: "none:0:0", hand: "none", dx: 0, dy: 0, entryCost: 0.0 },
      { key: "both:-1:0", hand: "both", dx: -1, dy: 0, entryCost: 0.14 },
      { key: "both:1:0", hand: "both", dx: 1, dy: 0, entryCost: 0.14 },
      { key: "both:-2:0", hand: "both", dx: -2, dy: 0, entryCost: 0.28 },
      { key: "both:2:0", hand: "both", dx: 2, dy: 0, entryCost: 0.28 },
      { key: "left:-1:0", hand: "left", dx: -1, dy: 0, entryCost: 0.18 },
      { key: "left:1:0", hand: "left", dx: 1, dy: 0, entryCost: 0.18 },
      { key: "right:-1:0", hand: "right", dx: -1, dy: 0, entryCost: 0.18 },
      { key: "right:1:0", hand: "right", dx: 1, dy: 0, entryCost: 0.18 },
      { key: "both:0:-1", hand: "both", dx: 0, dy: -1, entryCost: 0.14 },
      { key: "both:0:1", hand: "both", dx: 0, dy: 1, entryCost: 0.14 }
    ];

    this.invShiftMap = new Map();
    for (const st of this.shiftStates) {
      const cmap = new Map();
      for (const [ch, [x, y]] of this.keyXY.entries()) {
        if (st.hand === "none") {
          cmap.set(ch, ch);
        } else if (
          (st.hand === "left" && !this.leftHand.has(ch)) ||
          (st.hand === "right" && this.leftHand.has(ch))
        ) {
          cmap.set(ch, ch);
        } else {
          cmap.set(ch, this.nearestKey(x - st.dx * xPitch, y - st.dy * yPitch));
        }
      }
      this.invShiftMap.set(st.key, cmap);
    }
  }

  nearestKey(x, y) {
    let bestCh = this.keyList[0][0];
    let bestD = 1e9;
    for (let i = 0; i < this.keyList.length; i++) {
      const item = this.keyList[i];
      const dx = item[1] - x;
      const dy = item[2] - y;
      const d = dx * dx + dy * dy;
      if (d < bestD) {
        bestD = d;
        bestCh = item[0];
      }
    }
    return bestCh;
  }

  inverseShift(word, st) {
    if (st.hand === "none") return word;
    const cmap = this.invShiftMap.get(st.key);
    let out = "";
    for (let i = 0; i < word.length; i++) {
      const ch = word[i];
      out += cmap.get(ch) || ch;
    }
    return out;
  }

  shiftTransitionCost(prevS, curS) {
    if (prevS.key === curS.key) return 0.0;
    if (curS.hand === "none") return 0.08;
    if (prevS.hand === "none") return curS.entryCost;
    const delta = Math.hypot(prevS.dx - curS.dx, prevS.dy - curS.dy);
    return 0.14 * delta + (prevS.hand === curS.hand ? 0.0 : 0.14);
  }
}

class TrieNode {
  constructor() {
    this.children = new Map();
    this.word = null;
    this.logMaxFreq = 0.0;
    this.logFreq = 0.0;
  }
}

class RadialSpatialTrie {
  constructor(layout) {
    this.layout = layout;
    this.root = new TrieNode();
    this.vocab = new Set();
    this.logFreqMap = new Map();
    this.cache = new Map();
  }

  buildFromCounts(uniObj) {
    this.root = new TrieNode();
    this.vocab = new Set();
    this.logFreqMap = new Map();
    this.cache.clear();

    const boosted = Object.assign({}, uniObj);
    for (const w of HINGLISH_SMS_FLOOR) {
      boosted[w] = Math.max(boosted[w] || 0, 400);
    }

    for (const w in boosted) {
      if (w === "<s>" || w === "</s>") continue;
      const freq = boosted[w];
      this.vocab.add(w);
      const lf = Math.log1p(freq);
      this.logFreqMap.set(w, lf);

      let node = this.root;
      if (lf > node.logMaxFreq) node.logMaxFreq = lf;
      for (let i = 0; i < w.length; i++) {
        const ch = w[i];
        let nxt = node.children.get(ch);
        if (!nxt) {
          nxt = new TrieNode();
          node.children.set(ch, nxt);
        }
        node = nxt;
        if (lf > node.logMaxFreq) node.logMaxFreq = lf;
      }
      node.word = w;
      node.logFreq = lf;
    }
  }

  searchTrie(raw, useRing2 = true, maxCost = 1.55, beamSize = 64, allowWild = false, freqW = 0.085) {
    const L = raw.length;
    const neighborMap = useRing2 ? this.layout.circle : this.layout.ring1;
    const r1Map = this.layout.ring1;
    const r1Set = this.layout.ring1Set;

    const layers = new Array(L + 1);
    for (let i = 0; i <= L; i++) layers[i] = new Map();
    layers[0].set(this.root, 0.0);

    for (let i = 0; i <= L; i++) {
      let cur = layers[i];
      if (cur.size === 0) continue;

      const delPen = (i === 0 && L >= 4) ? 0.85 : (i === L ? 0.34 : 0.46);
      const hops = (i === L && L >= 2 && L <= 4) ? 2 : 1;

      for (let h = 0; h < hops; h++) {
        const entries = Array.from(cur.entries());
        entries.sort((a, b) => (a[1] - freqW * a[0].logMaxFreq) - (b[1] - freqW * b[0].logMaxFreq));
        const limit = Math.min(20, entries.length);
        const adds = [];
        for (let k = 0; k < limit; k++) {
          const [node, cost] = entries[k];
          const nc = cost + delPen;
          if (nc > maxCost) continue;
          for (const child of node.children.values()) {
            const prevC = cur.get(child);
            if (prevC === undefined || nc < prevC) adds.push([child, nc]);
          }
        }
        if (adds.length === 0) break;
        for (let k = 0; k < adds.length; k++) {
          const [child, nc] = adds[k];
          const prevC = cur.get(child);
          if (prevC === undefined || nc < prevC) cur.set(child, nc);
        }
      }

      if (cur.size > beamSize) {
        const pruned = Array.from(cur.entries())
          .sort((a, b) => (a[1] - freqW * a[0].logMaxFreq) - (b[1] - freqW * b[0].logMaxFreq))
          .slice(0, beamSize);
        cur = new Map(pruned);
        layers[i] = cur;
      }

      if (i === L) break;

      const chI = raw[i];
      const circleCands = neighborMap.get(chI) || [[chI, 0.0]];
      const nxtLayer = layers[i + 1];

      const isDouble = i > 0 && raw[i] === raw[i - 1];
      const prevR1 = i > 0 ? r1Set.get(raw[i - 1]) : null;
      const nextR1 = i + 1 < L ? r1Set.get(raw[i + 1]) : null;
      const isRollover = (prevR1 && prevR1.has(chI)) || (nextR1 && nextR1.has(chI));

      let insPen = 0.90;
      if (isDouble) insPen = 0.22;
      else if (i === 0) insPen = isRollover ? 0.88 : 1.05;
      else if (isRollover) insPen = 0.38;

      const canSwap = i + 1 < L;
      let swapFirst = null;
      let swapSecond = null;
      let nxt2Layer = null;
      if (canSwap) {
        swapFirst = r1Map.get(raw[i + 1]) || [[raw[i + 1], 0.0]];
        swapSecond = r1Map.get(chI) || [[chI, 0.0]];
        nxt2Layer = layers[i + 2];
      }

      for (const [node, cost] of cur.entries()) {
        const children = node.children;
        for (let cIdx = 0; cIdx < circleCands.length; cIdx++) {
          const [tch, subC] = circleCands[cIdx];
          const child = children.get(tch);
          if (child !== undefined) {
            const nc = cost + subC;
            if (nc <= maxCost) {
              const prevC = nxtLayer.get(child);
              if (prevC === undefined || nc < prevC) nxtLayer.set(child, nc);
            }
          }
        }

        if (allowWild && L >= 4 && cost + 0.88 <= maxCost) {
          const ncW = cost + 0.88;
          for (const child of children.values()) {
            if (child.logMaxFreq >= 5.5) {
              const prevC = nxtLayer.get(child);
              if (prevC === undefined || ncW < prevC) nxtLayer.set(child, ncW);
            }
          }
        }

        const ncIns = cost + insPen;
        if (ncIns <= maxCost) {
          const prevC = nxtLayer.get(node);
          if (prevC === undefined || ncIns < prevC) nxtLayer.set(node, ncIns);
        }

        if (canSwap && cost + 0.28 <= maxCost) {
          for (let a = 0; a < swapFirst.length; a++) {
            const [c1, p1] = swapFirst[a];
            const ch1 = children.get(c1);
            if (!ch1 || cost + 0.28 + p1 > maxCost) continue;
            for (let b = 0; b < swapSecond.length; b++) {
              const [c2, p2] = swapSecond[b];
              const ch2 = ch1.children.get(c2);
              if (ch2 !== undefined) {
                const ncTr = cost + 0.28 + p1 + p2;
                if (ncTr <= maxCost) {
                  const prevC = nxt2Layer.get(ch2);
                  if (prevC === undefined || ncTr < prevC) nxt2Layer.set(ch2, ncTr);
                }
              }
            }
          }
        }
      }
    }

    const dedupLen = raw.replace(/(.)\1+/g, "$1").length;
    let minAllowedLen = 1;
    if (L >= 5) minAllowedLen = Math.max(3, L - Math.max(2, Math.floor(L / 3)));
    else if (L >= 3) minAllowedLen = Math.max(2, dedupLen - 1);

    const found = new Map();
    for (const [node, cost] of layers[L].entries()) {
      const w = node.word;
      if (w !== null && w.length >= minAllowedLen) {
        const prev = found.get(w);
        if (prev === undefined || cost < prev) found.set(w, cost);
      }
    }
    return found;
  }

  generateCandidates(raw, topK = 18) {
    const cached = this.cache.get(raw);
    if (cached !== undefined) return cached;

    const baseSt = this.layout.shiftStates[0];
    if (/[0-9]/.test(raw) || raw.includes("http") || raw.includes("www.") || /[@_/\\]/.test(raw)) {
      return [[raw, baseSt, 0.0]];
    }

    const lfRaw = this.logFreqMap.get(raw) || 0.0;
    const isKnown = this.vocab.has(raw);
    const isStrongLong = isKnown && raw.length >= 4 && lfRaw >= 2.8;
    const isStrongShort = isKnown && raw.length >= 2 && raw.length <= 3 && lfRaw >= 4.0;

    const best = new Map();
    const record = (w, st, ed) => {
      let inertia = 0.0;
      if (w !== raw) {
        if (isStrongLong) {
          inertia = st.hand !== "none" ? 0.54 : 0.46;
        } else if (isStrongShort) {
          inertia = Math.min(0.68, 0.24 + 0.042 * lfRaw);
        }
      }
      const effEd = ed + inertia;
      const lf = this.logFreqMap.get(w) || 0.0;
      const rk = effEd + 0.45 * st.entryCost - 0.12 * lf;
      const prev = best.get(w);
      if (prev === undefined || rk < prev[0]) {
        best.set(w, [rk, st, effEd]);
      }
    };

    if (isStrongLong || isStrongShort) {
      record(raw, baseSt, 0.0);
      const fastMax = isStrongLong ? 0.42 : 0.45;
      for (const [w, ed] of this.searchTrie(raw, false, fastMax, 22, false).entries()) {
        record(w, baseSt, ed);
      }
    } else {
      for (const [w, ed] of this.searchTrie(raw, true, 1.55, 64, !isKnown).entries()) {
        record(w, baseSt, ed);
      }
    }

    const unshiftedGroups = new Map();
    for (let sIdx = 1; sIdx < this.layout.shiftStates.length; sIdx++) {
      const st = this.layout.shiftStates[sIdx];
      if ((isStrongLong || isStrongShort) && st.hand !== "both") continue;
      const u = this.layout.inverseShift(raw, st);
      if (u !== raw) {
        let list = unshiftedGroups.get(u);
        if (!list) {
          list = [];
          unshiftedGroups.set(u, list);
        }
        list.push(st);
      }
    }

    for (const [u, states] of unshiftedGroups.entries()) {
      let cheapest = states[0];
      for (let i = 1; i < states.length; i++) {
        if (states[i].entryCost < cheapest.entryCost) cheapest = states[i];
      }
      if (this.vocab.has(u)) {
        record(u, cheapest, 0.0);
      } else if (!(isStrongLong || isStrongShort)) {
        for (const [w, ed] of this.searchTrie(u, false, 0.38, 20, false).entries()) {
          record(w, cheapest, ed);
        }
      }
    }

    if (raw.length >= 2 && raw.length <= 4 && !isStrongShort) {
      const rev = raw.split("").reverse().join("");
      for (const [w, ed] of this.searchTrie(rev, false, 0.65, 24, false).entries()) {
        if (w.length === raw.length) {
          record(w, baseSt, ed + 0.28);
        }
      }
    }

    if (raw.length === 1) {
      for (const fw of ["i", "a"]) {
        if (!best.has(fw)) record(fw, baseSt, 0.72);
      }
    }

    if (!best.has(raw)) {
      best.set(raw, [-0.12 * lfRaw, baseSt, 0.0]);
    }

    const ranked = Array.from(best.entries())
      .sort((a, b) => a[1][0] - b[1][0])
      .slice(0, topK)
      .map(([w, tuple]) => [w, tuple[1], tuple[2]]);

    if (this.cache.size > 8000) this.cache.clear();
    this.cache.set(raw, ranked);
    return ranked;
  }
}

class PortableTrigramLM {
  constructor(data) {
    this.alpha = data.alpha !== undefined ? data.alpha : 0.4;
    this.totalTokens = Math.max(1, Number(data.total_tokens || 1));
    this.uni = data.uni || {};
    this.bi = data.bi || {};
    this.tri = data.tri || {};
    this.vocabSize = Math.max(1, Object.keys(this.uni).length);
    this.bigramCount = Object.keys(this.bi).length;
    this.trigramCount = Object.keys(this.tri).length;

    for (const w of HINGLISH_SMS_FLOOR) {
      this.uni[w] = Math.max(this.uni[w] || 0, 400);
    }
  }

  logProb(w, prev2, prev1) {
    const triKey = prev2 + "\t" + prev1 + "\t" + w;
    const c3 = this.tri[triKey];
    if (c3 > 0) {
      const denom = this.bi[prev2 + "\t" + prev1] || c3;
      return Math.log(c3 / Math.max(1, denom));
    }
    const biKey = prev1 + "\t" + w;
    const c2 = this.bi[biKey];
    if (c2 > 0) {
      const denom = this.uni[prev1] || c2;
      return Math.log(this.alpha * (c2 / Math.max(1, denom)));
    }
    const c1 = this.uni[w];
    if (c1 > 0) {
      return Math.log((this.alpha * this.alpha) * (c1 / this.totalTokens));
    }
    return Math.log((this.alpha * this.alpha * this.alpha) * (0.25 / (this.totalTokens + this.vocabSize)));
  }
}

class BpeTokenizerJS {
  constructor(jsonObj) {
    const model = jsonObj.model || {};
    this.vocab = model.vocab || {};
    this.mergeRanks = new Map();
    const merges = model.merges || [];
    for (let i = 0; i < merges.length; i++) {
      const m = merges[i];
      if (Array.isArray(m)) {
        this.mergeRanks.set(m[0] + "\u0000" + m[1], i);
      } else if (typeof m === "string") {
        const sp = m.indexOf(" ");
        if (sp > 0) {
          this.mergeRanks.set(m.slice(0, sp) + "\u0000" + m.slice(sp + 1), i);
        }
      }
    }
    this.wordCache = new Map();
  }

  encodeWord(word) {
    const hit = this.wordCache.get(word);
    if (hit !== undefined) return hit;

    let syms = Array.from(word);
    while (syms.length > 1) {
      let bestRank = Infinity;
      let bestA = null;
      let bestB = null;
      for (let i = 0; i < syms.length - 1; i++) {
        const r = this.mergeRanks.get(syms[i] + "\u0000" + syms[i + 1]);
        if (r !== undefined && r < bestRank) {
          bestRank = r;
          bestA = syms[i];
          bestB = syms[i + 1];
        }
      }
      if (bestA === null) break;

      const merged = [];
      for (let i = 0; i < syms.length; i++) {
        if (i < syms.length - 1 && syms[i] === bestA && syms[i + 1] === bestB) {
          merged.push(bestA + bestB);
          i++;
        } else {
          merged.push(syms[i]);
        }
      }
      syms = merged;
    }

    const ids = new Array(syms.length);
    for (let i = 0; i < syms.length; i++) {
      const id = this.vocab[syms[i]];
      ids[i] = id !== undefined ? id : UNK_IDX;
    }
    if (this.wordCache.size > 12000) this.wordCache.clear();
    this.wordCache.set(word, ids);
    return ids;
  }

  encode(text) {
    const pieces = text.match(/\w+|[^\w\s]+/g) || [];
    const out = [];
    for (let i = 0; i < pieces.length; i++) {
      const ids = this.encodeWord(pieces[i]);
      for (let j = 0; j < ids.length; j++) out.push(ids[j]);
    }
    return out;
  }
}

class BlindTypeEngineJS {
  constructor(lmData, bpeData = null, ortSession = null, xPitch = 1.0) {
    this.lm = new PortableTrigramLM(lmData);
    this.bpeTok = bpeData ? new BpeTokenizerJS(bpeData) : null;
    this.ortSession = ortSession;

    this.lambdaEdit = 5.2;
    this.lambdaTrans = 1.8;
    this.bpeMix = 0.65;
    this.beamWidth = 24;
    this.chunkSize = 8;
    this.lookahead = 3;

    this.setPitch(xPitch);
  }

  attachNeural(bpeData, ortSession) {
    this.bpeTok = bpeData ? new BpeTokenizerJS(bpeData) : null;
    this.ortSession = ortSession;
  }

  setPitch(xPitch) {
    this.layout = new KeyboardLayout(xPitch, 1.0, 1.35, 2.32);
    this.trie = new RadialSpatialTrie(this.layout);
    this.trie.buildFromCounts(this.lm.uni);
  }

  splitCandidates(raw) {
    if (raw.length < 4 || this.trie.vocab.has(raw)) return [];
    const splits = [];
    for (let k = 1; k < raw.length; k++) {
      const left = raw.slice(0, k);
      const right = raw.slice(k);
      if (this.trie.vocab.has(left) && this.trie.vocab.has(right)) {
        splits.push([left, right, 0.40]);
      }
      if (k < raw.length - 1 && this.layout.spaceMissKeys.has(raw[k])) {
        const r2 = raw.slice(k + 1);
        if (this.trie.vocab.has(left) && this.trie.vocab.has(r2)) {
          splits.push([left, r2, 0.46]);
        }
      }
    }
    return splits.slice(0, 6);
  }

  fastMergeCandidates(tok1, tok2) {
    const merged = tok1 + tok2;
    const baseSt = this.layout.shiftStates[0];
    if (this.trie.vocab.has(merged) && tok1.length >= 2 && tok2.length >= 2) {
      return [[merged, baseSt, 0.24]];
    }
    if (tok1.length >= 2 && tok2.length >= 2 && merged.length <= 14) {
      if (!this.trie.vocab.has(tok1) || !this.trie.vocab.has(tok2)) {
        const hits = this.trie.searchTrie(merged, false, 0.45, 20, false);
        return Array.from(hits.entries())
          .sort((a, b) => a[1] - b[1])
          .slice(0, 3)
          .map(([w, ed]) => [w, baseSt, ed + 0.34]);
      }
    }
    return [];
  }

  isShiftPunctWord(lowTok) {
    for (let i = 1; i < this.layout.shiftStates.length; i++) {
      if (this.trie.vocab.has(this.layout.inverseShift(lowTok, this.layout.shiftStates[i]))) {
        return true;
      }
    }
    return false;
  }

  preprocessTokens(rawText) {
    const rawParts = rawText.trim().split(/\s+/);
    const cores = [];
    const meta = [];

    for (let idx = 0; idx < rawParts.length; idx++) {
      const tok = rawParts[idx];
      const low = tok.toLowerCase();
      let lead = "";
      let trail = "";
      let core = low;

      while (core.length > 0 && '("\'['.includes(core[0])) {
        lead += core[0];
        core = core.slice(1);
      }

      if (core.length > 0 && !this.isShiftPunctWord(core)) {
        while (core.length > 0 && '.,!?;:)"\']'.includes(core[core.length - 1])) {
          if (".,;'".includes(core[core.length - 1]) && this.isShiftPunctWord(core)) break;
          trail = core[core.length - 1] + trail;
          core = core.slice(0, -1);
        }
      }

      if (!core) {
        core = low;
        lead = "";
        trail = "";
      }

      const alphaOrig = tok.replace(/[^A-Za-z]/g, "");
      let caseMode = "lower";
      if (alphaOrig.length >= 2 && alphaOrig === alphaOrig.toUpperCase()) {
        caseMode = "upper";
      } else if (
        alphaOrig.length > 0 &&
        alphaOrig[0] === alphaOrig[0].toUpperCase() &&
        (alphaOrig.length === 1 || alphaOrig.slice(1) !== alphaOrig.slice(1).toUpperCase())
      ) {
        caseMode = "title";
      }

      cores.push(core);
      meta.push([lead, trail, caseMode, tok]);
    }
    return { cores, meta };
  }

  applyCase(word, mode) {
    if (mode === "upper") return word.toUpperCase();
    if (mode === "title") return word.length > 0 ? word[0].toUpperCase() + word.slice(1) : word;
    return word;
  }

  decodeWindowNBest(windowTokens, initPrev2, initPrev1, initShift, commitLen, isFinal, nBest = 12) {
    const M = windowTokens.length;
    const beams = new Array(M + 1);
    for (let i = 0; i <= M; i++) beams[i] = new Map();

    const initKey = initPrev2 + "\t" + initPrev1 + "\t" + initShift.key;
    beams[0].set(initKey, {
      p2: initPrev2, p1: initPrev1, st: initShift,
      score: 0.0, lmSum: 0.0, chSum: 0.0,
      path: [], spans: [], cPath: null, cSpans: null, cState: null, cIdx: commitLen
    });

    for (let i = 0; i < M; i++) {
      if (beams[i].size === 0) continue;
      const active = Array.from(beams[i].values())
        .sort((a, b) => b.score - a.score)
        .slice(0, this.beamWidth);

      const rawTok = windowTokens[i];
      const cands1 = this.trie.generateCandidates(rawTok, 18);
      const splits1 = this.splitCandidates(rawTok);
      const candsMerge = i + 1 < M ? this.fastMergeCandidates(rawTok, windowTokens[i + 1]) : [];

      for (let aIdx = 0; aIdx < active.length; aIdx++) {
        const cur = active[aIdx];

        for (let c = 0; c < cands1.length; c++) {
          const [w, st, ed] = cands1[c];
          const lmS = this.lm.logProb(w, cur.p2, cur.p1);
          const pen = this.lambdaEdit * ed + this.lambdaTrans * this.layout.shiftTransitionCost(cur.st, st);
          const nlm = cur.lmSum + lmS;
          const nch = cur.chSum + pen;
          const ns = nlm - nch;
          const nxtPos = i + 1;
          const key = cur.p1 + "\t" + w + "\t" + st.key;
          const existing = beams[nxtPos].get(key);
          if (!existing || ns > existing.score) {
            const newPath = cur.path.concat([w]);
            const newSpans = cur.spans.concat([[i, i + 1, 1]]);
            let ncP = cur.cPath, ncSp = cur.cSpans, ncSt = cur.cState, ncIx = cur.cIdx;
            if (!isFinal && ncP === null && nxtPos >= commitLen) {
              ncP = newPath; ncSp = newSpans; ncSt = [cur.p1, w, st]; ncIx = nxtPos;
            }
            beams[nxtPos].set(key, {
              p2: cur.p1, p1: w, st, score: ns, lmSum: nlm, chSum: nch,
              path: newPath, spans: newSpans, cPath: ncP, cSpans: ncSp, cState: ncSt, cIdx: ncIx
            });
          }
        }

        const baseSt = this.layout.shiftStates[0];
        for (let s = 0; s < splits1.length; s++) {
          const [w1, w2, spPen] = splits1[s];
          const lmS = this.lm.logProb(w1, cur.p2, cur.p1) + this.lm.logProb(w2, cur.p1, w1);
          const pen = this.lambdaEdit * spPen + this.lambdaTrans * this.layout.shiftTransitionCost(cur.st, baseSt);
          const nlm = cur.lmSum + lmS;
          const nch = cur.chSum + pen;
          const ns = nlm - nch;
          const nxtPos = i + 1;
          const key = w1 + "\t" + w2 + "\t" + baseSt.key;
          const existing = beams[nxtPos].get(key);
          if (!existing || ns > existing.score) {
            const newPath = cur.path.concat([w1, w2]);
            const newSpans = cur.spans.concat([[i, i + 1, 2]]);
            let ncP = cur.cPath, ncSp = cur.cSpans, ncSt = cur.cState, ncIx = cur.cIdx;
            if (!isFinal && ncP === null && nxtPos >= commitLen) {
              ncP = newPath; ncSp = newSpans; ncSt = [w1, w2, baseSt]; ncIx = nxtPos;
            }
            beams[nxtPos].set(key, {
              p2: w1, p1: w2, st: baseSt, score: ns, lmSum: nlm, chSum: nch,
              path: newPath, spans: newSpans, cPath: ncP, cSpans: ncSp, cState: ncSt, cIdx: ncIx
            });
          }
        }

        for (let m = 0; m < candsMerge.length; m++) {
          const [w, st, ed] = candsMerge[m];
          const lmS = this.lm.logProb(w, cur.p2, cur.p1);
          const pen = this.lambdaEdit * ed + this.lambdaTrans * this.layout.shiftTransitionCost(cur.st, st);
          const nlm = cur.lmSum + lmS;
          const nch = cur.chSum + pen;
          const ns = nlm - nch;
          const nxtPos = i + 2;
          const key = cur.p1 + "\t" + w + "\t" + st.key;
          const existing = beams[nxtPos].get(key);
          if (!existing || ns > existing.score) {
            const newPath = cur.path.concat([w]);
            const newSpans = cur.spans.concat([[i, i + 2, 1]]);
            let ncP = cur.cPath, ncSp = cur.cSpans, ncSt = cur.cState, ncIx = cur.cIdx;
            if (!isFinal && ncP === null && nxtPos >= commitLen) {
              ncP = newPath; ncSp = newSpans; ncSt = [cur.p1, w, st]; ncIx = nxtPos;
            }
            beams[nxtPos].set(key, {
              p2: cur.p1, p1: w, st, score: ns, lmSum: nlm, chSum: nch,
              path: newPath, spans: newSpans, cPath: ncP, cSpans: ncSp, cState: ncSt, cIdx: ncIx
            });
          }
        }
      }
    }

    const dedup = new Map();
    for (const item of beams[M].values()) {
      const eosLp = isFinal ? this.lm.logProb("</s>", item.p2, item.p1) : 0.0;
      const nlm = item.lmSum + eosLp;
      const s1Total = nlm - item.chSum;
      const cPath = (isFinal || item.cPath === null) ? item.path : item.cPath;
      const cSpans = (isFinal || item.cPath === null) ? item.spans : item.cSpans;
      const cState = (isFinal || item.cPath === null) ? [item.p2, item.p1, item.st] : item.cState;
      const cIdx = (isFinal || item.cPath === null) ? M : item.cIdx;

      const sentKey = item.path.join(" ");
      const prev = dedup.get(sentKey);
      if (!prev || s1Total > prev.s1Total) {
        dedup.set(sentKey, {
          path: item.path, cPath, cSpans, cState, cIdx,
          s1Total, lmTriSum: nlm, chanPenSum: item.chSum
        });
      }
    }

    return Array.from(dedup.values())
      .sort((a, b) => b.s1Total - a.s1Total)
      .slice(0, nBest);
  }

  async rerankWindow(candidates, leftCtxWords, isFinal, useNeural = true, forceRerank = false) {
    if (
      !useNeural ||
      !this.ortSession ||
      !this.bpeTok ||
      candidates.length <= 1 ||
      (!forceRerank && (candidates[0].s1Total - candidates[1].s1Total) > 6.5)
    ) {
      return candidates.map(c => ({ item: c, score: c.s1Total }));
    }

    const prefixStr = leftCtxWords.join(" ");
    const seqs = [];
    let maxLen = 2;

    for (let i = 0; i < candidates.length; i++) {
      const body = candidates[i].path.join(" ");
      const text = prefixStr ? (prefixStr + " " + body) : body;
      const enc = this.bpeTok.encode(text).slice(0, MAX_SEQ_LEN - 2);
      const ids = [BOS_IDX].concat(enc);
      if (isFinal || ids.length < 2) ids.push(EOS_IDX);
      seqs.push(ids);
      if (ids.length > maxLen) maxLen = ids.length;
    }

    const B = seqs.length;
    const flat = new BigInt64Array(B * maxLen);
    for (let i = 0; i < B; i++) {
      const row = seqs[i];
      const base = i * maxLen;
      for (let j = 0; j < row.length; j++) {
        flat[base + j] = BigInt(row[j]);
      }
    }

    const inName = this.ortSession.inputNames[0] || "input_ids";
    const outName = this.ortSession.outputNames[0] || "seq_logprob";
    const inputTensor = new ort.Tensor("int64", flat, [B, maxLen]);
    const results = await this.ortSession.run({ [inName]: inputTensor });
    const neuralScores = results[outName].data;

    const scored = new Array(B);
    for (let i = 0; i < B; i++) {
      const c = candidates[i];
      const blendedLm = (1.0 - this.bpeMix) * c.lmTriSum + this.bpeMix * Number(neuralScores[i]);
      scored[i] = { item: c, score: blendedLm - c.chanPenSum };
    }
    scored.sort((a, b) => b.score - a.score);
    return scored;
  }

  async correctLine(rawLine, useNeural = true, includeTopK = false) {
    if (!rawLine.trim()) {
      return { text: rawLine, tokens: [], diffs: [], topK: [] };
    }

    const hasTerminalPunct = /[.!?]$/.test(rawLine.trim());
    const { cores, meta } = this.preprocessTokens(rawLine);
    const N = cores.length;

    const committedPlain = [];
    const committedFormatted = [];
    const tokenSegments = [];
    const diffs = [];
    let prev2 = "<s>";
    let prev1 = "<s>";
    let shiftSt = this.layout.shiftStates[0];
    let pos = 0;
    let topK = [];

    while (pos < N) {
      const winEnd = Math.min(N, pos + this.chunkSize + this.lookahead);
      const isLastChunk = winEnd >= N;
      const scoreEos = isLastChunk && hasTerminalPunct;
      const winTokens = cores.slice(pos, winEnd);
      const commitLen = isLastChunk ? winTokens.length : this.chunkSize;

      const cands = this.decodeWindowNBest(winTokens, prev2, prev1, shiftSt, commitLen, scoreEos, 12);
      const wantTopK = includeTopK && pos === 0 && isLastChunk && N <= 16;
      const ranked = await this.rerankWindow(cands, committedPlain.slice(-4), scoreEos, useNeural, wantTopK);

      if (wantTopK) {
        topK = ranked.slice(0, 3).map(r => ({
          text: r.item.path.join(" "),
          score: Number(r.score.toFixed(2))
        }));
      }

      const best = ranked[0].item;
      const cWords = best.cPath;
      const cSpans = best.cSpans;
      const rawConsumed = best.cIdx;

      for (let k = 0; k < cWords.length; k++) committedPlain.push(cWords[k]);

      let wPtr = 0;
      for (let s = 0; s < cSpans.length; s++) {
        const [sRel, eRel, emitN] = cSpans[s];
        const lead = meta[pos + sRel][0];
        const caseMode = meta[pos + sRel][2];
        const trail = meta[pos + eRel - 1][1];
        const origSlice = [];
        for (let r = sRel; r < eRel; r++) origSlice.push(meta[pos + r][3]);
        const origRaw = origSlice.join(" ");

        const emittedGroup = [];
        for (let k = 0; k < emitN; k++) {
          let wOut = cWords[wPtr++];
          if (k === 0) wOut = lead + this.applyCase(wOut, caseMode);
          if (k === emitN - 1) wOut = wOut + trail;
          committedFormatted.push(wOut);
          emittedGroup.push(wOut);
        }
        const fixedStr = emittedGroup.join(" ");
        const changed = origRaw.toLowerCase() !== fixedStr.toLowerCase();
        tokenSegments.push({ text: fixedStr, changed });
        if (changed) {
          diffs.push({ from: origRaw, to: fixedStr });
        }
      }

      prev2 = best.cState[0];
      prev1 = best.cState[1];
      shiftSt = best.cState[2];
      pos += Math.max(1, rawConsumed);
    }

    return { text: committedFormatted.join(" "), tokens: tokenSegments, diffs, topK };
  }

  async correctParagraph(rawText, useNeural = true, includeTopK = false) {
    const lines = rawText.split("\n");
    const outLines = [];
    const lineTokens = [];
    const allDiffs = [];
    let topK = [];
    for (let i = 0; i < lines.length; i++) {
      const res = await this.correctLine(lines[i], useNeural, includeTopK && lines.length === 1);
      outLines.push(res.text);
      lineTokens.push(res.tokens);
      for (let d = 0; d < res.diffs.length; d++) allDiffs.push(res.diffs[d]);
      if (res.topK.length > 0) topK = res.topK;
    }
    return { text: outLines.join("\n"), lineTokens, diffs: allDiffs, topK };
  }
}

let engine = null;

async function setupStage1(lmBuf, xPitch, fromCache) {
  self.postMessage({ type: "progress", stage: "s1", phase: "indexing", loaded: lmBuf.byteLength, total: lmBuf.byteLength, cached: fromCache });
  const lmData = await decodeGzipJson(lmBuf);
  engine = new BlindTypeEngineJS(lmData, null, null, xPitch || 1.0);
  self.postMessage({
    type: "stage1_ready",
    info: {
      vocabSize: engine.trie.vocab.size,
      bigramCount: engine.lm.bigramCount,
      trigramCount: engine.lm.trigramCount,
      cached: fromCache
    }
  });
}

async function setupStage2(bpeBuf, onnxBuf, fromCache) {
  if (!bpeBuf || !onnxBuf) {
    self.postMessage({ type: "stage2_ready", info: { hasNeural: false, reason: "Optional ONNX files absent", cached: false } });
    return;
  }
  self.postMessage({ type: "progress", stage: "s2", phase: "compiling", loaded: onnxBuf.byteLength, total: onnxBuf.byteLength, cached: fromCache });
  if (!ensureOrtLoaded()) {
    self.postMessage({ type: "stage2_ready", info: { hasNeural: false, reason: "ONNX Runtime CDN unavailable", cached: false } });
    return;
  }
  try {
    const bpeData = JSON.parse(new TextDecoder("utf-8").decode(new Uint8Array(bpeBuf)));
    const ortSession = await ort.InferenceSession.create(new Uint8Array(onnxBuf), {
      executionProviders: ["wasm"]
    });
    if (engine) {
      engine.attachNeural(bpeData, ortSession);
      await engine.correctLine("hello bhai", true, false);
    }
    self.postMessage({ type: "stage2_ready", info: { hasNeural: true, cached: fromCache } });
  } catch (err) {
    self.postMessage({
      type: "stage2_ready",
      info: { hasNeural: false, reason: err && err.message ? err.message : "WASM init failed", cached: false }
    });
  }
}

async function initFromUrls(basePath, xPitch) {
  // Progressive load: Stage 1 downloads & activates FIRST so user can type right away
  const lmRes = await fetchWithProgress(basePath + "/lm_pack.json.gz", "s1");
  await setupStage1(lmRes.buffer, xPitch, lmRes.cached);

  // Stage 2 downloads and compiles in background without blocking Stage-1 inference
  try {
    const [bpeRes, onnxRes] = await Promise.all([
      fetchWithProgress(basePath + "/bpe_tokenizer.json", "bpe"),
      fetchWithProgress(basePath + "/reranker_bpe_int8.onnx", "s2")
    ]);
    await setupStage2(bpeRes.buffer, onnxRes.buffer, bpeRes.cached && onnxRes.cached);
  } catch (err) {
    self.postMessage({
      type: "stage2_ready",
      info: { hasNeural: false, reason: "Stage-2 files skipped", cached: false }
    });
  }
}

async function initFromBuffers(lmBuf, bpeBuf, onnxBuf, xPitch) {
  await setupStage1(lmBuf, xPitch, true);
  await setupStage2(bpeBuf, onnxBuf, true);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    if (msg.type === "init_urls") {
      await initFromUrls(msg.basePath || "model", msg.xPitch || 1.0);
    } else if (msg.type === "init_buffers") {
      await initFromBuffers(msg.lmBuf, msg.bpeBuf, msg.onnxBuf, msg.xPitch || 1.0);
    } else if (msg.type === "set_pitch") {
      if (engine) engine.setPitch(Number(msg.xPitch) || 1.0);
      self.postMessage({ type: "pitch_updated", xPitch: Number(msg.xPitch) || 1.0 });
    } else if (msg.type === "correct") {
      if (!engine) {
        self.postMessage({ type: "error", reqId: msg.reqId, message: "Stage 1 still loading." });
        return;
      }
      const t0 = performance.now();
      const result = await engine.correctParagraph(msg.text, Boolean(msg.useNeural), Boolean(msg.includeTopK));
      const ms = performance.now() - t0;
      self.postMessage({
        type: "result",
        reqId: msg.reqId,
        rawText: msg.text,
        fixedText: result.text,
        lineTokens: result.lineTokens,
        diffs: result.diffs,
        topK: result.topK,
        usedNeural: Boolean(msg.useNeural && engine.ortSession),
        ms
      });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      reqId: msg.reqId || null,
      message: err && err.message ? err.message : String(err)
    });
  }
};
