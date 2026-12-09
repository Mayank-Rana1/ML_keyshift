# Standalone Zero-PyTorch Blind-Typing AI v3.2 Runtime
# Setup: pip install onnxruntime tokenizers numpy
# Run  : python run_local.py
import gzip, json, math, os, re, time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

LM_PACK_FILE = "lm_pack.json.gz"
BPE_TOKENIZER_FILE = "bpe_tokenizer.json"
RERANKER_ONNX_FILE = "reranker_bpe_int8.onnx"
MAX_SEQ_LEN = 64
PAD_IDX, BOS_IDX, EOS_IDX, UNK_IDX = 0, 1, 2, 3

class KeyboardLayout:
    """360-degree circular key neighborhoods + 11-state ±2 key 2D hand-shift model."""

    def __init__(
        self,
        rows: Sequence[str] = (
            "1234567890-=",
            "qwertyuiop[]",
            "asdfghjkl;'",
            "zxcvbnm,./",
        ),
        row_stagger: Sequence[float] = (0.0, 0.5, 0.75, 1.25),
        x_pitch: float = 1.0,
        y_pitch: float = 1.0,
        ring1_radius: float = 1.35,
        ring2_radius: float = 2.32,
    ):
        self.left_hand = set("12345qwertasdfgzxcvb")
        self.right_hand = set("67890-=yuiop[]hjkl;'nm,./")
        self.space_miss_keys = set("bnvm")

        self.key_xy: Dict[str, Tuple[float, float]] = {}
        self.key_list: List[Tuple[str, float, float]] = []
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                x = (c + row_stagger[r]) * x_pitch
                y = float(r) * y_pitch
                self.key_xy[ch] = (x, y)
                self.key_list.append((ch, x, y))

        self.ring1: Dict[str, List[Tuple[str, float]]] = {}
        self.circle: Dict[str, List[Tuple[str, float]]] = {}
        self.ring1_set: Dict[str, set] = defaultdict(set)

        for c1, x1, y1 in self.key_list:
            r1_list: List[Tuple[str, float]] = []
            full_c: List[Tuple[str, float]] = []
            for c2, x2, y2 in self.key_list:
                d = math.hypot(x1 - x2, y1 - y2)
                if d <= ring2_radius:
                    cost = 0.0 if d == 0.0 else (0.24 * d if d <= ring1_radius else 0.32 + 0.34 * (d - ring1_radius))
                    full_c.append((c2, cost))
                    if d <= ring1_radius:
                        r1_list.append((c2, cost))
                        if c1 != c2:
                            self.ring1_set[c1].add(c2)
            r1_list.sort(key=lambda t: t[1])
            full_c.sort(key=lambda t: t[1])
            self.ring1[c1] = r1_list
            self.circle[c1] = full_c

        self.shift_states: List[Tuple[str, int, int]] = [
            ("none", 0, 0),
            ("both", -1, 0), ("both", 1, 0), ("both", -2, 0), ("both", 2, 0),
            ("left", -1, 0), ("left", 1, 0),
            ("right", -1, 0), ("right", 1, 0),
            ("both", 0, -1), ("both", 0, 1),
        ]

        self.inv_shift_map: Dict[Tuple[str, int, int], Dict[str, str]] = {}
        for st in self.shift_states:
            hand, dx, dy = st
            cmap = {}
            for ch, (x, y) in self.key_xy.items():
                if hand == "none":
                    cmap[ch] = ch
                elif (hand == "left" and ch not in self.left_hand) or (hand == "right" and ch in self.left_hand):
                    cmap[ch] = ch
                else:
                    cmap[ch] = self.nearest_key(x - dx * x_pitch, y - dy * y_pitch)
            self.inv_shift_map[st] = cmap

    def nearest_key(self, x: float, y: float) -> str:
        best_ch, best_d = self.key_list[0][0], 1e9
        for ch, kx, ky in self.key_list:
            d = (kx - x) ** 2 + (ky - y) ** 2
            if d < best_d:
                best_d, best_ch = d, ch
        return best_ch

    def inverse_shift(self, word: str, state: Tuple[str, int, int]) -> str:
        if state[0] == "none":
            return word
        cmap = self.inv_shift_map[state]
        return "".join(cmap.get(ch, ch) for ch in word)

    @staticmethod
    def state_entry_cost(state: Tuple[str, int, int]) -> float:
        hand, dx, dy = state
        if hand == "none":
            return 0.0
        return (0.14 if hand == "both" else 0.18) * math.hypot(dx, dy)

    def shift_transition_cost(self, prev_s: Tuple[str, int, int], cur_s: Tuple[str, int, int]) -> float:
        if prev_s == cur_s:
            return 0.0
        if cur_s[0] == "none":
            return 0.08
        if prev_s[0] == "none":
            return self.state_entry_cost(cur_s)
        delta = math.hypot(prev_s[1] - cur_s[1], prev_s[2] - cur_s[2])
        return 0.14 * delta + (0.0 if prev_s[0] == cur_s[0] else 0.14)


class TrieNode:
    __slots__ = ("children", "word", "log_max_freq", "log_freq")

    def __init__(self):
        self.children: Dict[str, "TrieNode"] = {}
        self.word: Optional[str] = None
        self.log_max_freq: float = 0.0
        self.log_freq: float = 0.0


class RadialSpatialTrieV32:
    """
    v3.2 Final Spatial Trie:
    - Blocks phantom initial-letter drops ('nhi'->'hi', 'abji'->'bhi') & unrelated mid-word drops ('alao'->'all')
    - Tightens shifted-variant jitter to max 1 Ring-1 slip (blocks 'gor'->'fie'->'did', lets 'how' win)
    - Frequency-scaled inertia protects high-freq short words ('so'->'do') while allowing 'bit'->'but'
    - Shrinks 'hadh'->'had' vs 'have' gap so grammar recovers 'does not have to be'
    """

    def __init__(self, layout: KeyboardLayout):
        self.layout = layout
        self.root = TrieNode()
        self.vocab: set = set()
        self.log_freq_map: Dict[str, float] = {}
        self._cache: Dict[str, List[Tuple[str, Tuple[str, int, int], float]]] = {}

    def build_from_counts(self, uni_counts: Dict[str, int]):
        self.vocab = set(uni_counts.keys())
        self.log_freq_map.clear()
        self._cache.clear()
        for w, freq in uni_counts.items():
            if w in ("<s>", "</s>"):
                continue
            lf = math.log1p(freq)
            self.log_freq_map[w] = lf
            node = self.root
            if lf > node.log_max_freq:
                node.log_max_freq = lf
            for ch in w:
                nxt = node.children.get(ch)
                if nxt is None:
                    nxt = TrieNode()
                    node.children[ch] = nxt
                node = nxt
                if lf > node.log_max_freq:
                    node.log_max_freq = lf
            node.word = w
            node.log_freq = lf

    def search_trie(
        self,
        raw: str,
        use_ring2: bool = True,
        max_cost: float = 1.55,
        beam_size: int = 64,
        allow_wild: bool = False,
        freq_w: float = 0.085,
    ) -> Dict[str, float]:
        L = len(raw)
        neighbor_map = self.layout.circle if use_ring2 else self.layout.ring1
        r1_map = self.layout.ring1
        r1_set = self.layout.ring1_set

        layers: List[Dict[TrieNode, float]] = [{} for _ in range(L + 1)]
        layers[0][self.root] = 0.0

        for i in range(L + 1):
            cur = layers[i]
            if not cur:
                continue

            if i == 0 and L >= 4:
                del_pen = 0.85
            elif i == L:
                del_pen = 0.34
            else:
                del_pen = 0.46

            hops = 2 if (i == L and 2 <= L <= 4) else 1
            for _ in range(hops):
                seeds = sorted(cur.items(), key=lambda kv: kv[1] - freq_w * kv[0].log_max_freq)[:20]
                adds: List[Tuple[TrieNode, float]] = []
                for node, cost in seeds:
                    nc = cost + del_pen
                    if nc > max_cost:
                        continue
                    for child in node.children.values():
                        if nc < cur.get(child, 99.0):
                            adds.append((child, nc))
                if not adds:
                    break
                for child, nc in adds:
                    if nc < cur.get(child, 99.0):
                        cur[child] = nc

            if len(cur) > beam_size:
                cur = dict(sorted(cur.items(), key=lambda kv: kv[1] - freq_w * kv[0].log_max_freq)[:beam_size])
                layers[i] = cur

            if i == L:
                break

            ch_i = raw[i]
            circle_cands = neighbor_map.get(ch_i, [(ch_i, 0.0)])
            nxt_layer = layers[i + 1]

            is_double = i > 0 and raw[i] == raw[i - 1]
            is_rollover = (i > 0 and ch_i in r1_set.get(raw[i - 1], ())) or (
                i + 1 < L and ch_i in r1_set.get(raw[i + 1], ())
            )
            if is_double:
                ins_pen = 0.22
            elif i == 0:
                ins_pen = 0.88 if is_rollover else 1.05
            elif is_rollover:
                ins_pen = 0.38
            else:
                ins_pen = 0.90

            can_swap = i + 1 < L
            if can_swap:
                swap_first = r1_map.get(raw[i + 1], [(raw[i + 1], 0.0)])
                swap_second = r1_map.get(ch_i, [(ch_i, 0.0)])
                nxt2_layer = layers[i + 2]

            for node, cost in cur.items():
                children = node.children
                for target_ch, sub_c in circle_cands:
                    child = children.get(target_ch)
                    if child is not None:
                        nc = cost + sub_c
                        if nc <= max_cost and nc < nxt_layer.get(child, 99.0):
                            nxt_layer[child] = nc

                if allow_wild and L >= 4 and cost + 0.88 <= max_cost:
                    nc_w = cost + 0.88
                    for child in children.values():
                        if child.log_max_freq >= 5.5 and nc_w < nxt_layer.get(child, 99.0):
                            nxt_layer[child] = nc_w

                nc_ins = cost + ins_pen
                if nc_ins <= max_cost and nc_ins < nxt_layer.get(node, 99.0):
                    nxt_layer[node] = nc_ins

                if can_swap and cost + 0.28 <= max_cost:
                    for c1, p1 in swap_first:
                        ch1 = children.get(c1)
                        if ch1 is None or cost + 0.28 + p1 > max_cost:
                            continue
                        ch1_children = ch1.children
                        for c2, p2 in swap_second:
                            ch2 = ch1_children.get(c2)
                            if ch2 is not None:
                                nc_tr = cost + 0.28 + p1 + p2
                                if nc_tr <= max_cost and nc_tr < nxt2_layer.get(ch2, 99.0):
                                    nxt2_layer[ch2] = nc_tr

        dedup_len = len(re.sub(r"(.)\1+", r"\1", raw))
        if L >= 5:
            min_allowed_len = max(3, L - max(2, L // 3))
        elif L >= 3:
            min_allowed_len = max(2, dedup_len - 1)
        else:
            min_allowed_len = 1

        found: Dict[str, float] = {}
        for node, cost in layers[L].items():
            w = node.word
            if w is not None and len(w) >= min_allowed_len:
                found[w] = min(cost, found.get(w, 99.0))
        return found

    def generate_candidates(self, raw: str, top_k: int = 18) -> List[Tuple[str, Tuple[str, int, int], float]]:
        cached = self._cache.get(raw)
        if cached is not None:
            return cached

        base_st = ("none", 0, 0)
        if any(ch.isdigit() for ch in raw) or any(sym in raw for sym in ("http", "www.", "@", "_", "/", "\\")):
            return [(raw, base_st, 0.0)]

        lf_raw = self.log_freq_map.get(raw, 0.0)
        is_known = raw in self.vocab
        is_strong_long = is_known and len(raw) >= 4 and lf_raw >= 2.8
        is_strong_short = is_known and 2 <= len(raw) <= 3 and lf_raw >= 4.0

        best: Dict[str, Tuple[float, Tuple[str, int, int], float]] = {}

        def _record(w: str, st: Tuple[str, int, int], ed: float):
            inertia = 0.0
            if w != raw:
                if is_strong_long:
                    inertia = 0.54 if st[0] != "none" else 0.46
                elif is_strong_short:
                    inertia = min(0.68, 0.24 + 0.042 * lf_raw)
            eff_ed = ed + inertia
            lf = self.log_freq_map.get(w, 0.0)
            rk = eff_ed + 0.45 * self.layout.state_entry_cost(st) - 0.12 * lf
            prev = best.get(w)
            if prev is None or rk < prev[0]:
                best[w] = (rk, st, eff_ed)

        if is_strong_long or is_strong_short:
            _record(raw, base_st, 0.0)
            fast_max = 0.42 if is_strong_long else 0.45
            for w, ed in self.search_trie(raw, use_ring2=False, max_cost=fast_max, beam_size=22).items():
                _record(w, base_st, ed)
        else:
            for w, ed in self.search_trie(
                raw, use_ring2=True, max_cost=1.55, beam_size=64, allow_wild=(not is_known)
            ).items():
                _record(w, base_st, ed)

        unshifted_groups: Dict[str, List[Tuple[str, int, int]]] = defaultdict(list)
        for st in self.layout.shift_states[1:]:
            u = self.layout.inverse_shift(raw, st)
            if u != raw:
                unshifted_groups[u].append(st)

        # Max 1 Ring-1 jitter on top of a hand shift (0.38): blocks 'gor'->'fie'->'did', keeps 'ste'->'are' & 'huu'->'hii'
        for u, states in unshifted_groups.items():
            cheapest_st = min(states, key=self.layout.state_entry_cost)
            if u in self.vocab:
                _record(u, cheapest_st, 0.0)
            elif not (is_strong_long or is_strong_short):
                for w, ed in self.search_trie(u, use_ring2=False, max_cost=0.38, beam_size=20).items():
                    _record(w, cheapest_st, ed)

        if 2 <= len(raw) <= 4 and not is_strong_short:
            for w, ed in self.search_trie(raw[::-1], use_ring2=False, max_cost=0.65, beam_size=24).items():
                _record(w, base_st, ed + 0.28)

        if len(raw) == 1:
            for fw in ("i", "a"):
                if fw not in best:
                    _record(fw, base_st, 0.72)

        if raw not in best:
            best[raw] = (-0.12 * lf_raw, base_st, 0.0)

        ranked = sorted(best.items(), key=lambda kv: kv[1][0])[:top_k]
        res = [(w, st, ed) for w, (_, st, ed) in ranked]
        if len(self._cache) > 10_000:
            self._cache.clear()
        self._cache[raw] = res
        return res


class PortableTrigramLM:
    def __init__(self, alpha: float = 0.4):
        self.alpha = alpha
        self.uni: Dict[str, int] = {}
        self.bi: Dict[str, int] = {}
        self.tri: Dict[str, int] = {}
        self.total_tokens: int = 0
        self.vocab_size: int = 1

    def log_prob(self, w: str, prev2: str, prev1: str) -> float:
        c3 = self.tri.get(f"{prev2}\t{prev1}\t{w}", 0)
        if c3 > 0:
            denom = self.bi.get(f"{prev2}\t{prev1}", c3)
            return math.log(c3 / max(1, denom))

        c2 = self.bi.get(f"{prev1}\t{w}", 0)
        if c2 > 0:
            denom = self.uni.get(prev1, c2)
            return math.log(self.alpha * (c2 / max(1, denom)))

        c1 = self.uni.get(w, 0)
        if c1 > 0:
            return math.log((self.alpha ** 2) * (c1 / max(1, self.total_tokens)))

        return math.log((self.alpha ** 3) * (0.25 / (self.total_tokens + self.vocab_size)))

    @classmethod
    def load(cls, path: str) -> "PortableTrigramLM":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            data = json.load(f)
        lm = cls(alpha=data.get("alpha", 0.4))
        lm.total_tokens = int(data["total_tokens"])
        lm.uni = data["uni"]
        lm.bi = data["bi"]
        lm.tri = data["tri"]
        lm.vocab_size = max(1, len(lm.uni))
        return lm


class BlindTypeEngineV32:
    def __init__(
        self,
        bundle_dir: str = "model_bundle_v31",
        layout: Optional[KeyboardLayout] = None,
        lambda_edit: float = 5.2,
        lambda_trans: float = 1.8,
        bpe_mix: float = 0.65,
        beam_width: int = 24,
        chunk_size: int = 8,
        lookahead: int = 3,
    ):
        self.layout = layout or KeyboardLayout()
        self.lambda_edit = lambda_edit
        self.lambda_trans = lambda_trans
        self.bpe_mix = bpe_mix
        self.beam_width = beam_width
        self.chunk_size = chunk_size
        self.lookahead = lookahead

        self.lm = PortableTrigramLM.load(os.path.join(bundle_dir, LM_PACK_FILE))
        self.trie = RadialSpatialTrieV32(self.layout)
        self.trie.build_from_counts(self.lm.uni)

        self.ort_session = None
        self.bpe_tok = None
        onnx_path = os.path.join(bundle_dir, RERANKER_ONNX_FILE)
        tok_path = os.path.join(bundle_dir, BPE_TOKENIZER_FILE)
        if os.path.exists(onnx_path) and os.path.exists(tok_path):
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = max(1, min(4, os.cpu_count() or 2))
            self.ort_session = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
            self.bpe_tok = Tokenizer.from_file(tok_path)

    def _split_candidates(self, raw: str) -> List[Tuple[str, str, float]]:
        if len(raw) < 4 or raw in self.trie.vocab:
            return []
        splits = []
        for k in range(1, len(raw)):
            left, right = raw[:k], raw[k:]
            if left in self.trie.vocab and right in self.trie.vocab:
                splits.append((left, right, 0.40))
            if k < len(raw) - 1 and raw[k] in self.layout.space_miss_keys:
                r2 = raw[k + 1 :]
                if left in self.trie.vocab and r2 in self.trie.vocab:
                    splits.append((left, r2, 0.46))
        return splits[:6]

    def _fast_merge_candidates(self, tok1: str, tok2: str) -> List[Tuple[str, Tuple[str, int, int], float]]:
        merged = tok1 + tok2
        base_st = ("none", 0, 0)
        if merged in self.trie.vocab and len(tok1) >= 2 and len(tok2) >= 2:
            return [(merged, base_st, 0.24)]
        if len(tok1) >= 2 and len(tok2) >= 2 and len(merged) <= 14:
            if tok1 not in self.trie.vocab or tok2 not in self.trie.vocab:
                hits = self.trie.search_trie(merged, use_ring2=False, max_cost=0.45, beam_size=20)
                return [(w, base_st, ed + 0.34) for w, ed in sorted(hits.items(), key=lambda kv: kv[1])[:3]]
        return []

    def _is_shift_punct_word(self, low_tok: str) -> bool:
        for st in self.layout.shift_states[1:]:
            if self.layout.inverse_shift(low_tok, st) in self.trie.vocab:
                return True
        return False

    def _preprocess_tokens(self, raw_text: str):
        raw_parts = raw_text.strip().split()
        cores: List[str] = []
        meta: List[Tuple[str, str, str]] = []

        for tok in raw_parts:
            low = tok.lower()
            lead, trail, core = "", "", low

            while core and core[0] in '("\'[':
                lead += core[0]
                core = core[1:]

            if core and not self._is_shift_punct_word(core):
                while core and core[-1] in '.,!?;:)"\']':
                    if core[-1] in ".,;'" and self._is_shift_punct_word(core):
                        break
                    trail = core[-1] + trail
                    core = core[:-1]

            if not core:
                core, lead, trail = low, "", ""

            alpha_orig = re.sub(r"[^A-Za-z]", "", tok)
            if len(alpha_orig) >= 2 and alpha_orig.isupper():
                case_mode = "upper"
            elif alpha_orig and alpha_orig[0].isupper() and (len(alpha_orig) == 1 or not alpha_orig[1:].isupper()):
                case_mode = "title"
            else:
                case_mode = "lower"

            cores.append(core)
            meta.append((lead, trail, case_mode))
        return cores, meta

    @staticmethod
    def _apply_case(word: str, mode: str) -> str:
        if mode == "upper":
            return word.upper()
        if mode == "title":
            return word.capitalize()
        return word

    def _decode_window_nbest(
        self,
        window_tokens: List[str],
        init_prev2: str,
        init_prev1: str,
        init_shift: Tuple[str, int, int],
        commit_len: int,
        is_final: bool,
        n_best: int = 12,
    ):
        M = len(window_tokens)
        beams: List[Dict[Tuple[str, str, Tuple[str, int, int]], tuple]] = [{} for _ in range(M + 1)]
        beams[0][(init_prev2, init_prev1, init_shift)] = (0.0, 0.0, 0.0, (), (), None, None, None, commit_len)

        for i in range(M):
            if not beams[i]:
                continue
            active = sorted(beams[i].items(), key=lambda kv: kv[1][0], reverse=True)[: self.beam_width]
            raw_tok = window_tokens[i]

            cands_1 = self.trie.generate_candidates(raw_tok, top_k=18)
            splits_1 = self._split_candidates(raw_tok)
            cands_merge = self._fast_merge_candidates(raw_tok, window_tokens[i + 1]) if i + 1 < M else []

            for (p2, p1, prev_st), (score, lm_sum, ch_sum, path, spans, c_path, c_spans, c_state, c_idx) in active:
                for w, st, ed in cands_1:
                    lm_s = self.lm.log_prob(w, p2, p1)
                    pen = self.lambda_edit * ed + self.lambda_trans * self.layout.shift_transition_cost(prev_st, st)
                    nlm, nch = lm_sum + lm_s, ch_sum + pen
                    ns = nlm - nch
                    new_path = path + (w,)
                    new_spans = spans + ((i, i + 1, 1),)
                    nxt_pos = i + 1
                    nc_p, nc_sp, nc_st, nc_ix = c_path, c_spans, c_state, c_idx
                    if not is_final and nc_p is None and nxt_pos >= commit_len:
                        nc_p, nc_sp, nc_st, nc_ix = new_path, new_spans, (p1, w, st), nxt_pos
                    key = (p1, w, st)
                    if key not in beams[nxt_pos] or ns > beams[nxt_pos][key][0]:
                        beams[nxt_pos][key] = (ns, nlm, nch, new_path, new_spans, nc_p, nc_sp, nc_st, nc_ix)

                for w1, w2, sp_pen in splits_1:
                    lm_s = self.lm.log_prob(w1, p2, p1) + self.lm.log_prob(w2, p1, w1)
                    st = ("none", 0, 0)
                    pen = self.lambda_edit * sp_pen + self.lambda_trans * self.layout.shift_transition_cost(prev_st, st)
                    nlm, nch = lm_sum + lm_s, ch_sum + pen
                    ns = nlm - nch
                    new_path = path + (w1, w2)
                    new_spans = spans + ((i, i + 1, 2),)
                    nxt_pos = i + 1
                    nc_p, nc_sp, nc_st, nc_ix = c_path, c_spans, c_state, c_idx
                    if not is_final and nc_p is None and nxt_pos >= commit_len:
                        nc_p, nc_sp, nc_st, nc_ix = new_path, new_spans, (w1, w2, st), nxt_pos
                    key = (w1, w2, st)
                    if key not in beams[nxt_pos] or ns > beams[nxt_pos][key][0]:
                        beams[nxt_pos][key] = (ns, nlm, nch, new_path, new_spans, nc_p, nc_sp, nc_st, nc_ix)

                for w, st, ed in cands_merge:
                    lm_s = self.lm.log_prob(w, p2, p1)
                    pen = self.lambda_edit * ed + self.lambda_trans * self.layout.shift_transition_cost(prev_st, st)
                    nlm, nch = lm_sum + lm_s, ch_sum + pen
                    ns = nlm - nch
                    new_path = path + (w,)
                    new_spans = spans + ((i, i + 2, 1),)
                    nxt_pos = i + 2
                    nc_p, nc_sp, nc_st, nc_ix = c_path, c_spans, c_state, c_idx
                    if not is_final and nc_p is None and nxt_pos >= commit_len:
                        nc_p, nc_sp, nc_st, nc_ix = new_path, new_spans, (p1, w, st), nxt_pos
                    key = (p1, w, st)
                    if key not in beams[nxt_pos] or ns > beams[nxt_pos][key][0]:
                        beams[nxt_pos][key] = (ns, nlm, nch, new_path, new_spans, nc_p, nc_sp, nc_st, nc_ix)

        dedup: Dict[Tuple[str, ...], tuple] = {}
        for (p2, p1, st), (score, lm_sum, ch_sum, path, spans, c_path, c_spans, c_state, c_idx) in beams[M].items():
            eos_lp = self.lm.log_prob("</s>", p2, p1) if is_final else 0.0
            nlm = lm_sum + eos_lp
            s1_total = nlm - ch_sum
            if is_final or c_path is None:
                c_path, c_spans, c_state, c_idx = path, spans, (p2, p1, st), M
            prev = dedup.get(path)
            if prev is None or s1_total > prev[5]:
                dedup[path] = (path, c_path, c_spans, c_state, c_idx, s1_total, nlm, ch_sum)

        return sorted(dedup.values(), key=lambda x: x[5], reverse=True)[:n_best]

    def _rerank_window(self, candidates, left_ctx_words: List[str], is_final: bool, force_rerank: bool = False):
        if (
            self.ort_session is None
            or self.bpe_tok is None
            or len(candidates) <= 1
            or (not force_rerank and (candidates[0][5] - candidates[1][5]) > 6.5)
        ):
            return [(c, c[5]) for c in candidates]

        prefix_str = " ".join(left_ctx_words)
        texts = [
            f"{prefix_str} {' '.join(c[0])}".strip() if prefix_str else " ".join(c[0])
            for c in candidates
        ]
        encs = self.bpe_tok.encode_batch(texts)

        seqs = []
        max_len = 2
        for e in encs:
            ids = [BOS_IDX] + e.ids[: MAX_SEQ_LEN - 2] + ([EOS_IDX] if is_final else [])
            if len(ids) < 2:
                ids.append(EOS_IDX)
            seqs.append(ids)
            if len(ids) > max_len:
                max_len = len(ids)

        arr = np.full((len(seqs), max_len), PAD_IDX, dtype=np.int64)
        for idx, ids in enumerate(seqs):
            arr[idx, : len(ids)] = ids

        neural_scores = self.ort_session.run(None, {"input_ids": arr})[0]
        scored = []
        for item, n_s in zip(candidates, neural_scores):
            lm_tri_sum, chan_pen_sum = item[6], item[7]
            blended_lm = (1.0 - self.bpe_mix) * lm_tri_sum + self.bpe_mix * float(n_s)
            scored.append((item, blended_lm - chan_pen_sum))
        scored.sort(key=lambda kv: kv[1], reverse=True)
        return scored

    def correct(self, raw_text: str, n_best: int = 12, preserve_format: bool = True) -> str:
        if not raw_text.strip():
            return raw_text

        has_terminal_punct = raw_text.rstrip().endswith((".", "!", "?"))
        cores, meta = self._preprocess_tokens(raw_text)
        N = len(cores)
        committed_plain: List[str] = []
        committed_formatted: List[str] = []
        prev2, prev1, shift_st = "<s>", "<s>", ("none", 0, 0)
        pos = 0

        while pos < N:
            win_end = min(N, pos + self.chunk_size + self.lookahead)
            is_last_chunk = win_end >= N
            score_eos = is_last_chunk and has_terminal_punct
            win_tokens = cores[pos:win_end]
            commit_len = len(win_tokens) if is_last_chunk else self.chunk_size

            cands = self._decode_window_nbest(
                win_tokens,
                init_prev2=prev2,
                init_prev1=prev1,
                init_shift=shift_st,
                commit_len=commit_len,
                is_final=score_eos,
                n_best=n_best,
            )
            ranked = self._rerank_window(cands, committed_plain[-4:], is_final=score_eos)
            best = ranked[0][0]
            _, c_words, c_spans, c_state, raw_consumed = best[0], best[1], best[2], best[3], best[4]

            committed_plain.extend(c_words)
            if preserve_format:
                w_ptr = 0
                for s_rel, e_rel, emit_n in c_spans:
                    lead, _, case_mode = meta[pos + s_rel]
                    _, trail, _ = meta[pos + e_rel - 1]
                    for k in range(emit_n):
                        w_out = c_words[w_ptr]
                        w_ptr += 1
                        if k == 0:
                            w_out = lead + self._apply_case(w_out, case_mode)
                        if k == emit_n - 1:
                            w_out = w_out + trail
                        committed_formatted.append(w_out)
            else:
                committed_formatted.extend(c_words)

            prev2, prev1, shift_st = c_state
            pos += max(1, raw_consumed)

        return " ".join(committed_formatted)

    def inspect_top_k(self, raw_text: str, k: int = 3) -> List[Tuple[str, float]]:
        has_terminal_punct = raw_text.rstrip().endswith((".", "!", "?"))
        cores, _ = self._preprocess_tokens(raw_text)
        cands = self._decode_window_nbest(
            cores[:16], "<s>", "<s>", ("none", 0, 0), commit_len=len(cores[:16]), is_final=has_terminal_punct, n_best=12
        )
        ranked = self._rerank_window(cands, [], is_final=has_terminal_punct, force_rerank=True)
        return [(" ".join(item[0]), round(sc, 2)) for item, sc in ranked[:k]]


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    eng = BlindTypeEngineV32(here)
    print("Blind-Typing AI v3.2 loaded (zero PyTorch). Type English/Hinglish (or 'quit'):")
    while True:
        raw = input("\nRAW > ").strip()
        if not raw or raw.lower() in ("quit", "exit"):
            break
        t0 = time.perf_counter()
        print(f"FIX > {eng.correct(raw)}  ({(time.perf_counter() - t0) * 1000:.1f} ms)")
