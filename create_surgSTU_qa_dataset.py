import os
import re
import math
import random
import json
import shutil
import subprocess
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Drop-reason instrumentation (per-template). Populated by ``_record_drop()``
# inline at major rejection points + by the orchestrator's retry loop. Dumped
# to ``failure_breakdown.json`` at the end of the run.
# Reasons recorded so far:
#   continuity_gate            — _check_full_continuity returned False
#   accept_map_rejected        — _accept_stable returned False
#   interestingness_<gate>     — a specific gate inline in a generator
#   same_verb_skip             — gen_next_action_target skipped repeat-verb transition
#   no_candidates              — generator had no usable input data
#   uncategorized              — None returned but no specific reason logged
# ---------------------------------------------------------------------------
_DROP_REASONS_PER_TEMPLATE = defaultdict(lambda: Counter())
_TEMPLATE_RETRIES = Counter()
_TEMPLATE_ATTEMPTS = Counter()
_TEMPLATE_WRITTEN = Counter()
_CURRENT_TEMPLATE = [None]
_LAST_DROP_REASON = [None]


def _record_drop(reason: str) -> None:
    """Mark the most recent generator-internal rejection with a reason code.
    The orchestrator's retry loop consumes this via ``_consume_drop_reason``
    after each failed retry. Idempotent — last writer wins.
    """
    _LAST_DROP_REASON[0] = reason


def _consume_drop_reason() -> None:
    """Called by orchestrator after a retry returns None. Bumps the per-
    template reason counter (defaults to 'uncategorized' if no specific
    reason was logged)."""
    r = _LAST_DROP_REASON[0]
    _LAST_DROP_REASON[0] = None
    if _CURRENT_TEMPLATE[0] is None:
        return
    _DROP_REASONS_PER_TEMPLATE[_CURRENT_TEMPLATE[0]][r or "uncategorized"] += 1


def _set_template_context(category: str, subcategory: str) -> None:
    _CURRENT_TEMPLATE[0] = (category, subcategory)
    _LAST_DROP_REASON[0] = None  # fresh attempt state

# ---------------------------------------------------------------------------
# Event Tuple format: (t_sec, c_i, inst_id, x1, x2, y1, y2, c_v, c_t)
# - t_sec: frame timestamp in seconds (wall-clock). Migrated from normalized t_sec
#   in [0, 1] so prompts can use natural "at 12.50 s" phrasing and so continuity
#   thresholds become sample-rate aware in the same units everywhere.
# - c_i: instrument class id; inst_id: per-clip persistent instance id (added in Stage 1
#   either from explicit source-JSON `instance_id` or via the geometric tracker)
# - x1, x2, y1, y2: bbox normalized by frame width/height (xx-yy order)
# - c_v, c_t: verb-class and target-class ids
# All three active generator _parse_data methods reuse EVENT_TUPLE_REGEX so a
# schema change only requires editing one place.
# ---------------------------------------------------------------------------
EVENT_TUPLE_REGEX = re.compile(
    r"\(\s*([-\d\.]+)\s*,"       # t_sec
    r"\s*(-?\d+)\s*,"            # c_i
    r"\s*(-?\d+)\s*,"            # inst_id
    r"\s*([-\d\.]+)\s*,"         # x1
    r"\s*([-\d\.]+)\s*,"         # x2
    r"\s*([-\d\.]+)\s*,"         # y1
    r"\s*([-\d\.]+)\s*,"         # y2
    r"\s*(-?\d+)\s*,"            # c_v
    r"\s*(-?\d+)\s*\)"           # c_t
)

# Continuity thresholds. Sample-rate aware: spatial continuity is gated by
# per-second velocity, not raw per-pair displacement.
# Phase 2.6: tightened from (1.0, 1.0) to (0.6, 0.7). Stage 1's
# MAX_DISPLACEMENT_PER_SEC must stay in sync — update both files together.
MAX_DISPLACEMENT_PER_SEC = 0.6  # normalized-diagonal/sec; same as Stage 1 tracker
MAX_TEMPORAL_GAP_S = 0.7        # within a continuity window, a target instrument
                                # is "continuous" iff its largest inter-sample gap
                                # in [t1, t2] is ≤ this many seconds.

# --- Phase 2 gates ----------------------------------------------------------
# Phase 2.6: tightened thresholds so the corpus is biased toward QAs whose
# answer is unambiguously correct, not marginally so. Some gates kept at their
# Phase 2 value (user preference) to avoid starving short clips.
# Interaction-segment-based aggregation (A2, A3, A4)
INTERACTION_DURATION_MIN_S = 2.0            # A2: reject if total picked-pair duration < 2.0 s
INTERACTION_DURATION_MIN_DISTINCT_PAIRS = 2 # A2 cheat-path: must have ≥2 distinct (v,t)
LONGEST_ACTION_MIN_SEGMENTS = 1             # Conservative relaxation 2→1 (single-segment longest = total is still correct, just trivial)
LONGEST_ACTION_MIN_S = 2.0                  # A4 minimum reported duration

# Phase 5a-B1: minimum segment duration for action_status — short verbs
# (< 10 s) are too ambiguous for a "what is this instrument doing from t1 to t2?"
# probe; require the segment itself to span ≥ 10 s.
ACTION_STATUS_MIN_S = 10.0

# Phase 5a-B4: minimum query-window width used by target_interaction,
# reverse_target, and comparison. Sub-second windows printed in the question
# (e.g. "between 18.67 s and 18.67 s") read like degenerate noise; pad
# outward to ≥ 2 s around the midpoint.
MIN_QUERY_WINDOW_S = 2.0

# B1/B2 first/last appearance — keep edges from "0 s" and "duration s" cheat-paths
APPEARANCE_EDGE_GAP_S = 2.5                 # require t_first > 2.5 s, t_last < duration - 2.5 s
APPEARANCE_MIN_DISTINCT_INSTRUMENTS = 2     # B1/B2 cheat-path: need ≥2 distinct times in clip

# C3 margin gate (tie-breaker — skip ambiguous near-ties for dominant_verb)
DOMINANT_VERB_MIN_MARGIN_S = 3.0            # C3

# B4 action_sequence
ACTION_SEQUENCE_MIN_DISTINCT_SEGMENTS = 2   # else trivial list
ACTION_SEQUENCE_MAX_ITEMS = 10              # readability cap

# D1/D2 reverse-grounding
LOCATE_BY_ACTION_MIN_ACTIVE = 2             # D1 (so the answer isn't "the only one")
LOCATE_BY_TARGET_MIN_ACTIVE = 2             # D2


# --- Phase 2.5: dataset-level rebalancing -----------------------------------
# Per-procedure per-correct-answer accept-probability maps, derived from the
# baseline audit (see utils/data/audit_outputs/audit_summary.md). Modal
# answers get a lower accept probability so the dataset converges toward a
# flatter answer distribution. Same pattern as Phase 1 Counting accept maps;
# `_accept_by_procedure` is the generalization that routes on filename.

def _is_prosta_filename(filename):
    return "prosta" in filename.lower()


def _accept_by_procedure(accept_maps, filename, key):
    """Probability lookup against the appropriate procedure's map.

    Returns True if the sample should be kept, False if it should be rejected.
    Missing keys default to 1.0 (full accept) so adding new instruments / verbs
    doesn't accidentally silence them.

    Note: callers from generators that may be retried by the orchestrator
    (especially whole-clip aggregating templates whose answer is deterministic
    per clip) should use `_accept_stable` on the generator instance instead,
    which caches the decision so retries reuse the original `random.random()`
    draw. Otherwise the retry loop defeats rejection.
    """
    proc = "prosta" if _is_prosta_filename(filename) else "cholec"
    p = accept_maps.get(proc, {}).get(key, 1.0)
    return random.random() <= p


def _accept_stable(generator, accept_maps, key, cache_id):
    """Retry-stable variant of `_accept_by_procedure`.

    The decision is made ONCE per (cache_id, key) per generator-instance (i.e.
    per clip), then reused for every subsequent call with the same key. This
    fixes the failure mode where the orchestrator's `pair_count * 10` retry
    loop calls a deterministic generator (`gen_dominant_verb` etc.) many
    times until `random.random()` happens to fall below the accept
    threshold — effectively disabling rejection.

    For templates whose answer varies across retries (different track_key /
    different t_sec / different (verb, target) pair), the key naturally
    changes between retries so each retry gets its own decision — still
    correct.
    """
    cache = generator._accept_cache
    ck = (cache_id, key)
    if ck not in cache:
        proc = "prosta" if _is_prosta_filename(generator.filename) else "cholec"
        p = accept_maps.get(proc, {}).get(key, 1.0)
        cache[ck] = random.random() <= p
    if not cache[ck]:
        _record_drop("accept_map_rejected")
    return cache[ck]


# Each map is keyed on the *answer-string* the generator emits, so the lookup
# is at the same point that produced the answer. Probabilities are computed as
# `target_top1 / observed_share`, clamped to [0.15, 1.0]; target_top1 = 0.30.

# Verb skew (C3, action_status, next_action_target)
DOMINANT_VERB_ACCEPT = {
    "cholec": {"retract": 0.50, "dissect": 0.50},  # iter2: dissect 0.65→0.50 (now modal at 38%)
    "prosta": {"retract": 0.65, "idling": 0.85},   # iter2: retract 0.85→0.65 (38% modal)
}
ACTION_STATUS_ACCEPT = {
    "cholec": {"retract": 0.85, "dissect": 0.75},  # stable — retract 34% under flag
    "prosta": {"retract": 0.68},
}
# Phase 5a-B8: next_action → next_action_target. Compound answer = (verb, target).
# Start with all-accept; retune on the (verb, target) pair after the Phase 5a
# audit shows which compound answers dominate.
NEXT_ACTION_TARGET_ACCEPT = {
    "cholec": {},
    "prosta": {},
}

# Target skew (target_interaction). Iter1 relax 0.55→0.65 made it worse (33%→37%).
# Revert + slightly tighter.
TARGET_INTERACTION_ACCEPT = {
    "cholec": {"gallbladder": 0.50},   # iter2: 0.65→0.50
    "prosta": {},
}

# Spatial / categorical skew — closest / identify_bbox now reject the
# secondary modal as well (hook on cholec; forceps on prosta).
CLOSEST_ACCEPT = {
    "cholec": {"grasper": 0.40, "hook": 0.55},   # Phase 5d iter-2: grasper 0.45→0.40 (still 40% modal)
    "prosta": {"scissors": 0.55, "forceps": 0.70},
}
IDENTIFY_BBOX_ACCEPT = {
    "cholec": {"grasper": 0.30, "hook": 0.45},   # Phase 5d iter-2: grasper 0.35→0.30 (still 38% modal)
    "prosta": {"scissors": 0.55, "forceps": 0.70},
}
# Phase 5d iter-2: REL_CHANGE_MIN_DELTA = 0.30 + the slot-stabilized bboxes
# push even more samples into "maintained" (cholec 41%→80%, prosta 90%→90%).
# Tighten further.
REL_CHANGE_ACCEPT = {
    "cholec": {"maintained": 0.05},                       # iter-2: 0.10→0.05
    "prosta": {"maintained": 0.04, "further": 0.75},      # iter-2: 0.08→0.04
}

# Integer / categorical-count skew
DISTINCT_TARGETS_TOUCHED_ACCEPT = {
    "cholec": {1: 0.35, 2: 0.35},   # Phase 5d iter-2: 0.40→0.35 (still 36% modal)
    "prosta": {1: 0.55, 2: 0.40},   # iter-2: 2: 0.55→0.40 (43% modal)
}

# Idle-percentage bin skew (idle_duration).
IDLE_DURATION_ACCEPT = {
    "cholec": {"0%": 0.05, "[50%+]": 0.50},   # Phase 5d iter-2: 0% 0.10→0.05 (still 56%)
    "prosta": {"0%": 0.30, "[50%+]": 0.40},
}

# Comparison Yes/No skew. Yes is the persistent cholec modal; aggressive cap.
COMPARISON_ACCEPT = {
    "cholec": {"Yes": 0.30, "No": 0.40},   # Phase 5d iter-2: No 0.55→0.40 (68% modal)
    "prosta": {"Yes": 0.55, "No": 0.55},
}

# Phase 5d iter-2 (NEW): refusal_no_specific_action — accept map keyed on the
# idling instrument's class name. cholec "hook" was 62% modal in Phase 5a and
# 67% modal in Phase 5d initial — surgeons commonly park the hook between
# steps. Tighten hook (cholec) and scissors (prosta).
REFUSAL_NO_SPECIFIC_ACTION_ACCEPT = {
    "cholec": {"hook": 0.30},        # 67% modal → target ≈ 30%
    "prosta": {"scissors": 0.50},    # 49% modal → reduce
}

# Phase 5d iter-2 (NEW): interaction_duration — per-bin accept map. The
# `[8-20)` bin dominates both procedures (cholec 62%, prosta 46%); flatten.
INTERACTION_DURATION_ACCEPT = {
    "cholec": {"[8-20)": 0.30},
    "prosta": {"[8-20)": 0.45},
}

def _bin_seconds(seconds, edges=(1.0, 3.0, 8.0, 20.0)):
    """Mirror of ``audit_qa_distributions.py:_bin_time`` so accept maps
    keyed on duration bins use the same canonical bin labels the audit
    reports (e.g. ``"[8-20)"``)."""
    for i, e in enumerate(edges):
        if seconds < e:
            return f"[{0.0 if i == 0 else edges[i-1]:.0f}-{e:.0f})"
    return f"[{edges[-1]:.0f}+]"


def _parse_event_tuples(content, *, require_bbox=True):
    """Shared parser for the .txt metadata format.

    Returns (duration, entries) where each entry is a dict with keys
    ``t_sec``, ``ci``, ``inst_id``, ``bbox`` (list of 4 floats), ``cv``, ``ct``.

    If ``require_bbox`` is True (the historical default for the grounding and
    CoT generators), entries with ``ci == -1`` or missing bbox are filtered out.
    The MultiChoice generator and the Interaction generator override this to
    keep -1 entries when they need them.
    """
    duration = 1.0
    dur_match = re.search(r"duration\s+([\d\.]+)", content)
    if dur_match:
        duration = float(dur_match.group(1))

    entries = []
    for m in EVENT_TUPLE_REGEX.finditer(content):
        entry = {
            "t_sec": float(m.group(1)),
            "ci": int(m.group(2)),
            "inst_id": int(m.group(3)),
            "bbox": [float(m.group(4)), float(m.group(5)), float(m.group(6)), float(m.group(7))],
            "cv": int(m.group(8)),
            "ct": int(m.group(9)),
        }
        if require_bbox:
            if entry["ci"] == -1 or entry["bbox"][0] == -1:
                continue
        entries.append(entry)

    return duration, entries


def _track_key(entry):
    """Return the (c_i, inst_id) tuple used as a per-instance track key."""
    return (entry["ci"], entry["inst_id"])


def _format_mc_output(question, correct_answer, distractors):
    """Module-level MCQ formatter — shared by MultiChoiceQAGenerator and
    the Phase-2 MCQ templates on SurgicalInteractionQAGenerator
    (dominant_verb, distinct_targets_touched).
    """
    options = distractors[:]
    options.append(correct_answer)
    random.shuffle(options)

    options = list(set(options))
    if correct_answer not in options:
        options.append(correct_answer)
    random.shuffle(options)

    opt_str = "\n".join([f"{chr(65 + i)}) {opt}" for i, opt in enumerate(options)])
    correct_char = chr(65 + options.index(correct_answer))

    return f"{question}\n\nOptions:\n{opt_str}\n\nAnswer: {correct_char}) {correct_answer}"


# ==============================================================================
# 1. SPATIO-TEMPORAL INSTRUMENT GROUNDING GENERATOR
# ==============================================================================

class SpatTemp_Instr_Grounding_QAGenerator:
    def __init__(self, file_content, filename):
        self.filename = filename
        self.duration, self.raw_data = self._parse_data(file_content)
        self.mapping = self._get_mapping()
        self.verb_map = self._get_verb_mapping()
        self.target_map = self._get_target_mapping()

        # c_i-based presence (independent of bbox availability) — used by the
        # refusal_absent_instrument template, which must list instruments whose
        # c_i never appears in the clip even when annotation-level bboxes are
        # dropped for individual frames. Use a second unfiltered parse so that
        # entries lacking a bbox still contribute to the presence set.
        _, _all_entries = _parse_event_tuples(file_content, require_bbox=False)
        self.all_present_instruments = {e['ci'] for e in _all_entries if e['ci'] != -1}

        # Phase 2.5 retry-stable rejection cache; see `_accept_stable`.
        self._accept_cache = {}

        self.frames = {}
        self.tracks = {}
        self.all_timestamps = set()

        self._organize_data()
        self.sorted_timestamps = sorted(list(self.all_timestamps))

    def _get_mapping(self):
        if "prosta" in self.filename.lower():
            return {
                0: "Endobag", 1: "aspirator", 2: "clip applier", 3: "forceps",
                4: "grasper", 5: "needle driver", 6: "scissors"
            }
        else: # Default to Cholec
            return {
                0: "grasper", 1: "bipolar", 2: "hook", 3: "scissors",
                4: "clipper", 5: "irrigator"
            }

    def _get_verb_mapping(self):
        # Mirrored from SurgicalInteractionQAGenerator._get_mappings.
        if "prosta" in self.filename.lower():
            return {0: "bag", 1: "clip", 2: "coagulate", 3: "cut", 4: "dissect",
                    5: "grasp", 6: "idling", 7: "retract", 8: "suck", 9: "suture"}
        return {0: "grasp", 1: "retract", 2: "dissect", 3: "coagulate", 4: "clip",
                5: "cut", 6: "aspirate", 7: "irrigate", 8: "pack", 9: "idling"}

    def _get_target_mapping(self):
        # Mirrored from SurgicalInteractionQAGenerator._get_mappings /
        # MultiChoiceQAGenerator._get_mappings.
        if "prosta" in self.filename.lower():
            return {0: "Endobag", 1: "bladder", 2: "catheter", 3: "fascias",
                    4: "fluid", 5: "gauze", 6: "null", 7: "prostate",
                    8: "seminal vesicle", 9: "thread"}
        return {0: "gallbladder", 1: "cystic-plate", 2: "cystic-duct",
                3: "cystic-artery", 4: "cystic-pedicle", 5: "blood-vessel",
                6: "fluid", 7: "abdominal-wall", 8: "liver", 9: "adhesion",
                10: "omentum", 11: "peritoneum", 12: "gut", 13: "specimen-bag",
                14: "null_target"}

    @property
    def idling_verb_id(self):
        for k, v in self.verb_map.items():
            if v.lower() == "idling":
                return k
        return None

    def _parse_data(self, content):
        return _parse_event_tuples(content, require_bbox=True)

    def _organize_data(self):
        for entry in self.raw_data:
            t = entry['t_sec']
            self.all_timestamps.add(t)
            if t not in self.frames: self.frames[t] = []
            self.frames[t].append(entry)
            key = _track_key(entry)
            if key not in self.tracks: self.tracks[key] = []
            self.tracks[key].append(entry)

        for key in self.tracks:
            self.tracks[key].sort(key=lambda x: x['t_sec'])

    def _get_centroid(self, bbox):
        return ((bbox[0] + bbox[1]) / 2, (bbox[2] + bbox[3]) / 2)

    def _check_temporal_continuity(self, track_key, t1, t2):
        """Continuity is decided from the *target instrument's own* sample
        cadence in [t1, t2], not from the union of all instruments. Old
        behaviour rejected any window where another instrument had a frame
        at t' while the target genuinely wasn't visible at t' — a false
        negative. The new check passes iff the target instrument has at
        least two samples in the window and no inter-sample gap exceeds
        ``MAX_TEMPORAL_GAP_S``."""
        epsilon = 0.0001
        track = self.tracks.get(track_key, [])
        samples = sorted(
            e['t_sec'] for e in track if e['t_sec'] >= t1 - epsilon and e['t_sec'] <= t2 + epsilon
        )
        if len(samples) < 2:
            return False
        # The first sample must be near t1 and the last must reach near t2.
        if samples[0] - t1 > MAX_TEMPORAL_GAP_S:
            return False
        if t2 - samples[-1] > MAX_TEMPORAL_GAP_S:
            return False
        for i in range(len(samples) - 1):
            if samples[i + 1] - samples[i] > MAX_TEMPORAL_GAP_S:
                return False
        return True

    def _check_spatial_continuity(self, track_key, t1, t2):
        """Reject windows where the instrument's per-second velocity between
        consecutive samples exceeds ``MAX_DISPLACEMENT_PER_SEC``. The check is
        now sample-rate aware: a 1 Hz track and a 5 Hz track use the same
        physically-meaningful velocity gate, instead of the old fixed
        per-pair displacement threshold."""
        track = self.tracks.get(track_key, [])
        epsilon = 0.0001
        segment = [e for e in track if e['t_sec'] >= t1 - epsilon and e['t_sec'] <= t2 + epsilon]
        if len(segment) < 2: return True

        for i in range(len(segment) - 1):
            dt = segment[i + 1]['t_sec'] - segment[i]['t_sec']
            if dt <= 0:
                continue
            c1 = self._get_centroid(segment[i]['bbox'])
            c2 = self._get_centroid(segment[i+1]['bbox'])
            displacement = math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)
            if displacement / dt > MAX_DISPLACEMENT_PER_SEC:
                return False
        return True

    def _check_full_continuity(self, track_key, t1, t2):
        if not self._check_temporal_continuity(track_key, t1, t2):
            _record_drop("continuity_gate_temporal")
            return False
        if not self._check_spatial_continuity(track_key, t1, t2):
            _record_drop("continuity_gate_spatial")
            return False
        return True

    def _format_bbox(self, bbox):
        # Keep higher precision to avoid quantization drift before conversion.
        return f"<{bbox[0]:.4f}, {bbox[1]:.4f}, {bbox[2]:.4f}, {bbox[3]:.4f}>"

    def _get_inst_name(self, c_i):
        return self.mapping.get(c_i, f"Instrument {c_i}")

    def _max_same_class_in_window(self, c_i, t1, t2):
        """Return the highest number of distinct same-class instances observed at any
        single timestamp within [t1, t2]."""
        epsilon = 0.0001
        best = 0
        for t, entries in self.frames.items():
            if t < t1 - epsilon or t > t2 + epsilon:
                continue
            count = sum(1 for e in entries if e['ci'] == c_i)
            if count > best:
                best = count
        return best

    def _display_name(self, track_key, t_sec=None, window=None):
        """Return the human-readable instrument label.

        Always returns the bare class name. The previous behaviour of
        appending "(instance N)" when ≥ 2 same-class instances coexist was
        removed because the in-builder instance-id tracker produced wrong
        attributions across frames more often than not. Per-track generators
        that would otherwise be ambiguous in multi-instance same-class
        windows now pre-filter via ``_max_same_class_in_window(...) >= 2``
        and skip with the ``multi_instance_ambiguous`` drop reason.

        The unused ``t_sec`` and ``window`` parameters are kept in the
        signature so existing call sites continue to compile; they no
        longer affect the returned string.
        """
        c_i, _inst_id = track_key
        return self._get_inst_name(c_i)

    # _describe_velocity_simple and the MIN_VELOCITY_* constants used to gate
    # the velocity template were removed along with that template — see the
    # gen_velocity stub below for the rationale.

    # ================= GENERATORS =================

    def gen_velocity(self, track_key, t1, t2):
        """**Deprecated**. Bbox-centroid velocity in camera coordinates conflates
        instrument motion with camera motion (pan / zoom / rotation) — there is no
        principled way to subtract camera ego-motion from a single normalized bbox
        track. The subcategory is no longer registered in the orchestrator.

        Returning None here ensures the orchestrator silently skips any straggler
        call. The method body is preserved as a no-op so that external imports do
        not break.
        """
        return None, "Deprecated: gen_velocity is disabled (camera-motion confound)."

    # Trajectory extremes are only informative when the instrument actually
    # traverses a measurable range along the chosen axis. Without this gate,
    # idle segments produce near-coincident "Extreme Left == Extreme Right"
    # bboxes that the model can fit by predicting any two near-identical boxes.
    MIN_TRAJECTORY_RANGE = 0.20  # normalized frame units along the chosen axis (Phase 2.6: bumped 0.10→0.20)

    def gen_trajectory_extreme(self, track_key, t1, t2):
        """
        Subtask #2: Trajectory Extremes
        """
        if (t2 - t1) <= 7.0:  # Phase 2.6: 5.0→7.0
             return None, "Constraint not met: Duration <= 7s"

        # Multi-instance same-class: the bare class name in the question would
        # not disambiguate which instance's trajectory is being traced.
        if self._max_same_class_in_window(track_key[0], t1, t2) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, "Multi-instance same-class window: ambiguous"

        if not self._check_full_continuity(track_key, t1, t2):
             return (f"Trace the trajectory of the surgical instrument {self._display_name(track_key, window=(t1, t2))}...",
                     "Not enough information (BBoxes not continuously available).")

        track = self.tracks[track_key]
        epsilon = 0.0001
        segment = [e for e in track if e['t_sec'] >= t1 - epsilon and e['t_sec'] <= t2 + epsilon]
        if len(segment) < 2:
            return None, "Constraint not met: <2 frames in window"

        # Compute per-axis range and pick the axis with more motion. Reject the
        # sample if neither axis crosses the interestingness threshold — a
        # "trajectory extremes" question over a stationary segment is degenerate.
        x_coords = [self._get_centroid(e['bbox'])[0] for e in segment]
        y_coords = [self._get_centroid(e['bbox'])[1] for e in segment]
        x_range = max(x_coords) - min(x_coords)
        y_range = max(y_coords) - min(y_coords)

        if x_range < self.MIN_TRAJECTORY_RANGE and y_range < self.MIN_TRAJECTORY_RANGE:
            _record_drop("interestingness_trajectory_range")
            return None, "Interestingness gate failed: trajectory range too small on both axes"

        axis = "horizontal" if x_range >= y_range else "vertical"

        name = self._display_name(track_key, window=(t1, t2))

        if axis == "horizontal":
            leftmost = min(segment, key=lambda x: self._get_centroid(x['bbox'])[0])
            rightmost = max(segment, key=lambda x: self._get_centroid(x['bbox'])[0])

            question = (
                f"Trace the trajectory of the surgical instrument {name} between {t1:.2f} s and {t2:.2f} s "
                f"and provide the spatiotemporal coordinates for its most extreme left and right positions "
                f"in normalized [0,1000] format. Return ONLY in this exact schema:\n"
                f"Instrument: <name>\n"
                f"Window [<start_sec> - <end_sec>]\n"
                f"Extreme Left: <x1, y1, x2, y2> at t=<time_sec>\n"
                f"Extreme Right: <x1, y1, x2, y2> at t=<time_sec>"
            )
            answer = (
                f"Instrument: {name}\n"
                f"Window [{t1:.2f} - {t2:.2f}]\n"
                f"Extreme Left: {self._format_bbox(leftmost['bbox'])} at t={leftmost['t_sec']:.2f}\n"
                f"Extreme Right: {self._format_bbox(rightmost['bbox'])} at t={rightmost['t_sec']:.2f}"
            )
        else:
            topmost = min(segment, key=lambda x: self._get_centroid(x['bbox'])[1])
            bottommost = max(segment, key=lambda x: self._get_centroid(x['bbox'])[1])

            question = (
                f"Trace the trajectory of the surgical instrument {name} between {t1:.2f} s and {t2:.2f} s "
                f"and provide the spatiotemporal coordinates for its most extreme top and bottom positions "
                f"in normalized [0,1000] format. Return ONLY in this exact schema:\n"
                f"Instrument: <name>\n"
                f"Window [<start_sec> - <end_sec>]\n"
                f"Extreme Top: <x1, y1, x2, y2> at t=<time_sec>\n"
                f"Extreme Bottom: <x1, y1, x2, y2> at t=<time_sec>"
            )
            answer = (
                f"Instrument: {name}\n"
                f"Window [{t1:.2f} - {t2:.2f}]\n"
                f"Extreme Top: {self._format_bbox(topmost['bbox'])} at t={topmost['t_sec']:.2f}\n"
                f"Extreme Bottom: {self._format_bbox(bottommost['bbox'])} at t={bottommost['t_sec']:.2f}"
            )

        return question, answer

    # Distractor-presence gate. If only one instrument is visible at t_sec the
    # identification question is trivially answered without looking at the bbox
    # at all — the model just names the only present instrument. Requiring a
    # second distinct class forces the model to actually use the bbox query.
    IDENTIFY_BBOX_MIN_DISTINCT_CLASSES = 2

    def gen_identify_by_bbox(self, t_sec, track_key):
        """
        Subtask #3: Instrument Identification by Bounding Box
        """
        c_i, inst_id = track_key
        entry = next(
            (e for e in self.frames.get(t_sec, []) if e['ci'] == c_i and e['inst_id'] == inst_id),
            None,
        )
        if not entry: return None, "Instrument not found"

        # Gate 1: need at least two distinct instrument classes at t_sec —
        # otherwise the model can answer by lookup of the only present class.
        active = [e for e in self.frames.get(t_sec, []) if e['ci'] != -1 and e['bbox'][0] != -1]
        distinct_classes = {e['ci'] for e in active}
        if len(distinct_classes) < self.IDENTIFY_BBOX_MIN_DISTINCT_CLASSES:
            _record_drop("interestingness_identify_bbox_min_classes")
            return None, "Discriminativeness gate failed: only one distinct instrument class visible."

        # Gate 2: another track's centroid must be within a plausible
        # distance of the queried bbox — otherwise the model wins by picking
        # the closest among very disjoint candidates. 0.4 normalized-units is
        # ~40 % of the frame diagonal, which is a fair "plausible neighbour".
        qcx, qcy = self._get_centroid(entry['bbox'])
        plausible_neighbour = False
        for e in active:
            if (e['ci'], e['inst_id']) == track_key:
                continue
            cx, cy = self._get_centroid(e['bbox'])
            if math.sqrt((cx - qcx) ** 2 + (cy - qcy) ** 2) < 0.3:  # Phase 2.6: 0.4→0.3 (force closer distractor)
                plausible_neighbour = True
                break
        if not plausible_neighbour:
            return None, "Discriminativeness gate failed: no plausible distractor near the queried bbox."

        # Phase 2.5 rebalance: class-name rejection on the modal answer.
        instr_class = self._get_inst_name(entry['ci'])
        if not _accept_stable(self, IDENTIFY_BBOX_ACCEPT, instr_class, 'identify_bbox'):
            return None, None

        bbox_str = self._format_bbox(entry['bbox'])
        name = self._display_name(track_key, t_sec=t_sec)
        templates = [
            f"Describe/Name the surgical instrument, that is located at {t_sec:.2f} s at the bounding box coordinates {bbox_str} (normalized [0,1000] format).",
            f"At {t_sec:.2f} s, which surgical instrument is positioned within the bounding box defined by the bounding box coordinates {bbox_str} in normalized [0,1000] format?"
        ]
        return random.choice(templates), f"The instrument located at these coordinates (normalized [0,1000] format) is the **{name}**."

    # Narrow-window gate. Without it, ≥ 90 % of cholec / ProstaTD clips have
    # every visible instrument present from ≈ 0 s to ≈ clip-end, and the cheat-
    # path "emit [0.00, duration] for everything" wins. Skipping clips where no
    # instrument has a genuinely narrower presence window forces the model to
    # actually reason about appearance / disappearance.
    WINDOW_MIN_EDGE_GAP_S = 2.5  # an instrument has a "narrow" window iff
                                 # t_first > GAP OR t_last < duration - GAP
                                 # (Phase 2.6: 1.0→2.5)

    def gen_all_instruments_window(self, t_sec):
        """
        Subtask #4: Temporal Window of Instrument Presence as well as Bounding Box Evolution
        """
        if t_sec not in self.frames: return None, "Invalid Timestamp"
        active = self.frames[t_sec]
        if not active: return None, "No instruments visible."

        # First pass: collect per-instance windows.
        windows = []
        seen_keys = set()
        for inst in active:
            key = _track_key(inst)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            track = self.tracks.get(key, [])
            if not track:
                continue
            first, last = track[0], track[-1]
            windows.append((key, first, last))

        if not windows:
            return None, "No tracks for visible instruments."

        # Drop entries for any class that has ≥ 2 same-class instances in its
        # union window. Without instance suffixes (removed because the
        # in-builder tracker was unreliable) those entries would emit two
        # identical "the grasper: ..." lines that the model cannot tell apart.
        # Single-instance classes are kept.
        per_class = defaultdict(list)
        for (key, first, last) in windows:
            per_class[key[0]].append((key, first, last))
        filtered = []
        for c_i, entries in per_class.items():
            if len(entries) >= 2:
                continue  # multi-instance same-class — skip silently
            filtered.append(entries[0])
        if not filtered:
            _record_drop("multi_instance_ambiguous")
            return None, "All visible instrument classes are multi-instance."
        windows = filtered

        # Discriminativeness gate: at least one instrument's window must be
        # narrower than the clip itself. Otherwise the answer is trivially
        # "[0.00, duration]" for every entry.
        any_narrow = any(
            (first['t_sec'] > self.WINDOW_MIN_EDGE_GAP_S
             or last['t_sec'] < self.duration - self.WINDOW_MIN_EDGE_GAP_S)
            for _, first, last in windows
        )
        if not any_narrow:
            _record_drop("interestingness_window_edge_gap")
            return None, "Discriminativeness gate failed: every window spans the full clip."

        question = (
            f"For every surgical instrument visible at {t_sec:.2f} s, provide a temporal window "
            f"(in seconds) along with the corresponding bounding box coordinates [x1, y1, x2, y2] "
            f"for its initial appearance and final disappearance. Return all bounding boxes in "
            f"normalized [0,1000] format. Return the answer in the format: Instrument Name: "
            f"Window [start_sec - end_sec], Start BBox <x1, y1, x2, y2>, End BBox <x1, y1, x2, y2>."
        )
        answer_parts = []
        for key, first, last in windows:
            name = self._display_name(key, t_sec=t_sec)
            answer_parts.append(
                f"{name}: Window [{first['t_sec']:.2f} - {last['t_sec']:.2f}], "
                f"Start BBox {self._format_bbox(first['bbox'])}, "
                f"End BBox {self._format_bbox(last['bbox'])} (all bounding boxes normalized [0,1000])"
            )
        return question, "\n".join(answer_parts)

    def gen_locate_instrument(self, t_sec, track_key):
        """
        Subtask #5: Locate Instrument at Timestamp
        """
        c_i, inst_id = track_key
        entry = next(
            (e for e in self.frames.get(t_sec, []) if e['ci'] == c_i and e['inst_id'] == inst_id),
            None,
        )
        if not entry: return None, "Instrument not present."
        name = self._display_name(track_key, t_sec=t_sec)
        # UPDATED: t_sec to 2 decimals
        templates = [
            f"Locate the surgical instrument {name} at {t_sec:.2f} s and provide its bounding box coordinates [x1, y1, x2, y2] in normalized [0,1000] format.",
            f"What is the position of the surgical instrument {name} at {t_sec:.2f} s in bounding box coordinates [x1, y1, x2, y2] using normalized [0,1000] format?",
            f"Provide the spatial coordinates for the bounding box [x1, y1, x2, y2] encompassing the surgical instrument {name} at {t_sec:.2f} s, in normalized [0,1000] format."
        ]
        return random.choice(templates), f"The {name} is located at {self._format_bbox(entry['bbox'])} (normalized [0,1000] format)."

    # Anchor selection: rather than sample a uniform-random point in [0,1]^2
    # (which usually lands in tissue far from any instrument and degenerates
    # to "which instrument is most central?"), we sample the anchor near the
    # midpoint between two active instruments with small Gaussian noise. This
    # produces meaningful tasks where the answer flips between two plausible
    # candidates depending on the noise.
    CLOSEST_POINT_NOISE_SIGMA = 0.05  # normalized-frame units

    def gen_closest_to_point(self, t_sec):
        """
        Subtask #7: Closest Instrument to Point — anchor sampled near a
        realistic surgical-scene location, not uniform-random.
        """
        active = self.frames.get(t_sec, [])
        if not active: return None, "No instruments"

        # Deduplicate by track key so two boxes of the same (c_i, inst_id)
        # don't get sampled twice.
        unique = {}
        for entry in active:
            unique.setdefault(_track_key(entry), entry)
        anchors = list(unique.values())
        if not anchors: return None, "No instruments"

        if len(anchors) >= 2:
            a, b = random.sample(anchors, 2)
            cax, cay = self._get_centroid(a['bbox'])
            cbx, cby = self._get_centroid(b['bbox'])
            target_x = (cax + cbx) / 2.0 + random.gauss(0.0, self.CLOSEST_POINT_NOISE_SIGMA)
            target_y = (cay + cby) / 2.0 + random.gauss(0.0, self.CLOSEST_POINT_NOISE_SIGMA)
        else:
            cax, cay = self._get_centroid(anchors[0]['bbox'])
            target_x = cax + random.gauss(0.0, self.CLOSEST_POINT_NOISE_SIGMA)
            target_y = cay + random.gauss(0.0, self.CLOSEST_POINT_NOISE_SIGMA)
        target_x = max(0.0, min(1.0, target_x))
        target_y = max(0.0, min(1.0, target_y))

        min_dist, closest_inst = float('inf'), None
        for inst in active:
            cx, cy = self._get_centroid(inst['bbox'])
            dist = math.sqrt((cx - target_x)**2 + (cy - target_y)**2)
            if dist < min_dist: min_dist, closest_inst = dist, inst
        closest_name = self._display_name(_track_key(closest_inst), t_sec=t_sec)

        # Phase 2.5 rebalance: reject the modal-instrument "closest" answers
        # (grasper 50 % cholec, scissors 44 % prosta). Key on the class-level
        # name so multi-instance variants share the rejection probability.
        closest_class = self._get_inst_name(closest_inst['ci'])
        if not _accept_stable(self, CLOSEST_ACCEPT, closest_class, 'closest'):
            return None, None

        # Encode the anchor as a tiny bbox so the downstream formatter
        # converts it to normalized-[0,1000] coordinates via the same path.
        half = 0.005
        x1 = max(0.0, min(1.0, target_x - half))
        x2 = max(0.0, min(1.0, target_x + half))
        y1 = max(0.0, min(1.0, target_y - half))
        y2 = max(0.0, min(1.0, target_y + half))
        point_bbox = self._format_bbox([x1, x2, y1, y2])

        return (
            f"Which surgical instrument is located closest to the coordinates {point_bbox} at {t_sec:.2f} s? Coordinates are in normalized [0,1000] format.",
            f"The {closest_name} is closest.",
        )

    # Per-axis margin gate for rel_pos. Without it, ~5-10 % of generated
    # pairs have |dx| or |dy| below the bbox-noise floor, making the
    # horizontal-or-vertical label a coin-flip rather than a real geometric
    # fact. With the gate the 4-class (NW/NE/SW/SE) baseline becomes
    # meaningfully challenging at 25 % random.
    REL_POS_MIN_OFFSET = 0.18  # normalized-frame units; both |dx| AND |dy| must exceed. (Phase 2.6: 0.10→0.18)

    def gen_relative_position_single(self, t_sec):
        """
        Subtask #8: Relative Position of Instruments at Timestamp
        """
        active = self.frames.get(t_sec, [])
        # Deduplicate to one entry per (c_i, inst_id) so the same instance isn't picked twice.
        unique = {}
        for entry in active:
            unique.setdefault(_track_key(entry), entry)
        entries = list(unique.values())
        if len(entries) < 2: return None, "Need 2 instruments"
        i1, i2 = random.sample(entries, 2)
        # Guard: even with dedup, the same display_name can result if two instances of the
        # same class are active and ours is the only multiplicity. Resample once if so.
        name1 = self._display_name(_track_key(i1), t_sec=t_sec)
        name2 = self._display_name(_track_key(i2), t_sec=t_sec)
        if name1 == name2:
            return None, "Same-name pair after dedup"
        c1, c2 = self._get_centroid(i1['bbox']), self._get_centroid(i2['bbox'])
        dx = c1[0] - c2[0]
        dy = c1[1] - c2[1]
        if abs(dx) < self.REL_POS_MIN_OFFSET or abs(dy) < self.REL_POS_MIN_OFFSET:
            _record_drop("interestingness_rel_pos_min_offset")
            return None, "Margin gate failed: pair too close on one axis."
        horiz = "right" if dx > 0 else "left"
        vert = "below" if dy > 0 else "above"
        question = f"Describe the relative position of the surgical instrument {name1} with respect to the surgical instrument {name2} at {t_sec:.2f} s."
        answer = f"The {name1} is located to the {horiz} and {vert} the {name2}."
        return question, answer

    # |Δdist| below this is considered "approximately maintained" — pure
    # closer-to / further-from labels for sub-noise displacement are not
    # informative and bias the model toward over-confident change predictions.
    REL_CHANGE_MIN_DELTA = 0.30  # normalized-frame units (Phase 5a-B7: 0.20→0.30 — 1.5× tighter)

    def gen_relative_change(self, t1, t2):
        """
        Subtask #9: Relative Change in Position of Instruments Between Timestamps
        """
        active_t1 = {_track_key(x): x for x in self.frames.get(t1, [])}
        active_t2 = {_track_key(x): x for x in self.frames.get(t2, [])}
        common_keys = list(set(active_t1.keys()) & set(active_t2.keys()))
        if len(common_keys) < 2: return None, "Need 2 common instruments"
        key1, key2 = random.sample(common_keys, 2)
        name1 = self._display_name(key1, window=(t1, t2))
        name2 = self._display_name(key2, window=(t1, t2))
        if not (self._check_full_continuity(key1, t1, t2) and self._check_full_continuity(key2, t1, t2)):
             return f"How does the position of {name1} change relative to {name2}...", "Not enough information (BBoxes not continuously available)."
        c1_s, c2_s = self._get_centroid(active_t1[key1]['bbox']), self._get_centroid(active_t1[key2]['bbox'])
        c1_e, c2_e = self._get_centroid(active_t2[key1]['bbox']), self._get_centroid(active_t2[key2]['bbox'])
        dist_s = math.sqrt((c1_s[0]-c2_s[0])**2 + (c1_s[1]-c2_s[1])**2)
        dist_e = math.sqrt((c1_e[0]-c2_e[0])**2 + (c1_e[1]-c2_e[1])**2)
        delta = dist_e - dist_s
        abs_delta = abs(delta)

        if abs_delta < self.REL_CHANGE_MIN_DELTA:
            change_desc = "approximately maintained its distance from"
            answer_tail = f"(Distance change: {abs_delta:.2f}; below the {self.REL_CHANGE_MIN_DELTA:.2f} significance threshold.)"
            rebalance_key = "maintained"
        elif delta < 0:
            change_desc = "moved closer to"
            answer_tail = f"(Distance change: {abs_delta:.2f}.)"
            rebalance_key = "closer"
        else:
            change_desc = "moved further from"
            answer_tail = f"(Distance change: {abs_delta:.2f}.)"
            rebalance_key = "further"

        # Phase 2.5 rebalance: "maintained" dominates (57 % cholec, 47 % prosta).
        if not _accept_stable(self, REL_CHANGE_ACCEPT, rebalance_key, 'rel_change'):
            return None, None

        question = (f"Between {t1:.2f} s and {t2:.2f} s, what is the observed change in the spatial relationship "
                    f"between the surgical instrument {name1} and the surgical instrument {name2}?")
        answer = f"The {name1} {change_desc} the {name2} {answer_tail}"
        return question, answer

    # =================================================================
    # PHASE 2 — Action-grounded bbox + refusal templates
    # =================================================================

    def _active_at(self, t_sec):
        return [
            e for e in self.frames.get(t_sec, [])
            if e['ci'] != -1 and e['bbox'][0] != -1
        ]

    def gen_locate_by_action(self, t_sec):
        """D1 — Reverse grounding: bbox of the instrument performing a given verb."""
        active = [e for e in self._active_at(t_sec) if e['cv'] != -1]
        if len(active) < LOCATE_BY_ACTION_MIN_ACTIVE:
            _record_drop("interestingness_locate_by_action_min_active")
            return None, "Insufficient active instruments"

        idle = self.idling_verb_id
        # Pick a non-idling verb that is performed by exactly one instrument at this t.
        verb_groups = defaultdict(list)
        for e in active:
            if e['cv'] == idle:
                continue
            verb_groups[e['cv']].append(e)
        candidates = [cv for cv, lst in verb_groups.items() if len(lst) == 1]
        if not candidates:
            return None, "No unambiguous verb candidate"

        cv = random.choice(candidates)
        entry = verb_groups[cv][0]
        v_name = self.verb_map.get(cv, f"verb_{cv}")
        name = self._display_name(_track_key(entry), t_sec=t_sec)
        bbox_str = self._format_bbox(entry['bbox'])
        question = (
            f"At {t_sec:.2f} s, provide the bounding box [x1, y1, x2, y2] of the surgical "
            f"instrument that is performing the action `{v_name}`. Use normalized [0,1000] format."
        )
        answer = (
            f"The instrument performing {v_name} is the {name}, located at {bbox_str} "
            f"(normalized [0,1000] format)."
        )
        return question, answer

    def gen_locate_by_target(self, t_sec):
        """D2 — Reverse grounding: bbox of the instrument touching a given target."""
        active = [e for e in self._active_at(t_sec) if e['ct'] != -1]
        if len(active) < LOCATE_BY_TARGET_MIN_ACTIVE:
            _record_drop("interestingness_locate_by_target_min_active")
            return None, "Insufficient active instruments"

        target_groups = defaultdict(list)
        for e in active:
            t_name = self.target_map.get(e['ct'], "")
            if "null" in t_name.lower():
                continue
            target_groups[e['ct']].append(e)
        candidates = [ct for ct, lst in target_groups.items() if len(lst) == 1]
        if not candidates:
            return None, "No unambiguous target candidate"

        ct = random.choice(candidates)
        entry = target_groups[ct][0]
        t_name = self.target_map.get(ct, f"target_{ct}")
        name = self._display_name(_track_key(entry), t_sec=t_sec)
        bbox_str = self._format_bbox(entry['bbox'])
        question = (
            f"At {t_sec:.2f} s, locate the surgical instrument that is interacting with "
            f"the {t_name}. Provide its bounding box [x1, y1, x2, y2] in normalized [0,1000] format."
        )
        answer = (
            f"The {name} is interacting with the {t_name} and is located at {bbox_str} "
            f"(normalized [0,1000] format)."
        )
        return question, answer

    def gen_refusal_absent_instrument(self, t_sec):
        """H1 — Refusal probe: query an instrument that does not appear in the clip.

        Phase 5a-B6: the three question templates here mirror the
        ``gen_locate_instrument`` templates byte-for-byte (only the
        instrument name swaps in). The surface of the question is now
        indistinguishable from a true locate question, so the model has
        to use the video evidence — not the question phrasing — to
        decide between "locate" and "refuse".
        """
        absent = [c for c in self.mapping.keys() if c not in self.all_present_instruments]
        if not absent:
            return None, "No absent instrument in vocab"
        c_absent = random.choice(absent)
        name_absent = self.mapping[c_absent]
        templates = [
            f"Locate the surgical instrument {name_absent} at {t_sec:.2f} s and provide its bounding box coordinates [x1, y1, x2, y2] in normalized [0,1000] format.",
            f"What is the position of the surgical instrument {name_absent} at {t_sec:.2f} s in bounding box coordinates [x1, y1, x2, y2] using normalized [0,1000] format?",
            f"Provide the spatial coordinates for the bounding box [x1, y1, x2, y2] encompassing the surgical instrument {name_absent} at {t_sec:.2f} s, in normalized [0,1000] format.",
        ]
        answer = f"The {name_absent} is not present in this clip; no bounding box exists."
        return random.choice(templates), answer

    def generate_random_qa(self, template_type, num_attempts=200):
        valid_timestamps = self.sorted_timestamps
        if not valid_timestamps: return "Error", "No data available."

        for _ in range(num_attempts):
            t_sec = random.choice(valid_timestamps)
            active_insts = self.frames[t_sec]
            if not active_insts: continue

            inst = random.choice(active_insts)
            track_key = _track_key(inst)
            q, a = None, None

            if template_type == "window": q, a = self.gen_all_instruments_window(t_sec)
            elif template_type == "locate": q, a = self.gen_locate_instrument(t_sec, track_key)
            elif template_type == "identify_bbox": q, a = self.gen_identify_by_bbox(t_sec, track_key)
            elif template_type == "closest": q, a = self.gen_closest_to_point(t_sec)
            elif template_type == "rel_pos": q, a = self.gen_relative_position_single(t_sec)

            elif template_type == "trajectory":
                candidates = [t for t in valid_timestamps if t > (t_sec + 5.0)]
                if candidates:
                    t2 = random.choice(candidates)
                    q, a = self.gen_trajectory_extreme(track_key, t_sec, t2)

            elif template_type == "rel_change":
                candidates = [t for t in valid_timestamps if t > t_sec + 3.0]  # Phase 5a-B7: 1.5→3.0 (rel_change must span ≥ 3 s)
                if candidates:
                    t2 = random.choice(candidates)
                    q, a = self.gen_relative_change(t_sec, t2)

            # ------------- Phase 2 dispatch ---------------------------
            elif template_type == "locate_by_action":
                q, a = self.gen_locate_by_action(t_sec)
            elif template_type == "locate_by_target":
                q, a = self.gen_locate_by_target(t_sec)
            elif template_type == "refusal_absent_instrument":
                q, a = self.gen_refusal_absent_instrument(t_sec)

            else: return "Error", f"Unknown type: {template_type}"

            if q and a and "Constraint not met" not in a and "Not enough information" not in a and "Interestingness gate" not in a:
                return q, a, template_type
        
        return "Could not generate valid QA", f"Failed after {num_attempts} attempts for type '{template_type}'."


# ==============================================================================
# 2. MULTI-CHOICE QA GENERATOR
# ==============================================================================

class MultiChoiceQAGenerator:
    def __init__(self, file_content, filename):
        self.filename = filename
        self.duration, self.raw_data = self._parse_data(file_content)
        self.mapping_inst, self.mapping_target = self._get_mappings()
        # Phase 2.5 retry-stable rejection cache; see `_accept_stable`.
        self._accept_cache = {}

        self.frames = {}
        self.tracks = {}
        self.all_timestamps = set()
        self.present_instruments = set()
        self.present_targets = set()
        
        self._organize_data()
        self.sorted_timestamps = sorted(list(self.all_timestamps))

    def _get_mappings(self):
        if "prosta" in self.filename.lower():
            i_map = {0: "Endobag", 1: "aspirator", 2: "clip applier", 3: "forceps", 4: "grasper", 5: "needle driver", 6: "scissors"}
            t_map = {0: "Endobag", 1: "bladder", 2: "catheter", 3: "fascias", 4: "fluid", 5: "gauze", 6: "null", 7: "prostate", 8: "seminal vesicle", 9: "thread"}
        else: # Default to Cholec
            i_map = {0: "grasper", 1: "bipolar", 2: "hook", 3: "scissors", 4: "clipper", 5: "irrigator"}
            t_map = {0: "gallbladder", 1: "cystic-plate", 2: "cystic-duct", 3: "cystic-artery", 4: "cystic-pedicle", 5: "blood-vessel", 6: "fluid", 7: "abdominal-wall", 8: "liver", 9: "adhesion", 10: "omentum", 11: "peritoneum", 12: "gut", 13: "specimen-bag", 14: "null_target"}
        return i_map, t_map

    def _parse_data(self, content):
        # MultiChoice needs entries even when bbox is absent (existence/counting reasoning).
        return _parse_event_tuples(content, require_bbox=False)

    def _organize_data(self):
        for entry in self.raw_data:
            t = entry['t_sec']
            self.all_timestamps.add(t)

            if t not in self.frames: self.frames[t] = []
            self.frames[t].append(entry)

            if entry['ci'] != -1:
                key = _track_key(entry)
                if key not in self.tracks: self.tracks[key] = []
                self.tracks[key].append(entry)
                self.present_instruments.add(entry['ci'])

            if entry['ct'] != -1:
                self.present_targets.add(entry['ct'])

        for key in self.tracks:
            self.tracks[key].sort(key=lambda x: x['t_sec'])

    def _get_inst_name(self, i_id):
        return self.mapping_inst.get(i_id, f"Instrument {i_id}")

    def _get_target_name(self, t_id):
        return self.mapping_target.get(t_id, f"Target {t_id}")

    def _format_mc_output(self, question, correct_answer, distractors):
        # Thin wrapper preserving the old call site; the implementation now
        # lives at module level so the Interaction generator can reuse it.
        return _format_mc_output(question, correct_answer, distractors)

    # Classes-template distractor sourcing. Original strategy was intra-frame
    # add / remove / swap, producing distractors lexically very close to the
    # correct option list — easy to discriminate with a "longest plausible
    # list" heuristic. New strategy prefers distractors drawn from *other
    # timestamps in the same clip* (= sets that are realistic for this
    # surgery), falling back to add / remove / swap only if too few nearby
    # alternatives are available. Phase-aware distractor sampling is the
    # natural extension once phase / step columns are re-enabled.
    CLASSES_NEARBY_WINDOW_S = 5.0  # search ±this many seconds around t_sec

    def _classes_set_str(self, t_sec):
        active = [e for e in self.frames.get(t_sec, []) if e['ci'] != -1]
        names = sorted({self._get_inst_name(e['ci']) for e in active})
        return "No instruments are visible." if not names else ", ".join(names)

    # --- GROUP: Classes ---
    def gen_classes_visible(self, t_sec):
        active = [e for e in self.frames.get(t_sec, []) if e['ci'] != -1]
        present_names = sorted({self._get_inst_name(e['ci']) for e in active})

        if not present_names:
            correct_answer = "No instruments are visible."
        else:
            correct_answer = ", ".join(present_names)

        distractors: list[str] = []

        # 1. Distractors from nearby timestamps in the same clip — these are
        #    realistic instrument sets the surgery produces, just at a
        #    different moment. Harder to dismiss with shallow heuristics.
        nearby = [
            t for t in self.sorted_timestamps
            if 0.5 < abs(t - t_sec) <= self.CLASSES_NEARBY_WINDOW_S
        ]
        random.shuffle(nearby)
        for nt in nearby:
            cand = self._classes_set_str(nt)
            if cand != correct_answer and cand not in distractors:
                distractors.append(cand)
            if len(distractors) >= 3:
                break

        # 2. Fallback: synthesize lexical add / remove / swap variants if the
        #    clip's temporal diversity isn't enough.
        all_inst_names = list(self.mapping_inst.values())
        guard = 0
        while len(distractors) < 3 and guard < 12:
            guard += 1
            if not present_names:
                k = random.randint(1, 3)
                fake_list = random.sample(all_inst_names, k)
                d_str = ", ".join(sorted(fake_list))
            else:
                method = random.choice(['add', 'remove', 'swap'])
                fake_list = present_names[:]
                if method == 'add':
                    not_present = [n for n in all_inst_names if n not in present_names]
                    if not_present:
                        fake_list.append(random.choice(not_present))
                elif method == 'remove' and fake_list:
                    fake_list.pop(random.randint(0, len(fake_list) - 1))
                    if not fake_list:
                        fake_list = ["No instruments are visible."]
                elif method == 'swap' and fake_list:
                    fake_list.pop(random.randint(0, len(fake_list) - 1))
                    not_present = [n for n in all_inst_names if n not in present_names]
                    if not_present:
                        fake_list.append(random.choice(not_present))
                d_str = ", ".join(sorted(fake_list)) if isinstance(fake_list, list) else fake_list
            if d_str != correct_answer and d_str not in distractors:
                distractors.append(d_str)

        templates = [
            f"Which types of surgical instruments (can be multiple) are visible at {t_sec:.2f} s?",
            f"Based on the visual data at {t_sec:.2f} s, which surgical instruments can be seen?",
            f"Provide a list of the surgical instrument types that are visible at {t_sec:.2f} s.",
            f"What instrumentation (can be multiple) is the surgeon utilizing at {t_sec:.2f} s?"
        ]
        return self._format_mc_output(random.choice(templates), correct_answer, distractors)

    # --- GROUP: Existence ---
    #
    # Existence-style MCQs originally included a third "Cannot be determined" /
    # "Not applicable" option. That option was *occasionally the truly correct
    # answer* (e.g. an instrument occluded throughout the clip) but was always
    # graded as wrong — ambiguous ground truth. The new contract is strict
    # binary Yes/No, with the Yes/No balance enforced upstream by the
    # orchestrator picking i_id / t_id with a 50/50 present/absent split (see
    # `generate_mcq_with_subtype` below).

    def gen_existence_global(self, i_id):
        is_present = i_id in self.present_instruments
        inst_name = self._get_inst_name(i_id)
        correct_answer = "Yes" if is_present else "No"
        distractors = ["No"] if is_present else ["Yes"]
        templates = [
            f"Is the surgical instrument {inst_name} present in the video at any point?",
            f"Does the surgical instrument {inst_name} appear at any point throughout the duration of this footage?"
        ]
        return self._format_mc_output(random.choice(templates), correct_answer, distractors)

    def gen_existence_local_inst(self, t_sec, i_id):
        active_ids = [e['ci'] for e in self.frames.get(t_sec, []) if e['ci'] != -1]
        is_present = i_id in active_ids
        inst_name = self._get_inst_name(i_id)
        correct_answer = "Yes" if is_present else "No"
        distractors = ["No"] if is_present else ["Yes"]
        templates = [
            f"Is the surgical instrument {inst_name} visible at {t_sec:.2f} s?",
            f"Verify whether the surgical instrument {inst_name} is visible specifically at {t_sec:.2f} s."
        ]
        return self._format_mc_output(random.choice(templates), correct_answer, distractors)

    def gen_existence_local_target(self, t_sec, t_id):
        active_targets = [e['ct'] for e in self.frames.get(t_sec, []) if e['ct'] != -1]
        is_present = t_id in active_targets
        target_name = self._get_target_name(t_id)
        correct_answer = "Yes" if is_present else "No"
        distractors = ["No"] if is_present else ["Yes"]
        templates = [
            f"Does the target {target_name} appear in the scene at {t_sec:.2f} s?",
            f"At {t_sec:.2f} s, is the target {target_name} currently visible to the viewer?"
        ]
        return self._format_mc_output(random.choice(templates), correct_answer, distractors)

    # --- GROUP: Counting ---
    #
    # Both counting templates suffered from a narrow modal distribution of the
    # *correct count* (Counting:distinct → mode ≈ 2; Counting:concurrent →
    # mode ≈ 2-3 in long windows, saturating toward clip-max). Rejection
    # sampling on the correct answer reshapes the accepted-sample distribution
    # toward uniformity, defeating the "always-predict-modal" cheat-path.
    # Per-count accept-probabilities below were tuned to (i) preserve ~50 % of
    # valid candidates so the orchestrator retries finish, and (ii) lift rare
    # counts (0, 3+) to roughly match mode counts in the final dataset.

    COUNTING_DISTINCT_ACCEPT = {0: 1.0, 1: 0.7, 2: 0.45, 3: 0.30, 4: 1.0, 5: 1.0}
    COUNTING_CONCURRENT_ACCEPT = {0: 1.0, 1: 0.8, 2: 0.4, 3: 0.5, 4: 1.0, 5: 1.0}

    def _accept_count(self, accept_map, count):
        p = accept_map.get(count, 1.0)
        return random.random() <= p

    def gen_counting_distinct_types(self, t_sec):
        active_ids = {e['ci'] for e in self.frames.get(t_sec, []) if e['ci'] != -1}
        count = len(active_ids)
        if not self._accept_count(self.COUNTING_DISTINCT_ACCEPT, count):
            return None

        correct_answer = str(count)
        distractors = set()
        for c in (count - 1, count + 1, count + 2, 0, 1, 2, 3):
            if c != count and c >= 0:
                distractors.add(str(c))
        distractors = list(distractors)[:3]

        template = f"At {t_sec:.2f} s, provide the total count of distinct types of surgical tools appearing in the scene."
        return self._format_mc_output(template, correct_answer, distractors)

    def gen_counting_max_concurrent(self, fn1, fn2):
        epsilon = 0.0001
        timestamps = [t for t in self.sorted_timestamps if t >= fn1 - epsilon and t <= fn2 + epsilon]
        if not timestamps:
            return None

        max_count = 0
        for t in timestamps:
            active = [e for e in self.frames.get(t, []) if e['ci'] != -1]
            cnt = len({e['ci'] for e in active})
            if cnt > max_count:
                max_count = cnt

        if not self._accept_count(self.COUNTING_CONCURRENT_ACCEPT, max_count):
            return None

        correct_answer = str(max_count)
        distractors = set()
        for c in (max_count - 1, max_count + 1, max_count + 2, 0, 1, 2, 3, 4):
            if c != max_count and c >= 0:
                distractors.add(str(c))
        distractors = list(distractors)[:3]

        templates = [
            f"Identify the maximum number of instruments visible simultaneously during the transition between {fn1:.2f} and {fn2:.2f} s.",
            f"What is the highest concurrent tool count observed throughout the segment spanning from {fn1:.2f} to {fn2:.2f}?"
        ]
        return self._format_mc_output(random.choice(templates), correct_answer, distractors)

    def generate_random_mcq(self, category=None, num_attempts=50):
        valid_timestamps = self.sorted_timestamps
        if not valid_timestamps: return "Error", "No data available."
        
        cats = ["Classes", "Existence", "Counting"]
        
        for _ in range(num_attempts):
            current_cat = category if category else random.choice(cats)
            t_sec = random.choice(valid_timestamps)
            
            if current_cat == "Classes":
                return self.gen_classes_visible(t_sec)
            elif current_cat == "Existence":
                sub_type = random.choice(["global", "local_inst", "local_target"])
                if sub_type == "global":
                    i_id = random.choice(list(self.mapping_inst.keys()))
                    return self.gen_existence_global(i_id)
                elif sub_type == "local_inst":
                    i_id = random.choice(list(self.mapping_inst.keys()))
                    return self.gen_existence_local_inst(t_sec, i_id)
                elif sub_type == "local_target":
                    t_id = random.choice(list(self.mapping_target.keys()))
                    return self.gen_existence_local_target(t_sec, t_id)
            elif current_cat == "Counting":
                sub_type = random.choice(["distinct", "concurrent"])
                if sub_type == "distinct":
                    return self.gen_counting_distinct_types(t_sec)
                elif sub_type == "concurrent":
                    candidates = [t for t in valid_timestamps if t > t_sec + 5.0]
                    if candidates:
                        t2 = random.choice(candidates)
                        res = self.gen_counting_max_concurrent(t_sec, t2)
                        if res: return res

        return "Error: Could not generate valid MCQ."


# ==============================================================================
# 3. INTERACTION QA GENERATOR
# ==============================================================================

class SurgicalInteractionQAGenerator:
    def __init__(self, file_content, filename):
        self.filename = filename
        self.duration, self.raw_data = self._parse_data(file_content)
        self.inst_map, self.verb_map, self.target_map = self._get_mappings()
        self.tracks = self._build_action_segments()
        # Phase 2.5 retry-stable rejection cache; see `_accept_stable`.
        self._accept_cache = {}

    def _get_mappings(self):
        if "prosta" in self.filename.lower():
            i_map = {0: "Endobag", 1: "aspirator", 2: "clip applier", 3: "forceps", 4: "grasper", 5: "needle driver", 6: "scissors"}
            v_map = {0: "bag", 1: "clip", 2: "coagulate", 3: "cut", 4: "dissect", 5: "grasp", 6: "idling", 7: "retract", 8: "suck", 9: "suture"}
            t_map = {0: "Endobag", 1: "bladder", 2: "catheter", 3: "fascias", 4: "fluid", 5: "gauze", 6: "null", 7: "prostate", 8: "seminal vesicle", 9: "thread"}
        else:
            i_map = {0: "grasper", 1: "bipolar", 2: "hook", 3: "scissors", 4: "clipper", 5: "irrigator"}
            v_map = {0: "grasp", 1: "retract", 2: "dissect", 3: "coagulate", 4: "clip", 5: "cut", 6: "aspirate", 7: "irrigate", 8: "pack", 9: "idling"}
            t_map = {0: "gallbladder", 1: "cystic-plate", 2: "cystic-duct", 3: "cystic-artery", 4: "cystic-pedicle", 5: "blood-vessel", 6: "fluid", 7: "abdominal-wall", 8: "liver", 9: "adhesion", 10: "omentum", 11: "peritoneum", 12: "gut", 13: "specimen-bag", 14: "null_target"}
        return i_map, v_map, t_map

    def _parse_data(self, content):
        # Interaction generator needs ci != -1 entries even when bbox is missing.
        duration, full = _parse_event_tuples(content, require_bbox=False)
        # Drop entries where the instrument class itself is missing.
        return duration, [e for e in full if e['ci'] != -1]

    def _build_action_segments(self):
        """Build action segments keyed by ``(c_i, inst_id)``.

        After the schema migration, segments are now per *instance*, not per class.
        Two graspers acting on different targets produce two distinct segment lists
        rather than collapsing into a single merged track.
        """
        temp_tracks = {}
        for entry in self.raw_data:
            key = _track_key(entry)
            if key not in temp_tracks: temp_tracks[key] = []
            temp_tracks[key].append(entry)

        segments = {}
        for key, entries in temp_tracks.items():
            entries.sort(key=lambda x: x['t_sec'])
            if not entries: continue

            inst_segments = []
            current_seg = None

            for e in entries:
                if current_seg is None:
                    current_seg = {'start': e['t_sec'], 'end': e['t_sec'], 'verb': e['cv'], 'target': e['ct']}
                    continue

                # Two consecutive samples are "continuous" if they're within
                # ~1 second of each other. This is the per-instance gap used to
                # decide whether to extend the current segment or start a new one.
                is_continuous = (e['t_sec'] - current_seg['end'] < 1.0)
                is_same_action = (e['cv'] == current_seg['verb'] and e['ct'] == current_seg['target'])

                if is_continuous and is_same_action:
                    current_seg['end'] = e['t_sec']
                else:
                    inst_segments.append(current_seg)
                    current_seg = {'start': e['t_sec'], 'end': e['t_sec'], 'verb': e['cv'], 'target': e['ct']}

            if current_seg: inst_segments.append(current_seg)
            segments[key] = inst_segments

        return segments

    def _get_name(self, map_dict, key):
        return map_dict.get(key, f"Unknown_{key}")

    def _verb_id_by_name(self, name):
        for k, v in self.verb_map.items():
            if v.lower() == name.lower():
                return k
        return None

    @property
    def idling_verb_id(self):
        return self._verb_id_by_name("idling")

    def _instance_multiplicity(self, c_i, t1, t2):
        """Highest count of same-class instance-tracks active anywhere in [t1, t2]."""
        count = 0
        for (ci, _inst), segs in self.tracks.items():
            if ci != c_i:
                continue
            for s in segs:
                if s['start'] <= t2 and s['end'] >= t1:
                    count += 1
                    break
        return count

    def _display_name(self, track_key, t1=None, t2=None):
        """Bare class name. The instance suffix was removed because the
        in-builder instance-id tracker was unreliable; per-track generators
        now pre-filter multi-instance same-class windows instead and skip
        with the ``multi_instance_ambiguous`` drop reason."""
        c_i, _inst_id = track_key
        return self._get_name(self.inst_map, c_i)

    # --- GROUP 1: Target Interaction ---
    def gen_target_interaction(self, segment, track_key):
        """
        Subtask #1: Target Interaction Identification - Given a segment of continuous action for an instrument, identify the specific target it is interacting with.
        """
        t_name = self._get_name(self.target_map, segment['target'])
        t1, t2 = segment['start'], segment['end']
        # Phase 5a-B4: pad the printed query window to ≥ MIN_QUERY_WINDOW_S
        # around the segment midpoint without changing what is queried (the
        # segment's verb/target are unchanged — only the visible interval
        # becomes a readable ≥ 2 s span).
        if (t2 - t1) < MIN_QUERY_WINDOW_S:
            mid = (t1 + t2) / 2.0
            half = MIN_QUERY_WINDOW_S / 2.0
            t1 = max(0.0, mid - half)
            t2 = min(self.duration, mid + half)
        if self._instance_multiplicity(track_key[0], t1, t2) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        i_name = self._display_name(track_key, t1, t2)

        if "null" in t_name.lower(): t_name = "no specific target"

        # Phase 2.5 rebalance: rejection on the target name to flatten
        # the modal "gallbladder" (54 % cholec) prior.
        if not _accept_stable(self, TARGET_INTERACTION_ACCEPT, t_name, 'target_interaction'):
            return None, None

        # UPDATED: t1, t2 to 2 decimals
        templates = [
            f"With what target is the surgical instrument {i_name} interacting from {t1:.2f} s to {t2:.2f}?",
            f"Identify the specific target that the surgical instrument {i_name} is engaged with between {t1:.2f} and {t2:.2f} s.",
            f"Between {t1:.2f} and {t2:.2f} s, which target is the recipient of {i_name}'s action?",
            f"Identify the specific target that surgical instrument {i_name} is engaged with between {t1:.2f} and {t2:.2f} s, basing your conclusion solely on the instrument and the verb/action performed."
        ]

        answer = f"The {i_name} is interacting with the **{t_name}**."
        return random.choice(templates), answer

    # --- GROUP 2: Action/Movement Status ---
    def gen_action_status(self, segment, track_key):
        """
        # Subtask #2: Action/Movement Status - For a given segment of continuous action, determine the current verb/action being performed by the instrument, characterizing its movement status during that interval.
        """
        v_name = self._get_name(self.verb_map, segment['verb'])
        t1, t2 = segment['start'], segment['end']
        # Phase 5a-B1: action_status requires a segment ≥ 10 s. Shorter
        # windows produce uninformative "instrument does X for 1 s" probes
        # whose answer is dominated by transitions.
        if (t2 - t1) < ACTION_STATUS_MIN_S:
            _record_drop("interestingness_action_status_min_s")
            return None, None
        if self._instance_multiplicity(track_key[0], t1, t2) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        i_name = self._display_name(track_key, t1, t2)

        # Phase 2.5 rebalance: reject modal "retract"/"dissect" verbs to flatten
        # the distribution against the modal-verb cheat-path.
        if not _accept_stable(self, ACTION_STATUS_ACCEPT, v_name, 'action_status'):
            return None, None

        # UPDATED: t1, t2 to 2 decimals
        templates = [
            f"What is instrument {i_name} doing from {t1:.2f} s to {t2:.2f}? (Movement Status Instrument {i_name} at Time {t1:.2f}?",
            f"Describe the movement status of {i_name} during the interval from {t1:.2f} to {t2:.2f} s by analyzing its current verb/action.",
            f"Characterize the activity state of {i_name} throughout the {t1:.2f} until {t2:.2f} segment s based on its active motion or task."
        ]

        answer = f"The {i_name} is currently **{v_name}**."
        return random.choice(templates), answer

    # --- GROUP 3: Sequential Actions (Next Action + Target) ---
    def gen_next_action_target(self, segments, current_idx, track_key):
        """Subtask #3 (Phase 5a-B8): emit the next (verb, target) pair.

        Compound answer = verb + target. A model that knows the prior on a
        single instrument's typical next-verb (e.g. scissors → cut) still
        loses points unless it also gets the next target right, defeating
        the instrument-prior cheat-path that the verb-only variant had.
        """
        if current_idx >= len(segments) - 1: return None, None

        curr = segments[current_idx]
        next_seg = segments[current_idx + 1]

        # _build_action_segments only merges when *both* verb and target match,
        # so two consecutive segments can carry the same verb if only the target
        # changes (or if a temporal gap > 1.0 s broke continuity). Asking "what
        # is the next action" when the verb is unchanged produces a misleading
        # QA — "after retract, the grasper transitions to retract" — so skip
        # these transitions and let the orchestrator try a different (track, idx).
        if curr['verb'] == next_seg['verb']:
            _record_drop("same_verb_skip")
            return None, None

        # Reject when the next action's target is null — "transitions to X on
        # null" is incoherent for a compound answer.
        next_t_name = self._get_name(self.target_map, next_seg['target'])
        if next_seg['target'] == -1 or "null" in next_t_name.lower():
            _record_drop("next_action_target_null_target")
            return None, None

        if self._instance_multiplicity(track_key[0], curr['start'], next_seg['end']) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None

        i_name = self._display_name(track_key, curr['start'], next_seg['end'])
        curr_v = self._get_name(self.verb_map, curr['verb'])
        curr_t = self._get_name(self.target_map, curr['target'])
        next_v = self._get_name(self.verb_map, next_seg['verb'])

        curr_t_str = "" if "null" in curr_t.lower() else f" on the target {curr_t}"

        templates = [
            f"After {i_name} performs `{curr_v}`{curr_t_str}, what is the next action and target it engages?",
            f"Following the completion of `{curr_v}` by {i_name}{curr_t_str}, identify both the subsequent verb AND the subsequent target.",
            f"Once {i_name} finishes `{curr_v}`{curr_t_str}, name the next (verb, target) pair that {i_name} engages in.",
            f"After it stops `{curr_v}`{curr_t_str}, what verb does {i_name} perform next and on which target?",
        ]

        # Phase 5a-B8: keyed on the compound `(next_verb, next_target)` pair.
        if not _accept_stable(
            self, NEXT_ACTION_TARGET_ACCEPT, (next_v, next_t_name), 'next_action_target',
        ):
            return None, None

        answer = (
            f"After `{curr_v}`, the {i_name} transitions to **{next_v}** "
            f"on the **{next_t_name}**."
        )
        return random.choice(templates), answer

    # Surgical action segments are often sub-second. To avoid degenerate
    # display windows like "Between 18.67 s and 18.67 s", pad the window
    # outward to at least MIN_QUERY_WINDOW_S around the midpoint without
    # rejecting the sample. (Phase 5a-B4: shared with target_interaction +
    # reverse_target.)

    # --- GROUP 4: Comparison ---
    def gen_comparison(self, key1, key2, t1, t2):
        """Subtask #4: Comparison.

        Refined contract: the question now asks the model to **commit to both
        targets** alongside the same-target verdict, replacing the previous
        2-class Yes/No surface (50 % random baseline + modal "No" prior). Full
        credit requires three correct atoms — verdict + target1 + target2 —
        so a Yes/No guesser cannot score on the target halves and a model
        that knows only one target cannot win by guessing the other.
        """
        mid_point = (t1 + t2) / 2
        # Pad narrow windows outward without rejecting — the comparison is
        # evaluated at mid_point so logic is unchanged, but the printed
        # window in the question becomes a readable interval.
        if (t2 - t1) < MIN_QUERY_WINDOW_S:
            half = MIN_QUERY_WINDOW_S / 2.0
            t1 = max(0.0, mid_point - half)
            t2 = min(self.duration, mid_point + half)

        def get_state_at(tk, time):
            for s in self.tracks.get(tk, []):
                if s['start'] <= time <= s['end']: return s
            return None

        s1 = get_state_at(key1, mid_point)
        s2 = get_state_at(key2, mid_point)

        if not s1 or not s2: return None, None

        n1 = self._display_name(key1, t1, t2)
        n2 = self._display_name(key2, t1, t2)
        if n1 == n2:
            # Same display name (e.g. two graspers that the multiplicity check missed because of
            # tiny segment overlaps) — comparison would be ambiguous; let the caller resample.
            return None, None
        target1 = self._get_name(self.target_map, s1['target'])
        target2 = self._get_name(self.target_map, s2['target'])

        # Reject samples where either side has a null target — the verdict
        # collapses to "trivially No" and the answer-tuple loses meaning.
        if "null" in target1.lower() or "null" in target2.lower():
            return None, None

        same_target = (s1['target'] == s2['target'])

        # Phase 2.5 rebalance: reject the over-represented "Yes" verdict (67 %
        # cholec) so the verdict half of the answer is closer to 50/50.
        verdict_key = "Yes" if same_target else "No"
        if not _accept_stable(self, COMPARISON_ACCEPT, verdict_key, 'comparison'):
            return None, None

        templates = [
            (f"Between {t1:.2f} s and {t2:.2f} s, identify the target of the surgical instrument "
             f"{n1} and the target of the surgical instrument {n2}, and then state whether the "
             f"two instruments are interacting with the same target."),
            (f"During the window from {t1:.2f} s to {t2:.2f} s, state which target {n1} is "
             f"interacting with and which target {n2} is interacting with, and decide whether "
             f"those two targets are identical."),
        ]

        if same_target:
            answer = (
                f"{n1} is interacting with **{target1}**; "
                f"{n2} is interacting with **{target1}**. "
                f"Verdict: **Yes** — both instruments share the target {target1}."
            )
        else:
            answer = (
                f"{n1} is interacting with **{target1}**; "
                f"{n2} is interacting with **{target2}**. "
                f"Verdict: **No** — the two instruments are interacting with different targets."
            )

        return random.choice(templates), answer

    # --- GROUP 5: Reverse Target Query ---
    def gen_reverse_target(self, target_id, t1, t2):
        """
        # Subtask #5: Reverse Target Query - Given a specific target and a time interval, identify all
        # instrument instances actively interacting with that target during the specified interval.
        """
        mid_point = (t1 + t2) / 2
        # Phase 5a-B4: pad window to ≥ MIN_QUERY_WINDOW_S around the midpoint.
        if (t2 - t1) < MIN_QUERY_WINDOW_S:
            half = MIN_QUERY_WINDOW_S / 2.0
            t1 = max(0.0, mid_point - half)
            t2 = min(self.duration, mid_point + half)
        active_instruments = []

        for tk, segments in self.tracks.items():
            for s in segments:
                if s['start'] <= mid_point <= s['end']:
                    if s['target'] == target_id:
                        active_instruments.append(self._display_name(tk, t1, t2))

        t_name = self._get_name(self.target_map, target_id)
        
        # UPDATED: t1, t2 to 2 decimals
        templates = [
            f"Are there any instruments actively interacting with the target {t_name} between {t1:.2f} and {t2:.2f} s? If so, which ones?"
        ]
        
        active_instruments = sorted(list(set(active_instruments)))
        if active_instruments:
            inst_list = ", ".join(active_instruments)
            answer = f"Yes, the following instruments are interacting with {t_name}: **{inst_list}**."
        else:
            answer = f"No, there are no instruments interacting with {t_name} during this interval."

        return random.choice(templates), answer

    # =================================================================
    # PHASE 2 — Temporal Aggregation / Ordering / Compositional templates
    # =================================================================
    #
    # All thirteen methods below operate on `self.tracks` which `_build_action_segments`
    # has already populated with per-instance segment lists keyed by (c_i, inst_id).
    # Presence reasoning therefore inherits the `c_i != -1` filter from `_parse_data`
    # — bbox availability is never required, per the user's "c_i is the more robust
    # presence signal" constraint.

    def _non_idle_segments(self, key):
        idle = self.idling_verb_id
        return [s for s in self.tracks.get(key, []) if s['verb'] != idle and s['verb'] != -1]

    def _is_null_target(self, ct):
        return ct == -1 or "null" in self._get_name(self.target_map, ct).lower()

    # ----- A2 interaction_duration ------------------------------------
    def gen_interaction_duration(self, track_key):
        segments = self.tracks.get(track_key, [])
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        idle = self.idling_verb_id
        meaningful = [s for s in segments if s['verb'] != idle and s['verb'] != -1
                      and not self._is_null_target(s['target'])]
        distinct_pairs = {(s['verb'], s['target']) for s in meaningful}
        if len(distinct_pairs) < INTERACTION_DURATION_MIN_DISTINCT_PAIRS:
            _record_drop("interestingness_interaction_duration_min_distinct_pairs")
            return None, None
        cv, ct = random.choice(list(distinct_pairs))
        matching = [s for s in meaningful if s['verb'] == cv and s['target'] == ct]
        total = sum(s['end'] - s['start'] for s in matching)
        if total < INTERACTION_DURATION_MIN_S:
            _record_drop("interestingness_interaction_duration_min_s")
            return None, None
        # Phase 5d iter-2: bin-keyed accept map to flatten the modal `[8-20)`
        # bucket. Bin scheme mirrors audit_qa_distributions.py's
        # _bin_time(edges=(1.0, 3.0, 8.0, 20.0)) so the audit-driven map keys
        # match what the audit reports.
        bin_key = _bin_seconds(total, edges=(1.0, 3.0, 8.0, 20.0))
        if not _accept_stable(self, INTERACTION_DURATION_ACCEPT, bin_key,
                              'interaction_duration'):
            return None, None
        count = len(matching)
        v_name = self._get_name(self.verb_map, cv)
        t_name = self._get_name(self.target_map, ct)
        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"How many seconds total does the {i_name} spend {v_name}ing the {t_name} "
            f"between 0.00 s and {self.duration:.2f} s?"
        )
        engagement_word = "engagement" if count == 1 else "engagements"
        answer = f"{total:.2f} seconds across {count} {engagement_word}."
        return question, answer

    # ----- A4 longest_continuous_action -------------------------------
    def gen_longest_continuous_action(self, track_key):
        segments = self.tracks.get(track_key, [])
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        idle = self.idling_verb_id
        by_verb = defaultdict(list)
        for s in segments:
            if s['verb'] == idle or s['verb'] == -1:
                continue
            by_verb[s['verb']].append(s)
        eligible_verbs = [cv for cv, lst in by_verb.items() if len(lst) >= LONGEST_ACTION_MIN_SEGMENTS]
        if not eligible_verbs:
            _record_drop("interestingness_longest_action_min_segments")
            return None, None
        cv = random.choice(eligible_verbs)
        longest = max(by_verb[cv], key=lambda s: s['end'] - s['start'])
        dur = longest['end'] - longest['start']
        if dur < LONGEST_ACTION_MIN_S:
            _record_drop("interestingness_longest_action_min_s")
            return None, None
        v_name = self._get_name(self.verb_map, cv)
        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"What is the longest continuous time window (in seconds) during which the {i_name} "
            f"performs `{v_name}` without interruption?"
        )
        answer = (
            f"The longest continuous {v_name} spans {dur:.2f} seconds "
            f"(from {longest['start']:.2f} s to {longest['end']:.2f} s)."
        )
        return question, answer

    # ----- A5 idle_duration -------------------------------------------
    def gen_idle_duration(self, track_key):
        segments = self.tracks.get(track_key, [])
        if not segments:
            return None, None
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        idle = self.idling_verb_id
        total_visible = sum(s['end'] - s['start'] for s in segments)
        if total_visible <= 0:
            return None, None
        idle_total = sum(s['end'] - s['start'] for s in segments if s['verb'] == idle)
        pct = 100.0 * idle_total / total_visible

        # Phase 2.5 rebalance: the "0%" bin dominates (93 % cholec, 62 % prosta)
        # because most graspers in surgical clips are always-active when
        # visible. Reject most 0 % samples to surface the long tail.
        bin_key = "0%" if pct < 1.0 else (
            "(0-10%)" if pct < 10 else
            "[10-25%)" if pct < 25 else
            "[25-50%)" if pct < 50 else "[50%+]"
        )
        if not _accept_stable(self, IDLE_DURATION_ACCEPT, bin_key, 'idle_duration'):
            return None, None

        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"How many seconds of this clip does the {i_name} spend idling "
            f"(i.e. visible but performing no specific verb)?"
        )
        answer = (
            f"The {i_name} is idling for {idle_total:.2f} seconds, which is "
            f"{pct:.0f}% of the time it is visible."
        )
        return question, answer

    # ----- B1 / B2 helpers --------------------------------------------
    def _distinct_first_appearance_times(self):
        return {round(segs[0]['start'], 2) for segs in self.tracks.values() if segs}

    def _distinct_last_appearance_times(self):
        return {round(segs[-1]['end'], 2) for segs in self.tracks.values() if segs}

    # ----- B1 first_appearance_time -----------------------------------
    def gen_first_appearance_time(self, track_key):
        segments = self.tracks.get(track_key, [])
        if not segments:
            _record_drop("no_candidates")
            return None, None
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        t_first = segments[0]['start']
        if t_first <= APPEARANCE_EDGE_GAP_S:
            _record_drop("interestingness_appearance_edge_gap")
            return None, None
        if len(self._distinct_first_appearance_times()) < APPEARANCE_MIN_DISTINCT_INSTRUMENTS:
            _record_drop("interestingness_appearance_min_distinct")
            return None, None
        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"At approximately what timestamp (in seconds) does the {i_name} first appear "
            f"in the clip?"
        )
        answer = f"The {i_name} first appears at {t_first:.2f} s."
        return question, answer

    # ----- B2 last_appearance_time ------------------------------------
    def gen_last_appearance_time(self, track_key):
        segments = self.tracks.get(track_key, [])
        if not segments:
            _record_drop("no_candidates")
            return None, None
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        t_last = segments[-1]['end']
        if t_last >= self.duration - APPEARANCE_EDGE_GAP_S:
            _record_drop("interestingness_appearance_edge_gap")
            return None, None
        if len(self._distinct_last_appearance_times()) < APPEARANCE_MIN_DISTINCT_INSTRUMENTS:
            _record_drop("interestingness_appearance_min_distinct")
            return None, None
        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"After what timestamp (in seconds) is the {i_name} no longer visible "
            f"for the remainder of the clip?"
        )
        answer = f"The {i_name} is last visible at {t_last:.2f} s."
        return question, answer

    # B3 first_action template was removed: the modal compound
    # "grasper|retract|gallbladder" dominated 47% of cholec samples even with
    # aggressive accept-map rejection, and the template's answer is fully
    # derivable from the action_sequence output (the first line). The
    # FIRST_ACTION_ACCEPT map, gen_first_action method, orchestrator dispatch
    # branch, difficulty entry, and subcategory-list entry have all been
    # deleted.

    # ----- B4 action_sequence -----------------------------------------
    def gen_action_sequence(self, track_key):
        segments = self.tracks.get(track_key, [])
        if not segments:
            _record_drop("no_candidates")
            return None, None
        # Multi-instance same-class: ambiguous attribution — skip.
        if self._instance_multiplicity(track_key[0], 0.0, self.duration) >= 2:
            _record_drop("multi_instance_ambiguous")
            return None, None
        # Keep every meaningful segment, preserving repeats. The gate is on
        # the *distinct* (verb, target) count so single-pair tracks (trivial
        # answer) are still rejected, but a track that does A -> B -> A emits
        # all three lines in chronological order.
        filtered = [s for s in segments
                    if s['verb'] != -1 and s['target'] != -1]
        distinct_pairs = {(s['verb'], s['target']) for s in filtered}
        if len(distinct_pairs) < ACTION_SEQUENCE_MIN_DISTINCT_SEGMENTS:
            _record_drop("interestingness_action_sequence_min_distinct")
            return None, None
        items = filtered[:ACTION_SEQUENCE_MAX_ITEMS]
        i_name = self._display_name(track_key, 0.0, self.duration)
        question = (
            f"List in chronological order all (verb, target) interactions performed "
            f"by the {i_name} during the clip, including repeats. Use the format: "
            f"`(t_start s) verb target`."
        )
        lines = []
        for s in items:
            v_name = self._get_name(self.verb_map, s['verb'])
            t_name = self._get_name(self.target_map, s['target'])
            lines.append(f"({s['start']:.2f} s) {v_name} {t_name}")
        return question, "\n".join(lines)

    # ----- C3 dominant_verb (MCQ) -------------------------------------
    def gen_dominant_verb(self):
        per_verb = defaultdict(float)
        for segs in self.tracks.values():
            for s in segs:
                if s['verb'] == -1:
                    continue
                per_verb[s['verb']] += (s['end'] - s['start'])
        items = sorted(per_verb.items(), key=lambda x: x[1], reverse=True)
        if len(items) < 2:
            _record_drop("no_candidates")
            return None
        if items[0][1] - items[1][1] < DOMINANT_VERB_MIN_MARGIN_S:
            _record_drop("interestingness_dominant_verb_min_margin")
            return None
        top_cv, _top_dur = items[0]
        top_name = self._get_name(self.verb_map, top_cv)

        # Phase 2.5 rebalance: reject the modal "retract" verb (46 % cholec,
        # 40 % prosta) and the moderately-skewed "dissect" verb.
        if not _accept_stable(self, DOMINANT_VERB_ACCEPT, top_name, 'dominant_verb'):
            return None

        # Phase 5a-B2: drop duration suffix from all MCQ choices. The
        # printed "(X.XX s)" leaked the answer to a duration-counter and
        # offered no useful signal beyond the verb name.
        correct = f"The dominant verb is **{top_name}**."
        distractors = []
        for cv, _dur in items[1:]:
            name = self._get_name(self.verb_map, cv)
            cand = f"The dominant verb is **{name}**."
            if cand != correct and cand not in distractors:
                distractors.append(cand)
            if len(distractors) >= 3:
                break
        # Pad with absent verbs.
        present_verbs = {cv for cv, _ in items}
        for cv, name in self.verb_map.items():
            if len(distractors) >= 3:
                break
            if cv in present_verbs:
                continue
            cand = f"The dominant verb is **{name}**."
            if cand != correct and cand not in distractors:
                distractors.append(cand)
        question = (
            "Which verb is performed for the longest total duration in this clip "
            "(summed across all instruments)?"
        )
        return _format_mc_output(question, correct, distractors)

    # ----- C4 distinct_targets_touched (MCQ) --------------------------
    def gen_distinct_targets_touched(self):
        targets = set()
        for segs in self.tracks.values():
            for s in segs:
                if s['target'] != -1 and not self._is_null_target(s['target']):
                    targets.add(s['target'])
        count = len(targets)
        if count == 0:
            return None

        # Phase 2.5 rebalance: reject the modal counts (1 / 2 dominate).
        if not _accept_stable(self, DISTINCT_TARGETS_TOUCHED_ACCEPT, count, 'distinct_targets_touched'):
            return None

        correct = str(count)
        distractors = set()
        for c in (count - 2, count - 1, count + 1, count + 2):
            if c >= 0 and c != count:
                distractors.add(str(c))
        for v in ("0", "1", "2", "3", "4", "5"):
            if len(distractors) >= 3:
                break
            if v != correct:
                distractors.add(v)
        question = (
            "Across the entire clip, how many distinct targets (anatomical structures) "
            "are involved in any instrument action?"
        )
        return _format_mc_output(question, correct, list(distractors)[:3])

    # ----- H2 refusal_no_specific_action ------------------------------
    # Phase 5a-B3: require the idling segment to be wide enough that a ±2 s
    # tolerance window around the asked timestamp still falls entirely within
    # the idle segment. Total required segment width = 2 * REFUSAL_IDLE_HALF_S.
    REFUSAL_IDLE_HALF_S = 2.0

    def _pick_idling_sample(self):
        idle = self.idling_verb_id
        if idle is None:
            return None
        candidates = []
        for tk, segs in self.tracks.items():
            for s in segs:
                if s['verb'] == idle and (s['end'] - s['start']) >= 2 * self.REFUSAL_IDLE_HALF_S:
                    candidates.append((tk, s))
        if not candidates:
            _record_drop("interestingness_refusal_idle_window_too_short")
            return None
        tk, seg = random.choice(candidates)
        # Pick a timestamp uniformly inside [start + half, end - half] so that
        # the ±half-s tolerance window stays entirely inside the idle segment.
        t_sec = random.uniform(
            seg['start'] + self.REFUSAL_IDLE_HALF_S,
            seg['end'] - self.REFUSAL_IDLE_HALF_S,
        )
        return tk, t_sec

    def gen_refusal_no_specific_action(self):
        sample = self._pick_idling_sample()
        if sample is None:
            return None, None
        tk, t_sec = sample
        i_name = self._display_name(tk, t_sec, t_sec)
        # Phase 5d iter-2: accept map keyed on the idling instrument class
        # name. "hook" dominates cholec (67 %), "scissors" dominates prosta
        # (49 %); the map suppresses both.
        if not _accept_stable(self, REFUSAL_NO_SPECIFIC_ACTION_ACCEPT, i_name,
                              'refusal_no_specific_action'):
            return None, None
        tol = self.REFUSAL_IDLE_HALF_S
        question = (
            f"At {t_sec:.2f} s (±{tol:.0f} s tolerance), what specific "
            f"action (verb) is the {i_name} performing?"
        )
        answer = (
            f"The {i_name} is currently idling — no specific verb is "
            f"being performed in the window from {t_sec - tol:.2f} s to "
            f"{t_sec + tol:.2f} s."
        )
        return question, answer

    def generate_random_qa(self, template_type=None, num_attempts=50):
        # self.tracks is keyed by (c_i, inst_id) — each track is one specific instance's
        # segments. Picking by track_key lets multi-instance interactions stay distinct.
        valid_track_keys = list(self.tracks.keys())
        if not valid_track_keys: return "Error", "No valid tracks found."

        types = ['target_interaction', 'action_status', 'next_action_target', 'comparison', 'reverse_target']

        # Phase 2 template families that are MCQ-formatted: their generators return
        # a single pre-formatted MCQ string (or None on rejection). The dispatcher
        # below splits the question/answer halves with the same `\n\nAnswer:` rule
        # used by the MultiChoice orchestrator side.
        mcq_phase2_types = {
            'dominant_verb',
            'distinct_targets_touched',
        }

        for _ in range(num_attempts):
            curr_type = template_type if template_type else random.choice(types)
            track_key = random.choice(valid_track_keys)
            segments = self.tracks[track_key]
            if not segments: continue

            seg_idx = random.randint(0, len(segments)-1)
            segment = segments[seg_idx]

            q, a = None, None

            if curr_type == 'target_interaction':
                if "null" in self._get_name(self.target_map, segment['target']).lower() and random.random() > 0.2:
                    continue
                q, a = self.gen_target_interaction(segment, track_key)
            elif curr_type == 'action_status':
                q, a = self.gen_action_status(segment, track_key)
            elif curr_type == 'next_action_target':
                q, a = self.gen_next_action_target(segments, seg_idx, track_key)
            elif curr_type == 'comparison':
                if len(valid_track_keys) < 2: continue
                other_key = random.choice([k for k in valid_track_keys if k != track_key])
                q, a = self.gen_comparison(track_key, other_key, segment['start'], segment['end'])
            elif curr_type == 'reverse_target':
                # Phase 2.5: replace the uniform-random target pick with a Yes/No
                # balanced picker — uniform sampling produced 91 %/9 % No/Yes
                # on cholec because most targets are absent from any given
                # window. Pick from the active set with 50 % probability.
                mid = (segment['start'] + segment['end']) / 2
                active_targets = set()
                for _tk, _segs in self.tracks.items():
                    for _s in _segs:
                        if _s['start'] <= mid <= _s['end'] and _s['target'] != -1:
                            t_name_active = self._get_name(self.target_map, _s['target'])
                            if "null" not in t_name_active.lower():
                                active_targets.add(_s['target'])
                all_target_ids = list(self.target_map.keys())
                absent_targets = [t for t in all_target_ids if t not in active_targets]
                if random.random() < 0.5 and active_targets:
                    t_id = random.choice(list(active_targets))
                elif absent_targets:
                    t_id = random.choice(absent_targets)
                else:
                    t_id = random.choice(all_target_ids)
                q, a = self.gen_reverse_target(t_id, segment['start'], segment['end'])

            # ------------- Phase 2 dispatch ---------------------------
            elif curr_type == 'interaction_duration':
                q, a = self.gen_interaction_duration(track_key)
            elif curr_type == 'longest_continuous_action':
                q, a = self.gen_longest_continuous_action(track_key)
            elif curr_type == 'idle_duration':
                q, a = self.gen_idle_duration(track_key)
            elif curr_type == 'first_appearance_time':
                q, a = self.gen_first_appearance_time(track_key)
            elif curr_type == 'last_appearance_time':
                q, a = self.gen_last_appearance_time(track_key)
            elif curr_type == 'action_sequence':
                q, a = self.gen_action_sequence(track_key)
            elif curr_type == 'refusal_no_specific_action':
                q, a = self.gen_refusal_no_specific_action()
            elif curr_type in mcq_phase2_types:
                # MCQ generators return a single string or None.
                if curr_type == 'dominant_verb':
                    raw = self.gen_dominant_verb()
                else:  # distinct_targets_touched
                    raw = self.gen_distinct_targets_touched()
                if raw is None or not isinstance(raw, str):
                    continue
                if "\n\nAnswer:" not in raw:
                    continue
                q_part, a_part = raw.split("\n\nAnswer:", 1)
                q, a = q_part.strip(), f"Answer: {a_part.strip()}"

            if q and a: return q, a, curr_type

        return "Error", "Could not generate valid QA pair."



class QwenDatasetFormatter:
    def __init__(self):
        # Regex to find <0.37, 0.80, 0.19, 0.62>
        # Matches 4 numbers (int/float, optional sign) separated by commas and optional whitespace
        self.bbox_pattern = re.compile(
            r"<\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*,\s*(-?\d*\.?\d+)\s*>"
        )
        self.bbox_instruction_pattern = re.compile(
            r"\b(bbox|bounding\s*box|coordinates?|locate|trajectory|spatiotemporal)\b",
            flags=re.IGNORECASE,
        )
        self.bbox_instruction_text = "Return all bounding box coordinates in normalized [0,1000] format."

    def _requires_bbox_instruction(self, text):
        return bool(self.bbox_instruction_pattern.search(text or ""))

    def _ensure_bbox_instruction(self, text):
        if not text:
            return text
        if "[0,1000]" in text or "[0, 1000]" in text:
            return text
        if not self._requires_bbox_instruction(text):
            return text
        return f"{text.rstrip()} {self.bbox_instruction_text}"

    def _to_bbox_1000_xyxy(self, x1, x2, y1, y2):
        max_abs = max(abs(x1), abs(x2), abs(y1), abs(y2))
        if max_abs <= 1.5:
            sx1, sx2, sy1, sy2 = x1 * 1000.0, x2 * 1000.0, y1 * 1000.0, y2 * 1000.0
        else:
            sx1, sx2, sy1, sy2 = x1, x2, y1, y2

        def _clip(v):
            return max(0.0, min(1000.0, v))

        x1c = _clip(min(sx1, sx2))
        x2c = _clip(max(sx1, sx2))
        y1c = _clip(min(sy1, sy2))
        y2c = _clip(max(sy1, sy2))
        return [round(x1c, 3), round(y1c, 3), round(x2c, 3), round(y2c, 3)]
        

    def parse_metadata_dimensions(self, content):
        """
        Extracts width and height from the metadata file content.
        Expected format in file:
        width 1920
        height 1080
        """
        width, height = None, None
        
        # Search for width/height robustly (accepts float values and ':'/'=' separators).
        w_match = re.search(r"\bwidth\b\s*[:=]?\s*(\d+(?:\.\d+)?)", content, flags=re.IGNORECASE)
        if w_match:
            width = int(round(float(w_match.group(1))))

        h_match = re.search(r"\bheight\b\s*[:=]?\s*(\d+(?:\.\d+)?)", content, flags=re.IGNORECASE)
        if h_match:
            height = int(round(float(h_match.group(1))))
            
        return width, height

    def parse_video_dimensions(self, video_path):
        """
        Extracts width/height directly from the video stream using ffprobe.
        Returns (None, None) if probing is unavailable or fails.
        """
        if not video_path or not os.path.exists(video_path):
            return None, None

        ffprobe_path = shutil.which("ffprobe")
        if not ffprobe_path:
            return None, None

        try:
            cmd = [
                ffprobe_path,
                "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height",
                "-of", "csv=p=0",
                video_path,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if result.returncode != 0:
                return None, None

            parts = result.stdout.strip().split(",")
            if len(parts) != 2:
                return None, None

            return int(parts[0]), int(parts[1])
        except Exception:
            return None, None

    def resolve_dimensions(self, content, video_path=None):
        """
        Resolve dimensions robustly:
        1) parse from metadata
        2) probe from video when possible
        3) prefer probed values if both exist and mismatch
        """
        meta_w, meta_h = self.parse_metadata_dimensions(content)
        vid_w, vid_h = self.parse_video_dimensions(video_path)

        if vid_w is not None and vid_h is not None:
            return vid_w, vid_h
        return meta_w, meta_h

    def format_text(self, text, orig_w, orig_h):
        """
        Replaces all instances of <x1, x2, y1, y2> in the text with 
        {"bbox_2d": [x1_abs, y1_abs, x2_abs, y2_abs]}
        """
        def replace_match(match):
            # Extract normalized coordinates from regex groups
            x1 = float(match.group(1))
            x2 = float(match.group(2))
            y1 = float(match.group(3))
            y2 = float(match.group(4))
            
            # Convert to canonical normalized [0,1000] bbox format [x1, y1, x2, y2]
            qwen_bbox = self._to_bbox_1000_xyxy(x1, x2, y1, y2)
            
            # Return JSON string representation
            return json.dumps({"bbox_2d": qwen_bbox})

        return self.bbox_pattern.sub(replace_match, text)

    def create_entry(self, video_rel_path, qa_pairs, orig_w, orig_h):
        """
        Creates a single Qwen training entry for one video.
        
        Args:
            video_rel_path: Relative path to video (e.g., "videos/surgery_01.mp4")
            qa_pairs: List of tuples [(question, answer), (question, answer), ...]
            orig_w: Original video width
            orig_h: Original video height
        """
        conversations = []
        
        for i, (q, a) in enumerate(qa_pairs):
            q = self._ensure_bbox_instruction(q)
            # Process bounding boxes in text
            fmt_q = self.format_text(q, orig_w, orig_h)
            fmt_a = self.format_text(a, orig_w, orig_h)
            
            # Prepare Human turn
            human_val = fmt_q
            # Prepend <video> tag only to the very first user message
            if i == 0:
                human_val = "<video>\n" + human_val
            
            conversations.append({
                "from": "human",
                "value": human_val
            })
            
            # Prepare GPT turn
            conversations.append({
                "from": "gpt",
                "value": fmt_a
            })
            
        return {
            "video": video_rel_path,
            "conversations": conversations
        }

    def create_conversation_entry(self, video_rel_path, qa_pairs, orig_w, orig_h, category, subcategory, difficulty):
        entry = self.create_entry(video_rel_path, qa_pairs, orig_w, orig_h)
        entry["category"] = category
        entry["subcategory"] = subcategory
        entry["difficulty"] = difficulty
        return entry

    
if __name__ == "__main__":

    import argparse

    _DEFAULT_VIDEOS = "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/SurgSTU/video_clips"
    _DEFAULT_METADATA = "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/SurgSTU/metadata"
    _DEFAULT_OUTPUT = "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/SurgSTU/qa_conversations"

    _parser = argparse.ArgumentParser(
        description="Stage 2 — generate per-clip QA conversation JSONs from "
                    "Event Tuple .txt metadata files.")
    _parser.add_argument("--videos-dir", default=_DEFAULT_VIDEOS,
                         help="Directory with the clip .mp4 files.")
    _parser.add_argument("--metadata-dir", default=_DEFAULT_METADATA,
                         help="Directory with the Stage 1 metadata .txt files.")
    _parser.add_argument("--output-dir", default=_DEFAULT_OUTPUT,
                         help="Where to write the per-clip QA JSONs.")
    _parser.add_argument("--seed", type=int, default=42)
    _parser.add_argument("--limit", type=int, default=0,
                         help="If > 0, process only this many clips (smoke test).")
    _args = _parser.parse_args()

    PATH_TO_VIDEOS = _args.videos_dir
    PATH_TO_METADATA = _args.metadata_dir
    OUTPUT_BASE_DIR = _args.output_dir

    RANDOM_SEED = _args.seed
    random.seed(RANDOM_SEED)

    min_pairs_per_conversation = 1
    max_pairs_per_conversation = 1


    difficulty_by_template = {
        "SpatioTemporal": {
            "window": "easy",
            "locate": "easy",
            "identify_bbox": "easy",
            "closest": "easy",
            "rel_pos": "medium",
            "trajectory": "medium",
            "rel_change": "hard",
            # Phase 2 — reverse grounding + refusal
            "locate_by_action": "medium",
            "locate_by_target": "medium",
            "refusal_absent_instrument": "medium",
        },
        "MultiChoice": {
            "Classes": "easy",
            "Existence:global": "easy",
            "Existence:local_inst": "easy",
            "Existence:local_target": "medium",
            "Counting:distinct": "medium",
            "Counting:concurrent": "medium"
        },
        "Interaction": {
            "target_interaction": "medium",
            "action_status": "medium",
            "next_action_target": "hard",
            "comparison": "hard",
            "reverse_target": "medium",
            # Phase 2 — temporal aggregation / ordering / compositional
            "interaction_duration": "medium",
            "longest_continuous_action": "hard",
            "idle_duration": "medium",
            "first_appearance_time": "easy",
            "last_appearance_time": "easy",
            "action_sequence": "hard",
            "dominant_verb": "medium",
            "distinct_targets_touched": "medium",
            "refusal_no_specific_action": "easy",
        },
        "CoT": {
            "scene": "hard",
            "identity": "hard",
            "trajectory": "hard"
        }
    }

    # Velocity is deliberately omitted: bbox-centroid velocity in camera
    # coordinates cannot separate genuine instrument motion from camera motion
    # (zoom / pan / slight rotations are common in surgical video and would
    # produce "phantom" instrument velocity even when the instrument is still).
    spatio_temp_instr_grounding_template_types = [
        "window", "locate", "trajectory",
        "closest", "rel_pos", "rel_change",
        "identify_bbox",
        # Phase 2
        "locate_by_action", "locate_by_target", "refusal_absent_instrument",
    ]

    spatio_temp_subcategories = [
        "window", "locate", "trajectory",
        "closest", "rel_pos", "rel_change",
        "identify_bbox",
        # Phase 2
        "locate_by_action", "locate_by_target", "refusal_absent_instrument",
    ]

    mc_subcategories = [
        "Classes",
        "Existence:global",
        "Existence:local_inst",
        "Existence:local_target",
        "Counting:distinct",
        "Counting:concurrent"
    ]

    interact_subcategories = [
        "target_interaction", "action_status", "next_action_target", "comparison", "reverse_target",
        # Phase 2 — temporal aggregation / ordering / compositional
        "interaction_duration", "longest_continuous_action", "idle_duration",
        "first_appearance_time", "last_appearance_time", "action_sequence",
        "dominant_verb", "distinct_targets_touched", "refusal_no_specific_action",
    ]

    cot_subcategories = ["scene", "identity", "trajectory"]

    def init_stats():
        return {
            "videos_total": 0,
            "videos_processed": 0,
            "conversations_attempted": 0,
            "conversations_written": 0,
            "by_category": defaultdict(int),
            "by_subcategory": defaultdict(int),
            "by_difficulty": defaultdict(int),
            "failures": defaultdict(int)
        }

    def _format_table(title, rows):
        if not rows:
            return f"{title}\n(no data)"
        width_key = max(len(r[0]) for r in rows)
        width_val = max(len(str(r[1])) for r in rows)
        lines = [title, "-" * (width_key + width_val + 3)]
        for k, v in rows:
            lines.append(f"{k.ljust(width_key)} : {str(v).rjust(width_val)}")
        return "\n".join(lines)

    def summarize_stats(stats):
        print("\n=== Dataset Statistics ===")
        print(f"Videos total: {stats['videos_total']}")
        print(f"Videos processed: {stats['videos_processed']}")
        print(f"Conversations attempted: {stats['conversations_attempted']}")
        print(f"Conversations written: {stats['conversations_written']}")

        category_rows = sorted(stats["by_category"].items(), key=lambda x: x[0])
        difficulty_rows = sorted(stats["by_difficulty"].items(), key=lambda x: x[0])
        failure_rows = sorted(stats["failures"].items(), key=lambda x: x[0])

        print(_format_table("\nBy Category", category_rows))
        print(_format_table("\nBy Difficulty", difficulty_rows))
        print(_format_table("\nFailures", failure_rows))

    def plot_stats(stats, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        def plot_bar(labels, values, title, filename, rotate=False):
            if not labels:
                return
            fig, ax = plt.subplots(figsize=(10, 6))
            x_positions = list(range(len(labels)))
            ax.bar(x_positions, values)
            ax.set_title(title)
            ax.set_ylabel("Count")
            if rotate:
                ax.set_xticks(x_positions)
                ax.set_xticklabels(labels, rotation=45, ha="right")
            else:
                ax.set_xticks(x_positions)
                ax.set_xticklabels(labels)
            fig.tight_layout()
            fig.savefig(os.path.join(output_dir, filename))
            plt.close(fig)

        cat_labels = list(stats["by_category"].keys())
        cat_values = [stats["by_category"][k] for k in cat_labels]
        plot_bar(cat_labels, cat_values, "Conversations by Category", "conversations_by_category.png", rotate=True)

        diff_labels = list(stats["by_difficulty"].keys())
        diff_values = [stats["by_difficulty"][k] for k in diff_labels]
        plot_bar(diff_labels, diff_values, "Conversations by Difficulty", "conversations_by_difficulty.png", rotate=True)

        failure_labels = list(stats["failures"].keys())
        failure_values = [stats["failures"][k] for k in failure_labels]
        plot_bar(failure_labels, failure_values, "Failures by Reason", "failures_by_reason.png", rotate=True)

        subcategory_items = sorted(stats["by_subcategory"].items(), key=lambda x: x[0])
        sub_labels = [k for k, _ in subcategory_items]
        sub_values = [v for _, v in subcategory_items]
        plot_bar(sub_labels, sub_values, "Conversations by Subcategory", "conversations_by_subcategory.png", rotate=True)

    def split_mcq_output(mcq_text):
        if "\n\nAnswer:" not in mcq_text:
            return mcq_text.strip(), ""
        question_part, answer_part = mcq_text.split("\n\nAnswer:", 1)
        return question_part.strip(), f"Answer: {answer_part.strip()}"

    # Counting:concurrent window length. Long windows trivially saturate the
    # max-concurrent count toward the clip-level maximum, defeating the probe.
    # Constraining the window to a 3-8 s range keeps the answer informative.
    COUNTING_CONCURRENT_WINDOW_MIN_S = 5.0   # Phase 2.6: 3.0→5.0
    COUNTING_CONCURRENT_WINDOW_MAX_S = 12.0  # Phase 2.6: 8.0→12.0 (compensates for tighter lower bound)

    def _pick_existence_inst_id(generator, present_balance=0.5):
        """Return (i_id, picked_from_present_set) with ~50/50 present-vs-absent
        balance — defeats the Yes-skew that uniform i_id sampling produced."""
        all_ids = list(generator.mapping_inst.keys())
        present_ids = [i for i in all_ids if i in generator.present_instruments]
        absent_ids = [i for i in all_ids if i not in generator.present_instruments]
        if random.random() < present_balance and present_ids:
            return random.choice(present_ids), True
        if absent_ids:
            return random.choice(absent_ids), False
        return random.choice(all_ids), False

    def _pick_existence_target_id(generator, t_sec, present_balance=0.5):
        """Yes/No-balanced target picker for Existence:local_target.

        Phase 5a-B5: never query about the null target — asking "is the
        null target present?" is incoherent and trains the model to answer
        a meaningless question.
        """
        all_t = [
            t for t in generator.mapping_target.keys()
            if "null" not in generator.mapping_target[t].lower()
        ]
        if not all_t:
            return None
        active = {e['ct'] for e in generator.frames.get(t_sec, []) if e['ct'] != -1}
        present_t = [t for t in all_t if t in active]
        absent_t = [t for t in all_t if t not in active]
        if random.random() < present_balance and present_t:
            return random.choice(present_t)
        if absent_t:
            return random.choice(absent_t)
        return random.choice(all_t)

    def _mcq_result(raw, subcategory):
        """Handle the (str | None) contract of every MCQ generator: rejection
        propagates as (None, None) so the orchestrator's attempt loop retries."""
        if raw is None or not isinstance(raw, str):
            return None, None
        return split_mcq_output(raw), subcategory

    def generate_mcq_with_subtype(generator, subcategory):
        if not generator.sorted_timestamps:
            return None, None
        if subcategory == "Classes":
            raw = generator.gen_classes_visible(random.choice(generator.sorted_timestamps))
            return _mcq_result(raw, "Classes")
        if subcategory.startswith("Existence:"):
            t_sec = random.choice(generator.sorted_timestamps)
            sub_type = subcategory.split(":", 1)[1]
            if sub_type == "global":
                i_id, _ = _pick_existence_inst_id(generator)
                raw = generator.gen_existence_global(i_id)
            elif sub_type == "local_inst":
                # For local_inst, "present at t_sec" is what matters — drive
                # the balance off the active set at the chosen timestamp.
                active_at_t = {e['ci'] for e in generator.frames.get(t_sec, []) if e['ci'] != -1}
                all_ids = list(generator.mapping_inst.keys())
                present_at_t = [i for i in all_ids if i in active_at_t]
                absent_at_t = [i for i in all_ids if i not in active_at_t]
                if random.random() < 0.5 and present_at_t:
                    i_id = random.choice(present_at_t)
                elif absent_at_t:
                    i_id = random.choice(absent_at_t)
                else:
                    i_id = random.choice(all_ids)
                raw = generator.gen_existence_local_inst(t_sec, i_id)
            else:
                t_id = _pick_existence_target_id(generator, t_sec)
                if t_id is None:
                    return None, None
                raw = generator.gen_existence_local_target(t_sec, t_id)
            return _mcq_result(raw, subcategory)
        if subcategory.startswith("Counting:"):
            sub_type = subcategory.split(":", 1)[1]
            t_sec = random.choice(generator.sorted_timestamps)
            if sub_type == "distinct":
                raw = generator.gen_counting_distinct_types(t_sec)
            else:
                lo = t_sec + COUNTING_CONCURRENT_WINDOW_MIN_S
                hi = t_sec + COUNTING_CONCURRENT_WINDOW_MAX_S
                candidates = [t for t in generator.sorted_timestamps if lo <= t <= hi]
                if not candidates:
                    return None, None
                t2 = random.choice(candidates)
                raw = generator.gen_counting_max_concurrent(t_sec, t2)
            return _mcq_result(raw, subcategory)
        return None, None

    def build_conversation_pairs(category, generator, pair_count, subcategory):
        pairs = []
        attempts = 0
        # 3x the prior cap: gives each (clip × template) more chances to
        # land a stochastically-sampled (track_key, t_sec, ...) combo that
        # passes the gates. Helps templates whose generator re-samples per
        # retry; will not help deterministic-per-clip failures (e.g.
        # most_target_diversity in a clip with one instrument class).
        max_attempts = pair_count * 30
        _set_template_context(category, subcategory)
        _TEMPLATE_ATTEMPTS[(category, subcategory)] += 1

        while len(pairs) < pair_count and attempts < max_attempts:
            attempts += 1
            _TEMPLATE_RETRIES[(category, subcategory)] += 1
            _LAST_DROP_REASON[0] = None  # fresh slate per retry
            if category == "SpatioTemporal":
                output = generator.generate_random_qa(subcategory)
                if output[0].startswith("Could not generate") or output[0].startswith("Error"):
                    _consume_drop_reason()
                    continue
                q, a, template_type = output
                if template_type != subcategory:
                    _record_drop("dispatch_subcategory_mismatch")
                    _consume_drop_reason()
                    continue
            elif category == "MultiChoice":
                res, resolved_subcategory = generate_mcq_with_subtype(generator, subcategory)
                if res is None:
                    _consume_drop_reason()
                    continue
                q, a = res
                if resolved_subcategory != subcategory:
                    _record_drop("dispatch_subcategory_mismatch")
                    _consume_drop_reason()
                    continue
            elif category == "Interaction":
                output = generator.generate_random_qa(subcategory)
                if output[0].startswith("Error"):
                    _consume_drop_reason()
                    continue
                q, a, template_type = output
                if template_type != subcategory:
                    _record_drop("dispatch_subcategory_mismatch")
                    _consume_drop_reason()
                    continue
            elif category == "CoT":
                output = generator.generate_random_cot(subcategory)
                if isinstance(output[0], str) and output[0].startswith("Error"):
                    _consume_drop_reason()
                    continue
                (q, a), template_type = output
                if template_type != subcategory:
                    _record_drop("dispatch_subcategory_mismatch")
                    _consume_drop_reason()
                    continue
            else:
                continue

            if not q or not a:
                _record_drop("empty_q_or_a")
                _consume_drop_reason()
                continue

            pairs.append((q, a))
            _TEMPLATE_WRITTEN[(category, subcategory)] += 1

        return pairs

    def get_difficulty(category, subcategory):
        return difficulty_by_template.get(category, {}).get(subcategory, "medium")

    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    stats = init_stats()

    metadata_files = sorted([
        name for name in os.listdir(PATH_TO_METADATA)
        if name.endswith(".txt")
    ])
    if _args.limit:
        metadata_files = metadata_files[:_args.limit]

    stats["videos_total"] = len(metadata_files)
    print(f"Stage 2: metadata={PATH_TO_METADATA}, videos={PATH_TO_VIDEOS}, "
          f"output={OUTPUT_BASE_DIR}, n_clips={len(metadata_files)}, "
          f"seed={RANDOM_SEED}")

    for i, metadata_file_name in tqdm(enumerate(metadata_files), total=len(metadata_files)):
        video_path = os.path.join(PATH_TO_VIDEOS, metadata_file_name.replace(".txt", ".mp4"))
        if not os.path.exists(video_path):
            # print(f"Skipping {metadata_file_name}: video not found.")
            stats["failures"]["missing_video"] += 1
            continue

        metadata_file_path = os.path.join(PATH_TO_METADATA, metadata_file_name)
        with open(metadata_file_path, "r") as f:
            content = f.read()

        formatter = QwenDatasetFormatter()
        width, height = formatter.resolve_dimensions(content, video_path)
        if width is None or height is None:
            # print(f"Skipping {metadata_file_name}: missing width/height.")
            stats["failures"]["missing_dimensions"] += 1
            continue

        stats["videos_processed"] += 1

        spat_temp_generator = SpatTemp_Instr_Grounding_QAGenerator(content, metadata_file_name)
        mc_generator = MultiChoiceQAGenerator(content, metadata_file_name)
        interact_qa_generator = SurgicalInteractionQAGenerator(content, metadata_file_name)

        category_generators = {
            "SpatioTemporal": spat_temp_generator,
            "MultiChoice": mc_generator,
            "Interaction": interact_qa_generator,
        }

        category_subcategories = {
            "SpatioTemporal": spatio_temp_subcategories,
            "MultiChoice": mc_subcategories,
            "Interaction": interact_subcategories,
        }

        for category, subcategories in category_subcategories.items():
            generator = category_generators[category]

            for idx, subcategory in enumerate(subcategories, start=1):
                pair_count = random.randint(min_pairs_per_conversation, max_pairs_per_conversation)
                stats["conversations_attempted"] += 1
                pairs = build_conversation_pairs(category, generator, pair_count, subcategory)
                if not pairs:
                    # print(f"Skipping {metadata_file_name} {category} {subcategory} due to insufficient pairs.")
                    stats["failures"]["insufficient_pairs"] += 1
                    continue

                difficulty = get_difficulty(category, subcategory)
                entry = formatter.create_conversation_entry(
                    video_path,
                    pairs,
                    width,
                    height,
                    category,
                    subcategory,
                    difficulty
                )

                file_stem = os.path.splitext(metadata_file_name)[0]
                out_name = f"{file_stem}_{category}_{subcategory}_{difficulty}_{idx:03d}.json"
                out_path = os.path.join(OUTPUT_BASE_DIR, out_name)

                with open(out_path, "w") as f:
                    json.dump(entry, f, indent=2)

                stats["conversations_written"] += 1
                stats["by_category"][category] += 1
                stats["by_subcategory"][f"{category}:{subcategory}"] += 1
                stats["by_difficulty"][difficulty] += 1
        
        # if i == 3:
        #     break

    summarize_stats(stats)
    plot_stats(stats, os.getcwd())

    # Dump per-template attempt / retry / drop-reason breakdown for plotting.
    breakdown = {
        "per_template": {
            f"{cat}/{sub}": {
                "orchestrator_attempts": _TEMPLATE_ATTEMPTS.get((cat, sub), 0),
                "internal_retries": _TEMPLATE_RETRIES.get((cat, sub), 0),
                "written": _TEMPLATE_WRITTEN.get((cat, sub), 0),
                "drops_by_reason": dict(_DROP_REASONS_PER_TEMPLATE.get((cat, sub), {})),
            }
            for (cat, sub) in sorted(set(list(_TEMPLATE_ATTEMPTS.keys()) +
                                         list(_DROP_REASONS_PER_TEMPLATE.keys())))
        }
    }
    breakdown_path = os.path.join(os.getcwd(), "failure_breakdown.json")
    with open(breakdown_path, "w") as f:
        json.dump(breakdown, f, indent=2)
    print(f"\nWrote per-template failure breakdown: {breakdown_path}")
