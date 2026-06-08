import argparse
import json
import os
import cv2
from tqdm import tqdm
import math
from collections import defaultdict


MAX_LINES_PER_METADATA_TXT = 400  # includes the `duration ...` header line
FLOAT_DECIMALS = 5

# --- Instance-id tracking parameters (Stage 1) -------------------------------
# Per-class same-class instruments are matched frame-to-frame by centroid
# distance. The gate is duration-aware (max plausible normalized-diagonal speed
# per second), and short occlusions can revive a recently retired id.
MAX_DISPLACEMENT_PER_SEC = 0.6   # normalized-diagonal units per second (Phase 2.6: 1.0→0.6; keep in sync with Stage 2)
REID_WINDOW_S            = 1.0   # seconds; recover identity after brief occlusion (Phase 2.6: 1.5→1.0)
REID_DISTANCE_TOL        = 0.10  # normalized-diagonal units (Phase 2.6: 0.15→0.10)


def _iter_source_instruments(instruments_field):
    """Yield (name, entry_dict) for each instrument in a frame.

    Accepts both legacy and current source-JSON formats:
      - dict keyed by instrument name (legacy; cannot represent multi-instance)
      - list of {"name": ..., ...} entries (current; supports multi-instance)
    """
    if isinstance(instruments_field, dict):
        for name, data in instruments_field.items():
            if isinstance(data, dict):
                yield name, data
    elif isinstance(instruments_field, list):
        for entry in instruments_field:
            if isinstance(entry, dict):
                yield entry.get("name"), entry


def _bbox_to_normalized_centroid(pos, video_width, video_height):
    """Return (cx, cy) in [0, 1]² for a pixel-space [x1, y1, x2, y2] bbox; None if missing."""
    if pos is None or pos == "null":
        return None
    if not (isinstance(pos, (list, tuple)) and len(pos) == 4):
        return None
    if video_width <= 0 or video_height <= 0:
        return None
    cx = (float(pos[0]) + float(pos[2])) / 2.0 / float(video_width)
    cy = (float(pos[1]) + float(pos[3])) / 2.0 / float(video_height)
    return (cx, cy)


def _assign_instance_ids_for_class(per_frame_entries, fps, video_width, video_height):
    """Greedy nearest-centroid tracker for one instrument class across one clip.

    Args:
        per_frame_entries: dict {int_frame_key: list[entry_dict]} for a single c_i,
            where each entry_dict carries at least a "position" field.
        fps: video FPS for converting frame gaps to seconds.
        video_width, video_height: pixel dimensions used to normalize centroids.

    Returns:
        dict {int_frame_key: list[(entry_dict, inst_id:int)]}, preserving the order
        of entries within each frame.

    Algorithm:
        1) For each entry that carries an explicit ``instance_id`` field in the
           source JSON, lock that id in (it overrides the tracker).
        2) For the remaining entries, propagate ids frame-by-frame via greedy
           nearest-centroid assignment, gated by MAX_DISPLACEMENT_PER_SEC * dt.
        3) Unmatched entries try to revive a recently-retired id within
           REID_WINDOW_S / REID_DISTANCE_TOL, else mint a fresh id.
        4) Entries without a position fall back to "carry-forward" assignment:
           if exactly one active id has been seen, reuse it; otherwise mint new.

    Notes on the gate scaling:
        MAX_DISPLACEMENT_PER_SEC is in units of *normalized diagonal* per second.
        The Euclidean distance we compare against is also in normalized-diagonal
        units (frame is 1.0 × 1.0 in normalized space, diagonal ≈ √2), so the
        comparison is dimensionally consistent.
    """
    sorted_frames = sorted(per_frame_entries.keys())
    out = {}

    # 0) Reserve explicit ids declared in the source so the tracker never reuses them.
    explicit_ids = set()
    for fk in sorted_frames:
        for entry in per_frame_entries[fk]:
            iid = entry.get("instance_id") if isinstance(entry, dict) else None
            if isinstance(iid, int) and iid >= 0:
                explicit_ids.add(iid)
    next_id = (max(explicit_ids) + 1) if explicit_ids else 0

    active = {}    # inst_id -> (last_frame_key, last_centroid)
    retired = {}   # inst_id -> (exit_frame_key, exit_centroid)

    fps_safe = float(fps) if fps and fps > 0 else 30.0

    def _try_revive(centroid, frame_key):
        if centroid is None:
            return None
        best_id, best_d = None, float("inf")
        for riid, (rfk, rc) in retired.items():
            if rc is None:
                continue
            elapsed_s = (frame_key - rfk) / fps_safe
            if elapsed_s <= 0 or elapsed_s > REID_WINDOW_S:
                continue
            d = math.hypot(centroid[0] - rc[0], centroid[1] - rc[1])
            if d <= REID_DISTANCE_TOL and d < best_d:
                best_d, best_id = d, riid
        return best_id

    for fk in sorted_frames:
        entries = per_frame_entries[fk]
        centroids = [
            _bbox_to_normalized_centroid(e.get("position"), video_width, video_height)
            for e in entries
        ]

        # Pre-assign entries that carry explicit instance_id from the source.
        assigned = [None] * len(entries)
        for i, e in enumerate(entries):
            iid = e.get("instance_id") if isinstance(e, dict) else None
            if isinstance(iid, int) and iid >= 0:
                assigned[i] = iid

        # Greedy match the rest. Sort active ids by recency so the freshest tracks claim first.
        active_ids_sorted = sorted(active.keys(), key=lambda k: -active[k][0])
        for iid in active_ids_sorted:
            if iid in assigned:
                continue  # this id is locked elsewhere this frame via explicit_id
            last_fk, last_c = active[iid]
            if last_c is None:
                continue
            dt_s = max((fk - last_fk) / fps_safe, 1e-6)
            gate = MAX_DISPLACEMENT_PER_SEC * dt_s

            best_i, best_d = None, float("inf")
            for ci, c in enumerate(centroids):
                if assigned[ci] is not None or c is None:
                    continue
                d = math.hypot(c[0] - last_c[0], c[1] - last_c[1])
                if d < best_d:
                    best_d, best_i = d, ci
            if best_i is not None and best_d <= gate:
                assigned[best_i] = iid

        # Remaining unmatched entries: try re-id, else mint new
        for ci, c in enumerate(centroids):
            if assigned[ci] is not None:
                continue
            revived = _try_revive(c, fk)
            if revived is not None and revived not in assigned:
                assigned[ci] = revived
                retired.pop(revived, None)
                continue
            assigned[ci] = next_id
            next_id += 1

        # Update active / retired bookkeeping
        new_active = {}
        used = set(assigned)
        for iid, (lfk, lc) in active.items():
            if iid not in used:
                retired[iid] = (lfk, lc)
        for ci, iid in enumerate(assigned):
            new_active[iid] = (fk, centroids[ci] if centroids[ci] is not None else (active.get(iid, (None, None))[1]))
        active = new_active

        out[fk] = [(entries[ci], assigned[ci]) for ci in range(len(entries))]

    return out


def _assign_instance_ids_for_clip(data, frame_keys, instrument_mapping, fps, video_width, video_height):
    """Run instance-id assignment across the whole clip, returning a lookup table.

    Args:
        data: the raw per-frame JSON dict.
        frame_keys: sorted iterable of frame-index strings or ints to consider.
        instrument_mapping: name -> class id map (used to skip unknown instrument names).
        fps, video_width, video_height: clip metadata for the tracker.

    Returns:
        dict {(int_frame_key, instrument_name, ordinal): inst_id}

        ``ordinal`` is the 0-based occurrence index of (instrument_name) within the
        frame, used to disambiguate when the same name appears multiple times
        (which is the whole point of the tracker). Callers must iterate the
        source-JSON entries in the same canonical order to look up ids.
    """
    # Group per c_i across the clip.
    per_class_per_frame = defaultdict(lambda: defaultdict(list))
    # (frame_idx, name, ordinal_within_name) -> (c_i, entry_ref)
    entry_order = {}

    for raw_key in frame_keys:
        try:
            frame_idx = int(raw_key)
        except (TypeError, ValueError):
            continue
        frame_info = data.get(raw_key) or data.get(frame_idx) or {}
        name_counts = defaultdict(int)
        for inst_name, inst_data in _iter_source_instruments(frame_info.get("instruments", {})):
            c_i = instrument_mapping.get(inst_name, -1)
            if c_i == -1:
                continue
            ordinal = name_counts[inst_name]
            name_counts[inst_name] += 1
            per_class_per_frame[c_i][frame_idx].append(inst_data)
            entry_order[(frame_idx, inst_name, ordinal)] = c_i

    # Track per class.
    lookup = {}
    for c_i, frames_for_class in per_class_per_frame.items():
        assigned = _assign_instance_ids_for_class(
            frames_for_class, fps=fps,
            video_width=video_width, video_height=video_height,
        )
        # Re-index back to (frame, name, ordinal). The order within each frame
        # mirrors the order we appended in the gather step above, so positions
        # align.
        for frame_idx, items in assigned.items():
            ord_per_name = defaultdict(int)
            for entry, inst_id in items:
                name = entry.get("name")
                if name is None:
                    # Recover the name from the reverse map: any (frame_idx, *, ord)
                    # that resolves to this c_i and isn't claimed yet.
                    name = next(
                        (n for (f, n, _o), ci in entry_order.items()
                         if f == frame_idx and ci == c_i),
                        None,
                    )
                if name is None:
                    continue
                ordinal = ord_per_name[name]
                ord_per_name[name] += 1
                lookup[(frame_idx, name, ordinal)] = inst_id

    return lookup


def _safe_len_instruments(frame_info):
    instruments = frame_info.get("instruments", {})
    if instruments is None or instruments == "null":
        return 0
    if isinstance(instruments, dict):
        return len(instruments)
    return 0


def _select_frame_keys_max_lines(data, max_total_lines):
    """Select a subset of frame keys so total written lines stay within max_total_lines.

    We remove whole frames (timestamps) which removes *all* tuples sharing the same
    t_sec. The `duration ...` header line is expected to be included in max_total_lines.
    """

    max_tuple_lines = max(0, max_total_lines - 1)

    frame_keys = sorted(data.keys(), key=int)
    if not frame_keys or max_tuple_lines == 0:
        return []

    per_frame_lines = [_safe_len_instruments(data[k]) for k in frame_keys]
    total_tuple_lines = sum(per_frame_lines)

    if total_tuple_lines <= max_tuple_lines:
        return frame_keys

    stride = max(1, math.ceil(total_tuple_lines / max_tuple_lines))

    # Increase stride until the number of output tuples fits into the budget.
    while stride <= len(frame_keys):
        selected = frame_keys[::stride]

        # Keep chronological order and avoid duplicates.
        selected = sorted(set(selected), key=int)

        selected_tuple_lines = sum(_safe_len_instruments(data[k]) for k in selected)
        if selected_tuple_lines <= max_tuple_lines:
            return selected

        stride += 1

    # Fallback: write nothing but duration.
    return []


def prostaTD_convert_surgical_json_to_txt(duration, json_data, video_width, video_height, output_filename, fps=None):
    # Mapping instrument names to unique IDs (c_i)
    # You can modify this dictionary based on your specific class list
    instrument_mapping = {
        'Endobag': 0, 'aspirator': 1, 'clip applier': 2, 'forceps': 3,
        'grasper': 4, 'needle driver': 5, 'scissors': 6
    }

    verb_mapping = {
        'bag': 0, 'clip': 1, 'coagulate': 2, 'cut': 3, 'dissect': 4,
        'grasp': 5, 'null': 6, 'retract': 7, 'suck': 8, 'suture': 9
    }

    target_mapping = {
        'Endobag': 0, 'bladder': 1, 'catheter': 2, 'fascias': 3, 'fluid': 4,
        'gauze': 5, 'null': 6, 'prostate': 7, 'seminal vesicle': 8, 'thread': 9
    }

    phase_map = {
        'Idle': 0,
        'Left pelvic isolated lymphadenectomy': 1,
        'Right pelvic isolated lymphadenectomy': 2,
        'Developing the Space of Retzius': 3,
        'Ligation of the deep dorsal venous complex': 4,
        'Bladder neck identification and transection': 5,
        'Seminal vesicle dissection': 6,
        'Development of the plane between the prostate and rectum': 7,
        'Prostatic pedicle control': 8,
        'Severing of the prostate from the urethra': 9,
        'Bladder neck reconstruction': 10
    }

    step_map = {
        'Idle': 0,
        'Identification and dissection of the Iliac vein and artery': 1,
        'Cutting and dissection of the external iliac veins lymph node': 2,
        'Obturator nerve and vessel path identification, dissection and cutting of the obturator lymph nodes': 3,
        'Insert the lymph nodes in retrieval bags': 4,
        'Prevessical dissection': 5,
        'Ligation of the dorsal venous complex': 6,
        'Prostate dissection until the levator ani': 7,
        'Seminal vesicle dissection': 8,
        'Dissection of Denonviliers fascia': 9,
        'Cut the tissue between the prostate and the urethra': 10,
        'Hold prostate': 11,
        'Insert prostate in retrieval bag': 12,
        'Pass suture to the urethra': 13,
        'Pass suture to the bladder neck': 14,
        'Pull suture': 15,
        'Tie suture': 16,
        'Suction': 17,
        'Cut suture or tissue': 18,
        'Cut between the prostate and bladder neck': 19,
        'Vascular pedicle control': 20
    }

    data = json_data

    frame_keys_all = sorted(data.keys(), key=int)
    total_frames = len(frame_keys_all)
    frame_keys = _select_frame_keys_max_lines(data, MAX_LINES_PER_METADATA_TXT)

    # Run the instance-id tracker across all frames in this clip (one pass).
    inst_id_lookup = _assign_instance_ids_for_clip(
        data, frame_keys_all, instrument_mapping,
        fps=fps if fps else 30.0,
        video_width=video_width, video_height=video_height,
    )

    # Time conversion: prefer fps (true wall-clock time per frame). Fall back to
    # uniform-spacing-times-duration for clips where fps wasn't probed.
    fps_for_time = float(fps) if fps and fps > 0 else None

    def _frame_to_seconds(frame_idx):
        if fps_for_time is not None:
            return frame_idx / fps_for_time
        if total_frames > 1 and duration:
            return frame_idx / (total_frames - 1) * duration
        return 0.0

    with open(output_filename, 'w') as f:
        f.write(f"duration {duration}\n")
        for frame_key in frame_keys:
            frame_info = data[frame_key]
            frame_idx = int(frame_key)

            t_sec = _frame_to_seconds(frame_idx)

            # Phase and Step handling
            phase = frame_info.get("phase")
            step = frame_info.get("step")
            phase = phase_map.get(phase, -1)
            step = step_map.get(step, -1)
            phase_val = phase if phase is not None else -1
            step_val = step if step is not None else -1

            name_counts = defaultdict(int)
            for inst_name, inst_data in _iter_source_instruments(frame_info.get("instruments", {})):
                # Unique Identifier (c_i)
                c_i = instrument_mapping.get(inst_name, -1)
                if c_i == -1:
                    continue
                ordinal = name_counts[inst_name]
                name_counts[inst_name] += 1
                inst_id = inst_id_lookup.get((frame_idx, inst_name, ordinal), 0)

                # Normalized Coordinates (x1, x2, y1, y2)
                pos = inst_data.get("position")
                if pos is None or pos == "null":
                    x1, y1, x2, y2 = -1, -1, -1, -1
                else:
                    # Normalizing coordinates by width and height
                    x1 = pos[0] / video_width
                    y1 = pos[1] / video_height
                    x2 = pos[2] / video_width
                    y2 = pos[3] / video_height

                # Verb and Target Class (c_v, c_t)
                c_v = inst_data.get("verb")
                c_t = inst_data.get("target")

                c_v = verb_mapping.get(c_v, -1)
                c_t = target_mapping.get(c_t, -1)

                row = [
                    f"{t_sec:.{FLOAT_DECIMALS}f}",
                    str(c_i),
                    str(inst_id),
                    f"{x1:.{FLOAT_DECIMALS}f}", f"{x2:.{FLOAT_DECIMALS}f}",
                    f"{y1:.{FLOAT_DECIMALS}f}", f"{y2:.{FLOAT_DECIMALS}f}",
                    str(c_v),
                    str(c_t),
                    # str(phase_val),
                    # str(step_val),
                ]

                f.write(f"({', '.join(row)})\n")


def cholec_convert_surgical_json_to_txt(duration, json_data, video_width, video_height, output_filename, fps=None):

    instrument_mapping = {
        "grasper": 0,
        "bipolar": 1,
        "hook": 2,
        "scissors": 3,
        "clipper": 4,
        "irrigator": 5
    }

    verb_mapping = {
        "grasp": 0,
        "retract": 1,
        "dissect": 2,
        "coagulate": 3,
        "clip": 4,
        "cut": 5,
        "aspirate": 6,
        "irrigate": 7,
        "pack": 8,
        "null_verb": 9
    }

    target_mapping = {
        "gallbladder": 0,
        "cystic-plate": 1,
        "cystic-duct": 2,
        "cystic-artery": 3,
        "cystic-pedicle": 4,
        "blood-vessel": 5,
        "fluid": 6,
        "abdominal-wall/cavity": 7,
        "liver": 8,
        "adhesion": 9,
        "omentum": 10,
        "peritoneum": 11,
        "gut": 12,
        "specimen-bag": 13,
        "null_target": 14
    }

    phase_mapping = {
        "Preparation": 0,
        "CalotTriangleDissection": 1,
        "ClippingCutting": 2,
        "GallbladderDissection": 3,
        "GallbladderRetraction": 4,
        "CleaningCoagulation": 5,
        "GallbladderPackaging": 6
    }


    data = json_data

    frame_keys_all = sorted(data.keys(), key=int)
    total_frames = len(frame_keys_all)
    frame_keys = _select_frame_keys_max_lines(data, MAX_LINES_PER_METADATA_TXT)

    # Run the instance-id tracker across all frames in this clip (one pass).
    inst_id_lookup = _assign_instance_ids_for_clip(
        data, frame_keys_all, instrument_mapping,
        fps=fps if fps else 30.0,
        video_width=video_width, video_height=video_height,
    )

    fps_for_time = float(fps) if fps and fps > 0 else None

    def _frame_to_seconds(frame_idx):
        if fps_for_time is not None:
            return frame_idx / fps_for_time
        if total_frames > 1 and duration:
            return frame_idx / (total_frames - 1) * duration
        return 0.0

    with open(output_filename, 'w') as f:
        f.write(f"duration {duration}\n")
        for frame_key in frame_keys:
            frame_info = data[frame_key]
            frame_idx = int(frame_key)

            t_sec = _frame_to_seconds(frame_idx)

            # Phase and Step handling
            phase = frame_info.get("phase")
            phase = phase_mapping.get(phase, -1)
            phase_val = phase if phase is not None else -1
            step_val = -1

            name_counts = defaultdict(int)
            for inst_name, inst_data in _iter_source_instruments(frame_info.get("instruments", {})):
                # Unique Identifier (c_i)
                c_i = instrument_mapping.get(inst_name, -1)
                if c_i == -1:
                    continue
                ordinal = name_counts[inst_name]
                name_counts[inst_name] += 1
                inst_id = inst_id_lookup.get((frame_idx, inst_name, ordinal), 0)

                # Normalized Coordinates (x1, x2, y1, y2)
                pos = inst_data.get("position")
                if pos is None or pos == "null":
                    x1, y1, x2, y2 = -1, -1, -1, -1
                else:
                    # Normalizing coordinates by width and height
                    x1 = pos[0] / video_width
                    y1 = pos[1] / video_height
                    x2 = pos[2] / video_width
                    y2 = pos[3] / video_height

                # Verb and Target Class (c_v, c_t)
                c_v = inst_data.get("verb")
                c_t = inst_data.get("target")

                c_v = verb_mapping.get(c_v, -1)
                c_t = target_mapping.get(c_t, -1)

                row = [
                    f"{t_sec:.{FLOAT_DECIMALS}f}",
                    str(c_i),
                    str(inst_id),
                    f"{x1:.{FLOAT_DECIMALS}f}", f"{x2:.{FLOAT_DECIMALS}f}",
                    f"{y1:.{FLOAT_DECIMALS}f}", f"{y2:.{FLOAT_DECIMALS}f}",
                    str(c_v),
                    str(c_t),
                    # str(phase_val),
                    # str(step_val),
                ]

                f.write(f"({', '.join(row)})\n")




def _link_video_into_surgstu(src_video_path, output_path_videos, file_name):
    """Expose the source .mp4 under the SurgSTU/video_clips/ directory so Stage 2
    and Stage 4 can find it without the caller copying / symlinking by hand.

    Prefers a relative symlink (cheap, no extra disk) and falls back to a copy
    on filesystems where symlinks aren't supported (e.g. some NFS mounts, FAT).
    No-ops if the destination already exists.
    """
    if not os.path.exists(src_video_path):
        return False
    dest_path = os.path.join(output_path_videos, f"{file_name}.mp4")
    if os.path.exists(dest_path) or os.path.islink(dest_path):
        return True
    try:
        rel_src = os.path.relpath(src_video_path, start=output_path_videos)
        os.symlink(rel_src, dest_path)
        return True
    except (OSError, NotImplementedError):
        import shutil
        shutil.copy2(src_video_path, dest_path)
        return True


PROSTA_DEFAULT_JSON_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "dataset_02/ProstaTD/json_metadata_with_positional_information"
)
PROSTA_DEFAULT_VIDEO_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "dataset_02/ProstaTD/video_clips"
)
CHOLEC_DEFAULT_JSON_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "dataset_02/Cholec/json_metadata_with_positional_information"
)
CHOLEC_DEFAULT_VIDEO_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "dataset_02/Cholec/video_clips"
)
DEFAULT_OUT_TXT_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "SurgSTU/metadata"
)
DEFAULT_OUT_VIDEO_DIR = (
    "/data/Maack/surgical_computer_vision/Surgical_Action_VLM_dataset/"
    "SurgSTU/video_clips"
)


def _process_cohort(name: str, json_dir: str, video_dir: str,
                    out_txt_dir: str, out_video_dir: str,
                    converter, file_name_from_json):
    """Iterate one cohort's clip JSONs → write metadata .txt + symlink videos.

    ``converter``        : prostaTD_convert_surgical_json_to_txt or
                           cholec_convert_surgical_json_to_txt.
    ``file_name_from_json``: callable that turns a JSON filename into the
                             clip stem (differs between cohorts because
                             ProstaTD adds a ``_with_positions`` suffix).
    """
    if not os.path.isdir(json_dir):
        print(f"[{name}] skip: json dir missing {json_dir!r}")
        return
    os.makedirs(out_txt_dir, exist_ok=True)
    os.makedirs(out_video_dir, exist_ok=True)
    metadata_files = sorted(
        f for f in os.listdir(json_dir)
        if f.endswith(".json") and not f.endswith(".provenance.json")
    )
    n_missing_video = 0
    print(f"[{name}] {len(metadata_files)} clips: {json_dir} → {out_txt_dir}")
    for file in tqdm(metadata_files, desc=name):
        with open(os.path.join(json_dir, file), "r") as f:
            data = json.load(f)
        file_name = file_name_from_json(file)
        video_path = os.path.join(video_dir, f"{file_name}.mp4")
        if not os.path.exists(video_path):
            n_missing_video += 1
            continue
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = (frame_count / fps) if fps and fps > 0 else 0.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        out_txt = os.path.join(out_txt_dir, f"{file_name}.txt")
        converter(duration, data, width, height, out_txt, fps=fps)
        _link_video_into_surgstu(video_path, out_video_dir, file_name)
    if n_missing_video:
        print(f"[{name}] {n_missing_video} clips skipped (no .mp4 in {video_dir})")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 1 — convert ProstaTD/Cholec source JSONs into "
                    "Event Tuple .txt metadata files."
    )
    parser.add_argument("--cohorts", nargs="+",
                        choices=["prosta", "cholec"],
                        default=["prosta", "cholec"],
                        help="Which cohorts to process (default: both).")
    parser.add_argument("--prosta-json-dir", default=PROSTA_DEFAULT_JSON_DIR,
                        help="Input directory of ProstaTD per-clip JSONs.")
    parser.add_argument("--prosta-video-dir", default=PROSTA_DEFAULT_VIDEO_DIR,
                        help="Directory containing ProstaTD clip .mp4 files "
                             "(used for FPS / width / height probe).")
    parser.add_argument("--cholec-json-dir", default=CHOLEC_DEFAULT_JSON_DIR,
                        help="Input directory of Cholec per-clip JSONs.")
    parser.add_argument("--cholec-video-dir", default=CHOLEC_DEFAULT_VIDEO_DIR,
                        help="Directory containing Cholec clip .mp4 files.")
    parser.add_argument("--out-txt-dir", default=DEFAULT_OUT_TXT_DIR,
                        help="Output directory for the metadata .txt files.")
    parser.add_argument("--out-video-dir", default=DEFAULT_OUT_VIDEO_DIR,
                        help="Output directory for symlinked .mp4 clips.")
    args = parser.parse_args()

    if "prosta" in args.cohorts:
        _process_cohort(
            name="prosta",
            json_dir=args.prosta_json_dir,
            video_dir=args.prosta_video_dir,
            out_txt_dir=args.out_txt_dir,
            out_video_dir=args.out_video_dir,
            converter=prostaTD_convert_surgical_json_to_txt,
            file_name_from_json=lambda f: f[:-5].split("_with_positions")[0],
        )
    if "cholec" in args.cohorts:
        _process_cohort(
            name="cholec",
            json_dir=args.cholec_json_dir,
            video_dir=args.cholec_video_dir,
            out_txt_dir=args.out_txt_dir,
            out_video_dir=args.out_video_dir,
            converter=cholec_convert_surgical_json_to_txt,
            file_name_from_json=lambda f: f[:-5],
        )


if __name__ == "__main__":
    main()
