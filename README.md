# SurgSTU pipeline

Deterministic, template-driven pipeline that turns per-frame surgical
instrument annotations into fine-grained spatial-temporal QA
conversations for surgical Vision-Language Model training and
evaluation. This is the code accompanying *SurgSTU: A Spatial-Temporal
Understanding Benchmark from Public Surgical Video Datasets*
(Maack & Schlaefer, DataCV @ CVPR 2026).

The pipeline runs in two stages:

```
per-frame JSON   ──▶  Stage 1  ──▶  Event Tuple .txt   ──▶  Stage 2  ──▶  QA conversation JSON
                     (this repo)                              (this repo)
```

- **Stage 1** — `generate_tuple_format_for_metadata.py` — reads
  per-frame instrument annotations, runs a geometric instance-id
  tracker, and emits one Event Tuple `.txt` per clip.
- **Stage 2** — `create_surgSTU_qa_dataset.py` — consumes the Event
  Tuple files and produces per-clip × per-template QA conversation
  JSONs in the Qwen-VL conversation format.

Bringing your own data only requires producing the per-frame JSON
described below for each clip — the rest is automatic.

## Dependencies

Python 3.9+. Standard library plus:

```
opencv-python
tqdm
matplotlib
```

## Input — per-frame JSON metadata (Stage 1 input)

One JSON file per clip, top-level keys are zero-padded frame indices
into the source video. Each frame entry carries the visible
`instruments`, optional `phase` / `step`, and is otherwise free-form.

The `instruments` field is **dual-format**:

```jsonc
// Legacy format — dict keyed by instrument name. Cannot represent two
// same-class instruments in one frame.
{
  "000123": {
    "instruments": {
      "grasper": {
        "position": [x1, x2, y1, y2],   // pixels, source-video resolution
        "verb":   "grasp",              // or null
        "target": "gallbladder"         // or null
      }
    },
    "phase": "CalotTriangleDissection",
    "step":  null
  }
}

// Current format — list of entries. Required to disambiguate two
// same-class instruments. `instance_id` is optional; if missing,
// Stage 1's geometric tracker assigns one.
{
  "000124": {
    "instruments": [
      {
        "name": "grasper",
        "position": [x1, x2, y1, y2],
        "verb": "grasp",
        "target": "gallbladder",
        "instance_id": 0
      },
      {
        "name": "grasper",
        "position": [x1, x2, y1, y2],
        "verb": "retract",
        "target": "liver",
        "instance_id": 1
      }
    ]
  }
}
```

Conventions:

- `position` is `[x1, x2, y1, y2]` (x-x then y-y) in pixel coordinates
  measured against the source video's frame width / height. Stage 1
  normalizes these against the OpenCV-probed video resolution.
- `verb` and `target` may be `null` (idling / no specific target).
- Missing instruments in a frame ⇒ omit them; do not write empty
  records.
- Frames may be sparse — Stage 1 enforces a per-clip cap of
  `MAX_LINES_PER_METADATA_TXT = 300` tuples via stride sub-sampling.

Instrument / verb / target **class names** must match the hardcoded
maps inside the script (`prostaTD_convert_surgical_json_to_txt` for
ProstaTD, `cholec_convert_surgical_json_to_txt` for CholecT50). If
you bring your own dataset, add a third converter alongside these two
and register it in the `__main__` block.

## Intermediate — Event Tuple `.txt` format (Stage 1 output → Stage 2 input)

One file per clip. First line is a `duration` header in seconds.
Every subsequent line is a 9-field tuple in parentheses, comma-
separated.

```
duration 25.04
(0.00,  0, 0, 0.412, 0.602, 0.330, 0.512,  2,  4)
(0.50,  0, 0, 0.430, 0.618, 0.340, 0.522,  2,  4)
(0.50,  3, 0, 0.701, 0.844, 0.610, 0.770, -1, -1)
(1.00,  0, 0, 0.448, 0.635, 0.351, 0.533,  2,  4)
(1.00,  3, 0, 0.715, 0.857, 0.622, 0.781,  5,  7)
(1.50,  0, 0, 0.466, 0.652, 0.362, 0.544,  2,  4)
```

Field order:

| # | Field | Meaning |
|---|---|---|
| 1 | `t_sec` | Wall-clock frame timestamp in **seconds** (`frame_idx / fps`). |
| 2 | `c_i` | Instrument class id (dataset-specific). |
| 3 | `inst_id` | Per-clip persistent instance id (`0` for single-instance clips). |
| 4 | `x1` | Normalized left edge (∈ `[0, 1]`). |
| 5 | `x2` | Normalized right edge. |
| 6 | `y1` | Normalized top edge. |
| 7 | `y2` | Normalized bottom edge. |
| 8 | `c_v` | Verb class id (`-1` ⇒ idling / null). |
| 9 | `c_t` | Target class id (`-1` ⇒ no specific target). |

Notes:

- **`-1` is the only null sentinel.** Missing bbox columns are all
  `-1` together; `c_v == -1` and `c_t == -1` mean idling and no
  target respectively.
- The bbox order here is **x-x-y-y** (the source dataset convention).
  Stage 2's Qwen post-processor rewrites this to `[x1, y1, x2, y2]`
  when emitting `bbox_2d` JSON for the conversation output.
- The `duration` header is preserved as a sanity field — each row
  already carries `t_sec`, so it is redundant for time conversion.

## Output — QA conversation JSON (Stage 2 output)

One JSON file per `(clip × category × subcategory)` triple, in the
standard Qwen-VL multi-turn conversation format. Bboxes are encoded
as `{"bbox_2d": [x1, y1, x2, y2]}` in **`[0, 1000]` normalized xyxy**
(the Qwen3-VL convention).

```json
{
  "video": "/abs/path/to/cholec_02_141_166.mp4",
  "conversations": [
    {
      "from": "human",
      "value": "<video>\nWhere is the grasper located at 5.50 s? Return all bounding box coordinates in normalized [0,1000] format."
    },
    {
      "from": "gpt",
      "value": "The grasper is located at {\"bbox_2d\": [412, 330, 602, 512]}."
    }
  ],
  "category":    "SpatioTemporal",
  "subcategory": "locate",
  "difficulty":  "easy"
}
```

- `<video>\n` is prepended only to the very first `human` turn.
- Bbox literals embedded in question / answer text are auto-converted
  by Stage 2's `QwenDatasetFormatter` from the Event-Tuple x-x-y-y
  order to Qwen's xyxy order at the `[0, 1000]` scale.
- `category` ∈ `{SpatioTemporal, MultiChoice, Interaction}`.
  `subcategory` is one of the 30 templates listed in the paper.
- `difficulty` ∈ `{easy, medium, hard}`, hand-assigned per template
  for stratified evaluation.

## Running the pipeline

Both scripts are path-hardcoded `__main__` scripts — there are no CLI
flags. Edit the path constants at the top of each `__main__` block to
point at your data, then:

```bash
# Stage 1: per-clip JSON  →  Event Tuple .txt
python generate_tuple_format_for_metadata.py

# Stage 2: Event Tuple .txt  →  per-(clip × cat × sub) QA JSON
python create_surgSTU_qa_dataset.py
```

Dataset routing is by filename substring: a clip whose filename
contains the substring `"prosta"` (case-insensitive) is treated as
ProstaTD; everything else is treated as CholecT50. If you add a third
dataset, replicate one of the two existing class maps and switch on
your own substring inside each generator's `_get_mapping` helper.

Stage 2 is seeded (`RANDOM_SEED = 42` at the top of its `__main__`) and
deterministic — re-running with the same seed and the same Event
Tuple inputs produces byte-identical output.

## Citation

If you use this pipeline or the generated SurgSTU dataset, please cite:

```bibtex
@inproceedings{maack2026surgstu,
  title     = {{SurgSTU}: A Spatial-Temporal Understanding Benchmark
               from Public Surgical Video Datasets},
  author    = {Maack, Lennart and Schlaefer, Alexander},
  booktitle = {Proc. of the DataCV Workshop, CVPR},
  year      = {2026}
}
```
