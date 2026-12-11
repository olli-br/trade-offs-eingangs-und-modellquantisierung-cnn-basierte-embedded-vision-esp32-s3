# =============================================================================
# Bachelorarbeit | Embedded Vision auf dem ESP32-S3
# =============================================================================
#
# Arbeit:
#   Systematische Analyse der Trade-offs zwischen Eingangs- und
#   Modellquantisierung in einer CNN-basierten Embedded-Vision-Pipeline
#   auf einem ESP32-S3-Mikrocontroller
#
# Teilbereich:
#   Modellentwicklung
#
# Projektpfad:
#   03_Modellentwicklung/src/dataset.py
#
# Autor:    Oliver Braun
# GitHub:   https://github.com/olli-br
# Webseite: http://olli-br.de
# Jahr:     2026
#
# Copyright (c) 2026 Oliver Braun
# SPDX-License-Identifier: MIT
# Lizenztext: LICENSE im Hauptordner des Repositorys
# =============================================================================



from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from PIL import Image
from .utils import stable_int_seed

ALIASES = {
    "image_id": [
        "image_id",
        "capture_id",
        "bild_id",
        "id",
        "image",
        "bild",
        "image_number",
    ],
    "filename": [
        "filename",
        "file_name",
        "dateiname",
        "image_file",
        "file",
        "output_filename",
        "source_filename",
    ],
    "state": ["state", "state_id", "zustand", "zustand_id", "class_state"],
    "split": ["split", "subset", "dataset_split", "teilmenge"],
    "group": ["group_id", "group", "aufnahmegruppe", "aufnahmegruppe_id", "groupid"],
    "verification": ["verification", "verify", "verifikation", "verifikationsbild"],
}

STRICT_COLUMNS = {
    "filename": ["output_filename", "filename", "source_filename"],
    "image_id": ["image_number", "image_id", "capture_id"],
    "state": ["state_id", "state"],
    "split": ["split"],
    "group": ["group_id"],
    "verification": ["verification"],
}

METADATA_COLUMNS = [
    "camera_id",
    "camera_angle",
    "light_id",
    "turntable_id",
    "turntable_angle_deg",
    "part_id",
    "placement_id",
]

STATE_ORDER = ["S000", "S100", "S010", "S001", "S110", "S101", "S011", "S111"]
IGNORED_DATASET_DIRECTORIES = {"rejected", "verification"}
SPLIT_DIRECTORY_NAMES = {
    "training": ("train", "training"),
    "validation": ("validation",),
    "test": ("test",),
}

def _norm(value):
    return re.sub(r"[^a-z0-9_]+", "_", str(value).strip().lower()).strip("_")

def _column(columns, logical_name, strict=True, required=True):
    candidates = STRICT_COLUMNS[logical_name] if strict else ALIASES[logical_name]
    if strict:
        for candidate in candidates:
            if candidate in columns:
                return candidate
    else:
        mapping = {_norm(column): column for column in columns}
        for candidate in candidates:
            if _norm(candidate) in mapping:
                return mapping[_norm(candidate)]
    if required:
        raise ValueError(
            f"Spalte für {logical_name!r} fehlt. Erwartet {candidates}; "
            f"vorhanden {list(columns)}"
        )
    return None

def normalize_split(value, strict=False):
    text = str(value).strip()
    if strict:
        mapping = {
            "train": "training",
            "training": "training",
            "validation": "validation",
            "test": "test",
        }
        if text not in mapping:
            raise ValueError(
                f"Unbekannter Split {value!r}; erlaubt sind train, training, "
                "validation und test"
            )
        return mapping[text]
    normalized = _norm(text)
    mapping = {
        "train": "training",
        "training": "training",
        "val": "validation",
        "valid": "validation",
        "validation": "validation",
        "test": "test",
    }
    if normalized not in mapping:
        raise ValueError(f"Unbekannter Split {value!r}")
    return mapping[normalized]

def normalize_state(value, strict=False):
    text = str(value).strip()
    if strict:
        state = text.upper()
        if not re.fullmatch(r"S[01]{3}", state):
            raise ValueError(
                f"Ungültiger Zustand {value!r}; erwartet wird exakt S000 bis S111"
            )
        return state
    match = re.search(r"S([01])([01])([01])", text.upper())
    if match:
        return "S" + "".join(match.groups())
    low = text.lower().replace(" ", "")
    bits = [
        int("schraub" in low or "screw" in low),
        int("mutter" in low or "nut" in low),
        int("unterleg" in low or "washer" in low),
    ]
    if any(bits):
        return f"S{bits[0]}{bits[1]}{bits[2]}"
    if "leer" in low or "empty" in low:
        return "S000"
    raise ValueError(f"Zustand nicht interpretierbar: {value!r}")

def normalize_verification(value, strict=False):
    text = str(value).strip()
    if strict:
        mapping = {"0": False, "1": True, "false": False, "true": True, "False": False, "True": True}
        if text not in mapping:
            raise ValueError(
                f"Ungültige verification-Markierung {value!r}; erlaubt sind 0/1 oder true/false"
            )
        return mapping[text]
    normalized = _norm(text)
    mapping = {"0": False, "1": True, "false": False, "true": True, "no": False, "yes": True}
    if normalized not in mapping:
        raise ValueError(f"verification-Markierung nicht interpretierbar: {value!r}")
    return mapping[normalized]

def state_to_labels(state):
    state = normalize_state(state, strict=True)
    return np.array([int(state[1]), int(state[2]), int(state[3])], dtype=np.float32)

def quantize_4bit_u8(array):
    values = np.asarray(array, dtype=np.uint16)
    codes = (15 * values + 127) // 255
    return (17 * codes).astype(np.uint8)

def quantize_4bit_cut_u8(array):
    values = np.asarray(array, dtype=np.uint8)
    return ((values & np.uint8(0xF0)) | np.uint8(0x08)).astype(np.uint8)

def pack_4bit_u8(array, variant):
    pixels = np.asarray(array, dtype=np.uint8).reshape(-1)
    if pixels.size % 2:
        raise ValueError('4-Bit-Packung benötigt eine gerade Pixelanzahl')
    if variant in ('4bit_round', 4, '4bit_dithered'):
        if np.any(pixels % 17):
            raise ValueError('Rundungsbild enthält Werte außerhalb des 4-Bit-Codebuchs')
        codes = pixels // 17
    elif variant in ('4bit_cut', '4bit_cut_dithered'):
        if np.any((pixels & 0x0F) != 8):
            raise ValueError('Cut-Bild enthält Werte außerhalb des 4-Bit-Codebuchs')
        codes = pixels >> 4
    else:
        raise ValueError(f'Unbekannte 4-Bit-Variante: {variant}')
    return ((codes[0::2] << 4) | codes[1::2]).astype(np.uint8).tobytes()

def quantize_floyd_steinberg_u8(array, variant='4bit_round'):
    a = np.asarray(array, dtype=np.uint8)
    if a.ndim != 2:
        raise ValueError(f"Erwartet ein 2D-Grauwertbild, erhalten: {a.shape}")
    if variant not in ('4bit_round', '4bit_cut'):
        raise ValueError(f'Unbekannte Dithering-Kennlinie: {variant}')
    h, w = a.shape
    buf = [float(x) for x in a.reshape(-1).tolist()]
    result = bytearray(w * h)
    for y in range(h):
        for x in range(w):
            i = y * w + x
            v = min(255, max(0, buf[i]))
            if variant == '4bit_round':
                level = max(0, min(15, int(v / 17 + 0.5)))
                out = level * 17
            else:
                level = max(0, min(15, int(v // 16)))
                out = level * 16 + 8
            result[i] = out
            err = v - out
            if x + 1 < w:
                buf[i + 1] += err * 7 / 16
            if y + 1 < h:
                if x > 0:
                    buf[i + w - 1] += err * 3 / 16
                buf[i + w] += err * 5 / 16
                if x + 1 < w:
                    buf[i + w + 1] += err / 16
    return np.frombuffer(bytes(result), dtype=np.uint8).reshape(h, w)

@dataclass
class DatasetIndex:
    frame: pd.DataFrame
    plan_path: Path
    dataset_root: Path
    eight_root: Path
    four_root: Path | None
    dither_root: Path | None
    column_mapping: dict
    strict_schema: bool
    image_manifest: pd.DataFrame | None = None
    scene_split: pd.DataFrame | None = None
    assignment_file: str | None = None
    assignment_sha256: str | None = None

def _all_pngs(root):
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() == ".png"
        and not any(
            part.lower() in IGNORED_DATASET_DIRECTORIES
            for part in path.relative_to(root).parts[:-1]
        )
    )

def _index_pngs(root):
    by_name = {}
    by_stem = {}
    for path in _all_pngs(root):
        by_name.setdefault(path.name, []).append(path)
        by_stem.setdefault(path.stem, []).append(path)
    return by_name, by_stem

def _resolve_split_root(dataset_root, canonical_split):

    names = SPLIT_DIRECTORY_NAMES[canonical_split]
    existing = [dataset_root / name for name in names if (dataset_root / name).is_dir()]
    if len(existing) > 1:
        raise ValueError(
            f"Mehrdeutige Splitordner für {canonical_split!r}: "
            + ", ".join(str(path) for path in existing)
        )
    return existing[0] if existing else dataset_root / names[0]

def _locate(split_root, image_id, filename, by_name, by_stem, strict=True):
    candidates = []
    has_filename = filename and str(filename).lower() != "nan"
    if has_filename:
        candidates = [
            path
            for path in by_name.get(Path(str(filename)).name, [])
            if split_root in path.parents
        ]
    elif image_id:
        candidates = [
            path for path in by_stem.get(str(image_id), []) if split_root in path.parents
        ]
    if not candidates and not strict:
        candidates = [
            path
            for stem, paths in by_stem.items()
            if str(image_id) in stem
            for path in paths
            if split_root in path.parents
        ]
    unique = []
    seen = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    if len(unique) != 1:
        raise FileNotFoundError(
            f"Bild nicht exakt und eindeutig zuordenbar: id={image_id}, "
            f"file={filename}, split={split_root.name}, Treffer={len(unique)}"
        )
    return unique[0].resolve()

def load_dataset_index(dataset_root, strict_schema=True):
    root = Path(dataset_root).expanduser().resolve()
    plan = root / "capture_plan.csv"
    eight = root / "dataset_8bit_master"
    four = root / "dataset_4bit_round"
    if not four.is_dir():
        four = root / "dataset_4bit"
    dither = root / "dataset_4bit_dithered"
    if not plan.exists():
        raise FileNotFoundError(f"{plan} fehlt")
    if not eight.exists():
        raise FileNotFoundError(f"{eight} fehlt")
    if not four.exists():
        four = None
    if not dither.exists():
        dither = None
    raw = pd.read_csv(plan, sep=None, engine="python", dtype=str, keep_default_na=False)
    filename_col = _column(raw.columns, "filename", strict_schema, required=False)
    image_id_col = _column(raw.columns, "image_id", strict_schema, required=False)
    state_col = _column(raw.columns, "state", strict_schema)
    split_col = _column(raw.columns, "split", strict_schema)
    group_col = _column(raw.columns, "group", strict_schema)
    verification_col = _column(
        raw.columns, "verification", strict_schema, required=False
    )
    missing_metadata = [name for name in METADATA_COLUMNS if name not in raw.columns]
    if strict_schema and missing_metadata:
        raise ValueError(
            f"Pflichtspalten für Aufnahmebedingungen fehlen im capture_plan.csv: {missing_metadata}"
        )
    if filename_col is None and image_id_col is None:
        raise ValueError(
            "Weder ein kanonischer Dateiname noch eine Bild-ID wurde gefunden. "
            f"Vorhandene Spalten: {list(raw.columns)}"
        )
    by_name, by_stem = _index_pngs(eight)
    rows = []
    for row_index, row in raw.iterrows():
        filename = str(row[filename_col]).strip() if filename_col else ""
        explicit_image_id = str(row[image_id_col]).strip() if image_id_col else ""
        image_id = Path(filename).stem if filename else explicit_image_id
        if not image_id:
            raise ValueError(f"Zeile {row_index}: Bild-ID und Dateiname sind leer")
        state = normalize_state(row[state_col], strict=strict_schema)
        split = normalize_split(row[split_col], strict=strict_schema)
        group_id = str(row[group_col]).strip()
        if not group_id:
            raise ValueError(f"Zeile {row_index}: group_id ist leer")
        verification = (
            normalize_verification(row[verification_col], strict=strict_schema)
            if verification_col is not None
            else False
        )
        path8 = _locate(
            _resolve_split_root(eight, split),
            image_id,
            filename,
            by_name,
            by_stem,
            strict=strict_schema,
        )
        def variant_paths(variant_root):
            if variant_root is None:
                return (None, None)
            split_root = _resolve_split_root(variant_root, split)
            packed_root = _resolve_split_root(variant_root / "packed", split)
            return (str((split_root / path8.name).resolve()),
                    str((packed_root / (path8.stem + ".bin")).resolve()))
        path4, path4bin = variant_paths(four)
        path4dither, path4ditherbin = variant_paths(dither)
        rows.append(
            {
                "path4": path4,
                "path4bin": path4bin,
                "path4dither": path4dither,
                "path4ditherbin": path4ditherbin,
                "row_index": int(row_index),
                "image_id": image_id,
                "filename": path8.name,
                "state": state,
                "split": split,
                "group_id": group_id,
                "verification": bool(verification),
                "path8": str(path8),
                "relative_path8": path8.relative_to(root).as_posix(),
                **{
                    name: (str(row[name]).strip() if name in raw.columns else "")
                    for name in METADATA_COLUMNS
                },
            }
        )
    mapping = {
        "filename": filename_col,
        "image_id": image_id_col,
        "state": state_col,
        "split": split_col,
        "group": group_col,
        "verification": verification_col,
    }
    return DatasetIndex(
        pd.DataFrame(rows), plan, root, eight, four, dither, mapping, bool(strict_schema)
    )

EMPTY_STATE = STATE_ORDER[0]
SPLITS = ("training", "validation", "test")

def _part_rank(parts):
    def key(part):
        digits = re.sub(r"\D", "", str(part))
        return (int(digits) if digits else 0, str(part))
    return {part: rank for rank, part in enumerate(sorted(set(parts), key=key))}

def _angle_key(angle):
    try:
        return (0, float(angle), str(angle))
    except (TypeError, ValueError):
        return (1, 0.0, str(angle))

def _seeded(seed, label, values):
    return sorted(values, key=lambda v: (stable_int_seed(seed, f"{label}:{v}"), str(v)))

def _balanced_placements(items, placements, seed, restarts=200):
    n_place = len(placements)
    items = list(items)
    keys = (lambda i: ("split", i[1]), lambda i: ("heldout",), lambda i: ("size", i[2]),
            lambda i: ("split_size", i[1], i[2]), lambda i: ("state", i[0]),
            lambda i: ("state_split", i[0], i[1]))
    groupings = []
    for key in keys:
        members = {}
        for idx, item in enumerate(items):
            members.setdefault(key(item), []).append(idx)
        groupings.extend(np.array(idx) for idx in members.values())

    def even_cost(n):
        q, r = divmod(n, n_place)
        counts = np.array([q + 1] * r + [q] * (n_place - r), dtype=float)
        return float(((counts - n / n_place) ** 2).sum())

    lower = sum(even_cost(len(idx)) for idx in groupings)
    partner = [[b for b, ib in enumerate(items) if b != a and ib[0] == ia[0] and ib[2] == ia[2]]
               for a, ia in enumerate(items)]

    def cost(assign):
        total = 0.0
        for idx in groupings:
            counts = np.bincount(assign[idx], minlength=n_place).astype(float)
            total += float(((counts - counts.mean()) ** 2).sum())
        return total

    def allowed(assign, a, p):
        return all(assign[b] != p for b in partner[a])

    best, best_cost = None, np.inf
    rng = np.random.default_rng(stable_int_seed(seed, "split:placements"))
    n = len(items)
    for _ in range(restarts):
        assign = np.full(n, -1, dtype=int)
        for a in rng.permutation(n):
            assign[a] = next(int(p) for p in rng.permutation(n_place) if allowed(assign, a, int(p)))
        current = cost(assign)
        improved = True
        while improved and current > lower + 1e-9:
            improved = False
            for a in rng.permutation(n):
                for p in range(n_place):
                    if p != assign[a] and allowed(assign, a, p):
                        old = assign[a]
                        assign[a] = p
                        new = cost(assign)
                        if new < current - 1e-9:
                            current, improved = new, True
                        else:
                            assign[a] = old
            for a in range(n):
                for b in range(a + 1, n):
                    pa, pb = assign[a], assign[b]
                    if pa == pb:
                        continue
                    assign[a], assign[b] = pb, pa
                    if allowed(assign, a, pb) and allowed(assign, b, pa):
                        new = cost(assign)
                        if new < current - 1e-9:
                            current, improved = new, True
                            continue
                    assign[a], assign[b] = pa, pb
        if current < best_cost - 1e-9:
            best, best_cost = assign.copy(), current
        if best_cost <= lower + 1e-9:
            break
    return {item: placements[int(best[a])] for a, item in enumerate(items)}, bool(best_cost <= lower + 1e-9)

def _empty_state_assignment(empty, groups_needed, seed):
    per_group = empty.groupby("group_id").agg(angle=("camera_angle", "first"),
                                              placement=("placement_id", "first"))
    angles = sorted(per_group.angle.unique(), key=_angle_key)
    placements = sorted(per_group.placement.astype(str).unique())
    n_place = len(placements)
    perm = [int(x) for x in np.random.default_rng(stable_int_seed(seed, "split:empty")).permutation(n_place)]
    assignment, used = {}, set()
    for split, shift in (("validation", 0), ("test", n_place // 2)):
        if groups_needed[split] % len(angles):
            raise ValueError(f"{EMPTY_STATE}: {groups_needed[split]} {split}-Gruppen nicht auf "
                             f"{len(angles)} Kamerawinkel aufteilbar")
        count = groups_needed[split] // len(angles)
        for a, angle in enumerate(angles):
            for j in range(count):
                placement = placements[perm[(a * count + j + shift) % n_place]]
                cell = per_group[(per_group.angle == angle) & (per_group.placement.astype(str) == placement)]
                free = [g for g in _seeded(seed, f"split:empty:{split}", cell.index) if g not in used]
                if not free:
                    raise ValueError(f"{EMPTY_STATE}: zu wenige Gruppen für Winkel {angle}, Platzierung {placement}")
                assignment[free[0]] = split
                used.add(free[0])
    for group in per_group.index:
        assignment.setdefault(group, "training")
    return assignment

def assign_scene_split(frame, cfg):
    split_cfg = cfg["split"]
    if split_cfg.get("unit") != "scene":
        raise ValueError("Es wird ausschliesslich die szenengetrennte Aufteilung unterstuetzt")
    if split_cfg.get("strategy") != "size_placement_stratified":
        raise ValueError("split.strategy muss 'size_placement_stratified' sein")
    seed = int(split_cfg["assignment_seed"])
    protocol = cfg["protocol"]
    groups_needed = {
        "training": int(protocol["expected_train_groups_per_state"]),
        "validation": int(protocol["expected_validation_groups_per_state"]),
        "test": int(protocol["expected_test_groups_per_state"]),
    }
    frame = frame.copy()
    frame["storage_split"] = frame["split"]
    frame["verification_capture_plan"] = frame["verification"]
    if (frame.groupby(["state", "group_id"]).camera_angle.nunique() != 1).any():
        raise ValueError("Aufnahmegruppe mit mehreren Kamerawinkeln")
    object_states = [s for s in STATE_ORDER if s != EMPTY_STATE]
    scenes, ranks = {}, {}
    for state in object_states:
        subset = frame[frame.state == state]
        per_group = subset.groupby("group_id").agg(
            part=("part_id", "first"), placement=("placement_id", "first"),
            n_part=("part_id", "nunique"), n_placement=("placement_id", "nunique"))
        if (per_group.n_part > 1).any() or (per_group.n_placement > 1).any():
            raise ValueError(f"{state}: Aufnahmegruppe mit mehreren Bauteilsets/Platzierungen")
        if (per_group.part.astype(str).str.strip() == "").any() or (per_group.placement.astype(str).str.strip() == "").any():
            raise ValueError(f"{state}: part_id/placement_id fehlen")
        scenes[state] = {key: sorted(g.index) for key, g in per_group.groupby(["part", "placement"])}
        ranks[state] = _part_rank(per_group.part)
    sizes_per_scene = {len(g) for st in scenes.values() for g in st.values()}
    if len(sizes_per_scene) != 1:
        raise ValueError(f"Szenen mit unterschiedlicher Gruppenzahl: {sorted(sizes_per_scene)}")
    per_scene = sizes_per_scene.pop()
    need = {}
    for split in ("validation", "test"):
        if groups_needed[split] % per_scene:
            raise ValueError(f"{groups_needed[split]} {split}-Gruppen nicht durch {per_scene} Gruppen je Szene teilbar")
        need[split] = groups_needed[split] // per_scene
    n_sizes = {len(r) for r in ranks.values()}
    placements = sorted({sc[1] for st in scenes.values() for sc in st})
    n_size = next(iter(n_sizes))
    k = need["validation"]
    if (len(n_sizes) != 1 or need["test"] != k or not 1 <= k <= n_size
            or any(len(scenes[s]) != n_size * len(placements) for s in object_states)):
        raise ValueError("Geschichtete Aufteilung erwartet je Zustand gleich viele Bauteilsets, jedes in jeder "
                         "Platzierung, und je Split gleich viele Szenen (höchstens eine je Größe)")
    state_order = _seeded(seed, "split:state", object_states)
    size_perm = [int(x) for x in np.random.default_rng(stable_int_seed(seed, "split:sizes")).permutation(n_size)]
    items = []
    for idx, state in enumerate(state_order):
        for split, shift in (("validation", 0), ("test", n_size // 2)):
            excluded = {size_perm[(idx + shift + j) % n_size] for j in range(n_size - k)}
            items += [(state, split, size) for size in range(n_size) if size not in excluded]
    chosen_placement, placement_optimal = _balanced_placements(items, placements, seed)
    assignment, rows = {}, []
    for state in object_states:
        part_of_rank = {r: p for p, r in ranks[state].items()}
        chosen = {(part_of_rank[size], placement): split
                  for (st, split, size), placement in chosen_placement.items() if st == state}
        for scene, groups in scenes[state].items():
            split = chosen.get(scene, "training")
            for group in groups:
                assignment[(state, group)] = split
            rows.append(dict(state=state, part_id=scene[0], placement_id=scene[1], size_rank=ranks[state][scene[0]],
                             groups="+".join(groups), n_groups=len(groups), split=split))
    empty = frame[frame.state == EMPTY_STATE]
    for group, split in _empty_state_assignment(empty, groups_needed, seed).items():
        assignment[(EMPTY_STATE, group)] = split
        group_rows = empty[empty.group_id == group]
        rows.append(dict(state=EMPTY_STATE, part_id=group_rows.part_id.iloc[0],
                         placement_id=group_rows.placement_id.iloc[0], size_rank=-1, groups=group,
                         n_groups=1, split=split))
    frame["split"] = [assignment[(state, group)] for state, group in zip(frame.state, frame.group_id)]
    frame = _select_verification(frame, cfg, seed, state_order, size_perm, ranks)
    verified_groups = set(zip(frame.loc[frame.verification, "state"], frame.loc[frame.verification, "group_id"]))
    for row in rows:
        row["contains_verification"] = any((row["state"], g) in verified_groups for g in row["groups"].split("+"))
    table = pd.DataFrame(rows).sort_values(["state", "split", "part_id", "placement_id"]).reset_index(drop=True)
    labels = list(split_cfg.get("size_labels", []))
    table["size_label"] = [labels[r] if 0 <= r < len(labels) else ("" if r < 0 else f"Rang {r}") for r in table.size_rank]
    table.attrs["placement_balance_optimal"] = placement_optimal
    return frame, table

def _select_verification(frame, cfg, seed, state_order, size_perm, ranks):
    turntable = cfg.get("verification", {}).get("turntable_id")
    frame = frame.copy()
    frame["verification"] = False
    angles = sorted(frame.camera_angle.unique(), key=_angle_key)
    n_size = len(size_perm)
    def pick(rows, label):
        if turntable is not None:
            rows = rows[rows.turntable_id.astype(str) == str(turntable)]
        if rows.empty:
            raise ValueError(f"Kein Verifikationsbild mit Drehtellerstellung {turntable}: {label}")
        return _seeded(seed, f"verify:image:{label}", rows.image_id)[0]
    for state in STATE_ORDER:
        val = frame[(frame.state == state) & (frame.split == "validation")]
        chosen = []
        if state == EMPTY_STATE:
            used_placements = set()
            for angle in angles:
                groups = _seeded(seed, f"verify:{state}:{angle}", val[val.camera_angle == angle].group_id.unique())
                placement_of = val.groupby("group_id").placement_id.first()
                groups.sort(key=lambda g: placement_of[g] in used_placements)
                used_placements.add(placement_of[groups[0]])
                chosen.append(pick(val[val.group_id == groups[0]], f"{state}:{groups[0]}"))
        else:
            idx = state_order.index(state)
            val_sizes = {ranks[state][p] for p in val.part_id.unique()}
            order = [size_perm[(idx + j) % n_size] for j in range(n_size) if size_perm[(idx + j) % n_size] in val_sizes]
            if len(order) < len(angles):
                raise ValueError(f"{state}: zu wenige Validierungsgrößen für die Verifikationsbilder")
            part_of_rank = {r: p for p, r in ranks[state].items()}
            for angle, size in zip(angles, order):
                rows = val[(val.part_id == part_of_rank[size]) & (val.camera_angle == angle)]
                scene = _seeded(seed, f"verify:{state}:{size}", rows.placement_id.unique())[0]
                chosen.append(pick(rows[rows.placement_id == scene], f"{state}:{size}:{scene}:{angle}"))
        frame.loc[frame.image_id.isin(chosen), "verification"] = True
    return frame

def split_balance_report(table, frame, min_train_scenes):
    objects = table[table.state != EMPTY_STATE]
    sizes = sorted(objects.size_rank.unique())
    states = sorted(objects.state.unique())
    report, problems = {}, []
    for split in SPLITS:
        part = objects[objects.split == split]
        per_size = part.groupby("size_rank").size().reindex(sizes, fill_value=0)
        per_place = part.groupby("placement_id").size().reindex(sorted(objects.placement_id.unique()), fill_value=0)
        report[f"{split}_scenes_per_size_rank"] = {int(k): int(v) for k, v in per_size.items()}
        report[f"{split}_scenes_per_placement"] = {str(k): int(v) for k, v in per_place.items()}
        if per_size.max() - per_size.min() > 1:
            problems.append(f"{split}: Größen ungleich verteilt {per_size.to_dict()}")
        if per_place.max() - per_place.min() > 1:
            problems.append(f"{split}: Platzierungen ungleich verteilt {per_place.to_dict()}")
        if split != "training":
            duplicate = part.groupby("state").size_rank.apply(lambda s: s.duplicated().any())
            if duplicate.any():
                problems.append(f"{split}: dieselbe Größe mehrfach in einem Zustand")
            combos = part.groupby(["state", "size_rank"]).ngroups
            report[f"{split}_state_size_combinations"] = int(combos)
    report["state_size_combinations_total"] = len(states) * len(sizes)
    train = (objects[objects.split == "training"].groupby(["state", "size_rank"]).size()
             .reindex(pd.MultiIndex.from_product([states, sizes]), fill_value=0))
    report["min_training_scenes_per_state_and_size"] = int(train.min())
    report["max_training_scenes_per_state_and_size"] = int(train.max())
    if int(train.min()) < int(min_train_scenes):
        problems.append(f"Kombination aus Zustand und Größe mit nur {int(train.min())} Trainingsszenen")
    empty = frame[frame.state == EMPTY_STATE].drop_duplicates("group_id")
    per_angle = pd.crosstab(empty.split, empty.camera_angle)
    report["empty_state_groups_per_split_and_angle"] = {
        str(split): {str(a): int(v) for a, v in row.items()} for split, row in per_angle.iterrows()}
    for split, row in per_angle.iterrows():
        if row.max() - row.min() > 1:
            problems.append(f"{EMPTY_STATE}/{split}: Kamerawinkel ungleich verteilt {row.to_dict()}")
    report["placement_balance_optimal"] = bool(table.attrs.get("placement_balance_optimal", False))
    return report, problems

def image_split_table(frame, scene_table=None):
    labels = {}
    if scene_table is not None and "size_label" in scene_table.columns:
        labels = {(s, p): l for s, p, l in zip(scene_table.state, scene_table.part_id, scene_table.size_label)
                  if s != EMPTY_STATE}
    empty = frame.state == EMPTY_STATE
    out = pd.DataFrame({
        "image_id": frame.image_id,
        "split": frame.split,
        "state": frame.state,
        "size": [("" if s == EMPTY_STATE else labels.get((s, p), "")) for s, p in zip(frame.state, frame.part_id)],
        "part_id": frame.part_id,
        "placement_id": frame.placement_id,
        "camera_angle": frame.camera_angle,
        "turntable_id": frame.turntable_id,
        "light_id": frame.light_id,
        "group_id": frame.group_id,
        "scene_id": np.where(empty, frame.state + "|" + frame.group_id,
                             frame.state + "|" + frame.part_id.astype(str) + "|" + frame.placement_id.astype(str)),
        "verification": frame.verification.astype(bool),
        "storage_split": frame["storage_split"] if "storage_split" in frame.columns else "",
        "filename": frame.filename,
        "relative_path8": frame["relative_path8"] if "relative_path8" in frame.columns else "",
    })
    return out.sort_values("image_id").reset_index(drop=True)

DATASET_SPLIT_COLUMNS = ["image_id", "split", "state", "size", "part_id", "placement_id", "camera_angle",
                         "turntable_id", "light_id", "group_id", "scene_id", "verification", "storage_split",
                         "filename"]
DATASET_SPLIT_CHECK_COLUMNS = ["image_id", "split", "state", "group_id", "verification"]

def dataset_split_table(frame, scene_table=None):
    table = image_split_table(frame, scene_table)[DATASET_SPLIT_COLUMNS].copy()
    table["verification"] = table.verification.astype(int)
    return table

def dataset_split_path(cfg):

    name = cfg.get("split", {}).get("assignment_file")
    if not name:
        return None
    path = Path(name)
    return path if path.is_absolute() else Path(__file__).resolve().parents[1] / path

def check_dataset_split(frame, scene_table, path):
    import hashlib
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Festgelegter Datensatz-Split fehlt: {path}")
    stored = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8")
    missing = [c for c in DATASET_SPLIT_CHECK_COLUMNS if c not in stored.columns]
    if missing:
        raise ValueError(f"{path.name}: Spalten fehlen {missing}")
    expected = stored[DATASET_SPLIT_CHECK_COLUMNS].sort_values("image_id").reset_index(drop=True)
    computed = (dataset_split_table(frame, scene_table)[DATASET_SPLIT_CHECK_COLUMNS].astype(str)
                .sort_values("image_id").reset_index(drop=True))
    if not expected.equals(computed):
        only_file = sorted(set(expected.image_id) - set(computed.image_id))
        only_plan = sorted(set(computed.image_id) - set(expected.image_id))
        merged = expected.merge(computed, on="image_id", suffixes=("_file", "_computed"))
        differing = [c for c in DATASET_SPLIT_CHECK_COLUMNS[1:]
                     if (merged[f"{c}_file"] != merged[f"{c}_computed"]).any()]
        n_differing = int(sum((merged[f"{c}_file"] != merged[f"{c}_computed"])
                              for c in DATASET_SPLIT_CHECK_COLUMNS[1:]).gt(0).sum())
        raise ValueError(
            f"Die aus dem Aufnahmeplan berechnete Aufteilung weicht von {path.name} ab: {n_differing} Bilder mit "
            f"abweichenden Spalten {differing}, {len(only_file)} Bild-IDs nur in der Datei, {len(only_plan)} nur "
            "im Aufnahmeplan. Nichts trainieren, bevor die Ursache geklärt ist.")
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load_experiment_index(dataset_root, cfg, check_assignment=True):
    index = load_dataset_index(dataset_root, strict_schema=True)
    index.frame, index.scene_split = assign_scene_split(index.frame, cfg)
    path = dataset_split_path(cfg)
    if path is not None and check_assignment:
        index.assignment_sha256 = check_dataset_split(index.frame, index.scene_split, path)
        index.assignment_file = str(path)
    return index

def build_dataset_manifest(index):
    if index.image_manifest is not None:
        return index.image_manifest.copy()
    rows = []
    for row in index.frame.sort_values("image_id").itertuples(index=False):
        path = Path(row.path8)
        with Image.open(path) as image:
            mode = image.mode
            width, height = image.size
            gray = np.asarray(image.convert("L"), dtype=np.uint8)
        rows.append(
            {
                "image_id": row.image_id,
                "filename": row.filename,
                "relative_path": row.relative_path8,
                "state": row.state,
                "group_id": row.group_id,
                "split": row.split,
                "verification": bool(row.verification),
                "bytes": int(path.stat().st_size),
                "width": int(width),
                "height": int(height),
                "mode": mode,
                "pixel_min": int(gray.min()),
                "pixel_max": int(gray.max()),
                "pixel_mean": float(gray.mean()),
                "pixel_std": float(gray.std()),
                "fraction_zero": float(np.mean(gray == 0)),
                "fraction_255": float(np.mean(gray == 255)),
                "pixel_p01": float(np.percentile(gray, 1)),
                "pixel_p99": float(np.percentile(gray, 99)),
                "distinct_8bit_levels": int(np.unique(gray).size),
                "distinct_4bit_levels": int(np.unique(quantize_4bit_u8(gray)).size),
                **{name: getattr(row, name, "") for name in METADATA_COLUMNS},
            }
        )
    index.image_manifest = pd.DataFrame(rows)
    return index.image_manifest.copy()

def verify_dataset(index, cfg, verify_4bit=True):
    frame = index.frame
    protocol = cfg["protocol"]
    validation_cfg = cfg.get("dataset_validation", {})
    report = {
        "errors": [],
        "warnings": [],
        "observed": {},
        "expected": protocol.copy(),
        "strict_schema": index.strict_schema,
        "column_mapping": index.column_mapping,
    }

    def check(condition, message, warning=False):
        if not condition:
            report["warnings" if warning else "errors"].append(message)

    report["observed"]["capture_plan_rows"] = len(frame)
    check(
        len(frame) == protocol["expected_total_images"],
        f"Gesamt {len(frame)} != {protocol['expected_total_images']}",
    )
    check(frame["image_id"].is_unique, "image_id ist nicht eindeutig")
    check(frame["filename"].is_unique, "Dateiname ist nicht eindeutig")
    check(frame["path8"].is_unique, "Mindestens eine Masterdatei wird mehrfach referenziert")

    state_counts = frame.state.value_counts().to_dict()
    report["observed"]["images_per_state"] = state_counts
    check(
        len(state_counts) == protocol["expected_states"],
        f"Anzahl Zustände {len(state_counts)} != {protocol['expected_states']}",
    )
    check(set(state_counts) == set(STATE_ORDER), f"Zustände abweichend: {state_counts}")
    for state in STATE_ORDER:
        check(
            state_counts.get(state, 0) == protocol["expected_per_state"],
            f"{state}: {state_counts.get(state, 0)} != {protocol['expected_per_state']}",
        )
    split_counts = frame.split.value_counts().to_dict()
    report["observed"]["split_counts"] = split_counts
    for split, key in [
        ("training", "expected_train"),
        ("validation", "expected_validation"),
        ("test", "expected_test"),
    ]:
        check(
            split_counts.get(split, 0) == protocol[key],
            f"{split}: {split_counts.get(split, 0)} != {protocol[key]}",
        )

    leakage = frame.groupby(["state", "group_id"]).split.nunique()
    bad_leakage = leakage[leakage > 1]
    report["observed"]["group_leakage_count"] = len(bad_leakage)
    check(
        len(bad_leakage) == 0,
        f"{len(bad_leakage)} Zustand/Aufnahmegruppe-Kombinationen liegen in mehreren Splits",
    )
    objects = frame[frame.state != STATE_ORDER[0]]
    scene = (objects["state"].astype(str) + "|" + objects["part_id"].astype(str)
             + "|" + objects["placement_id"].astype(str))
    splits_per_scene = objects.assign(_scene=scene).groupby("_scene").split.nunique()
    report["observed"]["scenes_with_objects"] = int(len(splits_per_scene))
    report["observed"]["scenes_in_multiple_splits"] = int((splits_per_scene > 1).sum())
    report["observed"]["scenes_per_split"] = (
        objects.assign(_scene=scene).groupby("split")._scene.nunique().to_dict())
    check(
        (splits_per_scene <= 1).all(),
        f"{int((splits_per_scene > 1).sum())} Szenen liegen in mehreren Splits",
    )
    if "storage_split" in frame.columns:
        report["observed"]["images_outside_storage_split_folder"] = int(
            (frame.split != frame.storage_split).sum())
    report["observed"]["assignment_file"] = (Path(index.assignment_file).name if index.assignment_file else None)
    report["observed"]["assignment_file_sha256"] = index.assignment_sha256
    if cfg.get("split", {}).get("assignment_file"):
        check(index.assignment_sha256 is not None, "Festgelegter Datensatz-Split wurde nicht geprüft")
    scene_table = getattr(index, "scene_split", None)
    if scene_table is not None and "size_rank" in scene_table.columns:
        balance, problems = split_balance_report(
            scene_table, frame, int(cfg.get("split", {}).get("min_train_scenes_per_state_size", 3)))
        report["observed"]["split_balance"] = balance
        for problem in problems:
            check(False, f"Schichtung verletzt: {problem}")
        objects_scenes = scene_table[scene_table.state != STATE_ORDER[0]]
        report["observed"]["scenes_per_split_and_size"] = {
            str(split): {str(k): int(v) for k, v in part.groupby("size_label").size().items()}
            for split, part in objects_scenes.groupby("split")}
        report["observed"]["scenes_per_split_and_placement"] = {
            str(split): {str(k): int(v) for k, v in part.groupby("placement_id").size().items()}
            for split, part in objects_scenes.groupby("split")}
    groups_per_state = frame.groupby("state").group_id.nunique().to_dict()
    report["observed"]["groups_per_state"] = groups_per_state
    for state in STATE_ORDER:
        check(
            groups_per_state.get(state, 0) == protocol["expected_groups_per_state"],
            f"{state}: {groups_per_state.get(state, 0)} Gruppen != "
            f"{protocol['expected_groups_per_state']}",
        )
    group_sizes = frame.groupby(["state", "group_id"]).size()
    report["observed"]["group_size_distribution"] = {
        str(key): int(value)
        for key, value in group_sizes.value_counts().sort_index().items()
    }
    wrong_group_sizes = int(
        (group_sizes != protocol["expected_images_per_group"]).sum()
    )
    check(
        wrong_group_sizes == 0,
        f"{wrong_group_sizes} Zustand/Aufnahmegruppe-Kombinationen haben nicht "
        f"{protocol['expected_images_per_group']} Bilder",
    )
    for split, key in [
        ("training", "expected_train_groups_per_state"),
        ("validation", "expected_validation_groups_per_state"),
        ("test", "expected_test_groups_per_state"),
    ]:
        observed = (
            frame[frame.split == split].groupby("state").group_id.nunique().to_dict()
        )
        report["observed"][f"{split}_groups_per_state"] = observed
        for state in STATE_ORDER:
            check(
                observed.get(state, 0) == protocol[key],
                f"{split}/{state}: {observed.get(state, 0)} Gruppen != {protocol[key]}",
            )
    verification_cfg = cfg.get("verification", {})
    verification_column_present = index.column_mapping.get("verification") is not None
    report["observed"]["verification_column_present"] = verification_column_present
    if verification_column_present:
        verification_rows = frame[frame.verification].copy()
        report["observed"]["verification_total"] = int(len(verification_rows))
        report["observed"]["verification_per_state"] = (
            verification_rows.state.value_counts().reindex(STATE_ORDER, fill_value=0).astype(int).to_dict()
        )
        report["observed"]["verification_split_counts"] = (
            verification_rows.split.value_counts().to_dict()
        )
        expected_total = verification_cfg.get("expected_total")
        expected_per_state = verification_cfg.get("expected_per_state")
        required_split = verification_cfg.get("required_split")
        if expected_total is not None:
            check(
                len(verification_rows) == int(expected_total),
                f"Verifikationsbilder: {len(verification_rows)} != {int(expected_total)}",
            )
        if expected_per_state is not None:
            for state in STATE_ORDER:
                observed_count = int((verification_rows.state == state).sum())
                check(
                    observed_count == int(expected_per_state),
                    f"Verifikationsbilder/{state}: {observed_count} != {int(expected_per_state)}",
                )
        turntable = verification_cfg.get("turntable_id")
        if turntable is not None:
            off = verification_rows[verification_rows.turntable_id.astype(str) != str(turntable)]
            check(off.empty, f"{len(off)} Verifikationsbilder nicht an Drehtellerstellung {turntable}")
        per_state_angles = verification_rows.groupby("state").camera_angle.nunique()
        check(per_state_angles.eq(verification_rows.groupby("state").size()).all(),
              "Verifikationsbilder eines Zustands mit doppeltem Kamerawinkel")
        if required_split:
            invalid_verification_splits = verification_rows[
                verification_rows.split != str(required_split)
            ]
            check(
                invalid_verification_splits.empty,
                f"{len(invalid_verification_splits)} Verifikationsbilder liegen nicht im "
                f"geforderten Split {required_split!r}",
            )
    elif bool(verification_cfg.get("require_column", False)):
        check(False, "Pflichtspalte 'verification' fehlt im capture_plan.csv")
    manifest = build_dataset_manifest(index)
    expected_width = int(cfg["input"]["width"])
    expected_height = int(cfg["input"]["height"])
    invalid_format = manifest[
        (manifest.width != expected_width)
        | (manifest.height != expected_height)
        | (manifest["mode"] != "L")
    ]
    report["observed"]["invalid_8bit_format_count"] = len(invalid_format)
    check(
        invalid_format.empty,
        "Ungültige 8-Bit-Master: "
        + str(invalid_format[["image_id", "width", "height", "mode"]].head(10).to_dict("records")),
    )
    all_master = {path.resolve() for path in _all_pngs(index.eight_root)}
    referenced_master = {Path(path).resolve() for path in frame.path8}
    orphan_master = sorted(path.relative_to(index.dataset_root).as_posix() for path in all_master - referenced_master)
    report["observed"]["orphan_8bit_png_count"] = len(orphan_master)
    report["observed"]["orphan_8bit_png_examples"] = orphan_master[:20]
    check(
        not orphan_master,
        f"{len(orphan_master)} zusätzliche, nicht im capture_plan referenzierte 8-Bit-PNGs: "
        f"{orphan_master[:10]}",
        warning=not bool(validation_cfg.get("reject_orphan_pngs", True)),
    )
    minimum_std = float(validation_cfg.get("qc_min_pixel_std_warning", 2.0))
    maximum_saturated = float(
        validation_cfg.get("qc_max_saturated_fraction_warning", 0.98)
    )
    low_contrast = manifest[manifest.pixel_std < minimum_std]
    saturated = manifest[
        (manifest.fraction_zero + manifest.fraction_255) > maximum_saturated
    ]
    report["observed"]["qc_low_contrast_count"] = len(low_contrast)
    report["observed"]["qc_high_saturation_count"] = len(saturated)
    if len(low_contrast):
        report["warnings"].append(
            f"{len(low_contrast)} Bilder unterschreiten Pixel-Standardabweichung {minimum_std}; "
            "vor dem Hauptlauf visuell prüfen."
        )
    if len(saturated):
        report["warnings"].append(
            f"{len(saturated)} Bilder überschreiten den kombinierten Schwarz-/Weißanteil "
            f"{maximum_saturated:.3f}; vor dem Hauptlauf visuell prüfen."
        )
    if verify_4bit:
        dither_enabled = bool(cfg.get("dithering_experiment", {}).get("enabled", False))
        if index.four_root is None or (dither_enabled and index.dither_root is None):
            check(False, "Für die aktivierten Varianten fehlen dataset_4bit/ "
                         "oder dataset_4bit_dithered/")
        else:
            variants_to_check = [("plain", index.four_root, "path4", "path4bin")]
            if dither_enabled:
                variants_to_check.append(
                    ("dithered", index.dither_root, "path4dither", "path4ditherbin")
                )
            for variant, root, png_field, bin_field in variants_to_check:
                missing_png, missing_bin, bad_png, bad_bin = [], [], [], []
                wrong_quant, wrong_png_bin, wrong_dither = [], [], []
                expected_pngs, expected_bins = set(), set()
                for row in frame.itertuples(index=False):
                    png_path = Path(getattr(row, png_field))
                    bin_path = Path(getattr(row, bin_field))
                    expected_pngs.add(png_path.resolve())
                    expected_bins.add(bin_path.resolve())
                    if not png_path.is_file():
                        missing_png.append(row.image_id)
                    if not bin_path.is_file():
                        missing_bin.append(row.image_id)
                    if not png_path.is_file() or not bin_path.is_file():
                        continue
                    try:
                        with Image.open(png_path) as im:
                            if im.format != "PNG" or im.mode != "L" or im.size != (expected_width, expected_height):
                                bad_png.append(row.image_id)
                                continue
                            pixels = np.asarray(im, dtype=np.uint8)
                        if np.any(pixels % 17):
                            wrong_quant.append(row.image_id)
                        packed_pixels = load_packed4_u8(bin_path, expected_width, expected_height)
                        if not np.array_equal(pixels, packed_pixels):
                            wrong_png_bin.append(row.image_id)
                        if variant == "plain" and not np.array_equal(
                            pixels, quantize_4bit_u8(load_u8(row.path8))
                        ):
                            bad_png.append(row.image_id)
                        if variant == "dithered" and not np.array_equal(
                            pixels, quantize_floyd_steinberg_u8(load_u8(row.path8))
                        ):
                            wrong_dither.append(row.image_id)
                    except (ValueError, OSError) as error:
                        bad_bin.append((row.image_id, str(error)))
                all_png = {p.resolve() for p in _all_pngs(root)}
                all_bin = {p.resolve() for p in (root / "packed").rglob("*.bin")
                           if not any(x.lower() in IGNORED_DATASET_DIRECTORIES
                           for x in p.relative_to(root / "packed").parts[:-1])}
                orphan_png = sorted(str(p.relative_to(index.dataset_root))
                                    for p in all_png - expected_pngs)
                orphan_bin = sorted(str(p.relative_to(index.dataset_root))
                                    for p in all_bin - expected_bins)
                report["observed"][f"{variant}_4bit_validation"] = {
                    "expected": len(frame), "missing_png": len(missing_png),
                    "missing_bin": len(missing_bin), "bad_png": len(bad_png),
                    "bad_bin": len(bad_bin), "non_quantized_png": len(wrong_quant),
                    "png_packed_mismatches": len(wrong_png_bin),
                    "dither_reproduction_mismatches": len(wrong_dither),
                    "orphan_png": len(orphan_png), "orphan_bin": len(orphan_bin),
                }
                if variant == "plain":
                    report["observed"]["orphan_4bit_png_count"] = len(orphan_png)
                    report["observed"]["stored_4bit_pixel_mismatches"] = len(bad_png)
                for description, items in (
                    ("PNG fehlt", missing_png), ("BIN fehlt", missing_bin),
                    ("PNG-Format / 8-Bit-Abweichung", bad_png),
                    ("BIN-Länge / Format", bad_bin),
                    ("PNG nicht 16-stufig", wrong_quant),
                    ("PNG und gepackte BIN stimmen nicht überein", wrong_png_bin),
                    ("Floyd-Steinberg aus 8-Bit-Master reproduziert die gespeicherte "
                     "Dither-Datei nicht", wrong_dither),
                ):
                    check(not items, f"{variant}: {description}: {items[:8]}")
                check(not orphan_png, f"{variant}: nicht referenzierte PNGs {orphan_png[:8]}",
                      warning=not bool(validation_cfg.get("reject_orphan_pngs", True)))
                check(not orphan_bin, f"{variant}: nicht referenzierte BINs {orphan_bin[:8]}",
                      warning=not bool(validation_cfg.get("reject_orphan_pngs", True)))
        cut_mismatch = []
        cut_levels = np.arange(16, dtype=np.uint8) * 16 + 8
        for row in frame.itertuples(index=False):
            master = load_u8(row.path8)
            cut = quantize_4bit_cut_u8(master)
            expected = ((master >> 4) << 4) | 8
            packed = pack_4bit_u8(cut, '4bit_cut')
            p = np.frombuffer(packed, dtype=np.uint8)
            codes = np.empty(master.size, dtype=np.uint8)
            codes[0::2], codes[1::2] = p >> 4, p & 15
            if not (np.array_equal(cut, expected)
                    and np.array_equal(cut.reshape(-1), reconstruct_4bit_codes(codes, '4bit_cut'))
                    and np.isin(cut, cut_levels).all()):
                cut_mismatch.append(row.image_id)
        report['observed']['cut_4bit_derivation'] = {
            'expected': len(frame), 'mismatches': len(cut_mismatch),
            'source': 'dataset_8bit_master', 'reconstruction': '16*q+8',
        }
        check(not cut_mismatch, f'4bit_cut: Berechnung/Bitpackung fehlerhaft: {cut_mismatch[:8]}')
        config_path = index.dataset_root / "configuration" / "dataset_config.json"
        if config_path.is_file():
            try:
                capture_config = json.loads(config_path.read_text(encoding="utf-8"))
                preprocessing = capture_config.get("preprocessing", {})
                camera = capture_config.get("camera", {})
                check(capture_config.get("locked") is True, "Kamerakonfiguration ist nicht gesperrt")
                check("1600x1200" in camera.get("transport_frame", ""), "Kameraformat ist nicht UXGA")
                check("YUV422" in preprocessing.get("camera_transport", ""), "Y-Kanal-Ursprung nicht dokumentiert")
                check("Lanczos" in preprocessing.get("resize", ""), "Lanczos-Resize nicht dokumentiert")
                report["observed"]["camera_config_schema_version"] = capture_config.get("schema_version")
            except (ValueError, OSError, TypeError) as exc:
                check(False, f"Datensatzkonfiguration unlesbar: {exc}")
        elif bool(validation_cfg.get("require_capture_configuration", False)):
            check(False, "configuration/dataset_config.json fehlt")
    report["hard_failure"] = bool(report["errors"])
    return report

def load_u8(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)

def reconstruct_4bit_codes(codes, variant):
    q = np.asarray(codes, dtype=np.uint8)
    if variant in (4, '4bit_round', '4bit_dithered'):
        return (q * 17).astype(np.uint8)
    if variant in ('4bit_cut', '4bit_cut_dithered'):
        return ((q << 4) | np.uint8(8)).astype(np.uint8)
    raise ValueError(f'Unbekannte 4-Bit-Rekonstruktion: {variant}')

def load_packed4_u8(path, width=None, height=None, variant="4bit_round"):
    if width is None or height is None:
        from .eingang import form_hw
        height, width = form_hw()
    payload = Path(path).read_bytes()
    expected = width * height // 2
    if width * height % 2 or len(payload) != expected:
        raise ValueError(f"4-Bit-BIN: {len(payload)} Byte statt {expected}: {path}")
    packed = np.frombuffer(payload, dtype=np.uint8)
    codes = np.empty(width * height, dtype=np.uint8)
    codes[0::2] = packed >> 4
    codes[1::2] = packed & 15
    return reconstruct_4bit_codes(codes, variant).reshape(height, width)

def effective_bit_depth(variant):
    if variant in (4, 8):
        return variant
    if variant in ("4bit_round", "4bit_cut", "4bit_dithered", "4bit_cut_dithered"):
        return 4
    raise ValueError(f"Unbekannte Eingangsvariante: {variant!r}")

def load_variant_u8(row, bit_depth):
    if bit_depth == 8:
        return load_u8(row.path8)
    if bit_depth == '4bit_cut':
        return quantize_4bit_cut_u8(load_u8(row.path8))
    if bit_depth == '4bit_cut_dithered':
        return quantize_floyd_steinberg_u8(load_u8(row.path8), '4bit_cut')
    if bit_depth in (4, '4bit_round'):
        field = "path4bin"
    elif bit_depth == "4bit_dithered":
        field = "path4ditherbin"
    else:
        raise ValueError(f"Unbekannte Eingangsvariante: {bit_depth}")
    path = getattr(row, field, None)
    if not path:
        raise FileNotFoundError(f"Keine gespeicherte 4-Bit-Quelle für {field}")
    return load_packed4_u8(path, variant="4bit_round")

def select_representative_320(frame, seed, total=320):
    training = frame[frame.split == "training"].copy()
    if total <= 0 or total % len(STATE_ORDER):
        raise ValueError("PTQ-Anzahl muss positiv und durch 8 teilbar sein")
    per_state = total // len(STATE_ORDER)
    selected = []
    for state in STATE_ORDER:
        subset = training[training.state == state].copy()
        if len(subset) < per_state:
            raise ValueError(f"Zu wenig Trainingsbilder fuer PTQ: {state}")
        if subset.image_id.duplicated().any() or subset.group_id.isna().any():
            raise ValueError(f"Fehlende Gruppenzuordnung oder doppelte Bilder bei {state}")
        stratum_col = "camera_angle" if state == EMPTY_STATE else "part_id"
        stratum_of = subset.groupby("group_id")[stratum_col].first().astype(str)
        queues = {}
        for group in sorted(
            subset.group_id.unique(),
            key=lambda group: (stable_int_seed(seed, f"ptq:group:{state}:{group}"), str(group)),
        ):
            queues.setdefault(stratum_of[group], []).append(group)
        strata = sorted(queues, key=lambda st: (stable_int_seed(seed, f"ptq:stratum:{state}:{st}"), st))
        groups = []
        while any(queues[st] for st in strata):
            for st in strata:
                if queues[st]:
                    groups.append(queues[st].pop(0))
        per_group = {}
        for group in groups:
            rows = subset[subset.group_id == group]
            per_group[group] = rows.sort_values(
                "image_id", key=lambda ids: ids.map(
                    lambda image_id: stable_int_seed(seed, f"ptq:image:{state}:{image_id}")
                )
            ).to_dict("records")
        chosen = []
        position = 0
        while len(chosen) < per_state:
            progress = False
            for group in groups:
                if position < len(per_group[group]):
                    chosen.append(per_group[group][position])
                    progress = True
                    if len(chosen) == per_state:
                        break
            if not progress:
                raise RuntimeError(f"PTQ-Gruppenauswahl unvollstaendig: {state}")
            position += 1
        selected.extend(chosen)
    return (
        pd.DataFrame(selected)
        .sort_values(["state", "image_id"])
        .reset_index(drop=True)
    )