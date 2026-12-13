"""Truth marks: "it is actually here", and how far off BPS was.

The user picks a tracked device and clicks where it really is on the map.
For the next ``COLLECT_S`` seconds every positioning cycle of that device
is kept: the trilateration fix, the fingerprint fix and its trust, the floor
it elected, and the device's fingerprint (how the receivers heard it). The
device should stay put meanwhile; the panel says so.

With the cycles kept, a mark answers:

* how far off trilateration alone is, in metres, at that spot;
* how far off the fingerprint is, and every mix of the two
  (``evaluate``), so the panel can say which weight fits this house;
* what the receivers hear at a known point where no receiver sits: the
  mark becomes a fingerprint reference of its own (``reference``).

Idea from Sextant's truth marks by David Coulson (MIT,
https://github.com/davidcoulson/sextant). Pure: no Home Assistant imports.
"""
from __future__ import annotations

import math
import time
import uuid

COLLECT_S = 45          # cycles kept after a click
MIN_CYCLES = 5          # fewer than this: the mark tells nothing
MAX_MARKS = 60
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return None
    mid = n // 2
    return ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])


def new_mark(entity, floor, x, y, scale, now=None) -> dict:
    now = time.time() if now is None else now
    return {"id": uuid.uuid4().hex[:10], "entity": str(entity), "floor": str(floor),
            "x": float(x), "y": float(y), "scale": float(scale), "at": now,
            "until": now + COLLECT_S, "cycles": []}


def collecting(marks, entity, now=None) -> dict | None:
    """The mark still collecting cycles for this device, if any."""
    now = time.time() if now is None else now
    for m in marks:
        if m.get("entity") == entity and now <= m.get("until", 0):
            return m
    return None


def add_cycle(mark, floor, tri, fp, trust, vector, gain, raw=None):
    """One positioning cycle of a collecting mark. ``tri``/``fp`` are (x, y)
    or None; ``vector`` is the device's fingerprint, ``gain`` its gain then;
    ``raw`` the same readings before any receiver correction (for
    ``fit_corrections``)."""
    mark["cycles"].append({
        "raw": {k: round(v, 2) for k, v in (raw or {}).items()},
        "floor": floor,
        "tri": [round(float(tri[0]), 1), round(float(tri[1]), 1)] if tri else None,
        "fp": [round(float(fp[0]), 1), round(float(fp[1]), 1)] if fp else None,
        "trust": round(float(trust), 3) if _num(trust) else None,
        "vector": {k: round(v, 2) for k, v in (vector or {}).items()},
        "gain": round(float(gain), 4) if _num(gain) and gain > 0 else 1.0,
    })


def _error_m(mark, p):
    return math.hypot(p[0] - mark["x"], p[1] - mark["y"]) / mark["scale"]


def evaluate(marks) -> dict:
    """Median error (m) per method over every usable mark, plus per mark.

    Methods: "tri" (trilateration only), "fp" (fingerprint only) and
    "w<weight>" mixes as the blend in fingerprint.py does them (weight times
    trust). A cycle on the wrong floor counts in ``wrong_floor``, not in the
    distances.
    """
    per_mark = []
    pooled = {}
    for m in marks:
        cycles = m.get("cycles") or []
        if len(cycles) < MIN_CYCLES or not _num(m.get("scale")) or m["scale"] <= 0:
            continue
        errs = {}
        wrong = 0
        for c in cycles:
            if c.get("floor") != m["floor"]:
                wrong += 1
                continue
            tri, fp, t = c.get("tri"), c.get("fp"), c.get("trust")
            if tri:
                errs.setdefault("tri", []).append(_error_m(m, tri))
            if fp:
                errs.setdefault("fp", []).append(_error_m(m, fp))
            if tri:
                for w in WEIGHTS:
                    we = w * (t if _num(t) else 1.0) if fp else 0.0
                    p = (tri[0] * (1 - we) + fp[0] * we, tri[1] * (1 - we) + fp[1] * we) if fp else tri
                    errs.setdefault(f"w{w}", []).append(_error_m(m, p))
        row = {"id": m["id"], "entity": m["entity"], "floor": m["floor"], "at": m["at"],
               "cycles": len(cycles), "wrong_floor": wrong,
               "error": {k: round(_median(v), 2) for k, v in errs.items() if v}}
        per_mark.append(row)
        for k, v in row["error"].items():
            pooled.setdefault(k, []).append(v)
    summary = {k: round(_median(v), 2) for k, v in pooled.items()}
    best = None
    mixes = {k: v for k, v in summary.items() if k.startswith("w")}
    if mixes:
        best = float(min(mixes, key=lambda k: (mixes[k], -float(k[1:])))[1:])
    return {"marks": per_mark, "summary": summary, "best_weight": best, "usable": len(per_mark)}


def reference(mark) -> dict | None:
    """A finished mark as a fingerprint reference: the median of what the
    receivers heard, divided by the device's gain (the receivers' references
    are in beacon scale; the match multiplies the gain back)."""
    cycles = [c for c in mark.get("cycles") or [] if c.get("vector")]
    if len(cycles) < MIN_CYCLES:
        return None
    per = {}
    for c in cycles:
        g = c.get("gain") or 1.0
        for rx, d in c["vector"].items():
            if _num(d) and d > 0:
                per.setdefault(rx, []).append(d / g)
    vector = {rx: round(_median(v), 2) for rx, v in per.items() if len(v) >= MIN_CYCLES // 2 + 1}
    if not vector:
        return None
    return {"slug": f"mark:{mark['id']}", "floor": mark["floor"], "x": mark["x"], "y": mark["y"],
            "vector": vector}


def trim(marks, now=None):
    """Keep the newest MAX_MARKS; drop marks that ended with too few cycles."""
    now = time.time() if now is None else now
    keep = [m for m in marks if now <= m.get("until", 0) or len(m.get("cycles") or []) >= MIN_CYCLES]
    return keep[-MAX_MARKS:]


# --- Calibrating the receivers with the tracker itself -------------------------
# Receiver-to-receiver calibration measures the proxies' own adverts: their
# antennas, heights and paths, not a phone's. Truth marks are the tracker at a
# known spot, so the ratio of the true 3D distance to what each receiver read IS
# the correction that tracker needs. Through-floor readings at a mark give the
# slab loss directly. Receivers heard at few marks are shrunk toward the fleet.
FIT_MIN_MARKS = 3
FIT_PRIOR = 2.0          # pseudo-marks pulling a receiver toward the fleet median
FIT_MIN_TRUE_M = 0.5


def fit_corrections(marks, coords, mount_height, floor_stack, tracker_h):
    """Per-receiver correction factors and the slab loss from finished marks.

    ``coords``: the BPS layout; ``mount_height(coords, floor, receiver)`` and
    ``floor_stack(floor)`` -> (elevation, origin_x, origin_y) or None come from
    calibration.py. Returns a dict, or raises ValueError when the marks can't
    support a fit."""
    floors = {f.get("name"): f for f in (coords or {}).get("floor") or [] if f.get("scale")}
    levels = sorted({st[0] for st in (floor_stack(f) for f in floors.values()) if st})

    def place(fname, x, y, z_above):
        f = floors[fname]
        st, sc = floor_stack(f), float(f["scale"])
        if st:
            return ("stack", (x - st[1]) / sc, (y - st[2]) / sc, st[0] + z_above)
        return (fname, x / sc, y / sc, z_above)

    recv = {}
    for fname, f in floors.items():
        for r in f.get("receivers") or []:
            c = r.get("cords") or {}
            if r.get("entity_id") and _num(c.get("x")) and _num(c.get("y")):
                h = mount_height(coords, f, r)
                recv[r["entity_id"]] = (fname, place(fname, c["x"], c["y"], tracker_h if h is None else h))

    same, cross, used = {}, [], 0
    for m in marks:
        cycles = [c for c in m.get("cycles") or [] if c.get("raw")]
        if len(cycles) < MIN_CYCLES or m.get("floor") not in floors:
            continue
        used += 1
        here = place(m["floor"], m["x"], m["y"], tracker_h)
        per = {}
        for c in cycles:
            for slug, d in c["raw"].items():
                if _num(d) and d > 0:
                    per.setdefault(slug, []).append(d)
        for slug, ds in per.items():
            if slug not in recv or len(ds) < MIN_CYCLES // 2 + 1:
                continue
            rfloor, there = recv[slug]
            if here[0] != there[0]:
                continue                         # two unstacked floors: no shared frame
            true = math.dist(here[1:], there[1:])
            if true < FIT_MIN_TRUE_M:
                continue
            raw = _median(ds)
            if rfloor == m["floor"]:
                same.setdefault(slug, []).append(math.log(true / raw))
            elif levels:
                zs = [floor_stack(floors[rfloor])[0], floor_stack(floors[m["floor"]])[0]]
                crossings = abs(levels.index(zs[0]) - levels.index(zs[1]))
                cross.append((slug, raw, true, max(crossings, 1)))
    if used < FIT_MIN_MARKS or not same:
        raise ValueError(f"Need {FIT_MIN_MARKS}+ finished truth marks with readings; have {used}.")
    fleet = _median([v for vs in same.values() for v in vs])
    corr = {slug: round(math.exp((sum(vs) + FIT_PRIOR * fleet) / (len(vs) + FIT_PRIOR)), 4) for slug, vs in same.items()}
    for slug in recv:
        corr.setdefault(slug, round(math.exp(fleet), 4))     # never heard on its own floor at a mark
    slab = None
    if cross:
        per_cross = [math.log(raw * corr[slug] / true) / k for slug, raw, true, k in cross]
        slab = round(max(1.0, math.exp(_median(per_cross))), 3)
    err = lambda c: math.exp(_median([abs(v - math.log(c(slug))) for slug, vs in same.items() for v in vs]))
    return {"receivers": corr, "slab_factor": slab, "marks": used,
            "pairs": {slug: len(vs) for slug, vs in same.items()}, "cross_readings": len(cross),
            "error_factor_before": round(err(lambda s: 1.0), 3), "error_factor_after": round(err(lambda s: corr[s]), 3)}
