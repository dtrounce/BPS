"""Stacked floors: one 3D calibration across floors, and cross-floor receivers
in tracking. A floor joins the stack with "elevation" (m) and "origin" ({x, y}:
the canvas pixel of a point shared by every floor's plan)."""
import math
import random
from collections import deque

import pytest

from bps import calibration as cal_mod
import bps

FT = 0.3048
# Two floors drawn at different pixel scales and origins, as two plan images would be.
FLOORS = {"Down": (0.0, 684.3, 233.2, 39.23), "Up": (3.09, 111.7, 322.8, 77.39)}
RECV = {"Down": {"r1": (1, 10), "r7": (1, 32), "r2": (32, 33), "r3": (64, 18)},
        "Up": {"r6": (9, 28), "r5": (46, 1), "r4": (47, 33), "r8": (64, 16)}}


def _layout(stack=True, slab=None):
    floors = []
    for name, (z, ox, oy, sc) in FLOORS.items():
        f = {"name": name, "scale": sc,
             "receivers": [{"entity_id": k, "height": 1.0,
                            "cords": {"x": ox + u * FT * sc, "y": oy + v * FT * sc}}
                           for k, (u, v) in RECV[name].items()]}
        if stack:
            f["elevation"], f["origin"] = z, {"x": ox, "y": oy}
        if slab:
            f["calibration"] = {"slab_factor": slab}
        floors.append(f)
    return {"floor": floors, "stack_tracking": True, "tracker_height": 1.0}


def _world(name, u, v, h=1.0):
    return (u * FT, v * FT, FLOORS[name][0] + h)


def test_stacked_floors_share_receivers_and_pairs():
    lay = _layout()
    rmap = cal_mod._build_receiver_map(lay, "Up")
    assert set(rmap) == {k for d in RECV.values() for k in d}
    # Cross-floor true distance is the 3D distance in the shared frame.
    cal = {"receivers": rmap}
    d = cal_mod._true_distance_m(cal, "r1", "r6")
    assert d == pytest.approx(math.dist(_world("Down", 1, 10), _world("Up", 9, 28)), rel=1e-6)
    # Unstacked floors never pair across.
    cal2 = {"receivers": cal_mod._build_receiver_map(_layout(stack=False), "Up")}
    assert cal_mod._true_distance_m(cal2, "r1", "r6") is None


@pytest.mark.parametrize("offset", [1.0, 2.2])
def test_joint_solve_recovers_receiver_bias_despite_fleet_offset(offset):
    random.seed(3)
    lay = _layout()
    cal = {"receivers": cal_mod._build_receiver_map(lay, "Up"), "samples": {}, "matched_placed": {}}
    pos = {k: _world(n, u, v) for n, d in RECV.items() for k, (u, v) in d.items()}
    floor_of = {k: n for n, d in RECV.items() for k in d}
    rx_bias = {k: random.uniform(-0.12, 0.12) for k in pos}
    for a in pos:
        for b in pos:
            if a == b:
                continue
            slab = 0.15 if floor_of[a] != floor_of[b] else 0.0
            d = offset * math.dist(pos[a], pos[b]) * 10 ** (rx_bias[b] + slab)
            cal["samples"][f"{a}|{b}"] = deque([d * 10 ** random.gauss(0, 0.02) for _ in range(15)])
    res = cal_mod.solve(cal, "Up")
    assert set(res["floors"]) == {"Down", "Up"}
    assert res["cross_floor_pairs"] > 0
    assert res["error_factor_after"] < 1.15 < res["error_factor_before"] or offset == 1.0
    assert res["slab_factor"] == pytest.approx(10 ** 0.15, rel=0.15)
    mean = sum(rx_bias.values()) / len(rx_bias)
    errs = [abs(math.log10(res["receivers"][k]) + (rx_bias[k] - mean)) for k in pos]
    assert max(errs) < 0.08


def test_cross_floor_cords_need_flag_and_calibrated_slab():
    lay = _layout(slab=None)
    for f in lay["floor"]:
        for r in f["receivers"]:
            r["distance"] = 6.0
    up = lay["floor"][1]
    assert bps._cross_floor_cords(lay, up, 1.0) == []              # no slab yet
    lay = _layout(slab=1.4)
    for f in lay["floor"]:
        for r in f["receivers"]:
            r["distance"] = 6.0
    up = lay["floor"][1]
    out = bps._cross_floor_cords(lay, up, 1.0)
    assert len(out) == len(RECV["Down"])
    # r1 lands on the Up map where its plan position is, radius = horizontal leg in Up px.
    z, ox, oy, sc = FLOORS["Up"]
    x, y, r = out[0]
    assert (x, y) == pytest.approx((ox + 1 * FT * sc, oy + 10 * FT * sc), abs=1e-6)
    assert r == pytest.approx(sc * math.sqrt((6.0 / 1.4) ** 2 - 3.09 ** 2), rel=1e-6)
    lay["stack_tracking"] = False
    assert bps._cross_floor_cords(lay, up, 1.0) == []
