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


def _candidate_conf(lay, name, use_3d=True):
    """One floor's election confidence, as update_trilateration_and_zone scores it."""
    floor = next(f for f in lay["floor"] if f["name"] == name)
    z, ox, oy, sc = FLOORS[name]
    th = lay["tracker_height"]
    own = []
    for r in floor["receivers"]:
        dz = r["height"] - th
        hor = math.sqrt(max(r["distance"] ** 2 - dz * dz, 0.0))
        own.append((r["cords"]["x"], r["cords"]["y"], hor * sc))
    cords = own + bps._cross_floor_cords(lay, floor, th)
    weighted = [(x, y, r, 1.0) for x, y, r in cords]
    fix = bps.trilaterate(weighted, min_weight_radius=0.5 * sc)
    conf, _rms, _cov = bps._score_floor_fit(fix, weighted, sc)
    if use_3d:
        s3 = bps._stack_3d_score(lay, floor, fix, th)
        if s3:
            conf *= s3[0]
    return conf


def _readings(lay, truth_floor, u, v, slab, noise, rng):
    tx = _world(truth_floor, u, v, lay["tracker_height"])
    for f in lay["floor"]:
        crossings = 0 if f["name"] == truth_floor else 1
        for r in f["receivers"]:
            k = r["entity_id"]
            uu, vv = RECV[f["name"]][k]
            d = math.dist(tx, _world(f["name"], uu, vv, r["height"]))
            r["distance"] = d * slab ** crossings * math.exp(rng.gauss(0, noise))


def test_3d_score_keeps_a_tracker_downstairs_under_a_high_upstairs_receiver():
    """The kitchen-counter case: a phone downstairs, right under an upstairs receiver
    on a high shelf. Per floor, the upstairs fit explains its own receivers well
    (it puts the phone in the closet); only the downstairs receivers, read in 3D,
    say it cannot be up there."""
    rng = random.Random(7)
    lay = _layout(slab=None)                       # before a stacked calibration
    for r in lay["floor"][1]["receivers"]:
        if r["entity_id"] == "r6":
            r["height"] = 2.0                      # high shelf
    u, v = 9, 28                                    # under r6
    RECV["Down"]["r9"] = (12, 25)                   # a kitchen receiver near the phone
    z, ox, oy, sc = FLOORS["Down"]
    lay["floor"][0]["receivers"].append({"entity_id": "r9", "height": 1.0,
                                         "cords": {"x": ox + 12 * FT * sc, "y": oy + 25 * FT * sc}})
    try:
        wins_3d = wins_2d = 0
        trials = 200
        for _ in range(trials):
            _readings(lay, "Down", u, v, slab=1.5, noise=0.2, rng=rng)
            wins_3d += _candidate_conf(lay, "Down") > _candidate_conf(lay, "Up")
            wins_2d += _candidate_conf(lay, "Down", False) > _candidate_conf(lay, "Up", False)
        assert wins_3d / trials >= 0.97
        assert wins_3d > wins_2d
    finally:
        RECV["Down"].pop("r9", None)


def test_3d_score_needs_stack_tracking_and_drops_impossible_cross_readings():
    lay = _layout(slab=1.5)
    for f in lay["floor"]:
        for r in f["receivers"]:
            r["distance"] = 1.0                    # shorter than any floor-to-floor leg
    up = lay["floor"][1]
    assert bps._cross_floor_cords(lay, up, 1.0) == []   # impossible from Up: left out, not clamped to 0
    assert bps._stack_3d_score(lay, up, (500.0, 500.0), 1.0) is not None
    lay["stack_tracking"] = False
    assert bps._stack_3d_score(lay, up, (500.0, 500.0), 1.0) is None


@pytest.mark.parametrize("slab", [None, 1.5])
def test_3d_score_improves_floor_choice_anywhere_in_the_house(slab):
    rng = random.Random(5)
    lay = _layout(slab=slab)
    ok3 = ok2 = 0
    trials = 300
    for _ in range(trials):
        fl = rng.choice(["Down", "Up"])
        other = "Up" if fl == "Down" else "Down"
        _readings(lay, fl, rng.uniform(2, 66), rng.uniform(2, 32), slab=1.5, noise=0.35, rng=rng)
        ok3 += _candidate_conf(lay, fl) > _candidate_conf(lay, other)
        ok2 += _candidate_conf(lay, fl, False) > _candidate_conf(lay, other, False)
    assert ok3 / trials >= 0.9
    assert ok3 >= ok2


def test_heights_measured_from_the_lowest_floor():
    lay = _layout()
    up = lay["floor"][1]
    r = dict(up["receivers"][0], height=3.8)
    assert cal_mod.mount_height(lay, up, r) == pytest.approx(3.8)       # default: above its own floor
    lay["height_reference"] = "lowest_floor"
    assert cal_mod.mount_height(lay, up, r) == pytest.approx(3.8 - 3.09)
    down = lay["floor"][0]
    assert cal_mod.mount_height(lay, down, dict(down["receivers"][0], height=0.6)) == pytest.approx(0.6)
    # below the floor it belongs to: invalid, not negative
    assert cal_mod.mount_height(lay, up, dict(r, height=2.0)) is None


def _portal_data(stairs=True):
    sq = lambda x0, y0, x1, y1: [{"x": x0, "y": y0}, {"x": x1, "y": y0}, {"x": x1, "y": y1}, {"x": x0, "y": y1}]
    floors = [{"name": n, "scale": 10.0, "receivers": [],
               "zones": [{"entity_id": "stairs", "cords": sq(0, 0, 20, 20), "poly": True, "connects_floors": stairs},
                         {"entity_id": "room", "cords": sq(100, 100, 200, 200), "poly": True}]}
              for n in ("Down", "Up")]
    return [{"entity": "e", "data": {"floor": floors}}]


def test_near_portal_reads_the_stairs_zone():
    data = _portal_data()
    assert bps._near_portal(data, "e", "Down", (10, 10), 10.0) is True
    assert bps._near_portal(data, "e", "Down", (30, 10), 10.0) is True      # 1.0 m away, within 1.5 m
    assert bps._near_portal(data, "e", "Down", (150, 150), 10.0) is False
    assert bps._near_portal(_portal_data(False), "e", "Down", (10, 10), 10.0) is None


def test_floor_change_away_from_the_stairs_needs_a_sustained_clear_lead():
    probs = {"Down": 0.3, "Up": 0.7}
    solved = {"Down", "Up"}
    # at the stairs: the normal dwell (FLOOR_SWITCH_CYCLES) is enough
    ch = None
    for _ in range(bps.FLOOR_SWITCH_CYCLES):
        floor, ch = bps._elect_floor(probs, "Down", solved, ch, portal_ok=True)
    assert floor == "Up"
    # away from the stairs: many cycles inside FLOOR_NO_PORTAL_S do not move it ...
    ch, t = None, 1000.0
    for i in range(20):
        floor, ch = bps._elect_floor(probs, "Down", solved, ch, portal_ok=False, now=t + i)
    assert floor == "Down"
    # ... a lead held for FLOOR_NO_PORTAL_S does
    floor, ch = bps._elect_floor(probs, "Down", solved, ch, portal_ok=False, now=t + bps.FLOOR_NO_PORTAL_S + 1)
    assert floor == "Up"
    # a small lead away from the stairs never switches, however long
    ch = None
    for i in range(0, 600, 10):
        floor, ch = bps._elect_floor({"Down": 0.42, "Up": 0.58}, "Down", solved, ch, portal_ok=False, now=t + i)
    assert floor == "Down"


def test_truth_marks_fit_tracker_corrections_and_slab():
    from bps import truth
    rng = random.Random(11)
    lay = _layout()
    bias = {k: rng.uniform(0.7, 1.4) for d in RECV.values() for k in d}
    slab = 1.6
    marks = []
    spots = [("Down", 10, 12), ("Down", 40, 25), ("Down", 60, 10), ("Up", 15, 20), ("Up", 45, 12), ("Up", 62, 28)]
    for fl, u, v in spots:
        z, ox, oy, sc = FLOORS[fl]
        tx = _world(fl, u, v, lay["tracker_height"])
        m = truth.new_mark("e", fl, ox + u * FT * sc, oy + v * FT * sc, sc, now=0)
        for _ in range(8):
            raw = {}
            for f in lay["floor"]:
                for r in f["receivers"]:
                    uu, vv = RECV[f["name"]][r["entity_id"]]
                    d = math.dist(tx, _world(f["name"], uu, vv, r["height"]))
                    d *= (slab if f["name"] != fl else 1.0) / bias[r["entity_id"]] * math.exp(rng.gauss(0, 0.08))
                    raw[r["entity_id"]] = d
            truth.add_cycle(m, fl, None, None, None, {}, 1.0, raw)
        marks.append(m)
    fit = truth.fit_corrections(marks, lay, cal_mod.mount_height, cal_mod._floor_stack, lay["tracker_height"])
    assert fit["marks"] == 6
    for k, b in bias.items():
        assert fit["receivers"][k] == pytest.approx(b, rel=0.2)
    assert fit["slab_factor"] == pytest.approx(slab, rel=0.15)
    assert fit["error_factor_after"] < fit["error_factor_before"]
    with pytest.raises(ValueError):
        truth.fit_corrections(marks[:2], lay, cal_mod.mount_height, cal_mod._floor_stack, 1.0)


def test_confine_to_zones_marks_down_a_fix_off_the_floor():
    """An upper floor's zones are all it has: a fix over the garden is marked down by how far."""
    from shapely.geometry import Polygon
    from custom_components.bps import _confine_factor, CONFINE_SCALE_M
    house = [Polygon([(0, 0), (100, 0), (100, 50), (0, 50)])]          # 10 px per metre
    assert _confine_factor(house, (50, 25), 10) == 1.0
    assert _confine_factor(house, (100, 25), 10) == 1.0                 # on the wall
    two_m = _confine_factor(house, (120, 25), 10)
    assert abs(two_m - math.exp(-2 / CONFINE_SCALE_M)) < 1e-9
    assert _confine_factor(house, (150, 25), 10) < two_m < _confine_factor(house, (105, 25), 10)
