"""Arm clearance: arms that come inside the body outline swing out, others are left alone."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import arm_clearance as ac

V = np.array


def _proxy(chest_radius=0.15):
    return ac.Proxy(
        body={"chest": chest_radius, "head": 0.1},
        arms={"Left": {"upper": "uarm", "fore": "farm", "hand": "hand",
                       "radius": {"uarm": 0.04, "farm": 0.035, "hand": 0.03}}},
        side_shoulder={"Left": None, "Right": None},
        margin=0.01,
    )


def _segments(elbow, wrist, tip):
    return {
        "chest": (V([0.0, 0, 1.2]), V([0.0, 0, 1.45])),
        "head": (V([0.0, 0, 1.55]), V([0.0, 0, 1.75])),
        "uarm": (V([0.2, 0, 1.45]), V(elbow)),
        "farm": (V(elbow), V(wrist)),
        "hand": (V(wrist), V(tip)),
    }


def _clearance(seg, proxy):
    """Smallest gap between any arm test point and the body, minus the required gap."""
    arm = proxy.arms["Left"]
    gaps = []
    for p, r in ac._test_points(seg, arm):
        for bone, rb in proxy.body.items():
            d, _ = ac.point_segment(p, *seg[bone])
            gaps.append(d - (rb + r + proxy.margin))
    return min(gaps)


def _swing_segments(seg, proxy, swing):
    pivot = seg["uarm"][0]
    moved = dict(seg)
    for bone in ("uarm", "farm", "hand"):
        moved[bone] = tuple(pivot + swing @ (q - pivot) for q in seg[bone])
    return moved


def test_point_segment_clamps_to_the_ends():
    d, c = ac.point_segment(V([2.0, 1, 0]), V([0.0, 0, 0]), V([1.0, 0, 0]))
    assert np.allclose(c, [1, 0, 0]) and d == pytest.approx(np.sqrt(2))


def test_a_forearm_through_the_chest_is_swung_clear():
    """The knight's punch: the forearm cuts across the chest plate."""
    proxy = _proxy()
    seg = _segments(elbow=[0.25, 0.15, 1.3], wrist=[0.02, 0.1, 1.3], tip=[-0.05, 0.12, 1.3])
    assert _clearance(seg, proxy) < 0
    swing = ac.arm_swing(seg, proxy, "Left")
    assert _clearance(_swing_segments(seg, proxy, swing), proxy) > -1e-3


def test_a_hand_in_the_face_is_swung_clear():
    proxy = _proxy()
    seg = _segments(elbow=[0.3, 0.15, 1.45], wrist=[0.08, 0.12, 1.62], tip=[0.02, 0.1, 1.66])
    assert _clearance(seg, proxy) < 0
    swing = ac.arm_swing(seg, proxy, "Left")
    assert _clearance(_swing_segments(seg, proxy, swing), proxy) > -1e-3


def test_an_arm_already_clear_is_left_alone():
    proxy = _proxy()
    seg = _segments(elbow=[0.45, 0, 1.45], wrist=[0.7, 0, 1.45], tip=[0.8, 0, 1.45])
    assert np.allclose(ac.arm_swing(seg, proxy, "Left"), np.eye(3))


def test_skin_radii_ignore_a_few_stray_vertices():
    rng = np.random.default_rng(0)
    angle = rng.uniform(0, 2 * np.pi, 200)
    ring = np.c_[0.1 * np.cos(angle), 0.1 * np.sin(angle), rng.uniform(0, 1, 200)]
    points = np.r_[ring, [[2.0, 0, 0.5]]]  # one stray vertex far out
    radii = ac.skin_radii(points, ["bone"] * len(points), {"bone": (V([0.0, 0, 0]), V([0.0, 0, 1]))},
                          ["bone"], 85)
    assert radii["bone"] == pytest.approx(0.1, abs=1e-6)


def test_build_proxy_finds_body_and_arm_bones_by_role():
    mapping = {"b0": "Hips", "b1": "Chest", "b2": "Head", "b3": "LeftArm", "b4": "LeftForeArm",
               "b5": "LeftHand", "b6": "LeftShoulder", "b7": "LeftLeg"}
    segments = {b: (V([0.0, 0, i]), V([0.0, 0, i + 0.5])) for i, b in enumerate(mapping)}
    points = np.array([[0.05, 0, i + 0.2] for i in range(len(mapping))])
    proxy = ac.build_proxy(mapping, points, list(mapping), segments, height=1.8)
    # torso, neck, head and shoulders only: hanging hands rest beside the hips and thighs,
    # and wide trousers there pushed every hanging arm outward (the bald sensei, 2026-10-06)
    assert set(proxy.body) == {"b1", "b2", "b6"}
    assert proxy.arms["Left"]["fore"] == "b4" and "Right" not in proxy.arms
    assert proxy.side_shoulder["Left"] == "b6"
    assert proxy.margin == pytest.approx(0.018)


def test_smoothing_eases_in_and_never_shrinks_a_needed_swing():
    swing = ac._exp(V([0, 0, 0.4]))
    swings = [np.eye(3)] * 5 + [swing] + [np.eye(3)] * 5
    out = ac.smooth_swings(swings, radius=3)
    angles = [np.linalg.norm(ac._log(s)) for s in out]
    assert angles[5] == pytest.approx(0.4)
    assert 0 < angles[3] < angles[4] < 0.4  # eases in
    assert angles[0] == pytest.approx(0)


def test_log_and_exp_round_trip():
    v = V([0.3, -0.2, 0.5])
    assert np.allclose(ac._log(ac._exp(v)), v)


def test_swing_degrees_reads_the_turn_of_a_rotation():
    assert ac.swing_degrees(np.eye(3)) == 0.0
    c, s_ = np.cos(np.radians(30)), np.sin(np.radians(30))
    turn = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
    assert round(ac.swing_degrees(turn), 6) == 30.0


def test_hair_or_a_helmet_does_not_widen_the_head_past_the_torso():
    """Spiky hair made a fighter's head 1.5x a plain head, so guard fists by the chin were
    flung out beside it, hands up as if held at gunpoint (2026-10-07). The head counts as
    no wider than the torso (plus a little); a plain head is left alone."""
    capped = ac.limit_head({"spine": 0.08, "chest": 0.083, "head": 0.137, "neck": 0.05},
                           head_bones={"head"}, torso_bones={"spine", "chest"})
    assert capped["head"] == pytest.approx(0.083 * ac.HEAD_TO_TORSO)
    assert capped["chest"] == 0.083 and capped["neck"] == 0.05
    plain = {"spine": 0.075, "chest": 0.089, "head": 0.09}
    assert ac.limit_head(plain, head_bones={"head"}, torso_bones={"spine", "chest"}) == plain


def test_a_body_is_never_thicker_than_the_gap_its_rest_arms_leave():
    """A short, wide build (a frog in a cape, 2026-12-05) measured a torso so thick its own
    shoulders sat inside it, and every walk flung the arms out like wings. The character
    was built with its arms clear of its body, so the body is no thicker than that gap."""
    mapping = {"b1": "Chest", "b3": "LeftArm", "b4": "LeftForeArm", "b5": "LeftHand"}
    segments = {"b1": (V([0.0, 0, 1.2]), V([0.0, 0, 1.45])),
                "b3": (V([0.2, 0, 1.45]), V([0.3, 0, 1.2])),
                "b4": (V([0.3, 0, 1.2]), V([0.35, 0, 1.0])),
                "b5": (V([0.35, 0, 1.0]), V([0.37, 0, 0.9]))}
    # a cape owned by the chest: its vertices hang 0.4 out, far past the arm
    cape = [[0.4 * np.cos(a), 0.4 * np.sin(a), 1.3] for a in np.linspace(0, 2 * np.pi, 40)]
    arm = [[0.3, 0.03, 1.2], [0.33, 0.03, 1.1], [0.36, 0.03, 0.95]]
    points = np.array(cape + arm)
    owners = ["b1"] * len(cape) + ["b3", "b4", "b5"]
    proxy = ac.build_proxy(mapping, points, owners, segments, height=1.8)
    seg = {"chest": segments["b1"], "uarm": segments["b3"], "farm": segments["b4"], "hand": segments["b5"]}
    renamed = ac.Proxy(body={"chest": proxy.body["b1"]},
                       arms={"Left": {"upper": "uarm", "fore": "farm", "hand": "hand",
                                      "radius": {"uarm": proxy.arms["Left"]["radius"]["b3"],
                                                 "farm": proxy.arms["Left"]["radius"]["b4"],
                                                 "hand": proxy.arms["Left"]["radius"]["b5"]}}},
                       side_shoulder={"Left": None, "Right": None}, margin=proxy.margin)
    assert proxy.body["b1"] < 0.4
    assert _clearance(seg, renamed) >= -1e-9
    assert ac.swing_degrees(ac.arm_swing(seg, renamed, "Left")) == pytest.approx(0.0, abs=1e-6)


def test_a_slim_body_keeps_its_measured_thickness():
    """The cap only ever trims: a torso already clear of its rest arms is left as measured."""
    mapping = {"b1": "Chest", "b3": "LeftArm", "b4": "LeftForeArm", "b5": "LeftHand"}
    segments = {"b1": (V([0.0, 0, 1.2]), V([0.0, 0, 1.45])),
                "b3": (V([0.2, 0, 1.45]), V([0.45, 0, 1.3])),
                "b4": (V([0.45, 0, 1.3]), V([0.6, 0, 1.1])),
                "b5": (V([0.6, 0, 1.1]), V([0.65, 0, 1.0]))}
    torso = [[0.12 * np.cos(a), 0.12 * np.sin(a), 1.3] for a in np.linspace(0, 2 * np.pi, 40)]
    points = np.array(torso + [[0.45, 0.03, 1.3], [0.5, 0.03, 1.2], [0.62, 0.03, 1.05]])
    owners = ["b1"] * len(torso) + ["b3", "b4", "b5"]
    proxy = ac.build_proxy(mapping, points, owners, segments, height=1.8)
    assert proxy.body["b1"] == pytest.approx(0.12, abs=1e-6)
