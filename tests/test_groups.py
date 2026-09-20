"""Task organisation used to roll the map up from shooters to sections and platoons."""
from sim.units import COMPANY, INF, TANK


def members(level, hostile=False):
    return [idx for _, _, _, idx in COMPANY.groups(level, hostile=hostile)]


def test_every_shooter_appears_exactly_once_at_each_level():
    for hostile, n in ((False, COMPANY.nb), (True, COMPANY.nr)):
        for level in ("shooter", "section", "platoon"):
            seen = [i for idx in members(level, hostile) for i in idx]
            assert sorted(seen) == list(range(n)), (level, hostile)


def test_a_group_never_mixes_types():
    for level in ("section", "platoon"):
        for _, btype, _, idx in COMPANY.groups(level):
            assert {COMPANY.btype[i] for i in idx} == {btype}


def test_sections_are_pairs_and_platoons_gather_a_type():
    sections = dict((label, idx) for label, _, _, idx in COMPANY.groups("section"))
    assert sections["A/1"] == [0, 1] and sections["A/2"] == [2, 3]     # four tanks, two sections
    assert all(len(idx) <= 2 for idx in sections.values())

    platoons = {label: (btype, idx) for label, btype, _, idx in COMPANY.groups("platoon")}
    assert platoons["A"] == (TANK, [0, 1, 2, 3])
    assert platoons["1"] == (INF, [4, 5, 6, 7, 8, 9])


def test_echelon_matches_group_size():
    for label, _, echelon, idx in COMPANY.groups("platoon"):
        assert echelon == ("platoon" if len(idx) > 2 else "section"), label
    for _, _, echelon, _ in COMPANY.groups("shooter"):
        assert echelon == "team"
