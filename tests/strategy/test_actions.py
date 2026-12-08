from common.field import RED, BLUE
from strategy.actions import (DISCARD_BLOCK, GAZE_SITE, GAZE_SELF, N_GAZES, N_MACROS, RETURN_TOP,
                              MIRROR, gaze_to_real, to_real, macro_name)
from simulation.arena.pilot import macro_of, primitive

def test_sizes():
    assert N_MACROS == 38 and N_GAZES == 17

def test_new_macros_round_trip():
    for m in range(N_MACROS):
        assert primitive(m) is None or macro_of(primitive(m)) == m
    assert macro_name(DISCARD_BLOCK) == "DISCARD_BLOCK"

def test_mirroring_is_a_permutation():
    for team in (RED, BLUE):
        assert sorted(to_real(team, m) for m in range(N_MACROS)) == list(range(N_MACROS))
        assert sorted(gaze_to_real(team, g) for g in range(N_GAZES)) == list(range(N_GAZES))
    assert gaze_to_real(BLUE, GAZE_SITE + 1) == GAZE_SITE + MIRROR[1]
    assert gaze_to_real(BLUE, GAZE_SELF) == GAZE_SELF and to_real(BLUE, RETURN_TOP) == RETURN_TOP
