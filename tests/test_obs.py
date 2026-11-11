import numpy as np
import pytest

from worldsense.baselines import make
from worldsense.field import BLUE, RED, SITES
from worldsense.match import Match
from worldsense.obs import MIRROR, OBS_DIM, encode, encode_mask, to_real
from worldsense.pilot import N_MACROS, PLACE_BLOCK
from worldsense.sim import Sim


def test_mirror_matches_geometry():
    for i, j in enumerate(MIRROR):
        a, b = SITES[i], SITES[j]
        assert (a.x, a.y, a.level) == (-b.x, b.y, b.level)
        assert a.owner == (None if b.owner is None else 1 - b.owner)


def test_action_mapping():
    assert [to_real(RED, m) for m in range(N_MACROS)] == list(range(N_MACROS))
    assert sorted(to_real(BLUE, m) for m in range(N_MACROS)) == list(range(N_MACROS))
    assert to_real(BLUE, PLACE_BLOCK + 0) == PLACE_BLOCK + 2


def test_both_teams_see_a_mirrored_game_identically():
    # 同一个确定性策略镜像对战，双方每次决策时看到的观测应完全相同
    m = Match(seed=0)
    pol = make("home")
    seen = {RED: [], BLUE: []}
    while not m.sim.done and m.sim.t < 25:
        for t in m.pending():
            seen[t].append((encode(m.sim, t), encode_mask(m.sim, t)))
            m.assign(t, pol(m.sim, t))
        m.run()
    assert len(seen[RED]) == len(seen[BLUE]) > 5
    for (o1, k1), (o2, k2) in zip(seen[RED], seen[BLUE]):
        assert o1.shape == (OBS_DIM,)
        np.testing.assert_allclose(o1, o2, atol=1e-6)
        assert (k1 == k2).all()


def test_perf_is_observed_from_own_view():
    sim = Sim(seed=0, perf=(1.0, 1.3))
    red, blue = encode(sim, RED), encode(sim, BLUE)
    assert red[8] == 0 and red[16] == pytest.approx(1.0)
    assert blue[8] == pytest.approx(1.0) and blue[16] == 0
