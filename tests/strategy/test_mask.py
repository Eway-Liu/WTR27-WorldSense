import numpy as np
import pytest

from common.config import Config
from common.field import BLUE, RED, SITES
from common.rules import tower_state_index
from common.worldstate import Holding, WorldState
from strategy.actions import (DISCARD_BLOCK, FLIP_TOP, N_MACROS, PICK_BLOCK, PICK_STONE, PICK_TOP, PLACE_BLOCK,
                              PLACE_STONE, PLACE_TOP, RETURN_BLOCK, RETURN_TOP, WAIT)
from strategy.mask import THETA_ABORT, THETA_SELECT, feasibility, mask, premise_failed

CFG = Config()


def ws_with(**kw):
    ws = WorldState.initial(RED, CFG, -1300.0, 2500.0, 0.0)
    if "holding" in kw:
        ws.me.holding = kw.pop("holding")
    for k, v in kw.items():
        setattr(ws, k, v)
    return ws


def set_tower(ws, i, state):
    ws.towers[i].probs[:] = 0
    ws.towers[i].probs[state] = 1


def test_place_block_needs_block_in_hand_and_open_tower():
    ws = ws_with(holding=Holding.known(1, False, False))
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == 1
    set_tower(ws, 4, tower_state_index((BLUE, BLUE), None))
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == 0
    assert premise_failed(ws, PLACE_BLOCK + 4, CFG)


def test_probabilities_multiply():
    ws = ws_with(holding=Holding(np.array([0.5, 0.5, 0.0]), 0.0, 0.0))
    ws.towers[4].probs[:] = 0
    ws.towers[4].probs[0] = 0.4
    ws.towers[4].probs[tower_state_index((BLUE, BLUE), None)] = 0.6
    assert feasibility(ws, PLACE_BLOCK + 4, CFG) == pytest.approx(0.5 * 0.4)


def test_hysteresis_between_select_and_abort():
    ws = ws_with(holding=Holding(np.array([0.92, 0.08, 0.0]), 0.0, 0.0))
    m = PLACE_BLOCK + 4
    assert not mask(ws, CFG)[m] and not premise_failed(ws, m, CFG)   # 0.08 介于两阈值之间
    assert THETA_ABORT < 0.08 < THETA_SELECT


def test_opponent_exclusive_site_is_never_feasible():
    opp_site = next(s.id for s in SITES if s.owner == BLUE)
    ws = ws_with(holding=Holding.known(1, False, False))
    assert feasibility(ws, PLACE_BLOCK + opp_site, CFG) == 0
    ws = ws_with(holding=Holding.known(0, True, False))
    set_tower(ws, opp_site, tower_state_index((RED, RED), None))
    assert feasibility(ws, PLACE_TOP + opp_site, CFG) == 0


def test_discard_and_return():
    ws = ws_with(holding=Holding.known(1, True, False))
    assert feasibility(ws, DISCARD_BLOCK, CFG) == 1
    ws.supply.blocks, ws.supply.tops = CFG.transfer_capacity - 1, 0
    assert feasibility(ws, RETURN_TOP, CFG) == 1


def test_return_masked_when_transfer_full():
    ws = ws_with(holding=Holding.known(1, False, False))
    ws.supply.blocks, ws.supply.tops = CFG.transfer_capacity, 0
    assert not mask(ws, CFG)[RETURN_BLOCK]


def test_flip_needs_room():
    ws = ws_with(holding=Holding.known(2, False, False))
    set_tower(ws, 4, tower_state_index((RED, RED), BLUE))
    assert feasibility(ws, FLIP_TOP + 4, CFG) == 0
    ws.me.holding = Holding.known(0, False, False)
    assert feasibility(ws, FLIP_TOP + 4, CFG) == 1


def test_place_top_and_picks_and_stone():
    ws = ws_with(holding=Holding.known(0, True, False))
    set_tower(ws, 4, tower_state_index((RED, RED), None))
    assert feasibility(ws, PLACE_TOP + 4, CFG) == 1
    assert feasibility(ws, PICK_TOP, CFG) == 0          # 已有塔顶
    ws = ws_with()
    assert feasibility(ws, PICK_BLOCK, CFG) == 0         # 传递区无料
    ws.supply.blocks, ws.supply.tops, ws.supply.stone_ready = 2.0, 1.0, 1.0
    assert feasibility(ws, PICK_BLOCK, CFG) == 1
    assert feasibility(ws, PICK_TOP, CFG) == 1
    assert feasibility(ws, PICK_STONE, CFG) == 1
    ws.me.holding = Holding.known(0, False, True)
    assert feasibility(ws, PLACE_STONE, CFG) == 1
    ws.pedestal = np.array([0.0, 1.0, 0.0])
    assert feasibility(ws, PLACE_STONE, CFG) == 0


def test_wait_always_and_mask_shape():
    ws = ws_with()
    assert feasibility(ws, WAIT, CFG) == 1
    m = mask(ws, CFG)
    assert m.shape == (N_MACROS,) and m.dtype == bool and m[WAIT]


def test_opponent_exclusive_site_blocks_flip():
    opp_site = next(s.id for s in SITES if s.owner == BLUE)
    ws = ws_with(holding=Holding.known(0, False, False))
    set_tower(ws, opp_site, tower_state_index((RED, RED), BLUE))
    assert feasibility(ws, FLIP_TOP + opp_site, CFG) == 0


def test_running_macro_keeps_hysteresis_band_in_mask():
    from common.worldstate import MacroStatus
    ws = ws_with(holding=Holding(np.array([0.93, 0.07, 0.0]), 0.0, 0.0))
    a, b = PLACE_BLOCK + 4, PLACE_BLOCK + 5
    assert not mask(ws, CFG)[a] and not mask(ws, CFG)[b]
    ws.me.current = MacroStatus(a, 0, "running", 0.0, None)
    assert mask(ws, CFG)[a] and not mask(ws, CFG)[b]
    ws.me.current = MacroStatus(a, 0, "ok", 0.0, 1.0)
    assert not mask(ws, CFG)[a]
    ws.me.holding = Holding(np.array([0.96, 0.04, 0.0]), 0.0, 0.0)
    ws.me.current = MacroStatus(a, 0, "running", 0.0, None)
    assert not mask(ws, CFG)[a]
