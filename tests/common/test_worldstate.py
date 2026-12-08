from common.rules import N_TOWER_STATES, TOWER_STATES, tower_state_index
from common.worldstate import Holding, WorldState
from common.config import Config
from common.field import RED, BLUE

def test_tower_states_are_the_15_legal_ones():
    assert N_TOWER_STATES == len(set(TOWER_STATES)) == 15
    assert TOWER_STATES[0] == ((), None)
    for blocks, top in TOWER_STATES:
        assert top is None or len(blocks) == 2
        assert tower_state_index(blocks, top) == TOWER_STATES.index((blocks, top))

def test_initial_world_state():
    ws = WorldState.initial(RED, Config(), -1300.0, 2500.0, 0.0)
    assert len(ws.towers) == 10
    assert all(tb.probs[0] == 1 and tb.last_seen is None for tb in ws.towers)
    assert ws.towers[0].p_open() == 1 and ws.towers[0].p_ready_for_top() == 0
    assert ws.opponent.last_seen is None and abs(ws.opponent.intent.sum() - 1) < 1e-9
    assert ws.pedestal.tolist() == [1, 0, 0]
    assert ws.opponent.holding.blocks.tolist() == [1, 0, 0] and ws.opponent.holding.top == 0

def test_holding_known():
    h = Holding.known(1, True, False)
    assert h.blocks.tolist() == [0, 1, 0] and h.top == 1 and h.stone == 0

def test_initial_arrays_not_shared_and_p_top():
    ws = WorldState.initial(BLUE, Config(), 0.0, 0.0, 0.0)
    ws.towers[4].probs[:] = 0
    assert ws.towers[3].probs[0] == 1
    tb = ws.towers[0]
    tb.probs[:] = 0
    tb.probs[tower_state_index((0, 1), RED)] = 1
    assert tb.p_top(RED) == 1 and tb.p_top(BLUE) == 0


def test_intent_index_order():
    from common.field import SITES
    from common.worldstate import INTENT_KINDS, INTENT_OTHERS, N_INTENTS, intent_index
    idx = [intent_index(k, i) for k in INTENT_KINDS for i in range(len(SITES))] + [intent_index(o) for o in INTENT_OTHERS]
    assert idx == list(range(N_INTENTS)) and N_INTENTS == 35
    assert intent_index("place_top", 4) == len(SITES) + 4 and intent_index("other") == N_INTENTS - 1
