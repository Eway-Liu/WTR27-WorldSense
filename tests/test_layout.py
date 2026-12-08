import importlib, pathlib

def test_worldsense_package_is_gone():
    assert not (pathlib.Path(__file__).parents[1] / "worldsense").exists()

def test_new_modules_import():
    for name in ("common.field", "common.field_layout", "common.config", "common.rules",
                 "strategy.actions", "strategy.obs", "strategy.model",
                 "simulation.arena.sim", "simulation.arena.match", "simulation.arena.pilot",
                 "simulation.arena.baselines", "simulation.ui", "simulation.fonts"):
        importlib.import_module(name)

def test_rules_helpers():
    from common.config import Config
    from common.rules import next_batch, protected
    from common.field import SITES
    own = [s.id for s in SITES if s.owner is not None]
    public = [s.id for s in SITES if s.owner is None]
    assert not protected(own[:2])
    assert protected([own[0], public[0]])
    c = Config()
    assert next_batch(c, {"block": 0, "top": 0}, 0) == (2, 0, 1)
    assert next_batch(c, {"block": c.blocks_per_team, "top": c.tops_per_team}, 0) is None


def test_scene_has_no_sys_path_hack():
    src = (pathlib.Path(__file__).parents[1] / "simulation/scene/sim_field.py").read_text(encoding="utf-8")
    assert "sys.path" not in src


def test_capture_dir_stays_under_simulation():
    from simulation.tools import sim_app
    assert sim_app.CAPTURE_DIR == pathlib.Path(__file__).parents[1] / "simulation" / "captures"
