"""包依赖边界：common 只依赖标准库与 numpy；sense 只依赖 common；strategy 只依赖 common（与 torch）。

strategy 内部再分一层：WorldModel 把检测整理成 WorldState，策略（动作、掩码、观测、网络）只读 WorldState，
不直接读检测帧，也不 import WorldModel。
"""
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ALLOWED = {"common": {"common"}, "sense": {"common", "sense"}, "strategy": {"common", "strategy"}}
THIRD_PARTY = {"common": {"numpy"}, "sense": {"numpy"}, "strategy": {"numpy", "torch"}}   # 允许的第三方库
PROJECT = {"common", "sense", "strategy", "simulation"}


def imported_top_levels(path, pkg):
    """文件里所有 import 的顶层模块名；相对 import 视为本包。"""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            yield pkg if node.level else node.module.split(".")[0]


def test_package_boundaries():
    for pkg, allowed in ALLOWED.items():
        files = list((ROOT / pkg).rglob("*.py"))
        assert files, pkg
        for path in files:
            for top in imported_top_levels(path, pkg):
                if top in PROJECT:
                    assert top in allowed, f"{path} imports {top}"
                else:
                    assert top in sys.stdlib_module_names or top in THIRD_PARTY[pkg], f"{path} imports {top}"


def imported_modules(path):
    """文件里 import 的完整模块名。"""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), str(path))):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield f"strategy.{node.module}" if node.level else node.module   # 只用于 strategy 下的文件


def test_policy_reads_only_worldstate():
    for name in ("actions.py", "mask.py", "obs.py", "model.py"):
        for mod in imported_modules(ROOT / "strategy" / name):
            assert mod not in ("common.detections", "strategy.world_model"), f"strategy/{name} imports {mod}"


def test_relative_import_counts_as_own_package(tmp_path):
    f = tmp_path / "m.py"
    f.write_text("from . import a\nfrom .b import c\nimport simulation.x\nfrom common.y import z\n")
    assert list(imported_top_levels(f, "strategy")) == ["strategy", "strategy", "simulation", "common"]
