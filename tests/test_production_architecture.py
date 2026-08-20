import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CANONICAL_RUNNERS = (
    "run_harbut_width_sweep.py",
    "run_harbut_depth_case.py",
    "run_harbut_three_blob.py",
    "run_fwi_width_sweep.py",
    "run_fwi_depth_case.py",
    "run_fwi_three_blob.py",
)


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_canonical_runners_do_not_import_executable_runners_or_pogo():
    for filename in CANONICAL_RUNNERS:
        modules = imported_modules(ROOT / "scripts" / filename)
        assert not any(module.startswith("run_") for module in modules), filename
        assert not any("pogo" in module.lower() for module in modules), filename


def test_figure_script_has_only_publication_data_dependencies():
    modules = imported_modules(ROOT / "scripts" / "make_paper_figures.py")
    forbidden = ("harbut", "acoustic_fwi", "eikonal", "pogo")
    assert not any(
        module == name or module.startswith(name + ".")
        for module in modules
        for name in forbidden
    )
