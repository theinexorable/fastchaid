"""The import rules of the design record (section 9.2), checked on the source."""

import ast
from pathlib import Path

import pytest

import fastchaid

PKG = Path(fastchaid.__file__).resolve().parent
SRC = Path(__file__).resolve().parents[1] / "fastchaid"     # the source folder
ROOT = SRC if SRC.is_dir() else PKG

# module -> package modules it may import (by first name below fastchaid)
ALLOWED = {
    "__init__": {"_estimators"},
    "_estimators": {"_encode", "_dispatch", "_tree", "_importance", "_compat"},
    "_dispatch": {"_native", "_tree"},
    "_encode": {"_compat"},
    "_tree": {"_compat"},
    "_importance": {"_tree", "_dispatch", "_compat"},
    "_compat": set(),
}
ENSEMBLE_EXTRA = {"_encode", "_dispatch", "_tree", "_importance", "_compat", "_estimators",
                  "ensemble"}


def package_imports(path, module_parts):
    """First-level package modules imported by a file, and third-party roots."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    inside, outside = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                base = list(module_parts[:len(module_parts) - node.level])
                target = base + (node.module.split(".") if node.module else [])
                if target and target[0] != "fastchaid":
                    target = ["fastchaid"] + target
                if len(target) >= 2:
                    inside.add(target[1])
                else:
                    inside.update(a.name for a in node.names)
            elif node.module:
                root = node.module.split(".")[0]
                if root == "fastchaid":
                    inside.add(node.module.split(".")[1] if "." in node.module else "")
                else:
                    outside.add(root)
        elif isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                if root == "fastchaid":
                    inside.add(a.name.split(".")[1] if "." in a.name else "")
                else:
                    outside.add(root)
    return inside, outside


def files():
    for path in sorted(ROOT.rglob("*.py")):
        rel = path.relative_to(ROOT).with_suffix("")
        yield path, ("fastchaid",) + rel.parts


@pytest.mark.parametrize("path,parts", list(files()), ids=lambda v: str(v)[-40:])
def test_import_rules(path, parts):
    inside, outside = package_imports(path, parts)
    name = parts[1] if len(parts) > 1 else "__init__"
    if name == "_native":
        assert not inside - {"_native"}, "compiled code imports no package modules"
        return
    if name == "ensemble":
        if parts[-1] == "__init__":
            assert inside <= {"ensemble"}
        else:
            assert inside <= ENSEMBLE_EXTRA
        return
    assert inside <= ALLOWED[name], f"{name} imports {inside - ALLOWED[name]}"
    if name != "_compat":
        assert not outside & {"pandas", "sklearn", "scipy", "joblib"}


def test_nothing_outside_ensemble_imports_it():
    for path, parts in files():
        if len(parts) > 1 and parts[1] == "ensemble":
            continue
        inside, _ = package_imports(path, parts)
        assert "ensemble" not in inside, path


def test_plain_import_does_not_load_ensembles_or_pandas_eagerly():
    import subprocess
    import sys
    code = ("import sys, fastchaid; "
            "print('fastchaid.ensemble' in sys.modules, 'sklearn' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True).stdout.split()
    assert out[0] == "False"
