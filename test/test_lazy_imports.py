"""PEP 810 lazy imports (Python 3.15+): dead code, SKY-CIRC, SKY-L048, cleanup."""

import ast
import json
import sys
import textwrap

import pytest

from skylos.analyzer import analyze

pytestmark = pytest.mark.skipif(
    sys.version_info < (3, 15), reason="lazy imports need Python 3.15"
)


def _write(root, files):
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(  # skylos: ignore[SKY-D324] pytest-owned temporary fixture path
            textwrap.dedent(content), encoding="utf-8"
        )


def _scan(root, files, **options):
    _write(root, files)
    return json.loads(analyze(str(root), grep_verify=False, **options))


def _unused_imports(result):
    return {item["name"] for item in result["unused_imports"]}


# Dead code


def test_unread_lazy_import_of_effect_module_is_unused(tmp_path):
    result = _scan(tmp_path, {"app.py": "lazy import readline\n"})

    assert "readline" in _unused_imports(result)


def test_unread_eager_import_of_effect_module_is_kept(tmp_path):
    result = _scan(tmp_path, {"app.py": "import readline\n"})

    assert "readline" not in _unused_imports(result)


def test_lazy_modules_entry_makes_effect_import_unused(tmp_path):
    result = _scan(
        tmp_path,
        {"app.py": '__lazy_modules__ = ["readline"]\nimport readline\n'},
    )

    assert "readline" in _unused_imports(result)


def test_computed_lazy_modules_leaves_imports_eager(tmp_path):
    result = _scan(
        tmp_path,
        {"app.py": 'NAMES = ["readline"]\n__lazy_modules__ = NAMES\nimport readline\n'},
    )

    assert "readline" not in _unused_imports(result)


def test_unread_function_local_effect_import_is_kept(tmp_path):
    source = """
    def interactive():
        import readline
    """
    result = _scan(tmp_path, {"app.py": source})

    assert "readline" not in _unused_imports(result)


def test_lazy_modules_is_not_dead(tmp_path):
    result = _scan(
        tmp_path, {"app.py": '__lazy_modules__ = ["json"]\nimport json\nprint(json)\n'}
    )

    dead = [
        symbol["qualified_name"]
        for symbol in result["dead_code_evidence"]["symbols"]
        if symbol["classification"] == "likely_dead"
    ]
    assert not [name for name in dead if name.endswith("__lazy_modules__")]


# SKY-CIRC


def _cycles(result):
    return [finding["cycle"] for finding in result.get("circular_dependencies", [])]


def _cycle_project(a_body, b_body):
    return {
        "pkg/__init__.py": "",
        "pkg/a.py": a_body,
        "pkg/b.py": b_body,
    }


def test_lazy_cycle_read_only_in_functions_is_not_reported(tmp_path):
    files = _cycle_project(
        "lazy import pkg.b\n\ndef f():\n    return pkg.b.g\n",
        "lazy from pkg import a\n\ndef g():\n    return a.f\n",
    )

    assert _cycles(_scan(tmp_path, files)) == []


def test_lazy_cycle_read_at_import_time_is_reported(tmp_path):
    files = _cycle_project(
        "lazy import pkg.b\n\nVALUE = pkg.b\n",
        "lazy from pkg import a\n\nclass Holder:\n    ref = a\n",
    )

    assert _cycles(_scan(tmp_path, files)) == [["pkg.a", "pkg.b"]]


def test_lazy_edge_read_only_in_annotation_is_not_an_edge(tmp_path):
    files = _cycle_project(
        "lazy from pkg import b\n\ndef f(x: b.Thing) -> None:\n    pass\n",
        "from pkg import a\n\nVALUE = a\n",
    )

    assert _cycles(_scan(tmp_path, files)) == []


def test_lazy_modules_import_counts_as_lazy_for_cycles(tmp_path):
    files = _cycle_project(
        '__lazy_modules__ = ["pkg.b"]\nimport pkg.b\n\ndef f():\n    return pkg.b\n',
        "from pkg import a\n\nVALUE = a\n",
    )

    assert _cycles(_scan(tmp_path, files)) == []


def test_eager_cycle_is_still_reported(tmp_path):
    files = _cycle_project(
        "import pkg.b\n\ndef f():\n    return pkg.b\n",
        "from pkg import a\n\ndef g():\n    return a\n",
    )

    assert _cycles(_scan(tmp_path, files)) == [["pkg.a", "pkg.b"]]


# SKY-L048


def _l048_lines(tmp_path, source):
    result = _scan(tmp_path, {"app.py": source}, enable_quality=True)
    return sorted(
        finding["line"]
        for finding in result.get("quality", [])
        if finding["rule_id"] == "SKY-L048"
    )


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def f():\n    lazy import json\n", [2]),
        ("class C:\n    lazy import json\n", [2]),
        ("try:\n    lazy import json\nexcept ImportError:\n    pass\n", [2]),
        ("lazy from json import *\n", [1]),
        ("lazy import json\n", []),
        ("if True:\n    lazy import json\n", []),
        ("with open('x') as fh:\n    lazy import json\n", []),
    ],
    ids=["function", "class", "try", "star", "module", "if", "with"],
)
def test_lazy_import_python_rejects(tmp_path, source, expected):
    assert _l048_lines(tmp_path, source) == expected


# Cleanup


def _remove(tmp_path, source, name, line):
    from skylos.cli import remove_unused_import

    path = tmp_path / "app.py"
    _write(tmp_path, {"app.py": source})
    changed = remove_unused_import(str(path), name, line, root_path=str(tmp_path))
    return changed, path.read_text(encoding="utf-8")


def test_cleanup_drops_one_name_from_lazy_from_import(tmp_path):
    changed, text = _remove(
        tmp_path, "lazy from collections import OrderedDict, deque\n", "OrderedDict", 1
    )

    assert changed
    assert text == "lazy from collections import deque\n"


def test_cleanup_removes_whole_lazy_import(tmp_path):
    changed, text = _remove(tmp_path, "lazy import json\nimport os\n", "json", 1)

    assert changed
    assert text == "import os\n"


def test_cleanup_drops_name_from_parenthesised_lazy_import(tmp_path):
    source = "lazy from collections import (\n    OrderedDict,\n    deque,\n)\n"

    changed, text = _remove(tmp_path, source, "OrderedDict", 1)

    assert changed
    assert ast.dump(ast.parse(text)) == ast.dump(
        ast.parse("lazy from collections import deque\n")
    )


def test_cleanup_edits_lazy_import_with_line_continuation(tmp_path):
    source = "lazy from collections import OrderedDict, \\\n    deque\n"

    changed, text = _remove(tmp_path, source, "OrderedDict", 1)

    assert changed
    assert ast.dump(ast.parse(text)) == ast.dump(
        ast.parse("lazy from collections import deque\n")
    )


def test_comment_out_lazy_import(tmp_path):
    from skylos.cli import comment_out_unused_import

    path = tmp_path / "app.py"
    _write(tmp_path, {"app.py": "lazy import json\nimport os\n"})

    changed = comment_out_unused_import(str(path), "json", 1, root_path=str(tmp_path))

    assert changed
    text = path.read_text(encoding="utf-8")
    assert "# lazy import json" in text
    imported = [
        alias.name
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert imported == ["os"]


# Coupling


def test_coupling_uses_python_path_for_lazy_imports():
    from skylos.rules.quality.coupling import _needs_scope_resolution

    tree = ast.parse("lazy import json\n\nclass A:\n    pass\n")

    assert _needs_scope_resolution(tree)
