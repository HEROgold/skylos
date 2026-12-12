"""SKY-L048: a ``lazy`` import Python refuses to compile (PEP 810)."""

from __future__ import annotations

from pathlib import Path

from skylos.rules.base import SkylosRule

_WHERE = {
    "function": "inside a function",
    "class": "inside a class body",
    "try": "inside a try/except block",
    "star": "with `import *`",
}


class LazyImportPlacementRule(SkylosRule):
    """Python 3.15 raises SyntaxError for these, so the module never imports."""

    rule_id = "SKY-L048"
    name = "Lazy import Python rejects"

    def visit_node(self, node, context):
        from skylos.analysis.lazy_imports import lazy_import_facts

        filename = context.get("filename")
        findings = [
            {
                "rule_id": self.rule_id,
                "kind": "logic",
                "severity": "HIGH",
                "type": "import",
                "name": "lazy",
                "simple_name": "lazy",
                "value": place,
                "threshold": 0,
                "message": (
                    f"Python rejects a lazy import {_WHERE[place]}, so this "
                    "module raises SyntaxError when it is imported. Move the "
                    "import to module level or drop `lazy`."
                ),
                "file": filename,
                "basename": Path(filename or "").name,
                "line": statement.lineno,
                "col": statement.col_offset,
            }
            for statement, place in lazy_import_facts(node).rejected
        ]
        return findings or None
