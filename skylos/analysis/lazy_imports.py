"""PEP 810 lazy imports: which imports Python defers until first read.

Python 3.15 defers an import written ``lazy import m`` / ``lazy from m import
n``, and a plain import of a module named in a literal ``__lazy_modules__``.
Such an import binds its name at once but loads the module only when the
module first reads that name. Python rejects ``lazy`` inside a function,
class or ``try`` block and on ``from m import *``; ``ast.parse`` accepts all
of these and only ``compile`` refuses them.

Older runtimes cannot parse ``lazy`` at all, so every fact is empty there.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_IMPORTS = (ast.Import, ast.ImportFrom)
_TRY = (ast.Try, ast.TryStar)


@dataclass(frozen=True)
class LazyImportFacts:
    """Deferred imports of one module and the names it reads while importing."""

    deferred: frozenset[ast.stmt] = frozenset()
    import_time_reads: frozenset[str] = frozenset()
    rejected: tuple[tuple[ast.stmt, str], ...] = field(default=())

    def loads_at_import(self, node: ast.stmt) -> bool:
        """True when importing the module also loads what ``node`` imports."""
        if node not in self.deferred:
            return True
        return any(name in self.import_time_reads for name in bound_names(node))


_EMPTY = LazyImportFacts()


def bound_names(node: ast.stmt) -> list[str]:
    """Names an import statement binds in its scope."""
    if isinstance(node, ast.Import):
        return [alias.asname or alias.name.split(".")[0] for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        return [alias.asname or alias.name for alias in node.names if alias.name != "*"]
    return []


def lazy_import_facts(tree: ast.AST | None) -> LazyImportFacts:
    """Read a module's lazy-import facts from its tree."""
    if sys.version_info < (3, 15) or not isinstance(tree, ast.Module):
        return _EMPTY
    lazy_modules = _literal_lazy_modules(tree)
    deferred: set[ast.stmt] = set()
    rejected: list[tuple[ast.stmt, str]] = []
    for node, place in _imports_with_place(tree.body, None):
        is_lazy = bool(getattr(node, "is_lazy", 0))
        star = isinstance(node, ast.ImportFrom) and any(
            alias.name == "*" for alias in node.names
        )
        if is_lazy and (place or star):
            rejected.append((node, place or "star"))
        elif place is None and not star and (is_lazy or _named_in(node, lazy_modules)):
            deferred.add(node)
    if not deferred and not rejected:
        return _EMPTY
    return LazyImportFacts(
        deferred=frozenset(deferred),
        import_time_reads=_import_time_reads(tree.body) if deferred else frozenset(),
        rejected=tuple(rejected),
    )


def _imports_with_place(
    body: Iterable[ast.stmt], place: str | None
) -> Iterator[tuple[ast.stmt, str | None]]:
    """Yield every import with the innermost block Python rejects ``lazy`` in."""
    for node in body:
        if isinstance(node, _IMPORTS):
            yield node, place
        elif isinstance(node, _FUNCTIONS):
            yield from _imports_with_place(node.body, "function")
        elif isinstance(node, ast.ClassDef):
            yield from _imports_with_place(node.body, place or "class")
        elif isinstance(node, _TRY):
            for block in (node.body, *(h.body for h in node.handlers)):
                yield from _imports_with_place(block, place or "try")
            for block in (node.orelse, node.finalbody):
                yield from _imports_with_place(block, place)
        else:
            for name in ("body", "orelse", "finalbody"):
                yield from _imports_with_place(getattr(node, name, ()), place)
            for case in getattr(node, "cases", ()):
                yield from _imports_with_place(case.body, place)


def _literal_lazy_modules(tree: ast.Module) -> frozenset[str]:
    """Module names in ``__lazy_modules__``; empty unless every write is a literal."""
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets, value = [node.target], node.value
        else:
            continue
        if not any(
            isinstance(t, ast.Name) and t.id == "__lazy_modules__" for t in targets
        ):
            continue
        if not isinstance(value, (ast.List, ast.Tuple, ast.Set)) or not all(
            isinstance(item, ast.Constant) and isinstance(item.value, str)
            for item in value.elts
        ):
            return frozenset()
        names.update(
            item.value for item in value.elts if isinstance(item, ast.Constant)
        )
    return frozenset(names)


def _named_in(node: ast.stmt, lazy_modules: frozenset[str]) -> bool:
    if not lazy_modules:
        return False
    if isinstance(node, ast.Import):
        return all(alias.name in lazy_modules for alias in node.names)
    return (
        isinstance(node, ast.ImportFrom)
        and not node.level
        and node.module in lazy_modules
    )


def _import_time_reads(body: Iterable[ast.stmt]) -> frozenset[str]:
    """Names read while the module runs: not function bodies or annotations."""
    reads: set[str] = set()
    pending: list[ast.AST] = list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, (*_FUNCTIONS, ast.Lambda)):
            pending.extend(getattr(node, "decorator_list", ()))
            pending.extend(node.args.defaults)
            pending.extend(d for d in node.args.kw_defaults if d is not None)
            continue
        if isinstance(node, ast.AnnAssign):
            if node.value is not None:
                pending.append(node.value)
            continue
        if isinstance(node, ast.TypeAlias):
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            reads.add(node.id)
        pending.extend(ast.iter_child_nodes(node))
    return frozenset(reads)
