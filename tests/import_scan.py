"""AST helpers shared by the import-rule tests (layering, simulator confinement).

Imports inside ``if TYPE_CHECKING:`` blocks are not runtime imports and are
skipped; imports nested in functions or classes are included.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "neuroseq"


def public_python_files(root: Path) -> Iterator[Path]:
    """Python files owned by NeuroSeq, excluding ignored private repositories."""
    private = SRC / "substrates" / "private"
    return (path for path in root.rglob("*.py") if not path.is_relative_to(private))


def is_type_checking(node: ast.If) -> bool:
    test: ast.expr = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def runtime_imports(tree: ast.AST) -> list[tuple[int, str]]:
    """``(line, module)`` for every runtime import in ``tree``.

    ``from a import b`` yields both ``a`` and ``a.b`` (``b`` may be a module).
    """
    found: list[tuple[int, str]] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, ast.If) and is_type_checking(node):
            for statement in node.orelse:
                visit(statement)
            return
        if isinstance(node, ast.Import):
            found.extend((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.lineno, node.module))
            found.extend(
                (node.lineno, f"{node.module}.{alias.name}") for alias in node.names
            )
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


def module_runtime_imports(path: Path) -> list[tuple[int, str]]:
    """Runtime imports of the Python file at ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return runtime_imports(tree)
