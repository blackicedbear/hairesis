"""Design rule: vendor-specific code lives only in hairesis/backend/.

Checked on the syntax tree (not text), so docs and comments may mention vendors.
"""

import ast
import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "hairesis"

VENDOR_MODULES = {"bitsandbytes", "intel_extension_for_pytorch", "pynvml", "amdsmi"}
VENDOR_ATTRS = re.compile(r"^torch\.(cuda|xpu|mps|version\.hip|version\.cuda|backends\.(cuda|cudnn|mps))\b")
DEVICE_STRING = re.compile(r"^(cuda|xpu|mps|hip)(:\d+)?$")


def _dotted(node: ast.AST) -> str | None:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _docstring_nodes(tree: ast.AST) -> set[int]:
    ids = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                ids.add(id(body[0].value))
    return ids


def violations(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    docs = _docstring_nodes(tree)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in VENDOR_MODULES:
                    found.append((node.lineno, f"import {a.name}"))
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in VENDOR_MODULES:
            found.append((node.lineno, f"from {node.module} import ..."))
        elif isinstance(node, ast.Attribute):
            dotted = _dotted(node)
            if dotted and VENDOR_ATTRS.match(dotted):
                found.append((node.lineno, dotted))
            if node.attr == "cuda" and isinstance(getattr(node, "ctx", None), ast.Load) and dotted and not dotted.startswith("torch."):
                found.append((node.lineno, f".cuda() on {dotted}"))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs:
            if DEVICE_STRING.match(node.value):
                found.append((node.lineno, repr(node.value)))
    return found


def test_no_vendor_code_outside_backend():
    offenders = []
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC)
        if rel.parts[0] == "backend":
            continue
        for lineno, what in violations(path.read_text()):
            offenders.append(f"{rel}:{lineno}: {what}")
    assert not offenders, "Vendor-specific code outside hairesis/backend:\n" + "\n".join(sorted(set(offenders)))


def test_checker_catches_violations():
    bad = 'import bitsandbytes\nimport torch\nx = torch.cuda.is_available()\nd = "cuda:0"\ny = t.cuda()\n'
    assert {line for line, _ in violations(bad)} == {1, 3, 4, 5}
    ok = '"""mentions bitsandbytes and torch.cuda in a docstring"""\nimport torch\nd = torch.device(kind)\n'
    assert violations(ok) == []
