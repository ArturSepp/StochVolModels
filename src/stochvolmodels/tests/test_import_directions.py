"""Check imports in the installed library without executing the modules under test."""

import ast
import sys
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest

from stochvolmodels import architecture as policy

PACKAGE = Path(policy.__file__).parent
LOCATIONS = {
    ".".join(path.relative_to(PACKAGE).with_suffix("").parts): path
    for path in PACKAGE.rglob("*.py")
    if path.relative_to(PACKAGE).parts[0] != "tests"
}


class Imports(ast.NodeVisitor):
    """Collect (line, target, scope) including guarded, relative and lazy imports."""

    def __init__(self, source):
        self.package = ("stochvolmodels." + source).rpartition(".")[0]
        self.scope = ()
        self.deferred = False
        self.imports = []

    def record(self, node, target):
        name = resolve_name(target, self.package)
        self.imports.append((node.lineno, name, ".".join(self.scope), self.deferred))

    def visit_Import(self, node):
        for alias in node.names:
            self.record(node, alias.name)

    def visit_ImportFrom(self, node):
        base = resolve_name("." * node.level + (node.module or ""), self.package)
        for alias in node.names:
            name = f"{base}.{alias.name}"
            module = name.removeprefix("stochvolmodels.")
            if base == "stochvolmodels" or module in LOCATIONS or module + ".__init__" in LOCATIONS:
                self.record(node, name)
            else:
                self.record(node, base)

    def visit_ClassDef(self, node):
        self.scope += (node.name,)
        self.generic_visit(node)
        self.scope = self.scope[:-1]

    def visit_FunctionDef(self, node):
        # Defaults and decorators run while the enclosing module or class is defined.
        for expr in [*node.decorator_list, node.args]:
            self.visit(expr)
        if node.returns is not None:
            self.visit(node.returns)
        saved = self.deferred
        self.deferred = True
        self.scope += (node.name,)
        for statement in node.body:
            self.visit(statement)
        self.scope = self.scope[:-1]
        self.deferred = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_If(self, node):
        saved = self.deferred
        self.visit(node.test)
        if ast.unparse(node.test) in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            self.deferred = True
        for statement in node.body:
            self.visit(statement)
        self.deferred = saved
        for statement in node.orelse:
            self.visit(statement)

    def visit_Call(self, node):
        func = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if func in {"import_module", "_import_module", "__import__"}:
            if node.args and isinstance(node.args[0], ast.Constant):
                self.record(node, node.args[0].value)
        self.generic_visit(node)

    def visit_Assign(self, node):
        # The package initializers use these maps to implement __getattr__.
        names = [target.id for target in node.targets if isinstance(target, ast.Name)]
        if isinstance(node.value, ast.Dict) and any(
            name.endswith("_EXPORTS") or name in {"_MODULES", "_LAZY_MODULES"} for name in names
        ):
            saved = self.deferred
            self.deferred = True
            for value in node.value.values:
                target = value.elts[0] if isinstance(value, ast.Tuple) else value
                if isinstance(target, ast.Constant) and isinstance(target.value, str):
                    self.record(target, target.value)
            self.deferred = saved
        self.generic_visit(node)


def _check(source, text, used):
    """Report violations with their locations and retain only necessary exceptions."""
    layer = source.split(".")[0]
    if layer not in policy.LAYERS:
        return [f"{source}: unknown layer {layer}"]
    visitor = Imports(source)
    visitor.visit(ast.parse(text, filename=source))
    errors = []
    for line, name, scope, deferred in visitor.imports:
        top = name.split(".")[0]
        if top in sys.stdlib_module_names:
            continue
        if top == "stochvolmodels":
            target = name.removeprefix("stochvolmodels.")
            dest = target.split(".")[0]
            adapter = target == "data.fetch_option_chain" or target.startswith("fitters.adapters")
            research = source.startswith("fitters.adapters.") or source == "data.fetch_option_chain"
            if adapter and not research:
                errors.append(f"{source}:{line} -> {name} (research adapter)")
                continue
            if dest not in policy.LAYERS:
                errors.append(f"{source}:{line} -> {name} (unknown layer)")
                continue
            if dest == layer or dest in policy.ALLOWED_EDGES[layer]:
                continue
            if layer == "__init__" and deferred:
                continue
            if deferred and policy.FACADE_EXCEPTIONS.get(f"{source}.{scope}") == dest:
                continue
        else:
            target = top
            if top in policy.EXTERNAL_ALLOWANCES[layer]:
                continue
            if top in policy.MODULE_IMPORTS.get(source, ()):
                continue
            if deferred and top in policy.LAZY_IMPORTS.get(source, ()):
                continue
            if top in policy.LAYERS:
                errors.append(f"{source}:{line} -> {name} (unqualified package import)")
                continue
        if target in policy.STAGING_EXCEPTIONS.get(source, ()) or (
            deferred and target in policy.LAZY_STAGING_EXCEPTIONS.get(source, ())
        ):
            used.add((source, target))
        else:
            errors.append(f"{source}:{line} -> {name}")
    return errors


def test_import_directions():
    """Every production module follows the graph, including package initializers."""
    assert policy.LAYERS == policy.EXTERNAL_ALLOWANCES.keys()
    assert set(TopologicalSorter(policy.ALLOWED_EDGES).static_order()) == policy.LAYERS
    used = set()
    errors = []
    for module, path in sorted(LOCATIONS.items()):
        errors.extend(_check(module, path.read_text(encoding="utf-8-sig"), used))
    expected = {
        (source, target)
        for entries in (policy.STAGING_EXCEPTIONS, policy.LAZY_STAGING_EXCEPTIONS)
        for source, targets in entries.items()
        for target in targets
    }
    errors.extend(f"obsolete exception: {s} -> {t}" for s, t in sorted(expected - used))
    assert not errors, "\n" + "\n".join(errors)


@pytest.mark.parametrize(("source", "text"), [
    ("models.new", "import numpy, stochvolmodels.pricers as p"),
    ("models.nested.new", "from ... import valuation"),
    ("pde_solvers.new", "from stochvolmodels.models import PathModel"),
    ("utils.new", "if TYPE_CHECKING:\n    import pandas"),
    ("utils.funcs", "from stochvolmodels import pandas"),
    ("products.new", "def price():\n    from ..pricers import model_pricer"),
    ("models.__init__", "_EXPORTS = {'p': 'stochvolmodels.pricers'}"),
    ("__init__", "from .fitters.adapters import oca"),
    ("__init__", "_LAZY_MODULES = {'quotes': 'stochvolmodels.data.fetch_option_chain'}"),
    ("data.__init__", "from . import fetch_option_chain"),
    ("local_path", "import yaml"),
    ("fitters.adapters.oca", "import option_chain_analytics"),
    ("fitters.lsv_projection", "from ..pricers.logsv_pde_pricer import LogSvPdePricer"),
    ("pricers.model_pricer", "from stochvolmodels import calibration"),
    ("pricers.model_pricer", "def model_mc_price_chain():\n    from .. import valuation"),
    ("models.new", "import_module('stochvolmodels.pricers')"),
    ("new_layer.model", ""),
])
def test_forbidden_imports(source, text):
    """New modules, aliases and local imports must not bypass the policy."""
    assert _check(source, text, set())


@pytest.mark.parametrize(("method", "target"), [
    ("model_mc_price_chain", "valuation"),
    ("calibrate_model_params_to_chain", "calibration"),
])
def test_facade_scope(method, target):
    """Only the named method may defer an import of its specified layer."""
    text = f"class ModelPricer:\n    def {method}(self):\n        from .. import {target}"
    assert not _check("pricers.model_pricer", text, set())
    assert _check("pricers.model_pricer", text.replace(method, "unrelated"), set())
