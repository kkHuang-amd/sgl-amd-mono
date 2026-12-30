# SPDX-License-Identifier: Apache-2.0
"""Every name the persistent package takes from one of its modules is there, also where the module is handed on as an
object: kept in an attribute, passed to a function, walked over in a list. By the sources alone, nothing is imported."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MODEL = "sgl_amd_mono/deepseek_v41"
PERSISTENT = f"{MODEL}/persistent"
CHECKS = "test/kernels/deepseek_v41_persistent"
FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
NOTHING = frozenset()
# the nodes that hand a module on, and those that take a name from one
HANDS_ON = (
    ast.Import,
    ast.ImportFrom,
    ast.Assign,
    ast.AnnAssign,
    ast.NamedExpr,
    ast.For,
    ast.AsyncFor,
    ast.comprehension,
    ast.Call,
)
TAKES = (ast.Attribute, ast.ImportFrom, ast.Tuple, ast.Call)
# what a list of modules answers itself
CONTAINER = {*dir(tuple), *dir(list), *dir(dict)}


def parameters(function):
    a = function.args
    rest = [x for x in (a.vararg, a.kwarg) if x is not None]
    return [x.arg for x in (*a.posonlyargs, *a.args, *a.kwonlyargs, *rest)]


class Scope:
    """A module, class or function: its own nodes, and the modules each of its names may hold."""

    def __init__(self, source, node, parent):
        self.source, self.node, self.parent = source, node, parent
        self.hands_on, self.takes, self.inner, self.held = [], [], {}, {}
        if isinstance(node, FUNCTIONS):
            self.held = {name: set() for name in parameters(node)}
        self.outer = set()
        todo = list(ast.iter_child_nodes(node))
        while todo:
            n = todo.pop()
            if isinstance(n, HANDS_ON):
                self.hands_on.append(n)
            if isinstance(n, TAKES):
                self.takes.append(n)
            if isinstance(n, (*FUNCTIONS, ast.ClassDef)):
                self.held.setdefault(n.name, set())
                self.inner[n.name] = Scope(source, n, self)
                continue
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.held.setdefault(n.id, set())
            elif isinstance(n, ast.Lambda):
                for name in parameters(n):
                    self.held.setdefault(name, set())
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                self.outer.update(n.names)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    self.held.setdefault(a.asname or a.name.split(".")[0], set())
            todo.extend(ast.iter_child_nodes(n))
        for name in self.outer:
            self.held.pop(name, None)

    def walk(self):
        yield self
        for s in self.inner.values():
            yield from s.walk()

    def find(self, name):
        """The scope whose name ``name`` is here; a class's names are not its methods'."""
        s = self
        while s is not None:
            if name in s.held and (s is self or not isinstance(s.node, ast.ClassDef)):
                return s
            s = s.parent
        return None


class Source:
    def __init__(self, root, path):
        parts = path.relative_to(root).with_suffix("").parts
        self.path = path.relative_to(root).as_posix()
        self.is_package = parts[-1] == "__init__"
        self.name = ".".join(parts[:-1] if self.is_package else parts)
        self.top = Scope(self, ast.parse(path.read_text(encoding="utf-8")), None)
        self.scopes = list(self.top.walk())
        self.names = set(self.top.held)
        for s in self.scopes:
            self.names |= s.outer
        self.kept = {}  # attribute of an object of this file -> the modules it may be

    def base(self, node):
        """The module an ``ImportFrom`` takes its names from."""
        if not node.level:
            return node.module or ""
        parts = self.name.split(".")
        up = node.level - self.is_package
        parts = parts[: len(parts) - up]
        return ".".join([*parts, *([node.module] if node.module else [])])


class Package:
    def __init__(self, root):
        files = [
            *(root / PERSISTENT).rglob("*.py"),
            *(root / MODEL).glob("*.py"),
            *(root / MODEL / "glue").glob("*.py"),
            *(root / MODEL / "gfx950").glob("*.py"),
            *(root / "sgl_amd_mono/common").glob("*.py"),
            *(root / CHECKS).glob("*.py"),
        ]
        self.sources = {s.name: s for s in (Source(root, p) for p in sorted(files))}
        self.methods = {}
        for source in self.sources.values():
            for s in source.scopes:
                if isinstance(s.node, FUNCTIONS) and isinstance(
                    s.parent.node, ast.ClassDef
                ):
                    self.methods.setdefault((source.name, s.node.name), []).append(s)
        size = -1
        while size != (size := self.size()):
            for source in self.sources.values():
                for s in source.scopes:
                    for n in s.hands_on:
                        self.learn(s, n)

    def size(self):
        return sum(
            len(held)
            for source in self.sources.values()
            for names in (source.kept, *(s.held for s in source.scopes))
            for held in names.values()
        )

    # ---- which modules an expression may be ----

    def member(self, module, name):
        """What ``module.name`` is, where it is a module again."""
        if f"{module}.{name}" in self.sources:
            return {f"{module}.{name}"}
        return self.sources[module].top.held.get(name, NOTHING)

    def modules(self, s, x):
        if isinstance(x, ast.Name):
            at = s.find(x.id)
            return at.held[x.id] if at else NOTHING
        if isinstance(x, ast.Attribute):
            owners = self.modules(s, x.value)
            found = [self.member(m, x.attr) for m in owners]
            return NOTHING.union(*found, s.source.kept.get(x.attr, NOTHING))
        if isinstance(x, ast.IfExp):
            parts = (x.body, x.orelse)
        elif isinstance(x, ast.BoolOp):
            parts = x.values
        elif isinstance(x, (ast.Tuple, ast.List)):
            parts = x.elts  # a list of modules: any of them
        else:
            return NOTHING
        return NOTHING.union(*(self.modules(s, p) for p in parts))

    # ---- how a module gets from one name to another ----

    def bind(self, s, target, value):
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(
                target.elts
            ):
                for t, v in zip(target.elts, value.elts):
                    self.bind(s, t, v)
            return
        found = self.modules(s, value)
        if isinstance(target, ast.Name):
            at = s.find(target.id)
            if at:
                at.held[target.id] |= found
        elif isinstance(target, ast.Attribute) and found:
            s.source.kept.setdefault(target.attr, set()).update(found)

    def called(self, s, f):
        """The functions of these files a call may reach, and how many arguments they have before the call's."""
        if isinstance(f, ast.Name):
            at = s.find(f.id)
            if at is None:
                return []
            if f.id in at.inner:
                return self.entry(at.inner[f.id])
            homes = [
                self.sources.get(at.source.base(n))
                for n in at.hands_on
                if isinstance(n, ast.ImportFrom)
                and any((a.asname or a.name) == f.id == a.name for a in n.names)
            ]
            return [
                e
                for h in homes
                if h and f.id in h.top.inner
                for e in self.entry(h.top.inner[f.id])
            ]
        if not isinstance(f, ast.Attribute):
            return []
        owners = self.modules(s, f.value)
        if owners:
            tops = [self.sources[m].top.inner.get(f.attr) for m in owners]
            return [e for t in tops if t for e in self.entry(t)]
        return [(m, 1) for m in self.methods.get((s.source.name, f.attr), ())]

    @staticmethod
    def entry(s):
        if isinstance(s.node, ast.ClassDef):
            return [(s.inner["__init__"], 1)] if "__init__" in s.inner else []
        return [(s, 0)]

    def learn(self, s, n):
        if isinstance(n, ast.ImportFrom):
            base = s.source.base(n)
            for a in n.names:
                at = s.find(a.asname or a.name)
                if at is None or base not in self.sources:
                    continue
                at.held[a.asname or a.name] |= self.member(base, a.name)
        elif isinstance(n, ast.Import):
            for a in n.names:
                at = s.find(a.asname) if a.asname else None
                if at and a.name in self.sources:
                    at.held[a.asname].add(a.name)
        elif isinstance(n, ast.Assign):
            for t in n.targets:
                self.bind(s, t, n.value)
        elif isinstance(n, (ast.AnnAssign, ast.NamedExpr)) and n.value is not None:
            self.bind(s, n.target, n.value)
        elif isinstance(n, (ast.For, ast.AsyncFor, ast.comprehension)):
            each = isinstance(n.iter, (ast.Tuple, ast.List))
            for value in n.iter.elts if each else [n.iter]:
                self.bind(s, n.target, value)
        elif isinstance(n, ast.Call):
            for function, skip in self.called(s, n.func):
                a = function.node.args
                names = [x.arg for x in (*a.posonlyargs, *a.args)][skip:]
                passed = [
                    *zip(names, n.args),
                    *((k.arg, k.value) for k in n.keywords if k.arg in function.held),
                ]
                for name, value in passed:
                    function.held[name] |= self.modules(s, value)

    # ---- what is not there ----

    def lacks(self, module, name):
        return not (
            name in self.sources[module].names
            or f"{module}.{name}" in self.sources
            or name.startswith("__")
            or name in CONTAINER
        )

    def taken(self, s, n):
        """(modules, a name taken from them) in node ``n``."""
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load):
            yield self.modules(s, n.value), n.attr
        elif isinstance(n, ast.ImportFrom) and s.source.base(n) in self.sources:
            for a in n.names:
                yield {s.source.base(n)}, a.name
        else:
            # a module beside its names: getattr(m, "f"), route(m, "f", g), (m, ("f", "g"))
            beside = ()
            if isinstance(n, ast.Tuple):
                beside = n.elts[:2]
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
                if n.func.id == "route" or n.func.id == "getattr" and len(n.args) == 2:
                    beside = n.args[:2]
            if len(beside) == 2 and not isinstance(beside[0], ast.Tuple):
                at = beside[1]
                for x in at.elts if isinstance(at, ast.Tuple) else [at]:
                    if isinstance(x, ast.Constant) and isinstance(x.value, str):
                        yield self.modules(s, beside[0]), x.value

    def missing(self):
        return sorted(
            {
                f"{source.path}:{n.lineno}: {m} has no {name}"
                for source in self.sources.values()
                if source.path.startswith((PERSISTENT, f"{MODEL}/glue", CHECKS))
                for s in source.scopes
                for n in s.takes
                for modules, name in self.taken(s, n)
                for m in modules
                if self.lacks(m, name)
            }
        )


@pytest.fixture(scope="module")
def package():
    return Package(ROOT)


def test_every_name_taken_from_a_module_is_there(package):
    missing = package.missing()
    assert not missing, "\n".join(missing)


# files whose ``runner`` is the K1 / K2 runner
@pytest.mark.parametrize(
    "file",
    ["forward", "gfx950.addr_flow", "native.publish", "native.ri_live", "native.wix"],
)
def test_the_runner_has_what_is_read_from_it(package, file):
    home = PERSISTENT.replace("/", ".")
    runner = package.sources[f"{home}.gfx950.runner"].top.inner["DSV41MonoRunner"]
    has = set(runner.held) | {
        n.attr
        for s in runner.walk()
        for n in s.takes
        if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)
    }
    read = {
        n.attr
        for s in package.sources[f"{home}.{file}"].scopes
        for n in s.takes
        if isinstance(n, ast.Attribute)
        and isinstance(n.ctx, ast.Load)
        and isinstance(n.value, ast.Name)
        and n.value.id == "runner"
    }
    assert read and not read - has


def test_a_module_is_followed_where_it_is_handed_on(tmp_path):
    home = tmp_path / PERSISTENT
    home.mkdir(parents=True)
    for name, text in {
        "__init__": "",
        "whole": "def install():\n    pass\n",
        "cut": "SMALL = 1\n",
        "user": """
from . import cut, whole

TABLE = ((cut, ("SMALL", "_rows")),)


def install():
    for piece in (whole, cut):
        piece.install()


def size(m):
    return m.SMALL, m.LARGE


class Reader:
    def __init__(self, rank, meta):
        self.rank, self.meta = rank, meta

    def collect(self):
        size(self.meta)
        return self.meta._collect


def names():
    return Reader(0, cut).meta.NAMES
""",
    }.items():
        (home / f"{name}.py").write_text(text, encoding="utf-8")
    found = {line.rsplit(" ", 1)[1] for line in Package(tmp_path).missing()}
    assert found == {"install", "LARGE", "NAMES", "_collect", "_rows"}
