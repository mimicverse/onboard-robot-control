#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Hard-blocking cross-repository code hygiene gates (v0.6.0).

Gate A: Reject hand-rolled standard wheels (JPEG, SHA-256, 512-byte ustar TAR,
        hand-rolled Python/JS Protobuf varint codecs, duplicate IEEE CRC-32).
Gate B: Reject any tracked production source file exceeding the 800-line cap.
Gate C: Reject any directed module dependency cycle (len >= 2) or Tarjan SCC
        (size >= 2) within Rust crates (`*/src/`, file & module level incl.
        re-exports & submodules), Python packages/subpackages & script dirs,
        or JS/MJS module trees (static + dynamic imports).
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path, PurePosixPath

HYGIENE_TOOL_VERSION = "1.3.0"
DEFAULT_MAX_LINES = 800

WHEEL_SCAN_EXTS = frozenset({".rs", ".py", ".js", ".mjs", ".c", ".h"})
LINE_CAP_EXTS = frozenset({".rs", ".py", ".js", ".mjs", ".css", ".html", ".sh", ".c", ".h"})
SKIP_DIR_PARTS = frozenset({
    ".git", ".local-inputs", ".mypy_cache", ".pytest_cache", ".ruff_cache",
    ".venv", "__pycache__", "dist", "node_modules", "target", "third_party", "vendor",
})
NON_PROD_DIR_PARTS = frozenset({"benches", "examples", "fixtures", "testdata", "tests"})
SELF_EXEMPT_PATHS = frozenset({
    "ci/check_code_hygiene.py", "ci/check_disclosure.py", "ci/disclosure_schemas.py",
})
CRC32_ALLOWLIST_PACKAGE = "onboard-hardware-sdk"
CRC32_ALLOWLIST_PATHS = frozenset({"sdk/src/wire.rs"})

WHEEL_RULES: tuple[tuple[str, frozenset[str], re.Pattern[str]], ...] = (
    ("hand-rolled-jpeg", WHEEL_SCAN_EXTS, re.compile(r"\b(?:STD_Y_QUANT|AC_Y_VALS|STD_UV_QUANT)\b")),
    ("hand-rolled-sha256", WHEEL_SCAN_EXTS, re.compile(r"\b0x(?:428a_?2f98|6a09_?e667)\b", re.IGNORECASE)),
    ("hand-rolled-tar-ustar", WHEEL_SCAN_EXTS, re.compile(r"""(?:b"ustar\\(?:0|x00)"|b'ustar\\(?:0|x00)'|header\[257\.\.)""")),
    (
        "hand-rolled-protobuf-varint",
        frozenset({".py", ".js", ".mjs"}),
        re.compile(
            r"\b(?:def\s+_?(?:encode|decode|read|write)_varint(?:32|64)?"
            r"|(?:function|const|let|var)\s+_?(?:encode|decode|read|write)(?:_varint|Varint)(?:32|64)?)\b"
        ),
    ),
    ("hand-rolled-crc32", WHEEL_SCAN_EXTS, re.compile(r"\b(?:0xedb8_?8320|CRC32_TABLE)\b", re.IGNORECASE)),
)

_RUST_STRIP_RE = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|r(#+)"[\s\S]*?"\1|r"[^"]*"|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])\''
)
_RUST_CFG_TEST_RE = re.compile(r"#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]")
_RUST_USE_RE = re.compile(r"(?P<vis>\bpub(?:\s*\([^)]*\))?\s+)?\buse\s+(?P<body>[^;]+);")
_RUST_QUAL_PATH_RE = re.compile(r"\b(?:crate|super|self)(?:::[A-Za-z_][A-Za-z0-9_]*)+")
_RUST_PUB_ITEM_RE = re.compile(
    r"\bpub(?:\s*\([^)]*\))?\s+(?:async\s+|unsafe\s+|const\s+)*"
    r"(?:struct|enum|trait|fn|const|static|type|mod)\s+([A-Za-z_][A-Za-z0-9_]*)"
)

_JS_STRIP_RE = re.compile(r"""'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"|`(?:\\.|[^`\\])*`|//[^\n]*|/\*[\s\S]*?\*/""")
_JS_FROM_RE = re.compile(
    r"""\b(?:import|export)\s+(?:\*\s+as\s+[\w$]+|\*|\{[^;{}]*\}|[\w$]+(?:\s*,\s*(?:\{[^;{}]*\}|\*\s+as\s+[\w$]+))?)\s+from\s+['"]([^'"]+)['"]"""
)
_JS_BARE_IMPORT_RE = re.compile(r"""\bimport\s+['"]([^'"]+)['"]""")
_JS_DYN_LIT_RE = re.compile(r"""(?<!\.)\bimport\s*\(\s*(?:'([^'\n]+)'|"([^"\n]+)"|`([^`${}\n]+)`)\s*\)""")
_JS_DYN_VAR_RE = re.compile(r"""(?<!\.)\bimport\s*\(\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\)""")
_HTML_DATA_ATTR_RE = re.compile(r"""\b(data-[a-z0-9-]+)\s*=\s*["']([^"']+)["']""")
_REPLACE_PAIR_RE = re.compile(r"""\.replace\(\s*['"]([^'"]+)['"]\s*,\s*['"]([^'"]+)['"]\s*\)""")
_WEB_ROOT_NAMES = frozenset({"web", "static", "public"})


def _is_test_or_generated_file(rel: Path) -> bool:
    posix, lower = rel.as_posix(), rel.name.lower()
    if any(part in NON_PROD_DIR_PARTS for part in rel.parts):
        return True
    if rel.name == "Cargo.lock" or lower.endswith((".proto", "_pb2.py", "_pb2.pyi", "_pb.js", "_pb.ts")) or ".pb." in lower:
        return True
    if lower.startswith("test_") or any(t in lower for t in ("_test.", "_tests.", ".test.")) or lower in ("tests.rs", "tests.py"):
        return True
    return posix.startswith("ci/consumer/") and "test" in lower


def _discover_files(repo: Path) -> list[Path]:
    repo = repo.resolve()
    if (repo / ".git").exists():
        tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).split(b"\x00")
        untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo).split(b"\x00")
        rels = sorted({Path(raw.decode("utf-8")) for raw in (*tracked, *untracked) if raw})
    else:
        rels = []
        for dirpath, dirnames, filenames in os.walk(repo, followlinks=False):
            dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIR_PARTS)
            rel_dir = Path(dirpath).relative_to(repo)
            rels.extend(rel_dir / f if rel_dir != Path(".") else Path(f) for f in sorted(filenames))
    return [
        rel for rel in rels
        if not any(part in SKIP_DIR_PARTS for part in rel.parts) and not (repo / rel).is_symlink() and (repo / rel).is_file()
    ]


def _find_directed_cycles(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return deterministically sorted unique directed cycles (len >= 2)."""
    state: dict[str, int] = {}
    stack: list[str] = []
    seen: set[tuple[str, ...]] = set()
    cycles: list[list[str]] = []

    def dfs(node: str) -> None:
        state[node] = 1
        stack.append(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt == node:
                continue
            st = state.get(nxt, 0)
            if st == 1:
                raw = stack[stack.index(nxt) :]
                if len(raw) >= 2:
                    rot = min(range(len(raw)), key=lambda i: raw[i])
                    canon = tuple(raw[rot:] + raw[:rot])
                    if canon not in seen:
                        seen.add(canon)
                        cycles.append([*canon, canon[0]])
            elif st == 0:
                dfs(nxt)
        stack.pop()
        state[node] = 2

    for node in sorted(graph):
        if state.get(node, 0) == 0:
            dfs(node)
    return sorted(cycles)


def _find_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    """Return deterministically sorted Tarjan strongly connected components (size >= 2)."""
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    on_stack: set[str] = set()
    stack: list[str] = []
    sccs: list[list[str]] = []

    def strongconnect(v: str) -> None:
        nonlocal index
        indices[v] = lowlink[v] = index
        index += 1
        stack.append(v)
        on_stack.add(v)
        for w in sorted(graph.get(v, ())):
            if w == v:
                continue
            if w not in indices:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], indices[w])
        if lowlink[v] == indices[v]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) >= 2:
                sccs.append(sorted(comp))

    for node in sorted(graph):
        if node not in indices:
            strongconnect(node)
    return sorted(sccs)


def _strip_rust_non_prod(src: str) -> str:
    """Strip Rust comments, string/char literals, and `#[cfg(test)]` items."""
    cleaned = _RUST_STRIP_RE.sub(lambda m: '""' if m.group(0)[0] in ('"', "'", "r") else " ", src)
    out: list[str] = []
    pos = 0
    for match in _RUST_CFG_TEST_RE.finditer(cleaned):
        if match.start() < pos:
            continue
        out.append(cleaned[pos : match.start()])
        pos = _skip_rust_cfg_test_item(cleaned, match.end())
    out.append(cleaned[pos:])
    return "".join(out)


def _skip_rust_cfg_test_item(cleaned: str, start: int) -> int:
    j = start
    while j < len(cleaned) and cleaned[j] not in "{;":
        j += 1
    if j >= len(cleaned):
        return len(cleaned)
    if cleaned[j] == ";":
        return j + 1
    depth, j = 1, j + 1
    while j < len(cleaned) and depth > 0:
        depth += (cleaned[j] == "{") - (cleaned[j] == "}")
        j += 1
    return j


def _expand_rust_use_leaf(body: str, prefix: tuple[str, ...]) -> list[tuple[tuple[str, ...], str | None]]:
    alias: str | None = None
    if " as " in body:
        body, alias_part = body.rsplit(" as ", 1)
        alias = alias_part.strip()
    segs = tuple(s.strip() for s in body.strip().split("::") if s.strip())
    if not segs:
        return []
    if segs == ("self",):
        full = prefix
    elif segs[0] == "self" and prefix:
        full = prefix + segs[1:]
    else:
        full = prefix + segs
    if not full:
        return []
    return [(full, None if alias == "_" else (alias or full[-1]))]


def _expand_rust_use_tree(body: str, prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], str | None]]:
    body = body.strip()
    if not body or (not prefix and body.startswith("::")):
        return []
    if body.startswith("{") and body.endswith("}"):
        return _expand_rust_brace_list(body[1:-1], prefix)
    brace = body.find("{")
    if brace != -1 and body.endswith("}"):
        head = tuple(s.strip() for s in body[:brace].rstrip(":").split("::") if s.strip())
        return _expand_rust_use_tree(body[brace:], prefix + head)
    return _expand_rust_use_leaf(body, prefix)


def _expand_rust_brace_list(inner: str, prefix: tuple[str, ...]) -> list[tuple[tuple[str, ...], str | None]]:
    out: list[tuple[tuple[str, ...], str | None]] = []
    depth, start = 0, 0
    for idx, ch in enumerate(inner + ","):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            out.extend(_expand_rust_use_tree(inner[start:idx], prefix))
            start = idx + 1
    return out


def _resolve_rust_abs(
    raw_segs: tuple[str, ...], cur_mod: tuple[str, ...], known_mods: set[tuple[str, ...]]
) -> tuple[str, ...] | None:
    if not raw_segs:
        return None
    head = raw_segs[0]
    if head == "crate":
        return raw_segs[1:]
    if head == "self":
        return cur_mod + raw_segs[1:]
    if head == "super":
        ups = 0
        while ups < len(raw_segs) and raw_segs[ups] == "super":
            ups += 1
        return None if ups > len(cur_mod) else cur_mod[: len(cur_mod) - ups] + raw_segs[ups:]
    return cur_mod + raw_segs if (cur_mod + (head,)) in known_mods else None


def _resolve_rust_target_mod(
    abs_segs: tuple[str, ...],
    known_mods: set[tuple[str, ...]],
    reexports: dict[tuple[str, ...], tuple[str, ...]],
    glob_reexports: dict[tuple[str, ...], list[tuple[str, ...]]],
    defined_pubs: dict[tuple[str, ...], set[str]],
) -> tuple[str, ...] | None:
    cur = abs_segs
    seen: set[tuple[str, ...]] = {cur}
    max_steps = len(reexports) + sum(len(v) for v in glob_reexports.values()) + 1
    while len(seen) <= max_steps:
        next_cur = _step_rust_reexport(cur, known_mods, reexports, glob_reexports, defined_pubs)
        if next_cur is None or next_cur in seen:
            break
        seen.add(next_cur)
        cur = next_cur
    for k in range(len(cur), 0, -1):
        if cur[:k] in known_mods:
            return cur[:k]
    return None


def _step_rust_reexport(
    cur: tuple[str, ...],
    known_mods: set[tuple[str, ...]],
    reexports: dict[tuple[str, ...], tuple[str, ...]],
    glob_reexports: dict[tuple[str, ...], list[tuple[str, ...]]],
    defined_pubs: dict[tuple[str, ...], set[str]],
) -> tuple[str, ...] | None:
    for k in range(len(cur), 0, -1):
        if cur[:k] in reexports:
            return reexports[cur[:k]] + cur[k:]
    parent, sym = cur[:-1], cur[-1] if cur else ""
    for gtarget in glob_reexports.get(parent, ()):
        if sym in defined_pubs.get(gtarget, ()) or (gtarget + (sym,)) in reexports or (gtarget + (sym,)) in known_mods:
            return gtarget + (sym,)
    return None


def _group_rust_crates(files: list[Path]) -> dict[Path, list[Path]]:
    crates: dict[Path, list[Path]] = {}
    for rel in files:
        if rel.suffix != ".rs" or _is_test_or_generated_file(rel) or "src" not in rel.parts:
            continue
        src_idx = len(rel.parts) - 1 - rel.parts[::-1].index("src")
        sub = rel.parts[src_idx + 1 :]
        if sub and sub[0] != "bin":
            crates.setdefault(Path(*rel.parts[: src_idx + 1]), []).append(rel)
    return crates


def _load_rust_crate_modules(repo: Path, src_dir: Path, rs_files: list[Path]) -> dict[tuple[str, ...], str]:
    has_lib = any(rel.relative_to(src_dir).parts == ("lib.rs",) for rel in rs_files)
    mod_texts: dict[tuple[str, ...], str] = {}
    for rel in rs_files:
        sub = rel.relative_to(src_dir).parts
        if sub == ("build.rs",) or (sub == ("main.rs",) and has_lib):
            continue
        if sub in (("lib.rs",), ("main.rs",)):
            mod_tuple: tuple[str, ...] = ()
        elif sub[-1] == "mod.rs":
            mod_tuple = sub[:-1]
        else:
            mod_tuple = (*sub[:-1], Path(sub[-1]).stem)
        cleaned = _strip_rust_non_prod((repo / rel).read_text(encoding="utf-8", errors="replace"))
        mod_texts[mod_tuple] = f"{mod_texts.get(mod_tuple, '')}\n{cleaned}"
    return mod_texts


def _parse_rust_uses(
    mod_texts: dict[tuple[str, ...], str], known_mods: set[tuple[str, ...]]
) -> tuple[
    dict[tuple[str, ...], list[tuple[bool, tuple[str, ...]]]],
    dict[tuple[str, ...], tuple[str, ...]],
    dict[tuple[str, ...], list[tuple[str, ...]]],
]:
    reexports: dict[tuple[str, ...], tuple[str, ...]] = {}
    glob_reexports: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    parsed_uses: dict[tuple[str, ...], list[tuple[bool, tuple[str, ...]]]] = {}
    for mod_tuple, text in mod_texts.items():
        uses: list[tuple[bool, tuple[str, ...]]] = []
        for match in _RUST_USE_RE.finditer(text):
            is_pub = bool(match.group("vis"))
            for raw_segs, alias in _expand_rust_use_tree(match.group("body")):
                abs_segs = _resolve_rust_abs(raw_segs, mod_tuple, known_mods)
                if not abs_segs:
                    continue
                uses.append((is_pub, abs_segs))
                if is_pub and alias == "*":
                    glob_reexports.setdefault(mod_tuple, []).append(abs_segs[:-1])
                elif is_pub and alias:
                    reexports[mod_tuple + (alias,)] = abs_segs
        parsed_uses[mod_tuple] = uses
    return parsed_uses, reexports, glob_reexports


def _build_rust_crate_graph(mod_texts: dict[tuple[str, ...], str]) -> dict[str, set[str]]:
    known_mods = {m for m in mod_texts if m}
    defined_pubs = {m: set(_RUST_PUB_ITEM_RE.findall(txt)) for m, txt in mod_texts.items()}
    parsed_uses, reexports, glob_reexports = _parse_rust_uses(mod_texts, known_mods)
    graph: dict[str, set[str]] = {"::".join(m): set() for m in known_mods}
    for mod_tuple in sorted(known_mods):
        src_name = "::".join(mod_tuple)
        for is_pub, abs_segs in parsed_uses.get(mod_tuple, ()):
            target = _resolve_rust_target_mod(abs_segs, known_mods, reexports, glob_reexports, defined_pubs)
            if not target or target == mod_tuple:
                continue
            if is_pub and len(target) > len(mod_tuple) and target[: len(mod_tuple)] == mod_tuple:
                continue
            graph[src_name].add("::".join(target))
        for match in _RUST_QUAL_PATH_RE.finditer(_RUST_USE_RE.sub(" ", mod_texts[mod_tuple])):
            abs_segs = _resolve_rust_abs(tuple(match.group(0).split("::")), mod_tuple, known_mods)
            target = _resolve_rust_target_mod(abs_segs, known_mods, reexports, glob_reexports, defined_pubs) if abs_segs else None
            if target and target != mod_tuple:
                graph[src_name].add("::".join(target))
    return graph


def _collect_rust_scc_violations(src_dir: Path, graph: dict[str, set[str]]) -> list[str]:
    top_graph: dict[str, set[str]] = {}
    child_graphs: dict[str, dict[str, set[str]]] = {}
    for src_name, targets in graph.items():
        src_parts = src_name.split("::")
        top_graph.setdefault(src_parts[0], set())
        for dst_name in targets:
            dst_parts = dst_name.split("::")
            top_graph.setdefault(dst_parts[0], set())
            if src_parts[0] != dst_parts[0]:
                top_graph[src_parts[0]].add(dst_parts[0])
            elif len(src_parts) >= 2 and len(dst_parts) >= 2 and src_parts[1] != dst_parts[1]:
                cg = child_graphs.setdefault(src_parts[0], {})
                cg.setdefault(f"{src_parts[0]}::{src_parts[1]}", set()).add(f"{dst_parts[0]}::{dst_parts[1]}")
                cg.setdefault(f"{dst_parts[0]}::{dst_parts[1]}", set())

    violations = [f"{src_dir.as_posix()}: [rust-module-scc] {' <-> '.join(scc)}" for scc in _find_sccs(top_graph)]
    for parent_mod in sorted(child_graphs):
        for scc in _find_sccs(child_graphs[parent_mod]):
            violations.append(f"{src_dir.as_posix()}: [rust-module-scc] {' <-> '.join(scc)}")
    return violations


def _check_rust_cycles(repo: Path, files: list[Path]) -> list[str]:
    violations: list[str] = []
    for src_dir, rs_files in sorted(_group_rust_crates(files).items()):
        mod_texts = _load_rust_crate_modules(repo, src_dir, rs_files)
        graph = _build_rust_crate_graph(mod_texts)
        for cycle in _find_directed_cycles(graph):
            violations.append(f"{src_dir.as_posix()}: [rust-module-cycle] {' -> '.join(cycle)}")
        violations.extend(_collect_rust_scc_violations(src_dir, graph))
    return violations


def _iter_runtime_ast_imports(tree: ast.AST):
    """Yield Import / ImportFrom nodes while skipping `if TYPE_CHECKING:` blocks."""
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        elif isinstance(node, ast.If) and (
            (isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING")
            or (isinstance(node.test, ast.Attribute) and node.test.attr == "TYPE_CHECKING")
        ):
            stack.extend(node.orelse)
        else:
            stack.extend(ast.iter_child_nodes(node))


def _match_python_target(name: str, known: set[str], dir_prefix: str) -> str | None:
    cands = [name, name[len(dir_prefix) :]] if (dir_prefix and name.startswith(dir_prefix)) else [name]
    for raw in cands:
        parts = raw.split(".")
        for k in range(len(parts), 0, -1):
            cand = ".".join(parts[:k])
            if cand in known:
                return cand
    return None


def _resolve_python_import_from_base(node: ast.ImportFrom, cur_pkg: str) -> str | None:
    if node.level == 0:
        return node.module or ""
    pkg_parts = cur_pkg.split(".") if cur_pkg else []
    up = node.level - 1
    if up > len(pkg_parts):
        return None
    prefix = ".".join(pkg_parts[: len(pkg_parts) - up])
    return f"{prefix}.{node.module}" if (prefix and node.module) else (node.module or prefix)


def _collect_python_file_edges(
    tree: ast.AST, mod_name: str, cur_pkg: str, known: set[str], dir_prefix: str
) -> set[str]:
    edges: set[str] = set()
    for node in _iter_runtime_ast_imports(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                target = _match_python_target(alias.name, known, dir_prefix)
                if target and target != mod_name:
                    edges.add(target)
            continue
        base = _resolve_python_import_from_base(node, cur_pkg)
        if base is None:
            continue
        for alias in node.names:
            sub = f"{base}.{alias.name}" if (base and alias.name != "*") else (alias.name if alias.name != "*" else "")
            target = (
                (_match_python_target(sub, known, dir_prefix) if sub else None)
                or (_match_python_target(base, known, dir_prefix) if base else None)
            )
            if target and target != mod_name:
                edges.add(target)
    return edges


def _build_python_graph(repo: Path, mod_paths: dict[str, Path], *, dir_prefix: str = "") -> dict[str, set[str]]:
    known = set(mod_paths)
    graph: dict[str, set[str]] = {m: set() for m in known}
    for mod_name, rel in sorted(mod_paths.items()):
        try:
            tree = ast.parse((repo / rel).read_text(encoding="utf-8"), filename=rel.as_posix())
        except (SyntaxError, UnicodeDecodeError, OSError):
            continue
        cur_pkg = mod_name if rel.name == "__init__.py" else (mod_name.rsplit(".", 1)[0] if "." in mod_name else "")
        graph[mod_name].update(_collect_python_file_edges(tree, mod_name, cur_pkg, known, dir_prefix))
    return graph


def _build_python_subpkg_graphs(
    mod_paths: dict[str, Path], file_graph: dict[str, set[str]]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    subpkg_of = {
        m: (m if rel.name == "__init__.py" else (m.rsplit(".", 1)[0] if "." in m else m))
        for m, rel in mod_paths.items()
    }
    top_pkg_of = {m: ".".join(sp.split(".")[:2]) if "." in sp else sp for m, sp in subpkg_of.items()}
    subpkg_graph: dict[str, set[str]] = {sp: set() for sp in subpkg_of.values()}
    top_subpkg_graph: dict[str, set[str]] = {tp: set() for tp in top_pkg_of.values()}
    for src_mod, targets in file_graph.items():
        sp, stp = subpkg_of[src_mod], top_pkg_of[src_mod]
        for dst_mod in targets:
            dp, dtp = subpkg_of[dst_mod], top_pkg_of[dst_mod]
            if sp != dp:
                subpkg_graph[sp].add(dp)
            if stp != dtp:
                top_subpkg_graph[stp].add(dtp)
    return subpkg_graph, top_subpkg_graph


def _collect_python_subpkg_sccs(
    pkg_root: Path, mod_paths: dict[str, Path], file_graph: dict[str, set[str]]
) -> list[str]:
    root_pkg = pkg_root.name
    subpkg_graph, top_subpkg_graph = _build_python_subpkg_graphs(mod_paths, file_graph)
    violations: list[str] = []
    seen_sccs: set[tuple[str, ...]] = set()
    for scc in _find_sccs(subpkg_graph):
        seen_sccs.add(tuple(scc))
        violations.append(f"{pkg_root.as_posix()}: [python-subpackage-scc] {' <-> '.join(scc)}")
    exact_collapsed = {
        tuple(sorted({".".join(n.split(".")[:2]) if "." in n else n for n in prev}))
        for prev in seen_sccs
    }
    for scc in _find_sccs(top_subpkg_graph):
        key = tuple(scc)
        if key not in seen_sccs and key not in exact_collapsed and any(node != root_pkg for node in scc):
            seen_sccs.add(key)
            violations.append(f"{pkg_root.as_posix()}: [python-subpackage-scc] {' <-> '.join(scc)}")
    return violations


def _check_python_script_roots(repo: Path, uncovered: list[Path]) -> list[str]:
    violations: list[str] = []
    uncovered_dirs = {rel.parent for rel in uncovered}
    script_roots = sorted(
        d for d in uncovered_dirs if d == Path(".") or not any(p in uncovered_dirs for p in d.parents if p != Path("."))
    )
    for script_root in script_roots:
        mod_paths: dict[str, Path] = {}
        for rel in uncovered:
            if script_root == Path(".") and rel.parent == Path("."):
                mod_paths[rel.stem] = rel
            elif script_root != Path(".") and (script_root == rel.parent or script_root in rel.parents):
                sub = rel.relative_to(script_root)
                mod_paths[".".join((*sub.parent.parts, sub.stem))] = rel
        if len(mod_paths) >= 2:
            dir_prefix = f"{script_root.name}." if script_root != Path(".") else ""
            for cycle in _find_directed_cycles(_build_python_graph(repo, mod_paths, dir_prefix=dir_prefix)):
                violations.append(f"{script_root.as_posix()}: [python-module-cycle] {' -> '.join(cycle)}")
    return violations


def _check_python_cycles(repo: Path, files: list[Path]) -> list[str]:
    py_files = [rel for rel in files if rel.suffix == ".py" and not _is_test_or_generated_file(rel)]
    init_dirs = {rel.parent for rel in py_files if rel.name == "__init__.py"}
    pkg_roots = sorted(d for d in init_dirs if d.parent not in init_dirs)

    violations: list[str] = []
    covered: set[Path] = set()
    for pkg_root in pkg_roots:
        parent = pkg_root.parent
        mod_paths: dict[str, Path] = {}
        for rel in py_files:
            if pkg_root == rel.parent or pkg_root in rel.parents:
                covered.add(rel)
                sub = rel.relative_to(parent)
                parts = sub.parent.parts if rel.name == "__init__.py" else (*sub.parent.parts, sub.stem)
                mod_paths[".".join(parts)] = rel
        file_graph = _build_python_graph(repo, mod_paths)
        for cycle in _find_directed_cycles(file_graph):
            violations.append(f"{pkg_root.as_posix()}: [python-module-cycle] {' -> '.join(cycle)}")
        violations.extend(_collect_python_subpkg_sccs(pkg_root, mod_paths, file_graph))

    violations.extend(_check_python_script_roots(repo, [rel for rel in py_files if rel not in covered]))
    return violations


def _collect_html_data_modules(repo: Path, files: list[Path], web_root: Path) -> dict[str, set[str]]:
    raw_attrs: dict[str, set[str]] = {}
    placeholders: dict[str, set[str]] = {}
    for rel in files:
        if rel.suffix.lower() not in (".html", ".htm") or not (web_root == rel.parent or web_root in rel.parents):
            continue
        for attr, val in _HTML_DATA_ATTR_RE.findall((repo / rel).read_text(encoding="utf-8", errors="replace")):
            val = val.strip()
            if val.endswith((".js", ".mjs")):
                raw_attrs.setdefault(attr, set()).add(val)
            elif val:
                placeholders.setdefault(val, set()).add(attr)
    if placeholders:
        _resolve_html_placeholder_modules(repo, files, web_root.parent, placeholders, raw_attrs)
    return raw_attrs


def _resolve_html_placeholder_modules(
    repo: Path,
    files: list[Path],
    app_root: Path,
    placeholders: dict[str, set[str]],
    raw_attrs: dict[str, set[str]],
) -> None:
    for rel in files:
        if rel.suffix.lower() not in (".rs", ".py") or _is_test_or_generated_file(rel):
            continue
        if app_root != Path(".") and app_root != rel.parent and app_root not in rel.parents:
            continue
        for needle, repl in _REPLACE_PAIR_RE.findall((repo / rel).read_text(encoding="utf-8", errors="replace")):
            cleaned = repl.strip()
            if needle in placeholders and cleaned.endswith((".js", ".mjs")):
                for attr in placeholders[needle]:
                    raw_attrs.setdefault(attr, set()).add(cleaned)


def _resolve_js_spec(spec: str, src_rel: Path, web_root: Path, known: set[str]) -> str | None:
    clean = spec.split("?", 1)[0].split("#", 1)[0].strip()
    if not clean or clean.startswith(("//", "data:")) or "://" in clean:
        return None
    if clean.startswith("/"):
        norm = os.path.normpath(clean.lstrip("/")).replace("\\", "/")
    elif clean.startswith(("./", "../")):
        src_sub = src_rel.relative_to(web_root).parent.as_posix()
        norm = os.path.normpath(f"{src_sub}/{clean}" if src_sub not in ("", ".") else clean).replace("\\", "/")
    else:
        return None
    if norm.startswith(".."):
        return None
    for cand in (norm, f"{norm}.js", f"{norm}.mjs", f"{norm}/index.js", f"{norm}/index.mjs"):
        if cand in known:
            return cand
    return None


def _extract_js_specs(
    cleaned: str,
    repo: Path,
    files: list[Path],
    web_root: Path,
    data_mods_cache: list[dict[str, set[str]] | None],
) -> list[str]:
    specs = _JS_FROM_RE.findall(cleaned) + _JS_BARE_IMPORT_RE.findall(cleaned)
    specs.extend(g1 or g2 or g3 for g1, g2, g3 in _JS_DYN_LIT_RE.findall(cleaned))
    for ident in set(_JS_DYN_VAR_RE.findall(cleaned)):
        specs.extend(
            g1 or g2 or g3
            for g1, g2, g3 in re.findall(
                rf"""\b{re.escape(ident)}\s*=\s*(?:'([^'\n]+)'|"([^"\n]+)"|`([^`${{}}\n]+)`)""", cleaned
            )
        )
        attrs = {
            "data-" + re.sub(r"([A-Z])", r"-\1", c).lower()
            for c in re.findall(rf"""\b{re.escape(ident)}\s*=[^;\n]*\.dataset\.([A-Za-z0-9_]+)""", cleaned)
        }
        attrs.update(re.findall(rf"""\b{re.escape(ident)}\s*=[^;\n]*\.getAttribute\(\s*['"](data-[a-z0-9-]+)['"]\s*\)""", cleaned))
        if attrs:
            if data_mods_cache[0] is None:
                data_mods_cache[0] = _collect_html_data_modules(repo, files, web_root)
            for attr in attrs:
                specs.extend(sorted(data_mods_cache[0].get(attr, ())))
    return specs


def _check_js_cycles(repo: Path, files: list[Path]) -> list[str]:
    by_root: dict[Path, list[Path]] = {}
    for rel in files:
        if rel.suffix.lower() not in (".js", ".mjs") or _is_test_or_generated_file(rel):
            continue
        root = next(
            (Path(*rel.parts[: i + 1]) for i in range(len(rel.parts) - 2, -1, -1) if rel.parts[i] in _WEB_ROOT_NAMES),
            Path("."),
        )
        by_root.setdefault(root, []).append(rel)

    violations: list[str] = []
    for web_root, js_files in sorted(by_root.items()):
        known_map = {PurePosixPath(rel.relative_to(web_root).as_posix()).as_posix(): rel for rel in js_files}
        known = set(known_map)
        graph: dict[str, set[str]] = {n: set() for n in known}
        data_mods_cache: list[dict[str, set[str]] | None] = [None]
        for node_name, rel in sorted(known_map.items()):
            raw = (repo / rel).read_text(encoding="utf-8", errors="replace")
            cleaned = _JS_STRIP_RE.sub(lambda m: m.group(0) if m.group(0)[0] in ("'", '"', "`") else " ", raw)
            for spec in _extract_js_specs(cleaned, repo, files, web_root, data_mods_cache):
                target = _resolve_js_spec(spec, rel, web_root, known)
                if target and target != node_name:
                    graph[node_name].add(target)
        for cycle in _find_directed_cycles(graph):
            violations.append(f"{web_root.as_posix()}: [js-module-cycle] {' -> '.join(cycle)}")
    return violations


def _cargo_toml_data(manifest: Path) -> dict[str, object] | None:
    if not manifest.is_file():
        return None
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _cargo_package_name(manifest: Path) -> str | None:
    data = _cargo_toml_data(manifest)
    pkg = data.get("package") if data is not None else None
    name = pkg.get("name") if isinstance(pkg, dict) else None
    return name if isinstance(name, str) else None


def _crc32_allowlist_for_repo(repo: Path) -> frozenset[str]:
    root_data = _cargo_toml_data(repo / "Cargo.toml")
    if root_data is None:
        return frozenset()
    ws = root_data.get("workspace")
    members = ws.get("members") if isinstance(ws, dict) else None
    if (
        isinstance(members, list)
        and "sdk" in members
        and _cargo_package_name(repo / "sdk" / "Cargo.toml") == CRC32_ALLOWLIST_PACKAGE
    ):
        return CRC32_ALLOWLIST_PATHS
    if _cargo_package_name(repo / "Cargo.toml") == CRC32_ALLOWLIST_PACKAGE:
        return frozenset({"src/wire.rs"})
    return frozenset()


def _scan_single_file(
    repo: Path, rel: Path, *, max_lines: int, crc32_allowlist: frozenset[str]
) -> list[str]:
    suffix = rel.suffix.lower()
    if suffix not in WHEEL_SCAN_EXTS and suffix not in LINE_CAP_EXTS:
        return []
    posix = rel.as_posix()
    try:
        text = (repo / rel).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return [f"{posix}: [read-error] {exc}"]
    violations: list[str] = []
    lines = text.splitlines()
    if suffix in LINE_CAP_EXTS and len(lines) > max_lines:
        violations.append(f"{posix}: [file-line-cap] {len(lines)} lines > {max_lines} limit")
    if suffix in WHEEL_SCAN_EXTS and posix not in SELF_EXEMPT_PATHS:
        for lineno, line in enumerate(lines, 1):
            for rule_name, rule_exts, pattern in WHEEL_RULES:
                if suffix in rule_exts and not (rule_name == "hand-rolled-crc32" and posix in crc32_allowlist) and pattern.search(line):
                    violations.append(f"{posix}:{lineno}: [{rule_name}] {line.strip()[:100]}")
    return violations


def scan_repo(repo: Path, *, max_lines: int = DEFAULT_MAX_LINES) -> list[str]:
    violations: list[str] = []
    repo = repo.resolve()
    files = _discover_files(repo)
    crc32_allowlist = _crc32_allowlist_for_repo(repo)
    for rel in files:
        if not _is_test_or_generated_file(rel):
            violations.extend(_scan_single_file(repo, rel, max_lines=max_lines, crc32_allowlist=crc32_allowlist))
    violations.extend(_check_rust_cycles(repo, files))
    violations.extend(_check_python_cycles(repo, files))
    violations.extend(_check_js_cycles(repo, files))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", nargs="*", type=Path, help="Repository root(s) to check")
    parser.add_argument("--repo", "--root", dest="repo", type=Path, action="append", default=[], help="Repository root to check")
    parser.add_argument("--max-lines", type=int, default=DEFAULT_MAX_LINES, help=f"Max lines/file (default: {DEFAULT_MAX_LINES})")
    args = parser.parse_args()

    all_violations: list[str] = []
    for repo in [*args.repo, *args.repos] or [Path(".")]:
        all_violations.extend(scan_repo(repo, max_lines=args.max_lines))
    if all_violations:
        for item in all_violations:
            print(item, file=sys.stderr)
        print(f"Code hygiene check FAILED: {len(all_violations)} violation(s)", file=sys.stderr)
        return 1
    print(f"Code hygiene check passed (v{HYGIENE_TOOL_VERSION}): 0 violations (max {args.max_lines}L/file, 0 cycles)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
