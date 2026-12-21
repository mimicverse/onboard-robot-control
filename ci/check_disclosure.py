#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Verify public repositories and release artifacts stay hardware-neutral."""

from __future__ import annotations

import argparse
import bz2
import gzip
import importlib.util
import io
import json
import lzma
import marshal
import os
import re
import subprocess
import sys
import tarfile
import types
import zipfile
from pathlib import Path
from typing import Any

DISCLOSURE_SCANNER_VERSION = "4.0.0"


def _load_schemas_module() -> Any:
    path = Path(__file__).resolve().with_name("disclosure_schemas.py")
    spec = importlib.util.spec_from_file_location("_onboard_disclosure_schemas", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load sibling schema module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_SCHEMAS = _load_schemas_module()
DISCLOSURE_SCHEMA_VERSION = _SCHEMAS.DISCLOSURE_SCHEMA_VERSION
ONNX_SCHEMA_VERSION = _SCHEMAS.ONNX_SCHEMA_VERSION
ONNX_TENSOR_DATA_TYPE_STRING = _SCHEMAS.ONNX_TENSOR_DATA_TYPE_STRING
_PROTO_SCHEMAS = _SCHEMAS._PROTO_SCHEMAS
_ONNX_SCHEMAS = _SCHEMAS._ONNX_SCHEMAS
_extract_schema_proto_strings = _SCHEMAS.extract_schema_proto_strings
_pb_schema_for_location = _SCHEMAS.pb_schema_for_location
_extract_onnx_metadata_strings = _SCHEMAS.extract_onnx_metadata_strings
_self_test_proto_schemas = _SCHEMAS.self_test_proto_schemas
_self_test_onnx_schema = _SCHEMAS.self_test_onnx_schema

ALLOWED_ACTUATOR_KEYS = frozenset({
    "R", "actuator", "alpha", "armature", "control_law", "d_period_seconds",
    "deadzone_counts", "dtheta_stribeck", "friction_base", "friction_stribeck",
    "friction_viscous", "kt", "load_friction_external", "load_friction_external_stribeck",
    "load_friction_motor", "load_friction_motor_stribeck", "model", "startup_pwm_counts",
})
ALLOWED_SIM_WHEELS = frozenset({"mujoco-core", "numpy"})
CANONICAL_STL_HEADER_RE = re.compile(rb"^[A-Za-z0-9._-]+ exterior mesh\x00*$")
HASH_TOKEN_RE = re.compile(r"^--hash=[a-z0-9]+:[0-9a-fA-F]+$")
MAX_ARCHIVE_DEPTH = 8

# Public structural rules stay hardware- and vendor-neutral while catching
# accidental device paths, developer home paths, private lab IPs, CJK text, and board-driver re-entry.
# Vendor, CAD, revision-codename, and internal-domain lists belong in private DISCLOSURE_RULES_FILE.
STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dev-serial-path", re.compile(r"/dev/(?:ttyS|ttyUSB|ttyACM|i2c-|spidev)\w*")),
    ("raw-uart-device", re.compile(r"\bttyS(?:[1-9]\d*|0)\b")),
    ("developer-home-path", re.compile(
        r"(?:/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/|/root/[a-zA-Z0-9._-]+|"
        r"[A-Za-z]:[/\\]Users[/\\][a-zA-Z0-9._-]+[/\\]|~/code(?:/|\b))"
    )),
    ("board-crate-dir", re.compile(r"\bonboard[-_](?:board|gimbal)[-_]control\b")),
    ("board-io-crate", re.compile(r"\bonboard[-_]robot[-_]control[-_]board[-_]io\b")),
    ("usb-vid-pid-attr", re.compile(r"\bid(?:Vendor|Product)\b")),
    ("private-lab-ip", re.compile(
        r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b"
    )),
    ("cjk-text", re.compile(r"[\u4e00-\u9fff]")),
    ("cjk-escaped", re.compile(r"\\u\{?(?:4[eEfF]|[5-9][0-9a-fA-F])[0-9a-fA-F]{2}\}?")),
)
_UV_LOCK_PACKAGE_VERSION_RE = re.compile(
    r'version\s*=\s*"10\.\d+\.\d+\.\d+"|'
    r'https://files\.pythonhosted\.org/packages/[0-9a-f/]+/[A-Za-z0-9_.-]+-10\.\d+\.\d+\.\d+-[A-Za-z0-9_.-]+\.whl'
)
# Third-party RHEL/AlmaLinux Software Collections sysroot paths embedded in PyPI binary
# builds (e.g. onnxruntime's `/opt/rh/gcc-toolset-14/root/usr/include/c++/14/...`).
# Scrubbed ONLY before checking the public `developer-home-path` rule — NEVER for private rules.
_SCL_SYSROOT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9._/-])/opt/rh/(?:gcc-toolset|devtoolset)-\d+/root/usr/(?:include|lib(?:64)?|bin|share)/"
)

TEXT_EXTENSIONS = frozenset({
    "", ".c", ".cfg", ".conf", ".css", ".csv", ".h", ".html", ".in", ".ini",
    ".js", ".json", ".license", ".lock", ".md", ".mjs", ".py", ".rs", ".service",
    ".sh", ".svg", ".toml", ".ts", ".txt", ".urdf", ".xml", ".yaml", ".yml",
})
SKIP_DIRS = frozenset({".git"})
NON_GIT_SKIP_DIRS = frozenset({
    ".git", ".local-inputs", ".mypy_cache", ".venv", ".cache",
    ".pytest_cache", ".ruff_cache", "__pycache__", "build", "dist",
    "logs", "outputs", "runs", "target", "wandb",
})
SELF_RELATIVES = frozenset({Path("ci/check_disclosure.py"), Path("ci/disclosure_schemas.py")})
THIRD_PARTY_PYTHON_RE = re.compile(
    r"(?:^|!|/)python/(?:lib/python|include/|numpy/|numpy\.libs/|numpy-[^/]+\.dist-info/|mujoco/|mujoco_core-[^/]+\.dist-info/)"
)


def _canonical_stl_header(prefix: str | bytes | None) -> bytes | None:
    if prefix is None:
        return None
    if isinstance(prefix, str):
        raw = prefix.encode("ascii")
    elif isinstance(prefix, bytes):
        raw = prefix.rstrip(b"\x00") if len(prefix) == 80 else prefix
    else:
        raise ValueError("STL header prefix must be ASCII text or bytes")
    if not raw or len(raw) > 80 or b"\x00" in raw or any(b < 0x20 or b > 0x7E for b in raw):
        raise ValueError("STL header prefix must be 1..80 printable ASCII bytes")
    return raw.ljust(80, b"\x00")


def _read_rules_json(
    path: Path | None, *, require_rules: bool = False, show_snippets: bool = False
) -> tuple[dict[str, Any] | None, str]:
    if path is None:
        if require_rules:
            raise SystemExit("Disclosure check FAILED: --require-rules set without --rules or DISCLOSURE_RULES_FILE")
        return None, ""
    label = str(path) if show_snippets else "<redacted-rules-file>"
    try:
        if not path.is_file():
            raise SystemExit(f"Disclosure check FAILED: rules file not found: {label}")
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        raise SystemExit(f"Disclosure check FAILED: unable to read rules file: {label}") from None
    if not isinstance(raw, dict):
        raise SystemExit(f"Disclosure check FAILED: rules file has no patterns: {label}")
    return raw, label


def _compile_extra_rules(raw: dict[str, Any] | None, label: str) -> list[tuple[str, re.Pattern[str]]]:
    if raw is None:
        return []
    entries = raw.get("patterns")
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"Disclosure check FAILED: rules file has no patterns: {label}")
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for idx, entry in enumerate(entries, 1):
        flags = re.IGNORECASE if entry.get("ignore_case", True) else 0
        raw_name = str(entry.get("name", "")).strip()
        public_id = f"private-rule-{idx:02d}"
        compiled.append((f"{public_id}:{raw_name}" if raw_name else public_id, re.compile(entry["regex"], flags)))
    return compiled


def _load_rules_stl_header(raw: dict[str, Any] | None, label: str) -> bytes | None:
    if raw is None or raw.get("stl_header_prefix") is None:
        return None
    try:
        return _canonical_stl_header(raw["stl_header_prefix"])
    except (UnicodeEncodeError, ValueError):
        raise SystemExit(f"Disclosure check FAILED: invalid stl_header_prefix in rules file: {label}") from None


def _load_extra_rules(path: Path | None, *, require_rules: bool = False, show_snippets: bool = False) -> list[tuple[str, re.Pattern[str]]]:
    raw, label = _read_rules_json(path, require_rules=require_rules, show_snippets=show_snippets)
    return _compile_extra_rules(raw, label)


def _walk_code_const(const: object, found: list[str]) -> None:
    if isinstance(const, str):
        found.append(const)
    elif isinstance(const, bytes):
        found.append(const.decode("utf-8", errors="replace"))
    elif isinstance(const, types.CodeType):
        found.extend(_walk_code_strings(const))
    elif isinstance(const, (tuple, list, frozenset)):
        for item in const:
            _walk_code_const(item, found)


def _walk_code_strings(code: types.CodeType) -> list[str]:
    found: list[str] = []
    if code.co_filename:
        found.append(code.co_filename)
    if code.co_name:
        found.append(code.co_name)
    found.extend(name for name in code.co_names if isinstance(name, str))
    found.extend(name for name in code.co_varnames if isinstance(name, str))
    for const in code.co_consts:
        _walk_code_const(const, found)
    return found


def _extract_printable_strings(data: bytes, min_len: int = 4) -> str:
    matches = re.findall(rb"[ -~]{%d,}" % min_len, data)
    return "\n".join(m.decode("ascii", errors="ignore") for m in matches)


def _strip_requirements_comment(line: str) -> str:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return ""
    match = re.search(r"\s+#", line)
    return line[: match.start()].strip() if match is not None else line.strip()


class Scanner:
    _COMPRESSION_SUFFIXES = (".gz", ".xz", ".bz2")
    _TAR_SUFFIXES = (".tar.gz", ".tgz", ".crate", ".skill", ".tar.xz", ".txz", ".tar.bz2", ".tbz2", ".tar")
    _ARCHIVE_SUFFIXES = (*_TAR_SUFFIXES, ".zip", ".whl", ".gz", ".xz", ".a", ".rlib")
    _MAX_MEMBER_BYTES = 128 * 1024 * 1024
    _MAX_ARCHIVE_MEMBERS = 4096
    _MAX_TOTAL_DECOMPRESSED_BYTES = 512 * 1024 * 1024

    def __init__(
        self,
        extra_rules: list[tuple[str, re.Pattern[str]]],
        *,
        show_snippets: bool = False,
        stl_header: str | bytes | None = None,
    ) -> None:
        self.rules = [*STRUCTURAL_PATTERNS, *extra_rules]
        self.findings: list[str] = []
        self._decompressed_bytes = 0
        self._show_snippets = bool(show_snippets)
        self._stl_header = _canonical_stl_header(stl_header)
        self._chains: dict[str, tuple[tuple[str, str, str], ...]] = {}
        self._display_cache: dict[str, str] = {}

    def _display_rule(self, rule: str) -> str:
        if self._show_snippets:
            return rule
        prefix = ""
        body = rule
        if body.startswith("path:"):
            prefix = "path:"
            body = body[len("path:") :]
        if body.startswith("private-rule-"):
            body = body.split(":", 1)[0]
        return prefix + body

    @classmethod
    def _peeled_stems(cls, text: str) -> list[str]:
        candidates = [text]
        cur = text
        while True:
            lower = cur.lower()
            peeled = next((cur[: -len(ext)] for ext in cls._COMPRESSION_SUFFIXES if lower.endswith(ext) and len(cur) > len(ext)), None)
            if peeled is None:
                break
            candidates.append(peeled)
            cur = peeled
        return candidates

    def _mask_text_spans(self, text: str, mask: bytearray, offset: int) -> None:
        for candidate in self._peeled_stems(text):
            for _, pattern in self.rules:
                for match in pattern.finditer(candidate):
                    start, end = match.span()
                    if end > start:
                        mask[offset + start : offset + end] = b"\x01" * (end - start)

    def _render_chain(self, chain: tuple[tuple[str, str, str], ...]) -> str:
        raw_full = "".join(f"{sep}{raw}" for raw, _, sep in chain)
        mask = bytearray(len(raw_full))
        seg_ranges: list[tuple[int, int]] = []
        cursor = 0
        for raw, _, sep in chain:
            cursor += len(sep)
            start = cursor
            end = start + len(raw)
            seg_ranges.append((start, end))
            self._mask_text_spans(raw_full[:end], mask, 0)
            self._mask_text_spans(raw, mask, start)
            cursor = end

        out: list[str] = []
        for (raw, disp, sep), (start, end) in zip(chain, seg_ranges, strict=True):
            out.append(sep)
            if disp != raw or not any(mask[start:end]):
                out.append(disp)
                continue
            seg_mask = mask[start:end]
            idx = 0
            seg_len = len(raw)
            while idx < seg_len:
                if seg_mask[idx]:
                    out.append("<REDACTED>")
                    while idx < seg_len and seg_mask[idx]:
                        idx += 1
                else:
                    run_start = idx
                    while idx < seg_len and not seg_mask[idx]:
                        idx += 1
                    out.append(raw[run_start:idx])
        return "".join(out)

    def _display_for(self, location: str) -> str:
        if self._show_snippets:
            return location
        cached = self._display_cache.get(location)
        if cached is not None:
            return cached
        rendered = self._render_chain(self._chains.get(location, ((location, location, ""),)))
        self._display_cache[location] = rendered
        return rendered

    def _child_location(
        self,
        parent: str,
        member: str,
        *,
        sep: str = "!",
        display_member: str | None = None,
    ) -> str:
        raw = f"{parent}{sep}{member}"
        if not self._show_snippets:
            parent_chain = self._chains.get(parent, ((parent, parent, ""),))
            disp = member if display_member is None else display_member
            self._chains[raw] = (*parent_chain, (member, disp, sep))
            self._display_cache.pop(raw, None)
        return raw

    def _record(self, location: str, rule: str, detail: str, *, suffix: str = "") -> None:
        shown_rule = self._display_rule(rule)
        shown_loc = f"{self._display_for(location)}{suffix}"
        if self._show_snippets:
            snippet = detail.replace("\n", " ").strip()[:120]
            self.findings.append(f"{shown_loc} [{shown_rule}]: {snippet}")
        else:
            self.findings.append(f"{shown_loc} [{shown_rule}]")

    def _scan_text(self, location: str, text: str, *, label_suffix: str = "") -> None:
        skip_dev_home = bool(THIRD_PARTY_PYTHON_RE.search(location))
        is_uv_lock = Path(location.rsplit("!", 1)[-1]).name == "uv.lock"
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, pattern in self.rules:
                if skip_dev_home and rule_name in ("developer-home-path", "cjk-text"):
                    continue
                target_line = line
                if is_uv_lock and rule_name == "private-lab-ip":
                    target_line = _UV_LOCK_PACKAGE_VERSION_RE.sub("", target_line)
                elif rule_name == "developer-home-path":
                    target_line = _SCL_SYSROOT_PATH_RE.sub(" ", target_line)
                if pattern.search(target_line):
                    self._record(location, rule_name, line, suffix=f"{label_suffix}:{lineno}")

    def _scan_name(self, location: str) -> None:
        for rule_name, pattern in self.rules:
            if pattern.search(location):
                self._record(location, f"path:{rule_name}", location)

    def _check_parameters_json(self, location: str, data: bytes) -> None:
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._record(location, "parameters-json", f"Invalid JSON: {exc}")
            return
        if not isinstance(obj, dict):
            self._record(location, "parameters-json", "Expected JSON object")
            return
        unknown = sorted(set(obj.keys()) - ALLOWED_ACTUATOR_KEYS)
        if unknown:
            self._record(location, "parameters-json-keys", f"Disallowed keys: {unknown}")
        if obj.get("actuator") != "sampled_pd_motor":
            self._record(location, "parameters-json-actuator", f"Unexpected actuator={obj.get('actuator')!r}")
        if obj.get("control_law") != "sampled_pd_v1":
            self._record(location, "parameters-json-law", f"Unexpected control_law={obj.get('control_law')!r}")
        if obj.get("model") != "stribeck_load_v1":
            self._record(location, "parameters-json-model", f"Unexpected model={obj.get('model')!r}")

    def _check_requirements_options(self, location: str, lineno: int, tokens: list[str]) -> None:
        idx = 0
        while idx < len(tokens):
            opt = tokens[idx]
            if opt in ("--require-hashes", "--only-binary=:all:") or HASH_TOKEN_RE.match(opt):
                idx += 1
            elif opt == "--only-binary" and idx + 1 < len(tokens) and tokens[idx + 1] == ":all:":
                idx += 2
            else:
                self._record(location, "requirements-disallowed-option", f"Disallowed pip option {opt!r}", suffix=f":{lineno}")
                return

    def _check_requirements(self, location: str, text: str, *, enforce_sim_allowlist: bool) -> None:
        in_continuation = False
        for lineno, raw in enumerate(text.splitlines(), 1):
            cleaned = _strip_requirements_comment(raw)
            continues = cleaned.endswith("\\")
            body = cleaned[:-1].strip() if continues else cleaned
            if not body:
                in_continuation = continues
                continue
            tokens = body.split()
            if in_continuation:
                for token in tokens:
                    if not HASH_TOKEN_RE.match(token):
                        self._record(location, "requirements-continuation", f"Only --hash= tokens are allowed on continuation lines: {token!r}", suffix=f":{lineno}")
                in_continuation = continues
                continue
            if body.startswith("-"):
                self._check_requirements_options(location, lineno, tokens)
                in_continuation = continues
                continue
            spec = tokens[0]
            if any(marker in spec for marker in ("://", "@", "/", "\\")):
                self._record(location, "requirements-disallowed-source", f"Disallowed source: {spec!r}", suffix=f":{lineno}")
            elif enforce_sim_allowlist:
                pkg = re.split(r"[=<>!~\[]", spec, maxsplit=1)[0].replace("_", "-").lower()
                if pkg not in ALLOWED_SIM_WHEELS:
                    self._record(location, "sim-wheel-allowlist", f"Unapproved wheel {pkg!r}", suffix=f":{lineno}")
            for trailing in tokens[1:]:
                if not HASH_TOKEN_RE.match(trailing):
                    self._record(location, "requirements-disallowed-option", f"Invalid trailing token: {trailing!r}", suffix=f":{lineno}")
            in_continuation = continues

    def _check_stl(self, location: str, data: bytes) -> None:
        if len(data) < 84:
            self._record(location, "stl-header", "Binary STL shorter than 84 bytes")
            return
        header = data[:80]
        valid = header == self._stl_header if self._stl_header is not None else bool(CANONICAL_STL_HEADER_RE.fullmatch(header))
        if not valid:
            preview = header.rstrip(b"\x00").decode("utf-8", errors="replace")
            self._record(location, "stl-header", f"Non-canonical STL header: {preview!r}")
            return
        self._scan_text(location, header.rstrip(b"\x00").decode("ascii"), label_suffix=" (stl-header)")

    def _check_pyc(self, location: str, data: bytes) -> None:
        if len(data) <= 16:
            return
        try:
            code = marshal.loads(data[16:])
        except (ValueError, EOFError, TypeError):
            code = None
        if isinstance(code, types.CodeType):
            self._scan_text(location, "\n".join(_walk_code_strings(code)), label_suffix=" (pyc-ast)")
            return
        self._scan_text(location, _extract_printable_strings(data[16:]), label_suffix=" (pyc-strings)")

    def _check_binary_strings(self, location: str, data: bytes) -> None:
        skip_dev_home = bool(THIRD_PARTY_PYTHON_RE.search(location))
        for line in _extract_printable_strings(data, min_len=4).splitlines():
            for rule_name, pattern in self.rules:
                if skip_dev_home and rule_name in ("developer-home-path", "cjk-text"):
                    continue
                target_line = (
                    _SCL_SYSROOT_PATH_RE.sub(" ", line)
                    if rule_name == "developer-home-path"
                    else line
                )
                if pattern.search(target_line):
                    self._record(location, rule_name, line, suffix=" (binary)")

    def _check_pb(self, location: str, data: bytes) -> None:
        schema_name = _pb_schema_for_location(location)
        if schema_name is None:
            self._record(location, "protobuf-unknown-schema", "Unrecognized .pb filename/schema")
            self._check_binary_strings(location, data)
            return
        try:
            pb_strings = _extract_schema_proto_strings(data, schema_name)
        except (ValueError, UnicodeDecodeError) as exc:
            self._record(location, "protobuf-schema-error", str(exc))
            self._check_binary_strings(location, data)
            return
        for field_path, text in pb_strings:
            for rule_name, pattern in self.rules:
                if pattern.search(text):
                    self._record(location, rule_name, text, suffix=f" ({field_path})")

    def _scan_archive_bytes(self, location: str, lower: str, data: bytes, *, _depth: int) -> bool:
        is_archive = lower.endswith(self._ARCHIVE_SUFFIXES) or data.startswith((b"!<arch>\n", b"\x1f\x8b", b"\xfd7zXZ\x00"))
        if not is_archive:
            return False
        if _depth >= MAX_ARCHIVE_DEPTH:
            self._record(location, "archive-depth-exceeded", f"Nested archive depth exceeded {MAX_ARCHIVE_DEPTH}")
            return True
        if lower.endswith(self._TAR_SUFFIXES):
            self._scan_tar_bytes(location, data, _depth=_depth + 1)
            return True
        if lower.endswith((".zip", ".whl")):
            self._scan_zip_bytes(location, data, _depth=_depth + 1)
            return True
        if lower.endswith(".gz") or data.startswith(b"\x1f\x8b"):
            self._scan_single_compressed(location, lower, data, kind="gz", _depth=_depth + 1)
            return True
        if lower.endswith(".xz") or data.startswith(b"\xfd7zXZ\x00"):
            self._scan_single_compressed(location, lower, data, kind="xz", _depth=_depth + 1)
            return True
        self._scan_ar_bytes(location, data, _depth=_depth + 1)
        return True

    def _scan_single_compressed(self, location: str, lower: str, data: bytes, *, kind: str, _depth: int) -> None:
        ext = f".{kind}"
        disp = "gunzip" if kind == "gz" else "unxz"
        try:
            with (gzip.GzipFile(fileobj=io.BytesIO(data)) if kind == "gz" else lzma.LZMAFile(io.BytesIO(data))) as stream:
                inner = self._read_bounded_stream(location, stream)
        except (OSError, lzma.LZMAError):
            self._check_binary_strings(location, data)
            return
        if inner is None:
            return
        inner_name = Path(location[:-3]).name if lower.endswith(ext) and len(location) > 3 else disp
        self.scan_bytes(self._child_location(location, inner_name, display_member=disp), inner, _depth=_depth)

    def scan_bytes(self, location: str, data: bytes, *, _depth: int = 0) -> None:
        self._scan_name(location)
        lower = location.lower()
        if self._scan_archive_bytes(location, lower, data, _depth=_depth):
            return
        if lower.endswith(".stl"):
            self._check_stl(location, data)
            return
        if lower.endswith(".pyc"):
            self._check_pyc(location, data)
            return
        if lower.endswith(".onnx"):
            try:
                meta = _extract_onnx_metadata_strings(data)
            except ValueError as exc:
                self._record(location, "onnx-schema-error", str(exc))
                self._check_binary_strings(location, data)
                return
            self._scan_text(location, "\n".join(meta), label_suffix=" (onnx-meta)")
            return
        if lower.endswith(".pb"):
            self._check_pb(location, data)
            return
        if lower.endswith("/actuator/parameters.json") or lower == "actuator/parameters.json":
            self._check_parameters_json(location, data)
        if re.search(r"(?:^|[!/])(?:[^!/]*-)?requirements(?:-[^!/]+)?\.txt$", lower):
            enforce_sim = bool(re.search(r"(?:^|[!/])requirements-[^!/]+\.txt$", lower))
            self._check_requirements(location, data.decode("utf-8", errors="replace"), enforce_sim_allowlist=enforce_sim)
        if data.startswith((b"\x7fELF", b"\x00asm")):
            self._check_binary_strings(location, data)
            return
        suffix = Path(lower).suffix
        if suffix in TEXT_EXTENSIONS or b"\x00" not in data[:8192]:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                if suffix in TEXT_EXTENSIONS:
                    self._scan_text(location, data.decode("utf-8", errors="replace"))
                self._check_binary_strings(location, data)
                return
            self._scan_text(location, text)
            return
        self._check_binary_strings(location, data)

    def _read_bounded_stream(self, location: str, stream: Any, *, limit: int | None = None) -> bytes | None:
        cap = self._MAX_MEMBER_BYTES if limit is None else limit
        chunks: list[bytes] = []
        size = 0
        with stream:
            while True:
                chunk = stream.read(65536)
                if not chunk:
                    break
                size += len(chunk)
                self._decompressed_bytes += len(chunk)
                if size > cap:
                    self._record(location, "archive-size-limit", f"Decompressed archive entry exceeds {cap} bytes")
                    return None
                if self._decompressed_bytes > self._MAX_TOTAL_DECOMPRESSED_BYTES:
                    self._record(location, "archive-size-limit", f"Cumulative decompressed bytes exceed {self._MAX_TOTAL_DECOMPRESSED_BYTES}")
                    return None
                chunks.append(chunk)
        return b"".join(chunks)

    def _unwrap_compressed_tar(self, location: str, data: bytes) -> bytes | None:
        lower = location.lower()
        if lower.endswith((".tar.gz", ".tgz", ".crate")) or (lower.endswith(".skill") and data.startswith(b"\x1f\x8b")):
            return self._read_bounded_stream(location, gzip.GzipFile(fileobj=io.BytesIO(data)), limit=self._MAX_TOTAL_DECOMPRESSED_BYTES)
        if lower.endswith((".tar.xz", ".txz")):
            return self._read_bounded_stream(location, lzma.LZMAFile(io.BytesIO(data)), limit=self._MAX_TOTAL_DECOMPRESSED_BYTES)
        if lower.endswith((".tar.bz2", ".tbz2")):
            return self._read_bounded_stream(location, bz2.BZ2File(io.BytesIO(data)), limit=self._MAX_TOTAL_DECOMPRESSED_BYTES)
        return data

    def _scan_tar_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        try:
            tar_bytes = self._unwrap_compressed_tar(location, data)
        except (OSError, EOFError, lzma.LZMAError) as exc:
            self._record(location, "archive-corrupt", f"Unable to decompress tar archive: {exc}")
            return
        if tar_bytes is None:
            return
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as archive:
            members = archive.getmembers()
            if len(members) > self._MAX_ARCHIVE_MEMBERS:
                self._record(location, "archive-member-limit", f"Tar archive exceeds {self._MAX_ARCHIVE_MEMBERS} members")
                return
            for member in members:
                member_loc = self._child_location(location, member.name)
                if member.isdir():
                    self._scan_name(member_loc)
                    continue
                if member.issym() or member.islnk():
                    self._scan_name(member_loc)
                    if member.linkname:
                        self._scan_name(self._child_location(member_loc, member.linkname, sep=" -> "))
                    continue
                if not member.isfile() or self._check_skipped_runtime_artifact(member_loc, member.name.lstrip("./")):
                    continue
                extracted = archive.extractfile(member)
                if extracted is not None:
                    payload = self._read_bounded_stream(member_loc, extracted)
                    if payload is not None:
                        self.scan_bytes(member_loc, payload, _depth=_depth)

    def _scan_zip_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            if len(infos) > self._MAX_ARCHIVE_MEMBERS:
                self._record(location, "archive-member-limit", f"Zip archive exceeds {self._MAX_ARCHIVE_MEMBERS} members")
                return
            for info in infos:
                member_loc = self._child_location(location, info.filename)
                if info.is_dir():
                    self._scan_name(member_loc)
                    continue
                with archive.open(info, "r") as stream:
                    payload = self._read_bounded_stream(member_loc, stream)
                if payload is not None:
                    self.scan_bytes(member_loc, payload, _depth=_depth)

    @staticmethod
    def _decode_ar_member_name(name_text: str, payload: bytes, gnu_names: bytes) -> tuple[str, bytes]:
        if name_text.startswith("#1/"):
            try:
                ext_len = int(name_text[3:])
            except ValueError:
                ext_len = 0
            if 0 < ext_len <= len(payload):
                return payload[:ext_len].rstrip(b"\x00").decode("utf-8", errors="replace"), payload[ext_len:]
            return name_text, payload
        if name_text.startswith("/") and name_text[1:].isdigit():
            tail = gnu_names[int(name_text[1:]) :]
            sep = tail.find(b"/\n")
            if sep == -1:
                sep = tail.find(b"\n")
            raw_long = tail[:sep] if sep != -1 else tail
            return raw_long.rstrip(b"/").decode("utf-8", errors="replace"), payload
        return name_text.rstrip("/"), payload

    def _scan_ar_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        if not data.startswith(b"!<arch>\n"):
            self._check_binary_strings(location, data)
            return
        pos, end = 8, len(data)
        gnu_names = b""
        parsed_any = False
        while pos + 60 <= end:
            header = data[pos : pos + 60]
            if header[58:60] != b"`\n":
                self._check_binary_strings(location, data)
                return
            try:
                size = int(header[48:58].strip())
            except ValueError:
                self._check_binary_strings(location, data)
                return
            pos += 60
            if size < 0 or pos + size > end:
                self._check_binary_strings(location, data)
                return
            payload = data[pos : pos + size]
            pos += size + (size & 1)
            parsed_any = True
            name_text = header[0:16].decode("ascii", errors="replace").strip()
            if name_text == "//":
                gnu_names = payload
                continue
            if name_text in ("/", "/SYM64/"):
                continue
            member_name, payload = self._decode_ar_member_name(name_text, payload, gnu_names)
            self.scan_bytes(self._child_location(location, member_name), payload, _depth=_depth)
        if not parsed_any:
            self._check_binary_strings(location, data)

    def _check_skipped_runtime_artifact(self, location: str, rel: str) -> bool:
        if rel.startswith(("python/lib/python", "python/include/")):
            self._scan_name(location)
            return True
        if rel.startswith("wheelhouse/") and rel.endswith(".whl"):
            self._scan_name(location)
            wheel_pkg = Path(rel).name.split("-", 1)[0].replace("_", "-").lower()
            if wheel_pkg not in ALLOWED_SIM_WHEELS:
                self._record(location, "sim-wheel-allowlist", f"Unapproved wheel archive {Path(rel).name}")
            return True
        return False

    def scan_repo(self, repo: Path) -> None:
        repo = repo.resolve()
        if (repo / ".git").exists():
            tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=repo).split(b"\x00")
            untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo).split(b"\x00")
            paths = sorted({Path(raw.decode("utf-8")) for raw in (*tracked, *untracked) if raw})
        else:
            paths = []
            for dirpath, dirnames, filenames in os.walk(repo, followlinks=False):
                dirnames[:] = sorted(d for d in dirnames if d not in NON_GIT_SKIP_DIRS)
                rel_dir = Path(dirpath).relative_to(repo)
                for fname in sorted(filenames):
                    paths.append(rel_dir / fname if rel_dir != Path(".") else Path(fname))
        for rel in paths:
            if rel in SELF_RELATIVES or any(part in SKIP_DIRS for part in rel.parts):
                continue
            full = repo / rel
            if full.is_symlink():
                self._scan_name(rel.as_posix())
                self._scan_name(os.readlink(full))
            elif full.is_file():
                self.scan_bytes(rel.as_posix(), full.read_bytes())

    def scan_artifact(self, target: Path) -> None:
        target = target.resolve()
        if target.is_file():
            self.scan_bytes(target.name, target.read_bytes())
            return
        for entry in sorted(target.rglob("*")):
            if entry.is_symlink():
                self._scan_name(entry.relative_to(target).as_posix())
                self._scan_name(os.readlink(entry))
                continue
            if not entry.is_file():
                continue
            rel = entry.relative_to(target).as_posix()
            if self._check_skipped_runtime_artifact(rel, rel):
                continue
            self.scan_bytes(rel, entry.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, action="append", default=[], help="Git repository root to scan")
    parser.add_argument("--artifact", type=Path, action="append", default=[], help="Artifact file or directory to scan")
    parser.add_argument("--rules", type=Path, default=None, help="Optional JSON file with additional regex rules")
    parser.add_argument("--stl-header", default=None, help="Optional expected ASCII prefix for 80-byte binary STL headers")
    parser.add_argument("--require-rules", action="store_true", help="Fail closed without --rules or DISCLOSURE_RULES_FILE")
    parser.add_argument("--self-test-onnx", action="store_true", help="Run built-in protobuf/ONNX schema self-tests")
    parser.add_argument("--show-snippets", action="store_true", help="Include truncated snippets in stderr (avoid in public CI)")
    args = parser.parse_args()

    if args.self_test_onnx:
        _self_test_onnx_schema()
        if not args.repo and not args.artifact:
            print(
                f"Disclosure v{DISCLOSURE_SCHEMA_VERSION} schema self-test passed "
                f"(v0.6.0 Format 6 Skill/Library + pinned ONNX {ONNX_SCHEMA_VERSION[0]}, IR {ONNX_SCHEMA_VERSION[1]})"
            )
            return 0

    if not args.repo and not args.artifact:
        parser.error("Provide at least one --repo or --artifact path")

    rules_path = args.rules
    if rules_path is None and os.environ.get("DISCLOSURE_RULES_FILE"):
        rules_path = Path(os.environ["DISCLOSURE_RULES_FILE"])
    require_rules = args.require_rules or os.environ.get("DISCLOSURE_REQUIRE_RULES") == "1"

    raw_rules, rules_label = _read_rules_json(rules_path, require_rules=require_rules, show_snippets=args.show_snippets)
    extra_rules = _compile_extra_rules(raw_rules, rules_label)
    if args.stl_header is not None:
        try:
            stl_header = _canonical_stl_header(args.stl_header)
        except (UnicodeEncodeError, ValueError) as exc:
            raise SystemExit(f"Disclosure check FAILED: invalid --stl-header: {exc}") from None
    else:
        stl_header = _load_rules_stl_header(raw_rules, rules_label)
    scanner = Scanner(extra_rules, show_snippets=args.show_snippets, stl_header=stl_header)
    for repo in args.repo:
        scanner.scan_repo(repo)
    for artifact in args.artifact:
        scanner.scan_artifact(artifact)

    if scanner.findings:
        for finding in scanner.findings:
            print(finding, file=sys.stderr)
        print(f"Disclosure check FAILED: {len(scanner.findings)} finding(s)", file=sys.stderr)
        return 1

    print("Disclosure check passed: 0 findings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
