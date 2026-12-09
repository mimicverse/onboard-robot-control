#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Verify public repositories and release artifacts stay hardware-neutral."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import lzma
import marshal
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import types
import zipfile


ALLOWED_ACTUATOR_KEYS = frozenset({
    "R",
    "actuator",
    "alpha",
    "armature",
    "control_law",
    "d_period_seconds",
    "deadzone_counts",
    "dtheta_stribeck",
    "friction_base",
    "friction_stribeck",
    "friction_viscous",
    "kt",
    "load_friction_external",
    "load_friction_external_stribeck",
    "load_friction_motor",
    "load_friction_motor_stribeck",
    "model",
    "startup_pwm_counts",
})
ALLOWED_SIM_WHEELS = frozenset({"mujoco-core", "numpy"})
CANONICAL_STL_HEADER = b"Gorino M3.2 exterior mesh".ljust(80, b"\x00")
HASH_TOKEN_RE = re.compile(r"^--hash=[a-z0-9]+:[0-9a-fA-F]+$")
MAX_ARCHIVE_DEPTH = 8

# Public structural rules avoid naming confidential part numbers while catching
# accidental hardware paths, developer home paths, and board-driver re-entry.
STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dev-serial-path", re.compile(r"/dev/(?:ttyS|ttyUSB|ttyACM|i2c-|spidev)\w*")),
    ("raw-uart-device", re.compile(r"\bttyS(?:[1-9]\d*|0)\b")),
    ("developer-home-path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)")),
    ("board-crate-dir", re.compile(r"\bonboard[-_](?:board|gimbal)[-_]control\b")),
    ("board-io-crate", re.compile(r"\bonboard[-_]robot[-_]control[-_]board[-_]io\b")),
    ("usb-vid-pid-attr", re.compile(r"\b(?:idVendor|idProduct)\b")),
)

TEXT_EXTENSIONS = frozenset({
    "", ".c", ".cfg", ".conf", ".css", ".csv", ".h", ".html", ".in", ".ini",
    ".js", ".json", ".license", ".lock", ".md", ".mjs", ".py", ".rs", ".service",
    ".sh", ".svg", ".toml", ".ts", ".txt", ".urdf", ".xml", ".yaml", ".yml",
})
SKIP_DIRS = frozenset({".git"})
SELF_RELATIVE = Path("ci/check_disclosure.py")
THIRD_PARTY_PYTHON_RE = re.compile(
    r"(?:^|!|/)python/(?:lib/python|include/|numpy/|numpy\.libs/|numpy-[^/]+\.dist-info/|mujoco/|mujoco_core-[^/]+\.dist-info/)"
)


def _load_extra_rules(
    path: Path | None,
    *,
    require_rules: bool = False,
) -> list[tuple[str, re.Pattern[str]]]:
    if path is None:
        if require_rules:
            raise SystemExit("Disclosure check FAILED: --require-rules set without --rules or DISCLOSURE_RULES_FILE")
        return []
    if not path.is_file():
        raise SystemExit(f"Disclosure check FAILED: rules file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    entries = raw.get("patterns")
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"Disclosure check FAILED: rules file has no patterns: {path}")
    compiled: list[tuple[str, re.Pattern[str]]] = []
    for entry in entries:
        flags = re.IGNORECASE if entry.get("ignore_case", True) else 0
        compiled.append((entry["name"], re.compile(entry["regex"], flags)))
    return compiled


def _walk_code_strings(code: types.CodeType) -> list[str]:
    found: list[str] = []
    if code.co_filename:
        found.append(code.co_filename)
    if code.co_name:
        found.append(code.co_name)
    found.extend(name for name in code.co_names if isinstance(name, str))
    found.extend(name for name in code.co_varnames if isinstance(name, str))
    for const in code.co_consts:
        if isinstance(const, str):
            found.append(const)
        elif isinstance(const, bytes):
            found.append(const.decode("utf-8", errors="replace"))
        elif isinstance(const, types.CodeType):
            found.extend(_walk_code_strings(const))
    return found


def _extract_printable_strings(data: bytes, min_len: int = 4) -> str:
    matches = re.findall(rb"[ -~]{%d,}" % min_len, data)
    return "\n".join(m.decode("ascii", errors="ignore") for m in matches)


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
    raise ValueError("Truncated protobuf varint")


def _iter_proto_fields(data: bytes):
    """Yield `(field_no, wire_type, payload_or_none)` pairs, stopping cleanly on truncation."""
    pos = 0
    end = len(data)
    try:
        while pos < end:
            tag, pos = _read_varint(data, pos)
            field_no = tag >> 3
            wire_type = tag & 7
            if wire_type == 0:
                _, pos = _read_varint(data, pos)
                yield field_no, wire_type, None
            elif wire_type == 1:
                if pos + 8 > end:
                    break
                pos += 8
                yield field_no, wire_type, None
            elif wire_type == 5:
                if pos + 4 > end:
                    break
                pos += 4
                yield field_no, wire_type, None
            elif wire_type == 2:
                length, pos = _read_varint(data, pos)
                if pos + length > end:
                    break
                payload = data[pos : pos + length]
                pos += length
                yield field_no, wire_type, payload
            else:
                break
    except ValueError:
        return


def _decode_proto_str(payload: bytes) -> str:
    return payload.decode("utf-8", errors="replace").strip()


def _extract_onnx_attribute_strings(data: bytes) -> list[str]:
    """Extract string fields from an ONNX AttributeProto (1=name, 4=s, 8=strings, 13=doc_string)."""
    items: list[str] = []
    for field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type != 2 or payload is None:
            continue
        if field_no in (1, 4, 8, 13):
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
    return items


def _extract_onnx_node_strings(data: bytes) -> list[str]:
    """Extract string fields from an ONNX NodeProto."""
    items: list[str] = []
    for field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type != 2 or payload is None:
            continue
        if field_no in (1, 2, 3, 4, 6, 7):
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
        elif field_no == 5:
            items.extend(_extract_onnx_attribute_strings(payload))
    return items


def _extract_onnx_named_proto_strings(data: bytes, string_fields: tuple[int, ...]) -> list[str]:
    items: list[str] = []
    for field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type == 2 and payload is not None and field_no in string_fields:
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
    return items


def _extract_onnx_graph_strings(data: bytes) -> list[str]:
    """Extract metadata and identifier strings from an ONNX GraphProto (field 7)."""
    items: list[str] = []
    # GraphProto fields: 1=node, 2=name, 5=initializer (TensorProto: 8=name, 12=doc_string),
    # 10=doc_string, 11=input, 12=output, 13=value_info (ValueInfoProto: 1=name, 3=doc_string)
    for field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type != 2 or payload is None:
            continue
        if field_no in (2, 10):
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
        elif field_no == 1:
            items.extend(_extract_onnx_node_strings(payload))
        elif field_no == 5:
            items.extend(_extract_onnx_named_proto_strings(payload, (8, 12)))
        elif field_no in (11, 12, 13):
            items.extend(_extract_onnx_named_proto_strings(payload, (1, 3)))
    return items


def _extract_onnx_metadata_strings(data: bytes) -> list[str]:
    """Extract top-level strings, graph metadata/names (field 7), and metadata_props."""
    strings: list[str] = []
    # ModelProto fields: 2=producer_name, 3=producer_version, 4=domain,
    # 6=doc_string, 7=graph (GraphProto), 14=metadata_props (key/value strings)
    for field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type != 2 or payload is None:
            continue
        if field_no in (2, 3, 4, 6):
            text = _decode_proto_str(payload)
            if text:
                strings.append(text)
        elif field_no == 7:
            strings.extend(_extract_onnx_graph_strings(payload))
        elif field_no == 14:
            strings.extend(_extract_onnx_kv(payload))
    return strings


def _extract_onnx_kv(data: bytes) -> list[str]:
    items: list[str] = []
    for _field_no, wire_type, payload in _iter_proto_fields(data):
        if wire_type == 2 and payload is not None:
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
    return items


def _strip_requirements_comment(line: str) -> str:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return ""
    # Pip treats `#` as an inline comment only when preceded by whitespace.
    match = re.search(r"\s+#", line)
    if match is not None:
        return line[: match.start()].strip()
    return line.strip()


class Scanner:
    def __init__(self, extra_rules: list[tuple[str, re.Pattern[str]]]) -> None:
        self.rules = [*STRUCTURAL_PATTERNS, *extra_rules]
        self.findings: list[str] = []

    def _record(self, location: str, rule: str, detail: str) -> None:
        snippet = detail.replace("\n", " ").strip()[:120]
        self.findings.append(f"{location} [{rule}]: {snippet}")

    def _scan_text(self, location: str, text: str) -> None:
        skip_dev_home = bool(THIRD_PARTY_PYTHON_RE.search(location))
        for lineno, line in enumerate(text.splitlines(), 1):
            for rule_name, pattern in self.rules:
                if skip_dev_home and rule_name == "developer-home-path":
                    continue
                if pattern.search(line):
                    self._record(f"{location}:{lineno}", rule_name, line)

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
                        self._record(
                            f"{location}:{lineno}",
                            "requirements-continuation",
                            f"Only --hash= tokens are allowed on continuation lines: {token!r}",
                        )
                in_continuation = continues
                continue

            if body.startswith("-"):
                idx = 0
                while idx < len(tokens):
                    token = tokens[idx]
                    if token == "--require-hashes" or HASH_TOKEN_RE.match(token):
                        idx += 1
                    elif token == "--only-binary=:all:":
                        idx += 1
                    elif token == "--only-binary" and idx + 1 < len(tokens) and tokens[idx + 1] == ":all:":
                        idx += 2
                    else:
                        self._record(
                            f"{location}:{lineno}",
                            "requirements-disallowed-option",
                            f"Disallowed pip option {token!r}",
                        )
                        break
                in_continuation = continues
                continue

            spec = tokens[0]
            if any(marker in spec for marker in ("://", "@", "/", "\\")):
                self._record(
                    f"{location}:{lineno}",
                    "requirements-disallowed-source",
                    f"Direct URL, VCS, or path requirement is disallowed: {spec!r}",
                )
            elif enforce_sim_allowlist:
                pkg = re.split(r"[=<>!~\[]", spec, maxsplit=1)[0].replace("_", "-").lower()
                if pkg not in ALLOWED_SIM_WHEELS:
                    self._record(f"{location}:{lineno}", "sim-wheel-allowlist", f"Unapproved wheel {pkg!r}")

            for trailing in tokens[1:]:
                if not HASH_TOKEN_RE.match(trailing):
                    self._record(
                        f"{location}:{lineno}",
                        "requirements-disallowed-option",
                        f"Only --hash= tokens may follow a pinned requirement: {trailing!r}",
                    )
            in_continuation = continues

    def _check_stl(self, location: str, data: bytes) -> None:
        if len(data) < 84:
            self._record(location, "stl-header", "Binary STL shorter than 84 bytes")
            return
        header = data[:80]
        if header != CANONICAL_STL_HEADER:
            preview = header.rstrip(b"\x00").decode("utf-8", errors="replace")
            self._record(location, "stl-header", f"Non-canonical STL header: {preview!r}")

    def _check_pyc(self, location: str, data: bytes) -> None:
        if len(data) <= 16:
            return
        try:
            code = marshal.loads(data[16:])
        except (ValueError, EOFError, TypeError):
            # Bytecode from a different Python minor version: fall back to printable ASCII scan.
            self._scan_text(f"{location} (strings)", _extract_printable_strings(data))
            return
        if isinstance(code, types.CodeType):
            strings = _walk_code_strings(code)
            self._scan_text(f"{location} (pyc-ast)", "\n".join(strings))

    def _check_binary_strings(self, location: str, data: bytes) -> None:
        skip_dev_home = bool(THIRD_PARTY_PYTHON_RE.search(location))
        strings = _extract_printable_strings(data, min_len=4)
        for line in strings.splitlines():
            for rule_name, pattern in self.rules:
                if skip_dev_home and rule_name == "developer-home-path":
                    continue
                if pattern.search(line):
                    self._record(f"{location} (binary)", rule_name, line)

    def scan_bytes(self, location: str, data: bytes, *, _depth: int = 0) -> None:
        self._scan_name(location)
        lower = location.lower()

        if _depth < MAX_ARCHIVE_DEPTH:
            if lower.endswith((".tar.gz", ".tgz", ".crate", ".tar.xz", ".txz", ".tar.bz2", ".tbz2", ".tar")):
                self._scan_tar_bytes(location, data, _depth=_depth + 1)
                return
            if lower.endswith((".zip", ".whl")):
                self._scan_zip_bytes(location, data, _depth=_depth + 1)
                return
            if lower.endswith(".gz"):
                try:
                    inner = gzip.decompress(data)
                except OSError:
                    self._check_binary_strings(location, data)
                    return
                inner_name = location[:-3] if len(location) > 3 else f"{location}!gunzip"
                self.scan_bytes(f"{location}!{Path(inner_name).name}", inner, _depth=_depth + 1)
                return
            if lower.endswith(".xz"):
                try:
                    inner = lzma.decompress(data)
                except lzma.LZMAError:
                    self._check_binary_strings(location, data)
                    return
                inner_name = location[:-3] if len(location) > 3 else f"{location}!unxz"
                self.scan_bytes(f"{location}!{Path(inner_name).name}", inner, _depth=_depth + 1)
                return
            if data.startswith(b"!<arch>\n") or lower.endswith((".a", ".rlib")):
                self._scan_ar_bytes(location, data, _depth=_depth + 1)
                return

        if lower.endswith(".stl"):
            self._check_stl(location, data)
            return
        if lower.endswith(".pyc"):
            self._check_pyc(location, data)
            return
        if lower.endswith(".onnx"):
            meta = _extract_onnx_metadata_strings(data)
            self._scan_text(f"{location} (onnx-meta)", "\n".join(meta))
            return
        if lower.endswith("/actuator/parameters.json") or lower == "actuator/parameters.json":
            self._check_parameters_json(location, data)
        if re.search(r"(?:^|[!/])(?:[^!/]*-)?requirements(?:-[^!/]+)?\.txt$", lower):
            enforce_sim = bool(re.search(r"(?:^|[!/])requirements-[^!/]+\.txt$", lower))
            self._check_requirements(
                location,
                data.decode("utf-8", errors="replace"),
                enforce_sim_allowlist=enforce_sim,
            )

        if data.startswith(b"\x7fELF") or data.startswith(b"\x00asm"):
            self._check_binary_strings(location, data)
            return

        suffix = Path(lower).suffix
        if suffix in TEXT_EXTENSIONS or b"\x00" not in data[:8192]:
            try:
                text = data.decode("utf-8")
            except UnicodeDecodeError:
                self._scan_text(location, data.decode("utf-8", errors="replace"))
                self._check_binary_strings(location, data)
                return
            self._scan_text(location, text)
            return

        self._check_binary_strings(location, data)

    def _scan_tar_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as archive:
            for member in archive.getmembers():
                member_loc = f"{location}!{member.name}"
                if member.isdir():
                    self._scan_name(member_loc)
                    continue
                if not member.isfile():
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                with extracted:
                    self.scan_bytes(member_loc, extracted.read(), _depth=_depth)

    def _scan_zip_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                member_loc = f"{location}!{info.filename}"
                if info.is_dir():
                    self._scan_name(member_loc)
                    continue
                self.scan_bytes(member_loc, archive.read(info.filename), _depth=_depth)

    def _scan_ar_bytes(self, location: str, data: bytes, *, _depth: int) -> None:
        if not data.startswith(b"!<arch>\n"):
            self._check_binary_strings(location, data)
            return
        pos = 8
        end = len(data)
        gnu_names = b""
        parsed_any = False
        while pos + 60 <= end:
            header = data[pos : pos + 60]
            if header[58:60] != b"`\n":
                self._check_binary_strings(location, data)
                return
            raw_name = header[0:16]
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

            name_text = raw_name.decode("ascii", errors="replace").strip()
            if name_text == "//":
                gnu_names = payload
                continue
            if name_text in ("/", "/SYM64/"):
                continue
            if name_text.startswith("#1/"):
                try:
                    ext_len = int(name_text[3:])
                except ValueError:
                    ext_len = 0
                if 0 < ext_len <= len(payload):
                    member_name = payload[:ext_len].rstrip(b"\x00").decode("utf-8", errors="replace")
                    payload = payload[ext_len:]
                else:
                    member_name = name_text
            elif name_text.startswith("/") and name_text[1:].isdigit():
                offset = int(name_text[1:])
                tail = gnu_names[offset:]
                sep = tail.find(b"/\n")
                if sep == -1:
                    sep = tail.find(b"\n")
                raw_long = tail[:sep] if sep != -1 else tail
                member_name = raw_long.rstrip(b"/").decode("utf-8", errors="replace")
            else:
                member_name = name_text.rstrip("/")
            self.scan_bytes(f"{location}!{member_name}", payload, _depth=_depth)
        if not parsed_any:
            self._check_binary_strings(location, data)

    def scan_repo(self, repo: Path) -> None:
        repo = repo.resolve()
        tracked = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=repo
        ).split(b"\x00")
        untracked = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo
        ).split(b"\x00")
        paths = sorted({
            Path(raw.decode("utf-8"))
            for raw in (*tracked, *untracked)
            if raw
        })
        for rel in paths:
            if rel == SELF_RELATIVE or any(part in SKIP_DIRS for part in rel.parts):
                continue
            full = repo / rel
            if full.is_symlink():
                self._scan_name(rel.as_posix())
                self._scan_name(os.readlink(full))
                continue
            if not full.is_file():
                continue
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
            # Skip third-party CPython stdlib and verified upstream MuJoCo/NumPy wheels
            # while always checking wheel filenames and all first-party files/binaries/archives.
            if rel.startswith("python/lib/python") or rel.startswith("python/include/"):
                self._scan_name(rel)
                continue
            if rel.startswith("wheelhouse/") and rel.endswith(".whl"):
                self._scan_name(rel)
                wheel_pkg = Path(rel).name.split("-", 1)[0].replace("_", "-").lower()
                if wheel_pkg in ALLOWED_SIM_WHEELS:
                    continue
                self._record(rel, "sim-wheel-allowlist", f"Unapproved wheel archive {Path(rel).name}")
                continue
            self.scan_bytes(rel, entry.read_bytes())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, action="append", default=[], help="Git repository root to scan")
    parser.add_argument("--artifact", type=Path, action="append", default=[], help="Artifact file or directory to scan")
    parser.add_argument("--rules", type=Path, default=None, help="Optional JSON file with additional regex rules")
    parser.add_argument(
        "--require-rules",
        action="store_true",
        help="Fail closed if no extra rules file was supplied via --rules or DISCLOSURE_RULES_FILE",
    )
    args = parser.parse_args()

    if not args.repo and not args.artifact:
        parser.error("Provide at least one --repo or --artifact path")

    rules_path = args.rules
    if rules_path is None and os.environ.get("DISCLOSURE_RULES_FILE"):
        rules_path = Path(os.environ["DISCLOSURE_RULES_FILE"])
    require_rules = args.require_rules or os.environ.get("DISCLOSURE_REQUIRE_RULES") == "1"

    scanner = Scanner(_load_extra_rules(rules_path, require_rules=require_rules))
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
