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
CANONICAL_STL_HEADER = b"M3.2 exterior mesh".ljust(80, b"\x00")
HASH_TOKEN_RE = re.compile(r"^--hash=[a-z0-9]+:[0-9a-fA-F]+$")
MAX_ARCHIVE_DEPTH = 8

# Public structural rules stay hardware- and vendor-neutral while catching
# accidental device paths, developer home paths, private lab IPs, and board-driver re-entry.
# Vendor, CAD, revision-codename, and internal-domain lists belong in private DISCLOSURE_RULES_FILE.
STRUCTURAL_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dev-serial-path", re.compile(r"/dev/(?:ttyS|ttyUSB|ttyACM|i2c-|spidev)\w*")),
    ("raw-uart-device", re.compile(r"\bttyS(?:[1-9]\d*|0)\b")),
    ("developer-home-path", re.compile(r"(?:/home/[a-zA-Z0-9._-]+/|/Users/[a-zA-Z0-9._-]+/)")),
    ("board-crate-dir", re.compile(r"\bonboard[-_](?:board|gimbal)[-_]control\b")),
    ("board-io-crate", re.compile(r"\bonboard[-_]robot[-_]control[-_]board[-_]io\b")),
    ("usb-vid-pid-attr", re.compile(r"\bid(?:Vendor|Product)\b")),
    ("private-lab-ip", re.compile(r"\b(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b")),
    ("cjk-text", re.compile(r"[\u4e00-\u9fff]")),
)

TEXT_EXTENSIONS = frozenset({
    "", ".c", ".cfg", ".conf", ".css", ".csv", ".h", ".html", ".in", ".ini",
    ".js", ".json", ".license", ".lock", ".md", ".mjs", ".py", ".rs", ".service",
    ".sh", ".svg", ".toml", ".ts", ".txt", ".urdf", ".xml", ".yaml", ".yml",
})
SKIP_DIRS = frozenset({".git"})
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


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        if shift == 63 and byte > 1:
            raise ValueError("Protobuf varint exceeds uint64")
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


# Complete closed Protobuf wire schemas from onboard-skill-execution-sdk (`library.rs`)
# and onboard-task-api (`identity.rs`, `choice.rs`, `value.rs`).
# Every declared field across all 15 messages is mapped to `(expected_wire_type, kind)`:
# `(0, "varint")`, `(2, "string")`, `(2, "sha256")`, or `(2, "<NestedMessage>")`.
# Unknown field numbers and unexpected wire types fail closed.
_PROTO_SCHEMAS: dict[str, dict[int, tuple[int, str]]] = {
    "VerificationReport": {
        1: (2, "sha256"),
        2: (2, "string"),
        3: (2, "sha256"),
        4: (0, "varint"),
        5: (0, "varint"),
    },
    "LibraryRelease": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "string"),
        4: (2, "SkillContract"),
        5: (2, "VerifiedEntry"),
        6: (2, "ReleaseRef"),
        7: (0, "varint"),
    },
    "SkillContract": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "TypeRef"),
        4: (2, "TypeRef"),
        5: (2, "ResultSlot"),
        6: (2, "string"),
        7: (0, "varint"),
        8: (0, "varint"),
        9: (2, "string"),
        10: (2, "string"),
        11: (2, "string"),
        12: (2, "ChoiceContract"),
        13: (2, "WalkPlan"),
    },
    "TypeRef": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "string"),
        4: (2, "string"),
        5: (0, "varint"),
    },
    "ResultSlot": {
        1: (2, "string"),
        2: (2, "TypeRef"),
        3: (2, "string"),
    },
    "ChoiceContract": {
        1: (0, "varint"),
        2: (2, "string"),
        3: (2, "Value"),
        4: (0, "varint"),
    },
    "Value": {
        1: (0, "varint"),
        2: (0, "varint"),
        3: (2, "WalkTarget"),
    },
    "WalkPlan": {
        1: (2, "WalkTarget"),
        2: (0, "varint"),
        3: (0, "varint"),
        4: (0, "varint"),
        5: (0, "varint"),
        6: (0, "varint"),
    },
    "WalkTarget": {
        1: (0, "varint"),
        2: (0, "varint"),
        3: (0, "varint"),
    },
    "VerifiedEntry": {
        1: (2, "SkillEntry"),
        2: (2, "sha256"),
        3: (2, "sha256"),
    },
    "SkillEntry": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "sha256"),
        4: (2, "sha256"),
        5: (2, "string"),
        6: (2, "string"),
        7: (2, "string"),
        8: (2, "EntryMetadata"),
    },
    "EntryMetadata": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "string"),
        4: (2, "EntryMaterial"),
        5: (2, "RequiredWarning"),
    },
    "EntryMaterial": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "sha256"),
        4: (0, "varint"),
    },
    "RequiredWarning": {
        1: (2, "string"),
        2: (2, "string"),
    },
    "ReleaseRef": {
        1: (2, "string"),
        2: (2, "string"),
        3: (2, "string"),
        4: (2, "sha256"),
    },
}


def _iter_proto_fields_strict(data: bytes):
    """Yield `(field_no, wire_type, payload_or_none)` strictly, rejecting malformed/truncated wire data."""
    for field_no, wire_type, payload, _varint in _iter_proto_fields_detailed(data):
        yield field_no, wire_type, payload


def _iter_proto_fields_detailed(data: bytes):
    """Yield `(field_no, wire_type, payload_or_none, varint_or_none)` strictly."""
    pos = 0
    end = len(data)
    while pos < end:
        tag, pos = _read_varint(data, pos)
        field_no = tag >> 3
        wire_type = tag & 7
        if field_no == 0:
            raise ValueError("Invalid protobuf field number 0")
        if wire_type == 0:
            value, pos = _read_varint(data, pos)
            yield field_no, wire_type, None, value
        elif wire_type == 1:
            if pos + 8 > end:
                raise ValueError("Truncated 64-bit protobuf field")
            pos += 8
            yield field_no, wire_type, None, None
        elif wire_type == 5:
            if pos + 4 > end:
                raise ValueError("Truncated 32-bit protobuf field")
            pos += 4
            yield field_no, wire_type, None, None
        elif wire_type == 2:
            length, pos = _read_varint(data, pos)
            if pos + length > end:
                raise ValueError("Truncated length-delimited protobuf field")
            payload = data[pos : pos + length]
            pos += length
            yield field_no, wire_type, payload, None
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _extract_schema_proto_strings(data: bytes, schema_name: str, *, _depth: int = 0) -> list[tuple[str, str]]:
    """Extract `(field_path, text)` pairs strictly according to the declared Protobuf contract."""
    if _depth > 16:
        raise ValueError(f"Protobuf nesting limit exceeded at {schema_name}")
    schema = _PROTO_SCHEMAS[schema_name]
    items: list[tuple[str, str]] = []
    for field_no, wire_type, payload in _iter_proto_fields_strict(data):
        spec = schema.get(field_no)
        if spec is None:
            raise ValueError(
                f"Unexpected protobuf field {schema_name}.{field_no} (wire_type={wire_type})"
            )
        expected_wire_type, kind = spec
        if wire_type != expected_wire_type:
            raise ValueError(
                f"Unexpected wire type {wire_type} for {schema_name}.{field_no} "
                f"(expected {expected_wire_type})"
            )
        if kind == "varint":
            continue
        if payload is None:
            raise ValueError(f"Missing payload for {schema_name}.{field_no}")
        if kind == "string":
            items.append((f"{schema_name}.{field_no}", payload.decode("utf-8")))
        elif kind == "sha256":
            if len(payload) != 32:
                raise ValueError(
                    f"Expected 32-byte SHA-256 digest in {schema_name}.{field_no}, got {len(payload)} bytes"
                )
        else:
            for child_path, text in _extract_schema_proto_strings(payload, kind, _depth=_depth + 1):
                items.append((f"{schema_name}.{field_no}/{child_path}", text))
    return items


def _pb_schema_for_location(location: str) -> str | None:
    member = location.rsplit("!", 1)[-1]
    name = Path(member.lower()).name
    if name.endswith(".verification.pb"):
        return "VerificationReport"
    if name == "library.pb" or name.endswith(".library.pb"):
        return "LibraryRelease"
    return None


def _decode_proto_str(payload: bytes) -> str:
    return payload.decode("utf-8", errors="replace").strip()


# Complete official ONNX protobuf schema map generated directly from
# onnx==1.23.2 (IR_VERSION=14) `onnx.onnx_ml_pb2.ModelProto.DESCRIPTOR`.
# Every field records `(allowed_wire_types, kind)` so unknown fields, wire-type
# mismatches, and non-numeric strings/bytes/metadata/external_data/submessages
# are handled strictly and fail closed.
ONNX_SCHEMA_VERSION = ("1.23.2", 14)
ONNX_TENSOR_DATA_TYPE_STRING = 8
_ONNX_SCHEMAS: dict[str, dict[int, tuple[tuple[int, ...], str]]] = {
    "onnx.ModelProto": {
        1: ((0,), "numeric"),  # ir_version
        2: ((2,), "string"),  # producer_name
        3: ((2,), "string"),  # producer_version
        4: ((2,), "string"),  # domain
        5: ((0,), "numeric"),  # model_version
        6: ((2,), "string"),  # doc_string
        7: ((2,), "onnx.GraphProto"),  # graph
        8: ((2,), "onnx.OperatorSetIdProto"),  # opset_import
        14: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
        20: ((2,), "onnx.TrainingInfoProto"),  # training_info
        25: ((2,), "onnx.FunctionProto"),  # functions
        26: ((2,), "onnx.DeviceConfigurationProto"),  # configuration
    },
    "onnx.OperatorSetIdProto": {
        1: ((2,), "string"),  # domain
        2: ((0,), "numeric"),  # version
    },
    "onnx.GraphProto": {
        1: ((2,), "onnx.NodeProto"),  # node
        2: ((2,), "string"),  # name
        5: ((2,), "onnx.TensorProto"),  # initializer
        10: ((2,), "string"),  # doc_string
        11: ((2,), "onnx.ValueInfoProto"),  # input
        12: ((2,), "onnx.ValueInfoProto"),  # output
        13: ((2,), "onnx.ValueInfoProto"),  # value_info
        14: ((2,), "onnx.TensorAnnotation"),  # quantization_annotation
        15: ((2,), "onnx.SparseTensorProto"),  # sparse_initializer
        16: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
    },
    "onnx.NodeProto": {
        1: ((2,), "string"),  # input
        2: ((2,), "string"),  # output
        3: ((2,), "string"),  # name
        4: ((2,), "string"),  # op_type
        5: ((2,), "onnx.AttributeProto"),  # attribute
        6: ((2,), "string"),  # doc_string
        7: ((2,), "string"),  # domain
        8: ((2,), "string"),  # overload
        9: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
        10: ((2,), "onnx.NodeDeviceConfigurationProto"),  # device_configurations
    },
    "onnx.AttributeProto": {
        1: ((2,), "string"),  # name
        2: ((5,), "numeric"),  # f
        3: ((0,), "numeric"),  # i
        4: ((2,), "string"),  # s
        5: ((2,), "onnx.TensorProto"),  # t
        6: ((2,), "onnx.GraphProto"),  # g
        7: ((5, 2), "numeric"),  # floats
        8: ((0, 2), "numeric"),  # ints
        9: ((2,), "string"),  # strings
        10: ((2,), "onnx.TensorProto"),  # tensors
        11: ((2,), "onnx.GraphProto"),  # graphs
        13: ((2,), "string"),  # doc_string
        14: ((2,), "onnx.TypeProto"),  # tp
        15: ((2,), "onnx.TypeProto"),  # type_protos
        20: ((0,), "numeric"),  # type
        21: ((2,), "string"),  # ref_attr_name
        22: ((2,), "onnx.SparseTensorProto"),  # sparse_tensor
        23: ((2,), "onnx.SparseTensorProto"),  # sparse_tensors
    },
    "onnx.TensorProto": {
        1: ((0, 2), "numeric"),  # dims
        2: ((0,), "numeric"),  # data_type
        3: ((2,), "onnx.TensorProto.Segment"),  # segment
        4: ((5, 2), "numeric"),  # float_data
        5: ((0, 2), "numeric"),  # int32_data
        6: ((2,), "string"),  # string_data
        7: ((0, 2), "numeric"),  # int64_data
        8: ((2,), "string"),  # name
        9: ((2,), "tensor_raw_data"),  # raw_data
        10: ((1, 2), "numeric"),  # double_data
        11: ((0, 2), "numeric"),  # uint64_data
        12: ((2,), "string"),  # doc_string
        13: ((2,), "onnx.StringStringEntryProto"),  # external_data
        14: ((0,), "numeric"),  # data_location
        16: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
    },
    "onnx.TensorProto.Segment": {
        1: ((0,), "numeric"),  # begin
        2: ((0,), "numeric"),  # end
    },
    "onnx.StringStringEntryProto": {
        1: ((2,), "string"),  # key
        2: ((2,), "string"),  # value
    },
    "onnx.SparseTensorProto": {
        1: ((2,), "onnx.TensorProto"),  # values
        2: ((2,), "onnx.TensorProto"),  # indices
        3: ((0, 2), "numeric"),  # dims
    },
    "onnx.TypeProto": {
        1: ((2,), "onnx.TypeProto.Tensor"),  # tensor_type
        4: ((2,), "onnx.TypeProto.Sequence"),  # sequence_type
        5: ((2,), "onnx.TypeProto.Map"),  # map_type
        6: ((2,), "string"),  # denotation
        7: ((2,), "onnx.TypeProto.Opaque"),  # opaque_type
        8: ((2,), "onnx.TypeProto.SparseTensor"),  # sparse_tensor_type
        9: ((2,), "onnx.TypeProto.Optional"),  # optional_type
    },
    "onnx.TypeProto.Tensor": {
        1: ((0,), "numeric"),  # elem_type
        2: ((2,), "onnx.TensorShapeProto"),  # shape
    },
    "onnx.TensorShapeProto": {
        1: ((2,), "onnx.TensorShapeProto.Dimension"),  # dim
    },
    "onnx.TensorShapeProto.Dimension": {
        1: ((0,), "numeric"),  # dim_value
        2: ((2,), "string"),  # dim_param
        3: ((2,), "string"),  # denotation
    },
    "onnx.TypeProto.Sequence": {
        1: ((2,), "onnx.TypeProto"),  # elem_type
    },
    "onnx.TypeProto.Map": {
        1: ((0,), "numeric"),  # key_type
        2: ((2,), "onnx.TypeProto"),  # value_type
    },
    "onnx.TypeProto.Optional": {
        1: ((2,), "onnx.TypeProto"),  # elem_type
    },
    "onnx.TypeProto.SparseTensor": {
        1: ((0,), "numeric"),  # elem_type
        2: ((2,), "onnx.TensorShapeProto"),  # shape
    },
    "onnx.TypeProto.Opaque": {
        1: ((2,), "string"),  # domain
        2: ((2,), "string"),  # name
    },
    "onnx.NodeDeviceConfigurationProto": {
        1: ((2,), "string"),  # configuration_id
        2: ((2,), "onnx.ShardingSpecProto"),  # sharding_spec
        3: ((0,), "numeric"),  # pipeline_stage
    },
    "onnx.ShardingSpecProto": {
        1: ((2,), "string"),  # tensor_name
        2: ((0, 2), "numeric"),  # device
        3: ((2,), "onnx.IntIntListEntryProto"),  # index_to_device_group_map
        4: ((2,), "onnx.ShardedDimProto"),  # sharded_dim
    },
    "onnx.IntIntListEntryProto": {
        1: ((0,), "numeric"),  # key
        2: ((0, 2), "numeric"),  # value
    },
    "onnx.ShardedDimProto": {
        1: ((0,), "numeric"),  # axis
        2: ((2,), "onnx.SimpleShardedDimProto"),  # simple_sharding
    },
    "onnx.SimpleShardedDimProto": {
        1: ((0,), "numeric"),  # dim_value
        2: ((2,), "string"),  # dim_param
        3: ((0,), "numeric"),  # num_shards
    },
    "onnx.ValueInfoProto": {
        1: ((2,), "string"),  # name
        2: ((2,), "onnx.TypeProto"),  # type
        3: ((2,), "string"),  # doc_string
        4: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
    },
    "onnx.TensorAnnotation": {
        1: ((2,), "string"),  # tensor_name
        2: ((2,), "onnx.StringStringEntryProto"),  # quant_parameter_tensor_names
    },
    "onnx.TrainingInfoProto": {
        1: ((2,), "onnx.GraphProto"),  # initialization
        2: ((2,), "onnx.GraphProto"),  # algorithm
        3: ((2,), "onnx.StringStringEntryProto"),  # initialization_binding
        4: ((2,), "onnx.StringStringEntryProto"),  # update_binding
    },
    "onnx.FunctionProto": {
        1: ((2,), "string"),  # name
        4: ((2,), "string"),  # input
        5: ((2,), "string"),  # output
        6: ((2,), "string"),  # attribute
        7: ((2,), "onnx.NodeProto"),  # node
        8: ((2,), "string"),  # doc_string
        9: ((2,), "onnx.OperatorSetIdProto"),  # opset_import
        10: ((2,), "string"),  # domain
        11: ((2,), "onnx.AttributeProto"),  # attribute_proto
        12: ((2,), "onnx.ValueInfoProto"),  # value_info
        13: ((2,), "string"),  # overload
        14: ((2,), "onnx.StringStringEntryProto"),  # metadata_props
    },
    "onnx.DeviceConfigurationProto": {
        1: ((2,), "string"),  # name
        2: ((0,), "numeric"),  # num_devices
        3: ((2,), "string"),  # device
    },
}


def _extract_onnx_schema_strings(data: bytes, schema_name: str, *, _depth: int = 0) -> list[str]:
    if _depth > 24:
        raise ValueError(f"ONNX protobuf nesting limit exceeded at {schema_name}")
    schema = _ONNX_SCHEMAS[schema_name]
    items: list[str] = []
    tensor_data_type: int | None = None
    tensor_raw_payloads: list[bytes] = []
    for field_no, wire_type, payload, varint in _iter_proto_fields_detailed(data):
        spec = schema.get(field_no)
        if spec is None:
            raise ValueError(
                f"Unexpected ONNX field {schema_name}.{field_no} (wire_type={wire_type})"
            )
        allowed_wire_types, kind = spec
        if wire_type not in allowed_wire_types:
            raise ValueError(
                f"Unexpected wire type {wire_type} for ONNX field {schema_name}.{field_no} "
                f"(expected one of {allowed_wire_types})"
            )
        if schema_name == "onnx.TensorProto" and field_no == 2 and varint is not None:
            if varint == 0:
                raise ValueError(
                    "ONNX TensorProto explicitly specifies UNDEFINED (0) data_type"
                )
            tensor_data_type = varint
            continue
        if kind == "numeric":
            continue
        if payload is None:
            raise ValueError(f"Missing length-delimited payload for ONNX field {schema_name}.{field_no}")
        if kind == "tensor_raw_data":
            tensor_raw_payloads.append(payload)
            continue
        if kind == "string":
            text = _decode_proto_str(payload)
            if text:
                items.append(text)
        else:
            items.extend(_extract_onnx_schema_strings(payload, kind, _depth=_depth + 1))
    if tensor_raw_payloads and (
        tensor_data_type is None
        or tensor_data_type == 0
        or tensor_data_type == ONNX_TENSOR_DATA_TYPE_STRING
    ):
        for raw_payload in tensor_raw_payloads:
            text = _decode_proto_str(raw_payload)
            if text:
                items.append(text)
    return items


def _extract_onnx_metadata_strings(data: bytes) -> list[str]:
    """Recursively extract all ONNX string, identifier, external_data, and metadata fields."""
    return _extract_onnx_schema_strings(data, "onnx.ModelProto")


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
                if skip_dev_home and rule_name in ("developer-home-path", "cjk-text"):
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
                if skip_dev_home and rule_name in ("developer-home-path", "cjk-text"):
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
            try:
                meta = _extract_onnx_metadata_strings(data)
            except ValueError as exc:
                self._record(location, "onnx-schema-error", str(exc))
                self._check_binary_strings(location, data)
                return
            self._scan_text(f"{location} (onnx-meta)", "\n".join(meta))
            return
        if lower.endswith(".pb"):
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
                        self._record(f"{location} ({field_path})", rule_name, text)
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
                if suffix in TEXT_EXTENSIONS:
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
                if member.issym() or member.islnk():
                    self._scan_name(member_loc)
                    if member.linkname:
                        self._scan_name(f"{member_loc} -> {member.linkname}")
                    continue
                if not member.isfile():
                    continue
                norm = member.name.lstrip("./")
                if self._check_skipped_runtime_artifact(member_loc, norm):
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
            if any(part in SKIP_DIRS for part in rel.parts):
                continue
            full = repo / rel
            if full.is_symlink():
                self._scan_name(rel.as_posix())
                self._scan_name(os.readlink(full))
                continue
            if not full.is_file():
                continue
            self.scan_bytes(rel.as_posix(), full.read_bytes())

    def _check_skipped_runtime_artifact(self, location: str, rel: str) -> bool:
        """Skip third-party CPython stdlib and verified upstream MuJoCo/NumPy wheels."""
        if rel.startswith("python/lib/python") or rel.startswith("python/include/"):
            self._scan_name(location)
            return True
        if rel.startswith("wheelhouse/") and rel.endswith(".whl"):
            self._scan_name(location)
            wheel_pkg = Path(rel).name.split("-", 1)[0].replace("_", "-").lower()
            if wheel_pkg not in ALLOWED_SIM_WHEELS:
                self._record(location, "sim-wheel-allowlist", f"Unapproved wheel archive {Path(rel).name}")
            return True
        return False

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


def _encode_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def _pb_varint(field_no: int, value: int) -> bytes:
    return _encode_varint((field_no << 3) | 0) + _encode_varint(value)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _self_test_onnx_schema() -> None:
    """Verify ONNX protobuf extraction coverage, fail-closed rejection, and optional official descriptor match."""
    # Synthetic wire-accurate ModelProto exercising AttributeProto.ints (8, varint & packed),
    # AttributeProto.strings (9), TensorProto.metadata_props (16), TensorProto.string_data (6),
    # TensorProto.raw_data (9) for STRING vs FLOAT, NodeProto.device_configurations (10),
    # and TypeProto.opaque_type (7).
    attr_strings = _pb_bytes(1, b"value_strings") + _pb_bytes(9, b"MARK_ATTR_STRINGS_9")
    attr_ints_unpacked = _pb_bytes(1, b"value_ints") + _pb_varint(8, 7) + _pb_varint(8, 42)
    attr_ints_packed = _pb_bytes(1, b"value_ints_packed") + _pb_bytes(8, _encode_varint(1) + _encode_varint(2))
    dev_cfg = _pb_bytes(1, b"MARK_DEV_CFG_10")
    node = (
        _pb_bytes(3, b"const_node")
        + _pb_bytes(4, b"Constant")
        + _pb_bytes(5, attr_strings)
        + _pb_bytes(5, attr_ints_unpacked)
        + _pb_bytes(5, attr_ints_packed)
        + _pb_bytes(10, dev_cfg)
    )
    meta_entry = _pb_bytes(1, b"k") + _pb_bytes(2, b"MARK_TENSOR_META_16")
    tensor_float = (
        _pb_varint(2, 1)  # FLOAT
        + _pb_bytes(8, b"w_float")
        + _pb_bytes(9, b"SKIP_FLOAT_WEIGHT_BYTES")
        + _pb_bytes(16, meta_entry)
    )
    tensor_str_data = (
        _pb_varint(2, ONNX_TENSOR_DATA_TYPE_STRING)
        + _pb_bytes(6, b"MARK_STRING_DATA_6")
        + _pb_bytes(8, b"w_str")
    )
    tensor_str_raw = (
        _pb_bytes(9, b"MARK_STRING_RAW_9")  # raw_data before data_type tests order-independence
        + _pb_varint(2, ONNX_TENSOR_DATA_TYPE_STRING)
        + _pb_bytes(8, b"w_str_raw")
    )
    opaque_type = _pb_bytes(7, _pb_bytes(1, b"MARK_OPAQUE_DOM") + _pb_bytes(2, b"MARK_OPAQUE_NAME"))
    value_info = _pb_bytes(1, b"in0") + _pb_bytes(2, opaque_type)
    graph = (
        _pb_bytes(1, node)
        + _pb_bytes(2, b"test_graph")
        + _pb_bytes(5, tensor_float)
        + _pb_bytes(5, tensor_str_data)
        + _pb_bytes(5, tensor_str_raw)
        + _pb_bytes(11, value_info)
    )
    model = _pb_varint(1, 10) + _pb_bytes(7, graph)
    extracted = _extract_onnx_metadata_strings(model)
    required_markers = (
        "MARK_ATTR_STRINGS_9",
        "MARK_DEV_CFG_10",
        "MARK_TENSOR_META_16",
        "MARK_STRING_DATA_6",
        "MARK_STRING_RAW_9",
        "MARK_OPAQUE_DOM",
        "MARK_OPAQUE_NAME",
    )
    for marker in required_markers:
        if marker not in extracted:
            raise RuntimeError(f"ONNX schema self-test missed marker {marker!r}: {extracted!r}")
    if "SKIP_FLOAT_WEIGHT_BYTES" in extracted:
        raise RuntimeError("ONNX schema self-test mistakenly extracted numeric FLOAT raw_data")

    # Unknown field must fail closed.
    try:
        _extract_onnx_metadata_strings(model + _pb_varint(15, 1))
    except ValueError:
        pass
    else:
        raise RuntimeError("ONNX schema self-test failed to reject unknown ModelProto field 15")

    # Wrong wire type on AttributeProto.strings (varint instead of bytes) must fail closed.
    bad_attr_model = _pb_bytes(7, _pb_bytes(1, _pb_bytes(5, _pb_varint(9, 123))))
    try:
        _extract_onnx_metadata_strings(bad_attr_model)
    except ValueError:
        pass
    else:
        raise RuntimeError("ONNX schema self-test failed to reject varint wire type on AttributeProto.strings")

    # Explicit TensorProto.data_type = UNDEFINED (0) with raw_data must fail closed.
    undef_tensor = _pb_varint(2, 0) + _pb_bytes(9, b"HIDDEN_UNDER_UNDEFINED_TYPE") + _pb_bytes(8, b"w_undef")
    undef_model = _pb_varint(1, 10) + _pb_bytes(7, _pb_bytes(2, b"g") + _pb_bytes(5, undef_tensor))
    try:
        _extract_onnx_metadata_strings(undef_model)
    except ValueError:
        pass
    else:
        raise RuntimeError("ONNX schema self-test failed to reject explicit TensorProto.data_type=UNDEFINED (0)")

    # When official `onnx` is installed, verify exact descriptor parity against ModelProto.DESCRIPTOR.
    try:
        import onnx
        from google.protobuf.descriptor import FieldDescriptor as FD
        from onnx import onnx_ml_pb2
    except ImportError:
        return

    wire_by_type = {
        FD.TYPE_DOUBLE: 1,
        FD.TYPE_FLOAT: 5,
        FD.TYPE_INT64: 0,
        FD.TYPE_UINT64: 0,
        FD.TYPE_INT32: 0,
        FD.TYPE_FIXED64: 1,
        FD.TYPE_FIXED32: 5,
        FD.TYPE_BOOL: 0,
        FD.TYPE_STRING: 2,
        FD.TYPE_MESSAGE: 2,
        FD.TYPE_BYTES: 2,
        FD.TYPE_UINT32: 0,
        FD.TYPE_ENUM: 0,
        FD.TYPE_SFIXED32: 5,
        FD.TYPE_SFIXED64: 1,
        FD.TYPE_SINT32: 0,
        FD.TYPE_SINT64: 0,
    }
    official: dict[str, dict[int, tuple[tuple[int, ...], str]]] = {}

    def walk(desc) -> None:
        if desc.full_name in official:
            return
        table: dict[int, tuple[tuple[int, ...], str]] = {}
        official[desc.full_name] = table
        for field in desc.fields:
            wire = wire_by_type[field.type]
            if field.type == FD.TYPE_MESSAGE:
                table[field.number] = ((2,), field.message_type.full_name)
                walk(field.message_type)
            elif desc.full_name == "onnx.TensorProto" and field.name == "raw_data":
                table[field.number] = ((2,), "tensor_raw_data")
            elif field.type in (FD.TYPE_STRING, FD.TYPE_BYTES):
                table[field.number] = ((2,), "string")
            else:
                table[field.number] = ((wire, 2) if field.is_repeated else (wire,), "numeric")

    walk(onnx_ml_pb2.ModelProto.DESCRIPTOR)
    if official != _ONNX_SCHEMAS:
        raise RuntimeError(
            f"ONNX schema table drifted from installed onnx {onnx.__version__} (IR {onnx.IR_VERSION})"
        )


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
    parser.add_argument(
        "--self-test-onnx",
        action="store_true",
        help="Run built-in ONNX protobuf schema coverage and fail-closed regression checks",
    )
    args = parser.parse_args()

    if args.self_test_onnx:
        _self_test_onnx_schema()
        if not args.repo and not args.artifact:
            print(f"ONNX schema self-test passed (pinned ONNX {ONNX_SCHEMA_VERSION[0]}, IR {ONNX_SCHEMA_VERSION[1]})")
            return 0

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
