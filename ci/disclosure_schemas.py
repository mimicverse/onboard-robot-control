# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Closed v0.6.0 Protobuf and ONNX wire schemas for hardware-neutral disclosure checking."""

from __future__ import annotations

import struct
from pathlib import Path

DISCLOSURE_SCHEMA_VERSION = "4.0.0"
ONNX_SCHEMA_VERSION = ("1.23.2", 14)
ONNX_TENSOR_DATA_TYPE_STRING = 8
MAX_SKILL_PROTO_DEPTH = 16
MAX_ONNX_PROTO_DEPTH = 24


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


def _read_proto_field_strict(data: bytes, pos: int) -> tuple[int, int, bytes | None, int | None, int]:
    """Decode one protobuf field strictly, returning `(field_no, wire_type, payload, varint, next_pos)`."""
    end = len(data)
    tag, pos = _read_varint(data, pos)
    field_no = tag >> 3
    wire_type = tag & 7
    if field_no == 0:
        raise ValueError("Invalid protobuf field number 0")
    if wire_type == 0:
        value, pos = _read_varint(data, pos)
        return field_no, wire_type, None, value, pos
    if wire_type == 1:
        if pos + 8 > end:
            raise ValueError("Truncated 64-bit protobuf field")
        return field_no, wire_type, None, None, pos + 8
    if wire_type == 5:
        if pos + 4 > end:
            raise ValueError("Truncated 32-bit protobuf field")
        return field_no, wire_type, None, None, pos + 4
    if wire_type == 2:
        length, pos = _read_varint(data, pos)
        if pos + length > end:
            raise ValueError("Truncated length-delimited protobuf field")
        return field_no, wire_type, data[pos : pos + length], None, pos + length
    raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _iter_proto_fields_detailed(data: bytes):
    """Unified strict protobuf wire walker yielding `(field_no, wire_type, payload, varint)`."""
    pos = 0
    end = len(data)
    while pos < end:
        field_no, wire_type, payload, varint, pos = _read_proto_field_strict(data, pos)
        yield field_no, wire_type, payload, varint


# Closed v0.6.0 (Format 6) Protobuf wire schemas matching `onboard-skill-sdk`.
# Retired tags `SkillEntry.11` (SandboxedProgram), `SkillContract.11` (ChoiceContract),
# `SkillContract.13` (WalkPlan), `ChannelValues.2` (hold_duration_ms),
# `SkillInterfaceSpec.2` (operations), `SkillInterfaceSpec.4` (max_hold_duration_ms),
# `VerificationReport.2`, and `VerificationReport.9` are omitted so they fail closed.
_V = ((0,), "varint")
_BOOL = ((0,), "bool")
_F64 = ((1,), "fixed64")
_PF64 = ((1, 2), "packed_fixed64")
_STR = ((2,), "string")
_SHA = ((2,), "sha256")


def _msg(name: str) -> tuple[tuple[int, ...], str]:
    return ((2,), name)


_PROTO_SCHEMAS: dict[str, dict[int, tuple[tuple[int, ...], str]]] = {
    "LibraryRelease": {
        1: _V, 2: _STR, 3: _STR, 4: _STR, 5: _msg("SkillEntry"), 6: _msg("VerificationReport"),
    },
    "SkillEntry": {
        1: _msg("SkillIdentity"), 2: _msg("SkillContract"), 3: _msg("EntryMetadata"),
        4: _msg("EvidenceContract"), 10: _msg("DeclarativePolicy"),
        20: _msg("ArtifactRef"),
    },
    "SkillIdentity": {1: _STR, 2: _STR, 3: _STR, 4: _STR},
    "SkillContract": {
        1: _STR, 2: _STR, 3: _msg("TypeRef"), 4: _msg("TypeRef"), 5: _msg("ResultSlot"),
        6: _STR, 7: _V, 8: _V, 9: _STR, 10: _STR,
        12: _msg("SkillInterfaceSpec"),
    },
    "TypeRef": {1: _STR, 2: _STR, 3: _STR, 4: _STR, 5: _V},
    "ResultSlot": {1: _STR, 2: _msg("TypeRef"), 3: _STR},
    "ChannelValues": {1: _msg("ChannelValue")},
    "ChannelValue": {1: _STR, 2: _V},
    "SkillInterfaceSpec": {1: _V, 3: _msg("ChannelSpec"), 5: _V, 6: _BOOL},
    "ChannelSpec": {
        1: _STR, 2: _V, 3: _V, 4: _V, 5: _V, 6: _V, 7: _V, 8: _V,
        9: _STR, 10: _STR, 11: _msg("ChannelUiHint"),
    },
    "ChannelUiHint": {1: _STR, 2: _V, 3: _STR, 4: _STR},
    "EntryMetadata": {
        1: _STR, 2: _STR, 3: _STR, 4: _BOOL, 5: _BOOL, 6: _msg("RequiredWarning"), 7: _STR,
    },
    "RequiredWarning": {1: _STR, 2: _STR},
    "EvidenceContract": {
        1: _V, 2: _msg("BoundedDisplacementPlanSpec"), 3: _BOOL,
        4: _F64, 5: _F64, 6: _F64, 7: _F64, 8: _F64, 9: _F64, 10: _F64,
        11: _F64, 12: _PF64, 13: _F64,
    },
    "BoundedDisplacementPlanSpec": {1: _msg("ChannelValues"), 2: _V, 3: _V, 4: _V, 5: _V, 6: _V},
    "DeclarativePolicy": {
        1: _msg("PolicyIoContractRef"), 2: _msg("EntryPoseRef"), 3: _STR, 4: _SHA,
        5: _msg("ArtifactRef"), 6: _msg("ArtifactRef"), 7: _V, 8: _V, 9: _V,
    },
    "PolicyIoContractRef": {1: _STR, 2: _SHA, 3: _V, 4: _V, 5: _V},
    "EntryPoseRef": {1: _STR, 2: _SHA, 3: _PF64},
    "ArtifactRef": {1: _STR, 2: _STR, 3: _STR, 4: _SHA, 5: _V},
    "VerificationReport": {
        1: _SHA, 3: _BOOL, 4: _SHA, 5: _BOOL, 6: _STR, 7: _V, 8: _msg("WorldIdentity"),
        10: _BOOL,
    },
    "WorldIdentity": {1: _V, 2: _SHA},
}

_REPEATED_FIELDS: dict[str, frozenset[int]] = {
    "LibraryRelease": frozenset({5, 6}),
    "SkillEntry": frozenset({20}),
    "SkillContract": frozenset({5}),
    "ChannelValues": frozenset({1}),
    "SkillInterfaceSpec": frozenset({3}),
    "EntryMetadata": frozenset({6}),
    "EvidenceContract": frozenset({12}),
    "EntryPoseRef": frozenset({3}),
}


def extract_schema_proto_strings(
    data: bytes, schema_name: str, *, _depth: int = 0, max_depth: int = MAX_SKILL_PROTO_DEPTH
) -> list[tuple[str, str]]:
    """Extract `(field_path, text)` pairs strictly according to the declared Protobuf contract."""
    if _depth > max_depth:
        raise ValueError(f"Protobuf nesting limit exceeded at {schema_name} (max {max_depth})")
    schema = _PROTO_SCHEMAS[schema_name]
    repeated = _REPEATED_FIELDS.get(schema_name, frozenset())
    seen_singular: set[int] = set()
    items: list[tuple[str, str]] = []
    for field_no, wire_type, payload, varint in _iter_proto_fields_detailed(data):
        spec = schema.get(field_no)
        if spec is None:
            raise ValueError(f"Unexpected protobuf field {schema_name}.{field_no} (wire_type={wire_type})")
        if field_no not in repeated:
            if field_no in seen_singular:
                raise ValueError(f"Duplicate singular protobuf field {schema_name}.{field_no}")
            seen_singular.add(field_no)
        allowed_wire_types, kind = spec
        if wire_type not in allowed_wire_types:
            raise ValueError(
                f"Unexpected wire type {wire_type} for {schema_name}.{field_no} "
                f"(expected one of {allowed_wire_types})"
            )
        if kind == "bool":
            if varint != 1:
                raise ValueError(
                    f"Non-canonical boolean value {varint} for {schema_name}.{field_no} (expected 1)"
                )
            continue
        if kind in ("varint", "fixed64"):
            continue
        if kind == "packed_fixed64":
            if wire_type == 2:
                if payload is None:
                    raise ValueError(f"Missing packed payload for {schema_name}.{field_no}")
                if len(payload) % 8 != 0:
                    raise ValueError(
                        f"Malformed packed 64-bit payload in {schema_name}.{field_no}: "
                        f"length {len(payload)} is not a multiple of 8"
                    )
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
            for child_path, text in extract_schema_proto_strings(
                payload, kind, _depth=_depth + 1, max_depth=max_depth
            ):
                items.append((f"{schema_name}.{field_no}/{child_path}", text))
    return items


def pb_schema_for_location(location: str) -> str | None:
    member = location.rsplit("!", 1)[-1]
    name = Path(member.lower()).name
    if name == "manifest.pb" or name.endswith(".manifest.pb"):
        return "SkillEntry"
    if name == "verification.pb" or name.endswith(".verification.pb"):
        return "VerificationReport"
    if name == "library.pb" or name.endswith(".library.pb"):
        return "LibraryRelease"
    return None


def _decode_proto_str(payload: bytes) -> str:
    return payload.decode("utf-8", errors="replace").strip()


# Complete official ONNX protobuf schema map generated from
# onnx==1.23.2 (IR_VERSION=14) `onnx.onnx_ml_pb2.ModelProto.DESCRIPTOR`.
_N0 = ((0,), "numeric")
_N0P = ((0, 2), "numeric")
_N1P = ((1, 2), "numeric")
_N5 = ((5,), "numeric")
_N5P = ((5, 2), "numeric")
_RAW = ((2,), "tensor_raw_data")
_SSE = ((2,), "onnx.StringStringEntryProto")

_ONNX_SCHEMAS: dict[str, dict[int, tuple[tuple[int, ...], str]]] = {
    "onnx.ModelProto": {
        1: _N0, 2: _STR, 3: _STR, 4: _STR, 5: _N0, 6: _STR, 7: _msg("onnx.GraphProto"),
        8: _msg("onnx.OperatorSetIdProto"), 14: _SSE, 20: _msg("onnx.TrainingInfoProto"),
        25: _msg("onnx.FunctionProto"), 26: _msg("onnx.DeviceConfigurationProto"),
    },
    "onnx.OperatorSetIdProto": {1: _STR, 2: _N0},
    "onnx.GraphProto": {
        1: _msg("onnx.NodeProto"), 2: _STR, 5: _msg("onnx.TensorProto"), 10: _STR,
        11: _msg("onnx.ValueInfoProto"), 12: _msg("onnx.ValueInfoProto"),
        13: _msg("onnx.ValueInfoProto"), 14: _msg("onnx.TensorAnnotation"),
        15: _msg("onnx.SparseTensorProto"), 16: _SSE,
    },
    "onnx.NodeProto": {
        1: _STR, 2: _STR, 3: _STR, 4: _STR, 5: _msg("onnx.AttributeProto"), 6: _STR,
        7: _STR, 8: _STR, 9: _SSE, 10: _msg("onnx.NodeDeviceConfigurationProto"),
    },
    "onnx.AttributeProto": {
        1: _STR, 2: _N5, 3: _N0, 4: _STR, 5: _msg("onnx.TensorProto"),
        6: _msg("onnx.GraphProto"), 7: _N5P, 8: _N0P, 9: _STR, 10: _msg("onnx.TensorProto"),
        11: _msg("onnx.GraphProto"), 13: _STR, 14: _msg("onnx.TypeProto"),
        15: _msg("onnx.TypeProto"), 20: _N0, 21: _STR, 22: _msg("onnx.SparseTensorProto"),
        23: _msg("onnx.SparseTensorProto"),
    },
    "onnx.TensorProto": {
        1: _N0P, 2: _N0, 3: _msg("onnx.TensorProto.Segment"), 4: _N5P, 5: _N0P, 6: _STR,
        7: _N0P, 8: _STR, 9: _RAW, 10: _N1P, 11: _N0P, 12: _STR, 13: _SSE, 14: _N0, 16: _SSE,
    },
    "onnx.TensorProto.Segment": {1: _N0, 2: _N0},
    "onnx.StringStringEntryProto": {1: _STR, 2: _STR},
    "onnx.SparseTensorProto": {
        1: _msg("onnx.TensorProto"), 2: _msg("onnx.TensorProto"), 3: _N0P,
    },
    "onnx.TypeProto": {
        1: _msg("onnx.TypeProto.Tensor"), 4: _msg("onnx.TypeProto.Sequence"),
        5: _msg("onnx.TypeProto.Map"), 6: _STR, 7: _msg("onnx.TypeProto.Opaque"),
        8: _msg("onnx.TypeProto.SparseTensor"), 9: _msg("onnx.TypeProto.Optional"),
    },
    "onnx.TypeProto.Tensor": {1: _N0, 2: _msg("onnx.TensorShapeProto")},
    "onnx.TensorShapeProto": {1: _msg("onnx.TensorShapeProto.Dimension")},
    "onnx.TensorShapeProto.Dimension": {1: _N0, 2: _STR, 3: _STR},
    "onnx.TypeProto.Sequence": {1: _msg("onnx.TypeProto")},
    "onnx.TypeProto.Map": {1: _N0, 2: _msg("onnx.TypeProto")},
    "onnx.TypeProto.Optional": {1: _msg("onnx.TypeProto")},
    "onnx.TypeProto.SparseTensor": {1: _N0, 2: _msg("onnx.TensorShapeProto")},
    "onnx.TypeProto.Opaque": {1: _STR, 2: _STR},
    "onnx.NodeDeviceConfigurationProto": {1: _STR, 2: _msg("onnx.ShardingSpecProto"), 3: _N0},
    "onnx.ShardingSpecProto": {
        1: _STR, 2: _N0P, 3: _msg("onnx.IntIntListEntryProto"), 4: _msg("onnx.ShardedDimProto"),
    },
    "onnx.IntIntListEntryProto": {1: _N0, 2: _N0P},
    "onnx.ShardedDimProto": {1: _N0, 2: _msg("onnx.SimpleShardedDimProto")},
    "onnx.SimpleShardedDimProto": {1: _N0, 2: _STR, 3: _N0},
    "onnx.ValueInfoProto": {1: _STR, 2: _msg("onnx.TypeProto"), 3: _STR, 4: _SSE},
    "onnx.TensorAnnotation": {1: _STR, 2: _SSE},
    "onnx.TrainingInfoProto": {
        1: _msg("onnx.GraphProto"), 2: _msg("onnx.GraphProto"), 3: _SSE, 4: _SSE,
    },
    "onnx.FunctionProto": {
        1: _STR, 4: _STR, 5: _STR, 6: _STR, 7: _msg("onnx.NodeProto"), 8: _STR,
        9: _msg("onnx.OperatorSetIdProto"), 10: _STR, 11: _msg("onnx.AttributeProto"),
        12: _msg("onnx.ValueInfoProto"), 13: _STR, 14: _SSE,
    },
    "onnx.DeviceConfigurationProto": {1: _STR, 2: _N0, 3: _STR},
}


def extract_onnx_schema_strings(
    data: bytes, schema_name: str, *, _depth: int = 0, max_depth: int = MAX_ONNX_PROTO_DEPTH
) -> list[str]:
    if _depth > max_depth:
        raise ValueError(f"ONNX protobuf nesting limit exceeded at {schema_name} (max {max_depth})")
    schema = _ONNX_SCHEMAS[schema_name]
    items: list[str] = []
    tensor_data_type: int | None = None
    tensor_raw_payloads: list[bytes] = []
    for field_no, wire_type, payload, varint in _iter_proto_fields_detailed(data):
        spec = schema.get(field_no)
        if spec is None:
            raise ValueError(f"Unexpected ONNX field {schema_name}.{field_no} (wire_type={wire_type})")
        allowed_wire_types, kind = spec
        if wire_type not in allowed_wire_types:
            raise ValueError(
                f"Unexpected wire type {wire_type} for ONNX field {schema_name}.{field_no} "
                f"(expected one of {allowed_wire_types})"
            )
        if schema_name == "onnx.TensorProto" and field_no == 2 and varint is not None:
            if varint == 0:
                raise ValueError("ONNX TensorProto explicitly specifies UNDEFINED (0) data_type")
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
            items.extend(
                extract_onnx_schema_strings(payload, kind, _depth=_depth + 1, max_depth=max_depth)
            )
    if tensor_raw_payloads and (
        tensor_data_type is None or tensor_data_type == 0 or tensor_data_type == ONNX_TENSOR_DATA_TYPE_STRING
    ):
        for raw_payload in tensor_raw_payloads:
            text = _decode_proto_str(raw_payload)
            if text:
                items.append(text)
    return items


def extract_onnx_metadata_strings(
    data: bytes, *, max_depth: int = MAX_ONNX_PROTO_DEPTH
) -> list[str]:
    """Recursively extract all ONNX string, identifier, external_data, and metadata fields."""
    return extract_onnx_schema_strings(data, "onnx.ModelProto", max_depth=max_depth)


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


def _pb_fixed64(field_no: int, value: float) -> bytes:
    return _encode_varint((field_no << 3) | 1) + struct.pack("<d", value)


def _pb_bytes(field_no: int, payload: bytes) -> bytes:
    return _encode_varint((field_no << 3) | 2) + _encode_varint(len(payload)) + payload


def _verify_onnx_descriptor_parity() -> None:
    try:
        import onnx
        from google.protobuf.descriptor import FieldDescriptor as FD
        from onnx import onnx_ml_pb2
    except ImportError:
        return

    wire_by_type = {
        FD.TYPE_DOUBLE: 1, FD.TYPE_FLOAT: 5, FD.TYPE_INT64: 0, FD.TYPE_UINT64: 0,
        FD.TYPE_INT32: 0, FD.TYPE_FIXED64: 1, FD.TYPE_FIXED32: 5, FD.TYPE_BOOL: 0,
        FD.TYPE_STRING: 2, FD.TYPE_MESSAGE: 2, FD.TYPE_BYTES: 2, FD.TYPE_UINT32: 0,
        FD.TYPE_ENUM: 0, FD.TYPE_SFIXED32: 5, FD.TYPE_SFIXED64: 1, FD.TYPE_SINT32: 0,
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


def self_test_proto_schemas() -> None:
    """Verify v0.6.0 (Format 6) LibraryRelease/SkillEntry/VerificationReport extraction and fail-closed rejection."""
    sha = b"\xab" * 32
    ui_hint = _pb_bytes(1, b"MARK_UI_LABEL") + _pb_varint(2, 100) + _pb_bytes(3, b"KeyW") + _pb_bytes(4, b"KeyS")
    channel_spec = (
        _pb_bytes(1, b"MARK_CHANNEL_ID") + _pb_varint(2, 5) + _pb_varint(3, 1000) + _pb_varint(4, 1000)
        + _pb_varint(6, 100) + _pb_varint(8, 1)
        + _pb_bytes(9, b"MARK_UNIT") + _pb_bytes(10, b"MARK_FRAME") + _pb_bytes(11, ui_hint)
    )
    iface_continuous = _pb_varint(1, 1) + _pb_bytes(3, channel_spec) + _pb_varint(5, 1) + _pb_varint(6, 1)
    iface_finite = _pb_varint(1, 2) + _pb_varint(5, 3)
    ch_values = _pb_bytes(1, _pb_bytes(1, b"MARK_EV_CHANNEL") + _pb_varint(2, 200))
    disp_plan = _pb_bytes(1, ch_values) + _pb_varint(2, 20) + _pb_varint(3, 5) + _pb_varint(4, 10) + _pb_varint(5, 5) + _pb_varint(6, 2)
    evidence_contract = (
        _pb_varint(1, 1) + _pb_bytes(2, disp_plan)
        + _pb_fixed64(4, 30.0) + _pb_fixed64(5, 100.0) + _pb_fixed64(6, 0.2)
        + _pb_fixed64(7, 0.9) + _pb_fixed64(8, 0.5) + _pb_fixed64(9, 0.1) + _pb_fixed64(10, 0.25)
        + _pb_fixed64(11, 250.0) + _pb_bytes(12, struct.pack("<3d", 0.0, 0.0, -1.0)) + _pb_fixed64(13, 0.95)
    )
    contract_v6 = _pb_bytes(1, b"MARK_CONTRACT_ID") + _pb_bytes(2, b"0.6.0") + _pb_bytes(12, iface_continuous)
    contract_finite = _pb_bytes(1, b"skill.finite") + _pb_bytes(12, iface_finite)
    identity_policy = _pb_bytes(1, b"MARK_PUBLISHER") + _pb_bytes(2, b"MARK_SKILL_ID") + _pb_bytes(3, b"0.6.0") + _pb_bytes(4, b"declarative_policy")
    metadata = (
        _pb_bytes(1, b"MARK_DISPLAY_NAME") + _pb_bytes(2, b"MARK_DESCRIPTION")
        + _pb_bytes(3, b"reference_isolated") + _pb_varint(4, 1) + _pb_varint(5, 1)
        + _pb_bytes(6, _pb_bytes(1, b"MARK_WARN_ID") + _pb_bytes(2, b"MARK_WARN_TEXT"))
        + _pb_bytes(7, b"MARK_PROVENANCE")
    )
    model_ref = _pb_bytes(1, b"model_onnx") + _pb_bytes(2, b"MARK_MODEL_PATH") + _pb_bytes(3, b"application/octet-stream") + _pb_bytes(4, sha) + _pb_varint(5, 1024)
    policy_io = _pb_bytes(1, b"MARK_POLICY_IO_ID") + _pb_bytes(2, sha) + _pb_varint(3, 20) + _pb_varint(4, 23) + _pb_varint(5, 78)
    entry_pose = _pb_bytes(1, b"MARK_POSE_ID") + _pb_bytes(2, sha) + _pb_bytes(3, struct.pack("<2d", 0.1, -0.2))
    decl_policy = (
        _pb_bytes(1, policy_io) + _pb_bytes(2, entry_pose) + _pb_bytes(3, b"MARK_RECEIVER_ID")
        + _pb_bytes(4, sha) + _pb_bytes(5, model_ref) + _pb_varint(7, 250) + _pb_varint(8, 2) + _pb_varint(9, 1)
    )
    entry_policy = (
        _pb_bytes(1, identity_policy) + _pb_bytes(2, contract_v6) + _pb_bytes(3, metadata)
        + _pb_bytes(4, evidence_contract) + _pb_bytes(10, decl_policy) + _pb_bytes(20, model_ref)
    )
    entry_finite = (
        _pb_bytes(1, _pb_bytes(2, b"MARK_FINITE_SKILL"))
        + _pb_bytes(2, contract_finite)
        + _pb_bytes(10, decl_policy)
    )
    verification = (
        _pb_bytes(1, sha) + _pb_bytes(4, sha)
        + _pb_varint(5, 1) + _pb_bytes(6, b"MARK_VERIFIER_ID") + _pb_varint(7, 1700000000000)
        + _pb_bytes(8, _pb_varint(1, 2) + _pb_bytes(2, sha))
    )
    lib_v6 = (
        _pb_varint(1, 6) + _pb_bytes(2, b"MARK_LIB_PUBLISHER") + _pb_bytes(3, b"MARK_LIB_NAME")
        + _pb_bytes(4, b"0.6.0") + _pb_bytes(5, entry_policy) + _pb_bytes(5, entry_finite) + _pb_bytes(6, verification)
    )

    texts = [text for _path, text in extract_schema_proto_strings(lib_v6, "LibraryRelease")]
    expected_markers = (
        "MARK_LIB_PUBLISHER", "MARK_LIB_NAME", "MARK_PUBLISHER", "MARK_SKILL_ID",
        "MARK_CONTRACT_ID", "MARK_UI_LABEL", "KeyW", "KeyS", "MARK_CHANNEL_ID",
        "MARK_UNIT", "MARK_FRAME", "MARK_EV_CHANNEL", "MARK_DISPLAY_NAME", "MARK_DESCRIPTION",
        "MARK_WARN_ID", "MARK_WARN_TEXT", "MARK_PROVENANCE", "MARK_MODEL_PATH",
        "MARK_POLICY_IO_ID", "MARK_POSE_ID", "MARK_RECEIVER_ID", "MARK_FINITE_SKILL",
        "MARK_VERIFIER_ID",
    )
    for marker in expected_markers:
        if marker not in texts:
            raise RuntimeError(f"v0.6.0 proto self-test missed marker {marker!r}: {texts!r}")

    if "MARK_POSE_ID" not in [t for _, t in extract_schema_proto_strings(entry_policy, "SkillEntry")]:
        raise RuntimeError("SkillEntry standalone extraction missed MARK_POSE_ID")
    if "MARK_VERIFIER_ID" not in [t for _, t in extract_schema_proto_strings(verification, "VerificationReport")]:
        raise RuntimeError("VerificationReport standalone extraction missed MARK_VERIFIER_ID")

    for loc, expected in (
        ("skills/walk/manifest.pb", "SkillEntry"),
        ("skills/walk.skill!manifest.pb", "SkillEntry"),
        ("skills/walk/verification.pb", "VerificationReport"),
        ("skills/walk.verification.pb", "VerificationReport"),
        ("skills/library.pb", "LibraryRelease"),
        ("skills/unknown.pb", None),
    ):
        if pb_schema_for_location(loc) != expected:
            raise RuntimeError(f"pb_schema_for_location({loc!r}) != {expected!r}")

    for label, schema_name, bad_payload in (
        ("legacy v0.5 LibraryRelease.1 string", "LibraryRelease", _pb_bytes(1, b"legacy")),
        ("retired SkillEntry.11 (SandboxedProgram)", "SkillEntry", _pb_bytes(11, _pb_bytes(3, b"retired_abi"))),
        ("retired SkillContract.11 (ChoiceContract)", "SkillContract", _pb_bytes(11, _pb_varint(1, 1))),
        ("retired SkillContract.13 (WalkPlan)", "SkillContract", _pb_bytes(13, _pb_varint(2, 20))),
        ("retired ChannelValues.2 (hold_duration_ms)", "ChannelValues", _pb_varint(2, 500)),
        ("retired SkillInterfaceSpec.2 (operations, packed)", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_bytes(2, _encode_varint(1))),
        ("retired SkillInterfaceSpec.2 (operations, unpacked)", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_varint(2, 1)),
        ("retired SkillInterfaceSpec.4 (max_hold_duration_ms)", "SkillInterfaceSpec", _pb_varint(4, 10000)),
        ("unknown SkillInterfaceSpec.7", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_varint(7, 1)),
        ("non-canonical SkillInterfaceSpec.6 bool=0", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_varint(6, 0)),
        ("non-canonical SkillInterfaceSpec.6 bool=2", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_varint(6, 2)),
        ("duplicate singular SkillInterfaceSpec.6", "SkillInterfaceSpec", _pb_varint(1, 1) + _pb_varint(6, 1) + _pb_varint(6, 1)),
        ("retired VerificationReport.2", "VerificationReport", _pb_varint(2, 1)),
        ("retired VerificationReport.9", "VerificationReport", _pb_varint(9, 1)),
        ("malformed packed double in EvidenceContract.12", "EvidenceContract", _pb_bytes(12, b"\x00\x01\x02")),
        ("unknown EvidenceContract.14", "EvidenceContract", _pb_fixed64(14, 1.0)),
        ("malformed packed double in EntryPoseRef.3", "EntryPoseRef", _pb_bytes(1, b"pose") + _pb_bytes(2, sha) + _pb_bytes(3, b"\x00\x01\x02")),
        ("non-32-byte digest in ArtifactRef.4", "ArtifactRef", _pb_bytes(1, b"model_onnx") + _pb_bytes(4, b"\x01" * 16)),
        ("unknown VerificationReport.11", "VerificationReport", _pb_varint(11, 1)),
    ):
        try:
            extract_schema_proto_strings(bad_payload, schema_name)
        except ValueError:
            continue
        raise RuntimeError(f"v0.6.0 proto self-test failed to reject {label}")

    if MAX_SKILL_PROTO_DEPTH != 16:
        raise RuntimeError(f"Unexpected MAX_SKILL_PROTO_DEPTH: {MAX_SKILL_PROTO_DEPTH}")
    try:
        extract_schema_proto_strings(lib_v6, "LibraryRelease", max_depth=1)
    except ValueError:
        pass
    else:
        raise RuntimeError("v0.6.0 proto self-test failed to enforce max_depth")


def self_test_onnx_schema() -> None:
    """Verify v0.6.0 + ONNX protobuf extraction coverage, fail-closed rejection, and optional descriptor match."""
    self_test_proto_schemas()
    attr_strings = _pb_bytes(1, b"value_strings") + _pb_bytes(9, b"MARK_ATTR_STRINGS_9")
    attr_ints_unpacked = _pb_bytes(1, b"value_ints") + _pb_varint(8, 7) + _pb_varint(8, 42)
    attr_ints_packed = _pb_bytes(1, b"value_ints_packed") + _pb_bytes(8, _encode_varint(1) + _encode_varint(2))
    dev_cfg = _pb_bytes(1, b"MARK_DEV_CFG_10")
    node = (
        _pb_bytes(3, b"const_node") + _pb_bytes(4, b"Constant")
        + _pb_bytes(5, attr_strings) + _pb_bytes(5, attr_ints_unpacked)
        + _pb_bytes(5, attr_ints_packed) + _pb_bytes(10, dev_cfg)
    )
    meta_entry = _pb_bytes(1, b"k") + _pb_bytes(2, b"MARK_TENSOR_META_16")
    tensor_float = _pb_varint(2, 1) + _pb_bytes(8, b"w_float") + _pb_bytes(9, b"SKIP_FLOAT_WEIGHT_BYTES") + _pb_bytes(16, meta_entry)
    tensor_str_data = _pb_varint(2, ONNX_TENSOR_DATA_TYPE_STRING) + _pb_bytes(6, b"MARK_STRING_DATA_6") + _pb_bytes(8, b"w_str")
    tensor_str_raw = _pb_bytes(9, b"MARK_STRING_RAW_9") + _pb_varint(2, ONNX_TENSOR_DATA_TYPE_STRING) + _pb_bytes(8, b"w_str_raw")
    opaque_type = _pb_bytes(7, _pb_bytes(1, b"MARK_OPAQUE_DOM") + _pb_bytes(2, b"MARK_OPAQUE_NAME"))
    value_info = _pb_bytes(1, b"in0") + _pb_bytes(2, opaque_type)
    graph = (
        _pb_bytes(1, node) + _pb_bytes(2, b"test_graph") + _pb_bytes(5, tensor_float)
        + _pb_bytes(5, tensor_str_data) + _pb_bytes(5, tensor_str_raw) + _pb_bytes(11, value_info)
    )
    model = _pb_varint(1, 10) + _pb_bytes(7, graph)
    extracted = extract_onnx_metadata_strings(model)
    for marker in (
        "MARK_ATTR_STRINGS_9", "MARK_DEV_CFG_10", "MARK_TENSOR_META_16",
        "MARK_STRING_DATA_6", "MARK_STRING_RAW_9", "MARK_OPAQUE_DOM", "MARK_OPAQUE_NAME",
    ):
        if marker not in extracted:
            raise RuntimeError(f"ONNX schema self-test missed marker {marker!r}: {extracted!r}")
    if "SKIP_FLOAT_WEIGHT_BYTES" in extracted:
        raise RuntimeError("ONNX schema self-test mistakenly extracted numeric FLOAT raw_data")

    for label, payload in (
        ("unknown ModelProto field 15", model + _pb_varint(15, 1)),
        ("varint wire type on AttributeProto.strings", _pb_bytes(7, _pb_bytes(1, _pb_bytes(5, _pb_varint(9, 123))))),
        (
            "explicit TensorProto.data_type=UNDEFINED (0)",
            _pb_varint(1, 10)
            + _pb_bytes(7, _pb_bytes(2, b"g") + _pb_bytes(5, _pb_varint(2, 0) + _pb_bytes(9, b"HIDDEN") + _pb_bytes(8, b"w"))),
        ),
    ):
        try:
            extract_onnx_metadata_strings(payload)
        except ValueError:
            continue
        raise RuntimeError(f"ONNX schema self-test failed to reject {label}")

    if MAX_ONNX_PROTO_DEPTH != 24:
        raise RuntimeError(f"Unexpected MAX_ONNX_PROTO_DEPTH: {MAX_ONNX_PROTO_DEPTH}")
    try:
        extract_onnx_metadata_strings(model, max_depth=1)
    except ValueError:
        pass
    else:
        raise RuntimeError("ONNX schema self-test failed to enforce max_depth")

    _verify_onnx_descriptor_parity()


if __name__ == "__main__":
    self_test_onnx_schema()
    print(f"Disclosure v{DISCLOSURE_SCHEMA_VERSION} schema self-test passed")
