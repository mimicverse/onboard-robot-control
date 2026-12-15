# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Load a sealed simulation scene and build its MuJoCo specification."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path, PurePosixPath
from posixpath import normpath
import re
from xml.etree import ElementTree

import mujoco


_MANIFEST = "scene.json"
_URDF = "urdf/robot.urdf"
_MJCF = "mjcf/robot.xml"
_ACTUATOR_PARAMETERS = "actuator/parameters.json"
_VISUAL_DIRECTORY = PurePosixPath("meshes/visual")
_COLLISION_DIRECTORY = PurePosixPath("mjcf/collision")
_MESH_ASSETS = {
    "visual_meshes": (_VISUAL_DIRECTORY, ".stl"),
    "collision_meshes": (_COLLISION_DIRECTORY, ".obj"),
}
_SIMULATION_FIELDS = {
    "physics_dt", "decimation", "integrator", "iterations", "ls_iterations",
    "ccd_iterations", "fixed_joints", "floor_friction",
}
_OPTIONAL_SIMULATION_FIELDS = {"gimbal_joints", "body_joint_backlash_rad", "multi_ccd"}
_INTEGRATORS = {
    "euler": mujoco.mjtIntegrator.mjINT_EULER,
    "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}


def _object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Scene JSON requires distinct member names")
    return result


def _read(path: Path, digest: str) -> bytes:
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Scene asset digest mismatch: {path.name}")
    return data


def _fields(value, expected: set[str], label: str):
    if not isinstance(value, dict) or value.keys() != expected:
        raise ValueError(f"Invalid scene {label} fields")
    return value


def _number(value) -> bool:
    return type(value) in (int, float) and isfinite(value)


def _names(value, *, required: bool) -> tuple[str, ...]:
    if (not isinstance(value, list) or (required and not value)
            or not all(isinstance(name, str) and name and name.strip() == name for name in value)
            or len(value) != len(set(value))):
        raise ValueError("Scene joints require distinct nonempty names")
    return tuple(value)


def _asset(value) -> tuple[str, str]:
    value = _fields(value, {"path", "sha256"}, "asset")
    path, digest = value["path"], value["sha256"]
    if (not isinstance(path, str) or not isinstance(digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", digest) is None):
        raise ValueError("Scene assets require a relative path and SHA-256")
    return path, digest


def _mesh_assets(assets) -> list[tuple[str, str]]:
    result = []
    for key, (directory, suffix) in _MESH_ASSETS.items():
        entries = assets.get(key, [])
        if not isinstance(entries, list):
            raise ValueError(f"Scene {key} requires a list of assets")
        for entry in entries:
            path, digest = _asset(entry)
            member = PurePosixPath(path)
            if (member.parent != directory or member.suffix != suffix
                    or member.as_posix() != path or "\\" in member.name):
                raise ValueError(f"Invalid scene {key} path")
            result.append((path, digest))
    return result


def _xml(model: bytes, kind: str, root: str):
    try:
        document = ElementTree.fromstring(model)
    except ElementTree.ParseError as error:
        raise ValueError(f"Invalid scene {kind}") from error
    if document.tag != root:
        raise ValueError(f"Invalid scene {kind} root")
    return document


def _mjcf_meshes(mjcf: bytes) -> set[str]:
    document = _xml(mjcf, "MJCF", "mujoco")
    meshes = document.findall("./asset/mesh")
    external = [element for element in document.iter()
                if "file" in element.attrib or element.tag == "include"]
    if external != meshes or not meshes:
        raise ValueError("Scene MJCF requires external files to be declared meshes")
    compiler = document.find("compiler")
    settings = {} if compiler is None else compiler.attrib
    directory = settings.get("meshdir", settings.get("assetdir", ""))
    paths = [mesh.attrib["file"] for mesh in meshes]
    if any("\\" in path or PurePosixPath(path).is_absolute() for path in [directory, *paths]):
        raise ValueError("Scene MJCF mesh paths must be relative POSIX paths")
    root = PurePosixPath(_MJCF).parent / directory
    members = [normpath(root / path) for path in paths]
    if len(set(members)) != len(members):
        raise ValueError("Scene MJCF requires distinct mesh files")
    return set(members)


def _urdf_meshes(urdf: bytes) -> set[str]:
    names = set()
    for mesh in _xml(urdf, "URDF", "robot").iter("mesh"):
        file = mesh.get("filename")
        if file is None:
            raise ValueError("Scene URDF mesh has no filename")
        name = PurePosixPath(file).name
        member = f"{_VISUAL_DIRECTORY}/{name}"
        if file != f"../{member}" or "\\" in name:
            raise ValueError("Scene URDF requires relative visual mesh paths")
        names.add(member)
    return names


@dataclass(frozen=True, slots=True)
class Scene:
    joint_order: tuple[str, ...]
    simulation: dict
    actuator_parameters: dict
    _files: dict[str, bytes]

    def preview_manifest(
        self,
        prefix: str,
        binding: str,
        joints: list[str],
        *,
        gimbal_joints: list[str] | tuple[str, ...] = (),
    ) -> dict:
        urdf = self._files[_URDF]
        movable = {joint.get("name") for joint in _xml(urdf, "URDF", "robot").findall("joint")
                   if joint.get("type") in ("revolute", "continuous")}
        if len(joints) != len(set(joints)) or not movable.issuperset(joints):
            raise ValueError("The simulation feedback joints do not match the frozen URDF")
        gimbal_list = list(gimbal_joints)
        if len(gimbal_list) != len(set(gimbal_list)) or not set(joints).issuperset(gimbal_list):
            raise ValueError("The simulation gimbal joints must be distinct members of the preview joints")
        manifest = {
            "urdf": f"{prefix}/{_URDF}",
            "meshes": [f"{prefix}/{name}" for name in sorted(_urdf_meshes(urdf))],
            "binding": binding,
            "joints": {name: {"name": name, "direction": 1, "offset_rad": 0.0} for name in joints},
        }
        if gimbal_list:
            manifest["gimbal_joints"] = gimbal_list
        return manifest

    def spec(self, *, enable_gimbal: bool = False) -> mujoco.MjSpec:
        """Assemble the specified Body geometry on the flat reference plane."""
        meshes = {
            PurePosixPath(member).name: data
            for member, data in self._files.items()
            if PurePosixPath(member).parent in (_VISUAL_DIRECTORY, _COLLISION_DIRECTORY)
        }
        spec = mujoco.MjSpec.from_string(self._files[_MJCF].decode(), assets=meshes)
        fixed = self.simulation["fixed_joints"]
        gimbal = self.simulation.get("gimbal_joints", ())
        hinges = {
            joint.name for joint in spec.joints if joint.type == mujoco.mjtJoint.mjJNT_HINGE
        }
        if hinges != set(self.joint_order).union(fixed, gimbal):
            raise ValueError("Scene joint layout does not match the MJCF")
        if enable_gimbal and not gimbal:
            raise ValueError("The scene has no declared gimbal joints")
        for name in fixed if enable_gimbal else (*fixed, *gimbal):
            spec.delete(spec.joint(name))
        # Retain the model's collision shapes against the reference plane.
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.contype = 2
                geom.conaffinity = 1
        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=(0.0, 0.0, 0.05),
            friction=self.simulation["floor_friction"],
            contype=1,
            conaffinity=2,
        )
        option = spec.option
        x, y, z = option.gravity
        if x != 0 or y != 0 or not isfinite(z) or z >= 0:
            raise ValueError("Simulation requires vertical downward gravity")
        option.timestep = self.simulation["physics_dt"]
        option.integrator = _INTEGRATORS[self.simulation["integrator"]]
        option.iterations = self.simulation["iterations"]
        option.ls_iterations = self.simulation["ls_iterations"]
        option.ccd_iterations = self.simulation["ccd_iterations"]
        if "multi_ccd" in self.simulation:
            flag = int(mujoco.mjtDisableBit.mjDSBL_MULTICCD)
            if self.simulation["multi_ccd"]:
                option.disableflags &= ~flag
            else:
                option.disableflags |= flag
        return spec


def _read_manifest(path: Path, expected_sha256: str) -> tuple[bytes, dict]:
    if path.name != _MANIFEST:
        raise ValueError("Scene manifest must use the canonical path: scene.json")
    if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
        raise ValueError("Scene manifest must be a regular file in the scene directory")
    manifest = _read(path, expected_sha256)
    record = _fields(json.loads(manifest, object_pairs_hook=_object), {
        "schema_version", "id", "source", "simulation", "joint_order", "assets",
    }, "manifest")
    if (type(record["schema_version"]) is not int or record["schema_version"] != 1
            or not isinstance(record["id"], str)
            or re.fullmatch(r"[a-z0-9][a-z0-9._-]*", record["id"]) is None
            or not isinstance(record["source"], dict) or not record["source"]):
        raise ValueError("Invalid scene manifest identity or source")
    simulation = record["simulation"]
    if (not isinstance(simulation, dict)
            or not _SIMULATION_FIELDS <= simulation.keys() <= _SIMULATION_FIELDS | _OPTIONAL_SIMULATION_FIELDS):
        raise ValueError("Invalid scene simulation fields")
    return manifest, record


def read_simulation_settings(path: Path, expected_sha256: str) -> dict:
    """Read the clock settings from the locked manifest without opening assets."""
    return _read_manifest(path, expected_sha256)[1]["simulation"]


def read_scene(path: Path, expected_sha256: str) -> Scene:
    """Read a release scene's exact inventory and the bytes used to build it."""
    manifest, record = _read_manifest(path, expected_sha256)
    simulation = record["simulation"]
    joint_order = _names(record["joint_order"], required=True)
    fixed_joints = _names(simulation["fixed_joints"], required=False)
    gimbal = _names(simulation["gimbal_joints"], required=True) if "gimbal_joints" in simulation else ()
    all_joints = (*joint_order, *fixed_joints, *gimbal)
    friction = simulation["floor_friction"]
    backlash = simulation.get("body_joint_backlash_rad", 0.0)
    iterations = ("iterations", "ls_iterations", "ccd_iterations")
    if (len(set(all_joints)) != len(all_joints)
            or (gimbal and len(gimbal) != 3)
            or not _number(simulation["physics_dt"]) or simulation["physics_dt"] <= 0
            or not isinstance(simulation["integrator"], str)
            or simulation["integrator"] not in _INTEGRATORS
            or type(simulation["decimation"]) is not int or simulation["decimation"] <= 0
            or not _number(backlash) or backlash < 0
            or type(simulation.get("multi_ccd", True)) is not bool
            or any(type(simulation[field]) is not int or simulation[field] < 0 for field in iterations)
            or not isinstance(friction, list) or len(friction) != 3
            or any(not _number(value) or value < 0 for value in friction)):
        raise ValueError("Invalid scene simulation settings")
    canonical = {"urdf": _URDF, "mjcf": _MJCF, "actuator_parameters": _ACTUATOR_PARAMETERS}
    required = canonical.keys() | {"visual_meshes"}
    assets = record["assets"]
    if not isinstance(assets, dict) or not required <= assets.keys() <= required | {"collision_meshes"}:
        raise ValueError("Invalid scene assets fields")
    items = {}
    for key, expected in canonical.items():
        member, digest = _asset(assets[key])
        if member != expected:
            raise ValueError(f"Scene asset must use the canonical path: {expected}")
        items[member] = digest
    meshes = _mesh_assets(assets)
    items.update(meshes)
    root = path.parent
    entries = tuple(root.rglob("*"))
    mesh_names = {PurePosixPath(member).name for member, _ in meshes}
    if (len(mesh_names) != len(meshes)
            or any(entry.is_symlink() or not (entry.is_file() or entry.is_dir()) for entry in entries)
            or {entry.relative_to(root).as_posix() for entry in entries if entry.is_file()} != {*items, _MANIFEST}):
        raise ValueError("Scene directory does not match its manifest inventory")
    files = {member: _read(root / member, digest) for member, digest in items.items()}
    if {member for member, _ in meshes} != _mjcf_meshes(files[_MJCF]).union(_urdf_meshes(files[_URDF])):
        raise ValueError("Scene mesh inventory does not match the MJCF and URDF")
    parameters = json.loads(files[_ACTUATOR_PARAMETERS], object_pairs_hook=_object)
    if not isinstance(parameters, dict):
        raise ValueError("Invalid scene actuator parameters")
    files[_MANIFEST] = manifest
    return Scene(joint_order, simulation, parameters, files)


def stage_scene(path: Path, expected_sha256: str, destination: Path) -> Scene:
    """Stage the bytes read and verified from one sealed scene manifest."""
    root = destination.parent
    if destination.name != _MANIFEST or root.is_symlink():
        raise ValueError("Invalid scene staging destination")
    scene = read_scene(path, expected_sha256)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("Scene staging requires an empty directory")
    for member, data in scene._files.items():
        target = root / member
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as file:
            file.write(data)
    return scene
