#!/usr/bin/env python3.12
# SPDX-FileCopyrightText: 2026 mimicverse.ai
# SPDX-License-Identifier: GPL-3.0-only

"""Check product dependency boundaries and the software acceptance environment."""
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib


HARDWARE_SDK = "onboard-hardware-sdk"
SDK_ROOT = Path("target/inputs") / HARDWARE_SDK
HARDWARE_PIN = Path("inputs/hardware-sdk.sha256")


def cargo_graph(directory):
    return json.loads(subprocess.check_output([
        "cargo", "metadata", "--format-version", "1", "--locked", "--all-features",
        "--filter-platform", "aarch64-unknown-linux-gnu",
        "--filter-platform", "x86_64-unknown-linux-gnu",
    ], cwd=directory))


def _validate_archive_members(source, stem):
    expected = {}
    for member in source.getmembers():
        if not (member.isfile() or member.isdir()):
            return None
        parts = Path(member.name).parts
        if not parts or parts[0] != stem or ".." in parts:
            return None
        name = Path(*parts[1:]) if len(parts) > 1 else Path(".")
        if name != Path("."):
            expected[name] = member if member.isfile() else None
        for parent in name.parents:
            if parent != Path("."):
                expected.setdefault(parent, None)
    return expected


def archive_matches(source, stem, root):
    if not root.is_dir() or root.resolve() != root.absolute():
        return False

    expected = _validate_archive_members(source, stem)
    if expected is None:
        return False

    live = {entry.relative_to(root): entry for entry in root.rglob("*")}
    if live.keys() != expected.keys():
        return False
    for name, entry in live.items():
        if entry.is_symlink():
            return False
        member = expected[name]
        if member is None:
            if not entry.is_dir():
                return False
        else:
            extracted = source.extractfile(member)
            if not entry.is_file() or extracted is None:
                return False
            with extracted:
                if entry.read_bytes() != extracted.read():
                    return False
    return True


def sdk_archives(pin, location=None):
    if location is None:
        location = os.environ.get("ONBOARD_SDK_DIR")
    if not location or not Path(location).is_absolute():
        sys.exit("Set ONBOARD_SDK_DIR to the absolute path of the release SDK directory")
    archives = []
    for line in pin.read_text().splitlines():
        checksum, name = line.split()
        archive = Path(location) / name
        if Path(name).name != name or not archive.is_file():
            sys.exit(f"Missing release SDK: {name}")
        with archive.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != checksum:
                sys.exit(f"SDK archive digest mismatch: {name}")
        archives.append(archive)
    return archives


def locked_hardware_sdk(archive):
    archive = archive.absolute()
    locked, = sdk_archives(HARDWARE_PIN, archive.parent)
    if archive != locked:
        sys.exit(f"Hardware Interface SDK must use the locked archive: {locked.name}")
    return locked


def prepare_sdk_archives(pin):
    archives = sdk_archives(pin)
    for archive in archives:
        prepare_archive(archive)
    return archives


def prepare_archive(archive):
    name, _ = archive.stem.rsplit("-", 1)
    parent = SDK_ROOT.parent.absolute()
    root = parent / name
    parent.mkdir(parents=True, exist_ok=True)
    if parent.resolve() != parent:
        sys.exit("The SDK input directory must not be a symlink")
    # Writers repair invalid inputs under one lock. Healthy trees stay in place
    # for Cargo readers, and the prepared replacement appears in one rename.
    with (parent / ".sdk.lock").open("a") as lock, tarfile.open(archive) as source:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if archive_matches(source, archive.stem, root):
            return
        if _validate_archive_members(source, archive.stem) is None:
            sys.exit(f"Invalid archive members in {archive}")
        with tempfile.TemporaryDirectory(dir=parent) as temporary:
            stage = Path(temporary)
            source.extractall(stage, filter="data")
            prepared = stage / archive.stem
            if not archive_matches(source, archive.stem, prepared):
                sys.exit(f"Prepared SDK differs from the verified archive: {archive}")
            if root.exists() or root.is_symlink():
                root.rename(stage / "previous")
            prepared.rename(root)


def prepare_reference(sdk_archive, product_archives, consumer):
    shutil.copytree("ci/consumer", consumer, dirs_exist_ok=True)
    shutil.copy2("rust-toolchain.toml", consumer / "rust-toolchain.toml")
    packages = consumer / "packages"
    packages.mkdir()
    with (consumer / "Cargo.toml").open("a") as manifest:
        for section in re.split(r"(?m)(?=^\[)", Path("Cargo.toml").read_text()):
            if section.startswith(("[workspace.package]", "[workspace.dependencies]")):
                manifest.write("\n" + section)
    for archive in (sdk_archive,
                    *sorted(product_archives.glob("onboard-robot-control-*.crate"))):
        with tarfile.open(archive) as source:
            if _validate_archive_members(source, archive.stem) is None:
                sys.exit(f"Invalid archive members in {archive}")
            manifest = source.extractfile(f"{archive.stem}/Cargo.toml")
            if manifest is None:
                sys.exit(f"Missing Cargo.toml in {archive}")
            with manifest:
                package = tomllib.loads(manifest.read().decode())["package"]
            directory = (
                "hardware-sdk" if archive == sdk_archive
                else package["name"].removeprefix("onboard-robot-control-")
            )
            source.extractall(packages, filter="data")
        (packages / archive.stem).rename(packages / directory)


def verify_archive(graph, name, label, archive, expected_root):
    expected_root = expected_root.absolute()
    manifests = [Path(package["manifest_path"]) for package in graph["packages"]
                 if package["name"] == name]
    if manifests != [expected_root / "Cargo.toml"]:
        sys.exit(f"Cargo must use the {label} from the verified archive")
    with tarfile.open(archive) as source:
        if not archive_matches(source, archive.stem, expected_root):
            sys.exit(f"Cargo {label} differs from the verified archive")


def main():
    if sys.argv[1:] == ["--prepare-sdk"]:
        hardware = prepare_sdk_archives(HARDWARE_PIN)
        print(*hardware, sep="\n")
        return

    if sys.argv[1:2] == ["--prepare-reference"]:
        sdk_archive, product_archives, consumer = map(Path, sys.argv[2:])
        prepare_reference(locked_hardware_sdk(sdk_archive), product_archives, consumer)
        return

    if sys.argv[1:2] == ["--reference"]:
        sdk_archive, runtime_archive, consumer = map(Path, sys.argv[2:])
        sdk_archive = locked_hardware_sdk(sdk_archive)
        graph = cargo_graph(consumer)
        inputs = consumer / "packages"
        verify_archive(graph, HARDWARE_SDK, "Hardware Interface SDK", sdk_archive, inputs / "hardware-sdk")
        verify_archive(graph, "onboard-robot-control-runtime", "managed runtime host",
                       runtime_archive, inputs / "runtime")
        onboard_packages = {package["name"] for package in graph["packages"]
                           if package["name"].startswith("onboard-")}
        allowed = {path.name for path in consumer.joinpath("packages").iterdir()}
        # Reference inputs include scoped product archives and the verified Hardware SDK.
        allowed_onboard = {tomllib.loads((inputs / path / "Cargo.toml").read_text())["package"]["name"]
                           for path in allowed}
        if not onboard_packages <= allowed_onboard:
            sys.exit("The reference assembly uses an unselected first-party dependency")
        print("Cargo reference assembly inputs verified")
        return

    for lock in (Path("Cargo.lock"), Path("ci/consumer/Cargo.lock")):
        packages = tomllib.loads(lock.read_text())["package"]
        print(f"{lock}: checked {len(packages)} packages")
    archive = locked_hardware_sdk(Path(sys.argv[1]))

    # Check Cargo's product graph, including declarations for inactive target features.
    graph = cargo_graph(Path.cwd())
    verify_archive(graph, HARDWARE_SDK, "Hardware Interface SDK", archive, SDK_ROOT)
    sdk = "onboard-robot-control-sdk"
    core = "onboard-robot-control-core"
    locomotion = "onboard-robot-control-locomotion"
    runtime = "onboard-robot-control-runtime"
    teaching = "onboard-robot-control-teaching"
    assembly = "onboard-robot-control-assembly"
    inputs = {
        sdk: set(),
        core: {sdk, HARDWARE_SDK},
        runtime: {core, sdk, HARDWARE_SDK},
        "onboard-robot-control-operator": {sdk},
        teaching: {sdk},
        locomotion: {sdk, "ort", "ort-sys"},
        assembly: {locomotion, runtime, core, sdk, HARDWARE_SDK, "ort", "ort-sys"},
    }
    packages = {package["id"]: package for package in graph["packages"]}
    restricted_inputs = {"ort", "ort-sys"} | {
        package["name"] for package in packages.values()
        if "github.com/mimicverse/" in (package["repository"] or "")
    }
    edges = {node["id"]: node["dependencies"] for node in graph["resolve"]["nodes"]}
    for member in graph["workspace_members"]:
        product = packages[member]["name"]
        pending = [member]
        seen = set()
        while pending:
            package_id = pending.pop()
            if package_id in seen:
                continue
            seen.add(package_id)
            for dependency in packages[package_id]["dependencies"]:
                name = dependency["name"]
                restricted = name.startswith("onboard-") or name in restricted_inputs
                if restricted and name not in inputs[product]:
                    sys.exit(f"{product} product depends on forbidden package {name}")
            pending.extend(edges[package_id])
    print("Cargo product dependency boundaries verified")


if __name__ == "__main__":
    main()
