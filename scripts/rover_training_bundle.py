"""Copy a frozen recording split between Nautilus and the training volume."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pack(split_path, output):
    split = json.loads(Path(split_path).read_text())
    if set(split) != {"train", "validation", "test"} or not all(split.values()):
        raise ValueError("Need nonempty train, validation, and test recording lists")
    manifest = {"splits": {}, "sha256": {}}
    with Path(output).open("xb") as handle, tarfile.open(fileobj=handle, mode="w:gz") as archive:
        for group, paths in split.items():
            manifest["splits"][group] = []
            for index, path in enumerate(paths):
                name = f"{group}/{index:03d}.hdf5"
                checksum = digest(path)
                if checksum in manifest["sha256"].values():
                    raise ValueError("Duplicate recording contents in the split")
                manifest["splits"][group].append(name)
                manifest["sha256"][name] = checksum
                archive.add(path, arcname=name, recursive=False)
        content = json.dumps(manifest, indent=2).encode()
        entry = tarfile.TarInfo("split.json")
        entry.size = len(content)
        archive.addfile(entry, io.BytesIO(content))
    return digest(output)


def read_split(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "split.json").read_text())
    split = manifest["splits"]
    if set(split) != {"train", "validation", "test"} or not all(split.values()):
        raise ValueError("Need nonempty train, validation, and test recording lists")
    names = [name for paths in split.values() for name in paths]
    if len(set(names)) != len(names) or set(names) != set(manifest["sha256"]):
        raise ValueError("Recording paths overlap or the checksum list differs")
    if len(set(manifest["sha256"].values())) != len(names):
        raise ValueError("Duplicate recording contents in the split")
    for name in names:
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or path.suffix != ".hdf5" or digest(path) != manifest["sha256"][name]:
            raise ValueError(f"Invalid recording path or checksum: {name}")
    return {group: [str(directory / name) for name in paths] for group, paths in split.items()}


def unpack(archive_path, directory, checksum):
    directory = Path(directory)
    if digest(archive_path) != checksum:
        raise ValueError("Dataset archive checksum mismatch")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as temporary:
        with tarfile.open(archive_path) as archive:
            members = archive.getmembers()
            if (len({item.name for item in members}) != len(members)
                    or any(not item.isfile() for item in members)):
                raise ValueError("Dataset archive must contain unique regular files only")
            archive.extractall(temporary, filter="data")
        split = read_split(temporary)
        expected = {"split.json"} | {str(Path(path).relative_to(Path(temporary).resolve()))
                                    for paths in split.values() for path in paths}
        if {item.name for item in members} != expected:
            raise ValueError("Dataset archive contains files outside its split")
        Path(temporary).rename(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(pack(args.split, args.output), flush=True)
