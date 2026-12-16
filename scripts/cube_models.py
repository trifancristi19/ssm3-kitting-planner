"""Convert the 3MF models of the cube cell to binary STL for RoboDK (proposal of 15 December 2026).

The cubes, the storage tray and the show rack are the 3D models of the other project group, used
with their permission. The STL files go to robodk/models/cubes/. The cube STL files are in the
repository, and the station (robodk/Cube_Word_M0609.rdk) holds these cube models plus Daryl's own
conversions of the tray, the show rack, the camera block and the cabinet. The tray halves and the
show-rack halves are no longer used by the build and are kept out of git. The models remain the work
of that group and are not covered by the MIT licence of this repository (robodk/models/cubes/MODELS.md).

The script reads, from the folder given with --source:
    blokjes_prusa_3mf/blokje_NN_<LETTERS>_prusa.3mf   twelve cubes, one object each, with the volume
        "kubus (blauw)" (the body) and "letters (wit)" (the letters), split by the triangle ranges of
        Metadata/Slic3r_PE_model.config. Each cube becomes cube_NN_body.stl and cube_NN_letters.stl, so
        RoboDK can colour the body blue and the letters white.
    tray_2x6_prusa_XL.3mf            two objects, each one tray half of 2 x 3 pockets: tray_half_1.stl, tray_half_2.stl
    showmagazijn_prusa_XL (1).3mf    two objects, the left and the right show-rack half: show_rack_left.stl,
                                     show_rack_right.stl
The transport magazine is not used. Every part keeps the coordinates of its own object in mm (the
build transforms of the 3MF only place the parts on the print bed, so they are left out).

It also checks the letters in each cube's file name against config/cubes_letters.json and prints the
size of every part, so a changed model shows up.

    python scripts/cube_models.py --source "path/to/3D models"
"""

import argparse
import json
import re
import struct
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "robodk" / "models" / "cubes"
LETTERS_FILE = REPO / "config" / "cubes_letters.json"

CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
CUBE_FILE = re.compile(r"^blokje_(\d\d)_([A-Z]{4})_prusa\.3mf$")
TRAY_FILE = "tray_2x6_prusa_XL.3mf"
RACK_FILE = "showmagazijn_prusa_XL (1).3mf"
BODY, LETTERS = "kubus (blauw)", "letters (wit)"


class ModelError(RuntimeError):
    """A 3MF file that does not look as expected."""


def read_3mf(path):
    """The objects of a 3MF file in order, as (name, vertices, triangles, volumes).

    volumes maps a volume name to its (first, last) triangle index, read from the PrusaSlicer config.
    """
    with zipfile.ZipFile(path) as archive:
        model = ET.fromstring(archive.read("3D/3dmodel.model"))
        names = set(archive.namelist())
        config = archive.read("Metadata/Slic3r_PE_model.config") if "Metadata/Slic3r_PE_model.config" in names \
            else None
    if model.get("unit", "millimeter") != "millimeter":
        raise ModelError(f"{path.name} is not in mm")
    objects = []
    for obj in model.find(f"{CORE}resources").findall(f"{CORE}object"):
        mesh = obj.find(f"{CORE}mesh")
        if mesh is None:
            raise ModelError(f"{path.name} has an object without a mesh")
        vertices = [(float(v.get("x")), float(v.get("y")), float(v.get("z")))
                    for v in mesh.find(f"{CORE}vertices")]
        triangles = [(int(t.get("v1")), int(t.get("v2")), int(t.get("v3")))
                     for t in mesh.find(f"{CORE}triangles")]
        objects.append([obj.get("id"), vertices, triangles, {}])
    if config is not None:
        by_id = {obj[0]: obj for obj in objects}
        for obj in ET.fromstring(config).findall("object"):
            target = by_id.get(obj.get("id"))
            if target is None:
                continue
            name = obj.find("metadata[@key='name']")
            target[0] = name.get("value") if name is not None else target[0]
            for volume in obj.findall("volume"):
                label = volume.find("metadata[@key='name']").get("value")
                target[3][label] = (int(volume.get("firstid")), int(volume.get("lastid")))
    return [tuple(obj) for obj in objects]


def facets(vertices, triangles):
    return [(vertices[a], vertices[b], vertices[c]) for a, b, c in triangles]


def write_stl(path, tris, title):
    """Write the triangles as a binary STL with a normal for each facet."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(title.encode("ascii", "replace")[:80].ljust(80, b" "))
        file.write(struct.pack("<I", len(tris)))
        for p, q, r in tris:
            u = [q[i] - p[i] for i in range(3)]
            v = [r[i] - p[i] for i in range(3)]
            n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
            length = sum(c * c for c in n) ** 0.5 or 1.0
            file.write(struct.pack("<12fH", *(c / length for c in n), *p, *q, *r, 0))


def size_text(tris):
    points = [p for tri in tris for p in tri]
    spans = [(min(p[i] for p in points), max(p[i] for p in points)) for i in range(3)]
    return " ".join(f"{axis} {low:g}..{high:g}" for axis, (low, high) in zip("xyz", spans, strict=True))


def convert_cube(path, out, known):
    match = CUBE_FILE.match(path.name)
    number, letters = match.group(1), match.group(2)
    objects = read_3mf(path)
    if len(objects) != 1:
        raise ModelError(f"{path.name} has {len(objects)} objects, expected one cube")
    _, vertices, triangles, volumes = objects[0]
    if set(volumes) != {BODY, LETTERS}:
        raise ModelError(f"{path.name} has the volumes {sorted(volumes)}, expected {BODY!r} and {LETTERS!r}")
    cube = f"CUBE_{number}"
    expected = known.get(cube)
    if expected is not None and "".join(expected) != letters:
        print(f"Warning: {path.name} names the letters {letters}, config/cubes_letters.json gives "
              f"{''.join(expected)} for {cube}")
    for part, label in (("body", BODY), ("letters", LETTERS)):
        first, last = volumes[label]
        tris = facets(vertices, triangles[first:last + 1])
        write_stl(out / f"cube_{number}_{part}.stl", tris, f"{cube} {part} {letters}")
        print(f"cube_{number}_{part}.stl  {len(tris):4d} triangles  {size_text(tris)}")


def convert_pair(path, out, names):
    objects = read_3mf(path)
    if len(objects) != len(names):
        raise ModelError(f"{path.name} has {len(objects)} objects, expected {len(names)}")
    for (label, vertices, triangles, _), name in zip(objects, names, strict=True):
        tris = facets(vertices, triangles)
        write_stl(out / f"{name}.stl", tris, f"{name} ({label})")
        print(f"{name}.stl  {len(tris):4d} triangles  {size_text(tris)}  from {label!r}")


def known_letters():
    try:
        data = json.loads(LETTERS_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    cubes = data.get("cubes") if isinstance(data, dict) else None
    return cubes if isinstance(cubes, dict) else {}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Convert the 3MF models of the cube cell to binary STL for RoboDK.")
    parser.add_argument("--source", required=True, help="the folder with the 3MF files of the other project group")
    parser.add_argument("--out", default=str(OUT), help="the folder for the STL files (default robodk/models/cubes)")
    args = parser.parse_args(argv)
    source, out = Path(args.source), Path(args.out)
    cube_files = sorted(p for p in (source / "blokjes_prusa_3mf").glob("*.3mf") if CUBE_FILE.match(p.name))
    if len(cube_files) != 12:
        print(f"Expected 12 cube files in {source / 'blokjes_prusa_3mf'}, found {len(cube_files)}")
        return 1
    try:
        known = known_letters()
        for path in cube_files:
            convert_cube(path, out, known)
        convert_pair(source / TRAY_FILE, out, ["tray_half_1", "tray_half_2"])
        convert_pair(source / RACK_FILE, out, ["show_rack_left", "show_rack_right"])
    except (OSError, ModelError, zipfile.BadZipFile, ET.ParseError, AttributeError) as error:
        print("Stopped:", error)
        return 1
    print("Written to", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
