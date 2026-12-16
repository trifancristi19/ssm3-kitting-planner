"""The layout of the cube cell in RoboDK: every number that will be measured in the real cell (proposal).

config/cube_layout.json holds where the tray, the show rack, the camera tower, the regrip pad and the
table top are, in mm and degrees in the robot base frame (the table length runs along its own x). Its
first values are the estimates of the RoboDK station of the real cell that Daryl modelled
(robodk/Cube_Cell_Daryl_source.rdk), until Cristian measures the cell. ssm3.robodk_cubes builds the
station and runs the robot from this file, and scripts/cube_reach.py checks it. This module never
imports robodk, so the tests can use it.

It also holds the rules that turn the pockets found in the meshes of the tray and the rack into names:
    TRAY_1 to TRAY_6   the row of the tray nearer the robot base, from the pocket nearest the robot
                       base, and TRAY_7 to TRAY_12 the other row in the same order. In Daryl's station
                       TRAY_1 to TRAY_6 are where his six blocks stand, and the operator, who stands at
                       the front of the cabinet, sees TRAY_1 to TRAY_6 on the left and TRAY_6 and
                       TRAY_12 nearest to them.
    SHOW_1 to SHOW_6   from the operator's left to their right, as they read the rack.
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LAYOUT_FILE = ROOT / "config" / "cube_layout.json"

SIDES = {"+x": (1.0, 0.0), "-x": (-1.0, 0.0), "+y": (0.0, 1.0), "-y": (0.0, -1.0)}
SECTIONS = {
    "table": ("x", "y", "turn_deg", "top_z", "length", "width"),
    "operator": ("direction_deg",),
    "tray": ("x", "y", "z", "turn_deg", "pocket_floor"),
    "rack": ("x", "y", "z", "turn_deg", "apex_z"),
    "camera": ("x", "y", "z", "turn_deg", "lens_face_offset", "lens_height", "hold_distance"),
    "regrip_pad": ("x", "y", "size", "height"),
    "heights": ("safe_z", "lowest_safe_z", "approach"),
    "wrist": ("min_joint5_deg",),
}
OBJECTS = ("table", "tray", "rack", "camera")     # the sections that name an object of the station


class LayoutError(ValueError):
    """A layout file that does not fit."""


def load_layout(path=LAYOUT_FILE):
    """Read and check the layout file. Returns it as a dict, with every number as a float."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise LayoutError(f"the layout file {path} is missing") from None
    except json.JSONDecodeError as error:
        raise LayoutError(f"{path} is not valid JSON ({error.msg}, line {error.lineno})") from None
    if not isinstance(data, dict):
        raise LayoutError(f"{path} must hold one JSON object")
    if not isinstance(data.get("source_station"), str) or not data["source_station"]:
        raise LayoutError("source_station must be the path of the RoboDK station the cell is built from")
    out = {"note": str(data.get("note", "")), "source_station": data["source_station"]}
    for section, keys in SECTIONS.items():
        part = data.get(section)
        if not isinstance(part, dict):
            raise LayoutError(f"{section} is missing")
        out[section] = {}
        for key in keys:
            value = part.get(key)
            if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
                raise LayoutError(f"{section}.{key} must be a finite number")
            out[section][key] = float(value)
        if section in OBJECTS:
            if not isinstance(part.get("object"), str) or not part["object"]:
                raise LayoutError(f"{section}.object must be the name of an object in the station")
            out[section]["object"] = part["object"]
    if data["camera"].get("lens_side") not in SIDES:
        raise LayoutError(f"camera.lens_side must be one of {', '.join(SIDES)}")
    out["camera"]["lens_side"] = data["camera"]["lens_side"]
    cubes = data.get("cubes")
    if isinstance(cubes, bool) or not isinstance(cubes, int) or not 1 <= cubes <= 12:
        raise LayoutError("cubes must be a whole number from 1 to 12 (the tray has 12 pockets)")
    out["cubes"] = cubes
    heights, table = out["heights"], out["table"]
    if not 0 < heights["lowest_safe_z"] <= heights["safe_z"]:
        raise LayoutError("heights.lowest_safe_z must be above 0 and not above heights.safe_z")
    if heights["approach"] <= 0 or out["regrip_pad"]["size"] <= 0 or min(table["length"], table["width"]) <= 0:
        raise LayoutError("heights.approach, regrip_pad.size and the table length and width must be above 0")
    if not 0 <= out["wrist"]["min_joint5_deg"] < 90:
        raise LayoutError("wrist.min_joint5_deg must be at least 0 and under 90")
    if abs(math.cos(math.radians(out["operator"]["direction_deg"] - out["rack"]["turn_deg"]))) > 0.01:
        raise LayoutError("the operator must face the rack across its grooves, so operator.direction_deg and "
                          "rack.turn_deg must be 90 degrees apart")
    return out


def unused_pocket(position, cubes):
    """True when position is a tray pocket that the layout does not use: TRAY_n with n above cubes (the number
    of cubes in the layout file). False for anything else, such as "TRAY", "SHOW_1" or None. Never raises."""
    if not isinstance(position, str) or not position.startswith("TRAY_"):
        return False
    number = position[len("TRAY_"):]
    if not (number.isascii() and number.isdigit()):
        return False
    try:
        return int(number) > cubes
    except TypeError:
        return False


def lens_and_hold(layout):
    """The lens point on the camera tower and the point where the robot holds the centre of a cube for it."""
    camera = layout["camera"]
    dx, dy = SIDES[camera["lens_side"]]
    lens = (camera["x"] + dx * camera["lens_face_offset"], camera["y"] + dy * camera["lens_face_offset"],
            camera["z"] + camera["lens_height"])
    hold = (lens[0] + dx * camera["hold_distance"], lens[1] + dy * camera["hold_distance"], lens[2])
    return lens, hold


def lens_direction(layout):
    """The direction in degrees, seen from above, from a cube held for the camera to the lens."""
    dx, dy = SIDES[layout["camera"]["lens_side"]]
    return math.degrees(math.atan2(-dy, -dx))


def to_world(holder, x, y):
    """A point of a holder's own frame (its mesh) in the robot base frame, seen from above."""
    turn = math.radians(holder["turn_deg"])
    return (holder["x"] + x * math.cos(turn) - y * math.sin(turn),
            holder["y"] + x * math.sin(turn) + y * math.cos(turn))


def intervals(values, gap=3.0):
    """Sorted values split into runs whose neighbours lie within gap, as (lowest, highest) per run."""
    runs = []
    for value in sorted(values):
        if runs and value - runs[-1][1] <= gap:
            runs[-1][1] = value
        else:
            runs.append([value, value])
    return [tuple(run) for run in runs]


def pocket_middles(values, gap=3.0):
    """The middles of the pockets along one axis, from the coordinates of the edges of their floors.

    Each pocket floor has two edges, so the edges come in pairs: the first with the second, the third with
    the fourth and so on. Points closer than gap count as one edge."""
    edges = [sum(run) / 2 for run in intervals(values, gap)]
    if len(edges) % 2:
        raise LayoutError(f"the pocket floors have an odd number of edges ({len(edges)})")
    return [(edges[i] + edges[i + 1]) / 2 for i in range(0, len(edges), 2)]


def tray_pockets(points, floor_z, tolerance=0.05):
    """The pocket centres of the tray in its own frame, from its mesh points: the corners of the pocket floors
    at floor_z give the edges, and each pair of edges one pocket. Returns [(x, y), ...]."""
    floor = [p for p in points if abs(p[2] - floor_z) <= tolerance]
    if not floor:
        raise LayoutError(f"the tray mesh has no points at the pocket floor z {floor_z}")
    xs = pocket_middles([p[0] for p in floor])
    ys = pocket_middles([p[1] for p in floor])
    return [(x, y) for x in xs for y in ys]


def rack_pockets(points, apex_z, band=2.0, half_width=2.0):
    """The pocket centres of the show rack along its grooves (its own x), from its mesh points: the bottom of
    each V-groove, near the apex and the middle line, ends at both ends of its pocket. Returns [x, ...]."""
    bottom = [p[0] for p in points if abs(p[1]) <= half_width and abs(p[2] - apex_z) <= band]
    if not bottom:
        raise LayoutError(f"the rack mesh has no groove bottom near z {apex_z}")
    return pocket_middles(bottom)


def name_tray_pockets(local_centres, tray, robot_xy=(0.0, 0.0)):
    """Names for the 12 tray pockets, from their centres in the tray's own frame (rows along its x).

    The rows are split by the sign of the tray's own y. TRAY_1 to TRAY_6 are the row nearer the robot base,
    TRAY_7 to TRAY_12 the other row, each from the pocket nearest the robot base. Returns {name: (x, y)} in
    the robot base frame."""
    if len(local_centres) != 12:
        raise LayoutError(f"the tray must have 12 pockets, the mesh gave {len(local_centres)}")
    rows = [[to_world(tray, x, y) for x, y in local_centres if y < 0],
            [to_world(tray, x, y) for x, y in local_centres if y >= 0]]
    if sorted(len(row) for row in rows) != [6, 6]:
        raise LayoutError("the tray pockets do not form two rows of six")

    def distance(p):
        return math.hypot(p[0] - robot_xy[0], p[1] - robot_xy[1])

    rows.sort(key=lambda row: sum(distance(p) for p in row))
    names = {}
    for first, row in zip((1, 7), rows, strict=True):
        for i, p in enumerate(sorted(row, key=distance)):
            names[f"TRAY_{first + i}"] = p
    return names


def name_show_pockets(local_xs, rack, operator_deg):
    """Names for the 6 show pockets, from their x in the rack's own frame: SHOW_1 on the operator's left to
    SHOW_6 on their right. The operator stands in the direction operator_deg from the cell and looks back at
    it, so their left lies in the direction operator_deg - 90. Returns {name: (x, y)} in the robot base frame."""
    if len(local_xs) != 6:
        raise LayoutError(f"the show rack must have 6 pockets, the mesh gave {len(local_xs)}")
    left = math.radians(operator_deg - 90)
    world = [to_world(rack, x, 0.0) for x in local_xs]
    ordered = sorted(world, key=lambda p: -(p[0] * math.cos(left) + p[1] * math.sin(left)))
    return {f"SHOW_{i + 1}": p for i, p in enumerate(ordered)}
