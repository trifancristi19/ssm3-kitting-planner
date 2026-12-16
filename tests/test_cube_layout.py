"""Tests for config/cube_layout.json and ssm3.cube_layout without RoboDK (16 December 2026).

The layout file holds every number of the cube cell that will be measured (Daryl's estimates for now). The tests
check its shape, the checks on a bad file, and the rules that find and name the pockets of the tray and the show
rack in their meshes, with small made-up meshes in the shape of Daryl's tray and rack. No test imports robodk.
"""

import importlib
import json
import math
import sys

import pytest

from ssm3 import cube_layout
from ssm3.cube_layout import (
    LAYOUT_FILE,
    SECTIONS,
    LayoutError,
    lens_and_hold,
    lens_direction,
    load_layout,
    name_show_pockets,
    name_tray_pockets,
    pocket_middles,
    rack_pockets,
    to_world,
    tray_pockets,
    unused_pocket,
)


def raw():
    return json.loads(LAYOUT_FILE.read_text(encoding="utf-8"))


def write(tmp_path, data):
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# Footprints of the holders seen from above in their own frames, from the meshes of Daryl's station (mm). These
# are the sizes of the models, not layout values, so they do not change when the cell is measured.
HOLDER_SIZE = {"tray": (440.0, 158.0), "rack": (556.0, 84.0), "camera": (150.0, 90.0)}


def corners(x, y, turn_deg, length, width):
    """The four corners, seen from above, of a rectangle with its middle at x, y, turned by turn_deg."""
    turn = math.radians(turn_deg)
    return [(x + a * math.cos(turn) - b * math.sin(turn), y + a * math.sin(turn) + b * math.cos(turn))
            for a in (-length / 2, length / 2) for b in (-width / 2, width / 2)]


def footprints(layout):
    """The rectangles of the holders and the regrip pad, seen from above, as lists of corners."""
    shapes = {part: corners(layout[part]["x"], layout[part]["y"], layout[part]["turn_deg"], *HOLDER_SIZE[part])
              for part in HOLDER_SIZE}
    pad = layout["regrip_pad"]
    shapes["regrip_pad"] = corners(pad["x"], pad["y"], 0.0, pad["size"], pad["size"])
    return shapes


def separated(a, b):
    """True when two convex shapes (lists of corners) do not overlap: some edge direction separates them."""
    for shape in (a, b):
        for i in range(len(shape)):
            (x1, y1), (x2, y2) = shape[i], shape[(i + 1) % len(shape)]
            axis = (y1 - y2, x2 - x1)
            pa = [axis[0] * x + axis[1] * y for x, y in a]
            pb = [axis[0] * x + axis[1] * y for x, y in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return True
    return False


def ordered(rectangle):
    """The corners of corners() in the order around the rectangle."""
    return [rectangle[0], rectangle[1], rectangle[3], rectangle[2]]


def test_the_layout_file_loads_with_every_section_as_finite_numbers():
    layout = load_layout()
    for section, keys in SECTIONS.items():
        for key in keys:
            assert isinstance(layout[section][key], float), f"{section}.{key}"
            assert math.isfinite(layout[section][key]), f"{section}.{key}"
    for section in ("table", "tray", "rack", "camera"):
        assert layout[section]["object"]
    assert layout["camera"]["lens_side"] in cube_layout.SIDES
    assert 1 <= layout["cubes"] <= 12
    assert layout["heights"]["lowest_safe_z"] <= layout["heights"]["safe_z"]
    assert layout["note"]


def test_the_layout_file_names_a_source_station_under_robodk():
    layout = load_layout()
    assert layout["source_station"].startswith("robodk/") and layout["source_station"].endswith(".rdk")
    assert layout["source_station"] != "robodk/Letter_Sort_M0609.rdk"


def test_the_holders_and_the_pad_stand_on_the_table():
    layout = load_layout()
    table = layout["table"]
    turn = math.radians(table["turn_deg"])
    for part, shape in footprints(layout).items():
        for x, y in shape:
            dx, dy = x - table["x"], y - table["y"]
            along = dx * math.cos(turn) + dy * math.sin(turn)
            across = -dx * math.sin(turn) + dy * math.cos(turn)
            assert abs(along) <= table["length"] / 2 and abs(across) <= table["width"] / 2, part


def test_the_holders_and_the_pad_do_not_overlap():
    shapes = {name: ordered(shape) for name, shape in footprints(load_layout()).items()}
    names = sorted(shapes)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert separated(shapes[a], shapes[b]), f"{a} overlaps {b}"


def test_the_camera_hold_point_is_outside_the_tower_and_the_holders_stand_on_the_table_top():
    layout = load_layout()
    _, hold = lens_and_hold(layout)
    tower = ordered(footprints(layout)["camera"])
    point = [(hold[0] + dx, hold[1] + dy) for dx in (-0.5, 0.5) for dy in (-0.5, 0.5)]
    assert separated(tower, ordered(point))
    for part in ("tray", "rack", "camera"):
        assert abs(layout[part]["z"] - layout["table"]["top_z"]) <= 10, part


def test_the_overlap_check_sees_an_overlap():
    a = ordered(corners(0, 0, 0, 100, 100))
    assert not separated(a, ordered(corners(60, 0, 45, 100, 100)))
    assert separated(a, ordered(corners(200, 0, 30, 100, 100)))


@pytest.mark.parametrize("change, message", [
    (lambda d: d.pop("tray"), "tray is missing"),
    (lambda d: d["rack"].update(x="far"), "rack.x must be a finite number"),
    (lambda d: d["rack"].update(x=True), "rack.x must be a finite number"),
    (lambda d: d["rack"].update(x=float("nan")), "rack.x must be a finite number"),
    (lambda d: d["heights"].update(safe_z=float("inf")), "heights.safe_z must be a finite number"),
    (lambda d: d["table"].update(width=0), "table length and width"),
    (lambda d: d["camera"].update(lens_side="up"), "camera.lens_side"),
    (lambda d: d.update(cubes=13), "cubes must be"),
    (lambda d: d.update(cubes=2.5), "cubes must be"),
    (lambda d: d["heights"].update(lowest_safe_z=500), "lowest_safe_z"),
    (lambda d: d["wrist"].update(min_joint5_deg=95), "min_joint5_deg"),
    (lambda d: d["operator"].update(direction_deg=0), "across its grooves"),
    (lambda d: d["tray"].update(object=""), "tray.object"),
    (lambda d: d.pop("source_station"), "source_station"),
])
def test_a_bad_layout_file_is_refused(tmp_path, change, message):
    data = raw()
    change(data)
    with pytest.raises(LayoutError, match=message):
        load_layout(write(tmp_path, data))


def test_a_file_that_is_not_json_is_refused(tmp_path):
    path = tmp_path / "layout.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(LayoutError, match="not valid JSON"):
        load_layout(path)


def test_a_missing_layout_file_is_refused(tmp_path):
    with pytest.raises(LayoutError, match="is missing"):
        load_layout(tmp_path / "none.json")


@pytest.mark.parametrize("side", ["+x", "-x", "+y", "-y"])
def test_the_camera_hold_point_lies_in_front_of_the_lens_side(tmp_path, side):
    data = raw()
    data["camera"]["lens_side"] = side
    layout = load_layout(write(tmp_path, data))
    lens, hold = lens_and_hold(layout)
    camera = layout["camera"]
    dx, dy = cube_layout.SIDES[side]
    assert lens == pytest.approx((camera["x"] + dx * camera["lens_face_offset"],
                                  camera["y"] + dy * camera["lens_face_offset"], camera["z"] + camera["lens_height"]))
    assert hold == pytest.approx((lens[0] + dx * camera["hold_distance"], lens[1] + dy * camera["hold_distance"],
                                  lens[2]))
    back = math.radians(lens_direction(layout))          # from the held cube back to the lens
    assert (math.cos(back), math.sin(back)) == pytest.approx((-dx, -dy), abs=1e-9)


def test_to_world_turns_a_holder_point():
    tray = {"x": -500.0, "y": 350.0, "turn_deg": 90.0}
    assert to_world(tray, 170, -40) == pytest.approx((-460, 520))


def tray_mesh():
    """The pocket floors (z 5) of a 2 x 6 tray as Daryl's: 62 wide, 68 apart along x, rows at y -40 and 40."""
    points = []
    for x0 in (-201, -133, -65, 3, 71, 139):
        for y0 in (-71, 9):
            points += [[x0, y0, 5], [x0 + 62, y0, 5], [x0, y0 + 62, 5], [x0 + 62, y0 + 62, 5]]
    return points + [[-220, -79, 0], [220, 79, 20]]


def rack_mesh():
    """The groove bottoms of a 6 pocket rack as Daryl's: walls ending at z 9 and a relief slot to z 6."""
    points = []
    for x in (-200, -120, -40, 40, 120, 200):
        for y in (-1.5, 1.5):
            points += [[x - 31.13, y, 9], [x + 31.13, y, 9], [x - 30.87, y, 6], [x + 30.87, y, 6]]
    return points + [[-263.3, 0, 0], [278, 42, 43.5]]


def test_the_tray_pockets_are_found_in_the_mesh():
    pockets = tray_pockets(tray_mesh(), 5)
    assert sorted(pockets) == sorted((x, y) for x in (-170, -102, -34, 34, 102, 170) for y in (-40, 40))


def test_the_rack_pockets_are_found_in_the_mesh():
    assert rack_pockets(rack_mesh(), 7.5) == pytest.approx([-200, -120, -40, 40, 120, 200])


def test_pocket_edges_must_come_in_pairs():
    with pytest.raises(LayoutError, match="odd number"):
        pocket_middles([0, 10, 20])


def test_the_tray_numbering_rule_on_daryls_tray():
    names = name_tray_pockets(tray_pockets(tray_mesh(), 5), {"x": -500.0, "y": 350.0, "turn_deg": 90.0})
    assert len(names) == 12
    assert names["TRAY_1"] == pytest.approx((-460, 180))     # nearer row, nearest pocket to the robot base
    assert names["TRAY_6"] == pytest.approx((-460, 520))
    assert names["TRAY_7"] == pytest.approx((-540, 180))
    assert names["TRAY_12"] == pytest.approx((-540, 520))    # the far corner


def test_the_tray_rows_are_split_by_the_tray_not_by_rounding():
    """A diagonal of the 2 x 6 grid runs through two corner pockets, so the rows come from the tray's own y."""
    for turn in (0.0, 45.0, 90.0, 180.0, 270.0):
        names = name_tray_pockets(tray_pockets(tray_mesh(), 5), {"x": 600.0, "y": 0.0, "turn_deg": turn})
        assert len(names) == 12


def test_the_show_pockets_run_from_the_operators_left():
    rack = {"x": 0.0, "y": 500.0, "turn_deg": 0.0}
    names = name_show_pockets(rack_pockets(rack_mesh(), 7.5), rack, 90.0)     # the operator at +y, left is +x
    assert [names[f"SHOW_{n}"][0] for n in range(1, 7)] == pytest.approx([200, 120, 40, -40, -120, -200])
    names = name_show_pockets(rack_pockets(rack_mesh(), 7.5), rack, 270.0)    # the operator at -y, left is -x
    assert names["SHOW_1"][0] == pytest.approx(-200)


def test_a_wrong_number_of_pockets_is_refused():
    with pytest.raises(LayoutError, match="12 pockets"):
        name_tray_pockets([(0, 0)] * 11, {"x": 0.0, "y": 0.0, "turn_deg": 0.0})
    with pytest.raises(LayoutError, match="6 pockets"):
        name_show_pockets([0.0] * 5, {"x": 0.0, "y": 0.0, "turn_deg": 0.0}, 90.0)


def test_the_layout_module_does_not_import_robodk(monkeypatch):
    monkeypatch.setitem(sys.modules, "robodk", None)  # any import of robodk now raises ImportError
    monkeypatch.delitem(sys.modules, "ssm3.cube_layout")
    module = importlib.import_module("ssm3.cube_layout")
    assert module.load_layout()["cubes"] >= 1


@pytest.mark.parametrize("position, cubes, unused", [
    ("TRAY_12", 11, True),
    ("TRAY_11", 11, False),
    ("TRAY_1", 1, False),
    ("TRAY_2", 1, True),
    ("TRAY_12", 12, False),
    ("TRAY", 11, False),
    ("TRAY_", 11, False),
    ("TRAY_x", 11, False),
    ("TRAY_\u00b2", 1, False),          # a superscript digit, which int() cannot read
    ("SHOW_1", 0, False),
    ("SHOW_7", 6, False),
    ("REGRIP", 11, False),
    (None, 11, False),
    (12, 11, False),
    ("TRAY_12", None, False),
    ("TRAY_12", "11", False),
])
def test_unused_pocket_names_only_tray_pockets_above_the_cubes(position, cubes, unused):
    assert unused_pocket(position, cubes) is unused
