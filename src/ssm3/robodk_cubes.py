"""The cube cell in RoboDK: the station and the fixed robot routines (proposal of 15 December 2026).

A second RoboDK cell next to the letter cell (Project/Meetings/Cube_Cell_Design_2026-12-15.md in the
course folder). Up to twelve letter cubes of 60 mm, CUBE_01 to CUBE_12, stand in a storage tray of
2 x 6 pockets. A camera on a tower next to the tray reads the letter on the face of a cube that the
robot holds at CAMERA, and the robot puts cubes in a show rack, SHOW_1 to SHOW_6, with the wanted
letter facing the operator. The cubes are the 3D models of the other project group, used with their
permission (see robodk/models/cubes/MODELS.md). The cell is the real one as Daryl modelled it in
RoboDK: the Doosan M0609 with the OnRobot 2FG7, the cabinet it stands on, the tray, the show rack
("Kit") and the camera tower, taken from robodk/Cube_Cell_Daryl_source.rdk, which this module only reads
and which is kept out of git (see SOURCE_HELP for where to get it).

The layout. Every position comes from config/cube_layout.json (ssm3.cube_layout), whose values are
Daryl's estimates until Cristian measures the cell (proposal). The pocket centres are found in the
meshes of Daryl's tray and rack when the station is built, and named as ssm3.cube_layout describes.
With his values the operator stands at the front of the cabinet (+y) and reads the rack from there,
so their left is +x and SHOW_1 is the pocket at the largest x (proposal, Cristian checks it). In the
tray the cubes stand upright on the pocket floor. In the rack each pocket is a 45 degree V-groove
along x, and a cube rests on one edge, tilted 45 degrees, with its front face up towards the
operator. The camera tower's lens side is not known, so the lens is taken on the face that points
at the robot (proposal), and the robot holds a cube there with the face it reads towards the lens.
The regrip pad is a flat pad on the cabinet where the robot sets a cube down to grip it again.

The gripper (measured in RoboDK on 15 December 2026). The 2FG7 joint runs from 0 to 55, and the
gap between the fingers, 20 to 30 mm below the tool point, is the joint value plus 27.8 mm, so the
widest opening is about 82.8 mm and a 60 mm cube fits. The fingers meet the cube faces at 32 (gap
59.8). The fingers are about 7 mm thick and 33 mm wide and reach 34.5 mm below the tool point.

Gripping (our choices from those numbers, all proposal). The tool point is 48 mm from the centre of
the cube along the tool axis, so in a straight grip it is 18 mm above the cube and the fingers hold
the top 16.5 mm. Between two cubes along a tray row there are only 8 mm, so in the tray the fingers
close across the rows (20 mm), and in the rack they close along the groove, on the two faces at its
ends. A grip is the turn of the fingers about the cube (0, 90, 180 or 270 degrees) and a tilt of
0 or plus or minus 45 degrees about the finger axis: with a tilt the gripper leans 45 degrees while
the cube stands upright, and the same grip holds a tilted cube in the rack with the gripper straight
down. Every pose the robot uses is checked before it moves: it must be reachable, the straight move
down to it must keep joint 5 at wrist.min_joint5_deg or more (near 0 the wrist is singular, RoboDK
refuses the straight move and a joint move instead swung a cube into the next one on 15 December
2026), and there must be a safe height above it (see below). Of the grips that pass, a straight one
is taken when it can, else a tilted one. When the grip in hand does not pass where the cube must go,
place() sets the cube down on REGRIP and grips it again with one that does.

Safe heights (proposal). A joint move only starts and ends at the safe height of its own area: the
highest tool height up to heights.safe_z that the arm reaches on a straight lift there, and never
below heights.lowest_safe_z. Everything below that is a straight move, which RoboDK tests for a
collision before the robot makes it.

Only three routines exist, with names, never coordinates:
    pick(cube, position)    place(cube, position, turns)    scan_cube(position)
turns is the number of quarter turns about the vertical axis, counter-clockwise seen from above, which
brings the next letter of the face order [-y, -x, +y, +x] to the front, as in ssm3.cubes. Face k
faces the operator when the cube stands k quarter turns from the way it was modelled turned with -y
to the operator. Collision checking is on by default, as in the letter cell (DD51).

This module imports robodk, so only scripts/cube_robodk_run.py and scripts/cube_reach.py import it.
No test does.

Build the station (RoboDK open). robodk/Cube_Word_M0609.rdk is in the repository and opens as it is,
so only a changed layout file needs a rebuild, which replaces that file:
    python -m ssm3.robodk_cubes --build [--force]   # --force to replace an existing station
Put the cubes back in TRAY_1 to TRAY_n with their first letter to the front:
    python -m ssm3.robodk_cubes --reset
"""

import argparse
import math
import struct
import tempfile
import time
from itertools import combinations
from pathlib import Path

from robodk import robolink, robomath
from ssm3.cube_layout import (
    LAYOUT_FILE,
    ROOT,
    SIDES,
    lens_and_hold,
    lens_direction,
    load_layout,
    name_show_pockets,
    name_tray_pockets,
    rack_pockets,
    tray_pockets,
    unused_pocket,
)
from ssm3.cubes import load_cube_letters
from ssm3.robodk_cell import box, find, hide_axes, robot_and_base, station_items
from ssm3.robodk_program import ik_seed, robot_pairs

STATION_FILE = ROOT / "robodk" / "Cube_Word_M0609.rdk"
STATION_NAME = "Cube Word M0609"
MODELS = ROOT / "robodk" / "models" / "cubes"

CUBE = 60.0               # cube edge, from the 3MF files of the other project group (mm)

# Measured on the 2FG7 in RoboDK (15 December 2026)
GAP_AT_ZERO = 27.8        # finger gap at joint value 0, the gap grows 1 mm per unit
CLOSED_ON_CUBE = 32.0     # gap 59.8: the fingers meet the faces of a 60 mm cube
OPEN_ON_CUBE = 40.0       # gap 67.8, about 4 mm beside each face (proposal)
FINGER_REACH = 34.5       # the fingertips reach this far below the tool point

HOLD = 48.0               # tool point from the centre of a held cube, along the tool axis (proposal)
GRIP_TIME = 0.3
READ_TOLERANCE = 20.0     # a cube whose centre is within this many mm of a position stands on it
STEP = 10.0               # mm between two checks along a straight move
TILTS = (0, 45, -45)
GRIPS = tuple((g, t) for t in TILTS for g in (0, 90, 180, 270))

FACES = ("-y", "-x", "+y", "+x")
FACE_NORMALS = ((0, -1, 0), (-1, 0, 0), (0, 1, 0), (1, 0, 0))

BLUE, WHITE = [0.1, 0.3, 0.75, 1], [0.97, 0.97, 0.97, 1]
CUBE_NAME = "CUBE_{:02d}"
PAD_NAME, CAMERA_BODY, LENS_NAME = "Regrip_Pad", "Camera_Body", "Camera_Lens"


class CellError(RuntimeError):
    """A call that does not fit the cell (the robot does not move), or a move that RoboDK stopped."""


# Positions and poses

def kind(position):
    return position.split("_")[0] if "_" in position else position


def yaw(front, direction_deg):
    """The turn of a cube about z (radians) that puts face index front (0 is -y) towards direction_deg."""
    return math.radians(direction_deg + 90 + 90 * front)


def show_tilt(operator_deg):
    """The tilt of a cube in the show rack: 45 degrees about the groove, so the face towards the operator
    turns up towards them."""
    turn = math.radians(operator_deg - 90)
    return robomath.rotz(turn) * robomath.rotx(math.pi / 4) * robomath.rotz(-turn)


def rest_pose(position, centre, front, layout):
    """The pose of a cube (its model frame: bottom centre, as modelled) on a position, with face front
    towards the operator, or towards the lens at CAMERA. centre is where the middle of the cube is."""
    operator = layout["operator"]["direction_deg"]
    k = kind(position)
    if k == "SHOW":
        turn = show_tilt(operator) * robomath.rotz(yaw(front, operator))
    elif k == "CAMERA":
        turn = robomath.rotz(yaw(front, lens_direction(layout)))
    else:
        turn = robomath.rotz(yaw(front, operator))
    return robomath.transl(*centre) * turn * robomath.transl(0, 0, -CUBE / 2)


def grasp(grip):
    """The tool pose relative to the cube (its model frame) for grip (g, t): the fingers close along the
    cube's own x axis turned by g degrees about its z, and the gripper leans t degrees about that axis."""
    g, t = grip
    return (robomath.transl(0, 0, CUBE / 2) * robomath.rotz(math.radians(g)) * robomath.rotx(math.radians(t))
            * robomath.transl(0, 0, HOLD) * robomath.rotx(math.pi))


def fingers_fit(position, tool_pose, layout):
    """True when the fingers close level and along the direction this kind of position needs: across the
    tray rows, along the rack grooves, any level direction on the pad and at the camera."""
    fx, fy, fz = tool_pose.VX()
    if abs(fz) > 0.1:
        return False
    k = kind(position)
    if k == "TRAY":
        direction = math.radians(layout["tray"]["turn_deg"] + 90)    # the tray rows run along its own x
    elif k == "SHOW":
        direction = math.radians(layout["rack"]["turn_deg"])         # the grooves run along its own x
    else:
        return True
    return abs(fx * math.cos(direction) + fy * math.sin(direction)) > 0.9


def tilt_fits(position, tool_pose):
    """True when the gripper points down enough for this kind of position. At CAMERA it must point straight
    down, because the cube turns about the tool axis there and must stay upright."""
    down = -tool_pose.VZ()[2]
    return down > 0.999 if kind(position) == "CAMERA" else down > 0.6


def front_face(pose, operator_deg):
    """The side face of a cube with this pose that points most towards the operator."""
    vx, vy = pose.VX(), pose.VY()
    towards = (math.cos(math.radians(operator_deg)), math.sin(math.radians(operator_deg)))
    scores = [sum((nx * vx[i] + ny * vy[i]) * towards[i] for i in range(2)) for nx, ny, _ in FACE_NORMALS]
    return max(range(4), key=lambda k: scores[k])


def face_towards(pose, point):
    """The side face of a cube with this pose that points most towards point (the camera lens)."""
    centre = (pose * robomath.transl(0, 0, CUBE / 2)).Pos()
    direction = [point[i] - centre[i] for i in range(3)]
    vx, vy = pose.VX(), pose.VY()
    scores = []
    for nx, ny, _ in FACE_NORMALS:
        normal = [nx * vx[i] + ny * vy[i] for i in range(3)]
        scores.append(sum(normal[i] * direction[i] for i in range(3)))
    return max(range(4), key=lambda k: scores[k])


def read_stl(path):
    """The triangles of a binary STL, as a flat list of points (three per triangle)."""
    data = Path(path).read_bytes()
    count = struct.unpack_from("<I", data, 80)[0]
    points = []
    for i in range(count):
        values = struct.unpack_from("<12f", data, 84 + 50 * i)
        points += [list(values[3:6]), list(values[6:9]), list(values[9:12])]
    return points


def shape(rdk, parts, name):
    """One object from (points, colour) pairs."""
    item = rdk.AddShape(sum(([robomath.Mat(points).tr(), colour] for points, colour in parts), []))
    item.setName(name)
    return item


# Reach, for the Cell and for scripts/cube_reach.py

def _wrap(angle):
    """An angle in degrees brought into -180 to 180."""
    return (angle + 180) % 360 - 180


def wrist_margin(joints):
    """How far joint 5 is from the wrist singularity (0 or 180 degrees), in degrees."""
    angle = abs(_wrap(joints[4]))
    return min(angle, 180 - angle)


def _distance(a, b):
    return sum(abs(a[i, j] - b[i, j]) for i in range(3) for j in range(4))


def ik_all(robot, pose):
    """All joint solutions of the robot for a tool pose in its frame."""
    found = robot.SolveIK_All(pose, robot.PoseTool(), robot.PoseFrame())
    return [[found[i, j] for i in range(6)] for j in range(found.size(1))] if found.size(0) >= 6 else []


def solve_near(robot, pose, reference):
    """The solution nearest to reference in joints 1 to 5, unwound towards it, or None when out of reach."""
    solutions = ik_all(robot, pose)
    if not solutions:
        return None
    joints = min(solutions, key=lambda s: sum(abs(_wrap(s[i] - reference[i])) for i in range(5)))
    joints[:5] = [reference[i] + _wrap(joints[i] - reference[i]) for i in range(5)]
    return joints


def seed(pose):
    """The elbow-up arm of robodk_program.ik_seed for the place of a tool pose."""
    x, y = pose.Pos()[:2]
    return ik_seed(x, y)


def path(a, b):
    """Tool poses along a straight move from a to b, about STEP mm or 5 degrees apart, b included."""
    x, y, z, w, p, r = robomath.Pose_2_UR(robomath.invH(a) * b)
    steps = max(1, int(math.dist((0, 0, 0), (x, y, z)) / STEP), int(math.degrees(math.dist((0, 0, 0), (w, p, r))) / 5))
    return [a * robomath.UR_2_Pose([v * i / steps for v in (x, y, z, w, p, r)]) for i in range(1, steps + 1)]


def line_joint5(robot, a, b, start=None):
    """The smallest |joint 5| along a straight move from tool pose a to b, or None when a point on the way
    cannot be reached or the arm would jump to another solution (more than 30 degrees in a joint 1 to 5)."""
    joints = start or solve_near(robot, a, seed(a))
    if joints is None:
        return None
    smallest = wrist_margin(joints)
    for pose in path(a, b):
        following = solve_near(robot, pose, joints)
        if following is None or any(abs(following[i] - joints[i]) > 30 for i in range(5)):
            return None
        joints = following
        smallest = min(smallest, wrist_margin(joints))
    return smallest


def highest_above(robot, pose, top, min_joint5):
    """The highest tool height up to top that a straight lift from pose reaches with |joint 5| at
    min_joint5 or more on the way, or None when pose itself cannot be reached."""
    joints = solve_near(robot, pose, seed(pose))
    if joints is None:
        return None
    z0 = best = pose.Pos()[2]
    while best < top - 1e-6:
        z = min(top, best + STEP)
        following = solve_near(robot, robomath.transl(0, 0, z - z0) * pose, joints)
        if (following is None or any(abs(following[i] - joints[i]) > 30 for i in range(5))
                or wrist_margin(following) < min_joint5):
            break
        joints, best = following, z
    return best


def grip_check(robot, tool_pose, layout):
    """What the cell needs of a pose it grips or sets a cube down at, from straight above it. Returns a dict:
    reach (the pose itself), approach (heights.approach above it), joint5 (the smallest |joint 5| on the
    straight move between them, None when there is none), safe (the safe height above the approach, see the
    module docstring) and ok (all of them fine)."""
    heights, limit = layout["heights"], layout["wrist"]["min_joint5_deg"]
    above = robomath.transl(0, 0, heights["approach"]) * tool_pose
    reach = solve_near(robot, tool_pose, seed(tool_pose)) is not None
    approach = solve_near(robot, above, seed(above)) is not None
    joint5 = line_joint5(robot, above, tool_pose) if reach and approach else None
    safe = highest_above(robot, above, heights["safe_z"], limit) if approach else None
    ok = joint5 is not None and joint5 >= limit and safe is not None and safe >= heights["lowest_safe_z"]
    return {"reach": reach, "approach": approach, "joint5": joint5, "safe": safe, "ok": ok}


# The robot side

class Cell:
    """The robot side of the cube cell. Like ssm3.robodk_cell.Cell it reads which cube stands on which
    position (and which face is in front) from the station when it starts, checks every call before
    the robot moves and keeps that record up to date.

    With collisions on (the default), RoboDK checks every move of the arm, the gripper and the held
    cube against the cabinet, the tray, the rack, the camera tower, the regrip pad and the other cubes,
    and the arm against itself (robodk_program.robot_pairs). The gripper is checked against the tray
    and the rack at all times, also while it goes straight down into a pocket, because the fingers must
    never touch them. Only the held cube may touch the holder it is set into during that last straight
    move (and the cabinet in the tray, whose pocket floor is level with the cabinet top in Daryl's
    station). A collision stops the robot where it hit and the call ends with a CellError.
    """

    def __init__(self, rdk, collisions=True, letters=None, layout=None):
        self.rdk = rdk
        self.layout = layout or load_layout()
        self.letters = letters or load_cube_letters()
        self.operator = self.layout["operator"]["direction_deg"]
        self.min_joint5 = self.layout["wrist"]["min_joint5_deg"]
        self.used_pockets = self.layout["cubes"]      # TRAY_1 to TRAY_n are used, see cube_layout.unused_pocket
        self.robot, self.base = robot_and_base(rdk)
        tools = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == self.robot]
        if not tools:
            raise CellError("the M0609 has no tool")
        self.tool = tools[0]
        grippers = [g for g in station_items(rdk, robolink.ITEM_TYPE_ROBOT) if "2FG7" in g.Name()]
        self.gripper = grippers[0] if grippers else None
        targets = {t.Name(): t for t in station_items(rdk, robolink.ITEM_TYPE_TARGET)
                   if kind(t.Name()) in ("TRAY", "SHOW", "CAMERA", "REGRIP")}
        missing = [name for name in ("CAMERA", "REGRIP") if name not in targets]
        if missing:
            raise CellError(f"the station has no target {', '.join(missing)}, open {STATION_FILE.name}")
        # A target holds a tool pose, and the cube centre is HOLD along the tool axis from it for every grip
        self.centres = {name: tuple((self._local(t) * robomath.transl(0, 0, HOLD)).Pos())
                        for name, t in targets.items()}
        self.cubes = {o.Name(): o for o in station_items(rdk, robolink.ITEM_TYPE_OBJECT)
                      if o.Name().startswith("CUBE_")}
        self.lens = find(rdk, LENS_NAME, robolink.ITEM_TYPE_FRAME)
        self.robot.setPoseFrame(self.base)
        self.robot.setPoseTool(self.tool)
        self.robot.setSpeed(300, 90)
        held = [name for name, cube in self.cubes.items() if cube.Parent() == self.tool]
        self.holding, self.grip = (held[0], self._grip_of(self.cubes[held[0]])) if held else (None, None)
        self.front = {}
        self.at = self._read_state()
        self._fit_cache = {}
        self.obstacles = [self.layout[part]["object"] for part in ("table", "tray", "rack", "camera")] + \
                         [CAMERA_BODY, PAD_NAME]
        self.collisions, self.collided, self._watched = collisions, False, None
        self.regrips, self.hits = 0, []
        if not collisions:
            self.rdk.setCollisionActive(robolink.COLLISION_OFF)
            return
        self._parts = self._collision_parts()
        self._watch()
        self.rdk.setCollisionActive(robolink.COLLISION_ON)

    # State

    def _local(self, item):
        return robomath.invH(self.base.PoseAbs()) * item.PoseAbs()

    def _read_state(self):
        at = {p: None for p in self.centres if kind(p) in ("TRAY", "SHOW", "REGRIP")}
        for name, cube in self.cubes.items():
            pose = self._local(cube)
            self.front[name] = front_face(pose, self.operator)
            if name == self.holding:
                continue
            cx, cy, _ = (pose * robomath.transl(0, 0, CUBE / 2)).Pos()
            for position in at:
                x, y, _ = self.centres[position]
                if math.hypot(cx - x, cy - y) < READ_TOLERANCE:
                    if at[position]:
                        raise CellError(f"{at[position]} and {name} both stand on {position}, put one back")
                    at[position] = name
        return at

    def _grip_of(self, cube):
        """The grip of a held cube, read from where it hangs on the tool."""
        relative = robomath.invH(self.tool.PoseAbs()) * cube.PoseAbs()
        return min(GRIPS, key=lambda grip: _distance(robomath.invH(grasp(grip)), relative))

    def front_letter(self, cube):
        return self.letters[cube][self.front[cube]]

    def show_word(self):
        """The letters the show rack shows from SHOW_1, with _ for an empty pocket."""
        names = sorted((p for p in self.at if kind(p) == "SHOW"), key=lambda p: int(p.split("_")[1]))
        return "".join(self.front_letter(self.at[p]) if self.at[p] else "_" for p in names)

    # Collisions

    def _collision_parts(self):
        objects = [({item.Name()}, item, 0) for item in station_items(self.rdk, robolink.ITEM_TYPE_OBJECT)
                   if item.Name() in self.obstacles or item.Name().startswith("CUBE_")]
        missing = sorted(set(self.obstacles) - {next(iter(n)) for n, _, _ in objects})
        if missing:
            raise CellError(f"the station has no {', '.join(missing)}, so it cannot be checked for collisions")
        links = self._links(self.robot, objects[0][1])
        self._arm_links = len(links)
        parts = [({"arm" if link else "arm base", f"arm_{link}"}, self.robot, link) for link in links]
        if self.gripper:
            parts += [({"gripper"}, self.gripper, link) for link in self._links(self.gripper, objects[0][1])]
        return parts + [({"gripper"}, self.tool, 0)] + objects

    def _links(self, robot, other):
        count = 0
        while count < 20 and self.rdk.setCollisionActivePair(robolink.COLLISION_OFF, robot, other, count, 0):
            count += 1
        return list(range(count))

    def _holders(self, position):
        """The objects the held cube may touch while it goes straight into or out of position."""
        k = kind(position)
        if k == "REGRIP":
            return {PAD_NAME}
        if k == "TRAY":
            return {self.layout["tray"]["object"], self.layout["table"]["object"]}
        if k == "SHOW":
            return {self.layout["rack"]["object"]}
        return set()

    def wanted_pairs(self, near=None):
        """The (moving part, obstacle) pairs to check in the next move. near: the position the gripper
        goes straight down to or up from, whose holder the held cube may touch."""
        movers = ["arm", "gripper"] + ([self.holding] if self.holding else [])
        obstacles = self.obstacles + sorted(c for c in self.cubes if c != self.holding)
        touched = {(self.holding, name) for name in self._holders(near)} if near and self.holding else set()
        return {(m, o) for m in movers for o in obstacles if (m, o) not in touched} | robot_pairs(self._arm_links)

    def _watch(self, near=None):
        if not self.collisions:
            return
        wanted = self.wanted_pairs(near)
        if wanted == self._watched:
            return
        states, first, second, first_links, second_links = [], [], [], [], []
        for (names_a, item_a, link_a), (names_b, item_b, link_b) in combinations(self._parts, 2):
            on = any((a, b) in wanted or (b, a) in wanted for a in names_a for b in names_b)
            states.append(robolink.COLLISION_ON if on else robolink.COLLISION_OFF)
            first.append(item_a)
            second.append(item_b)
            first_links.append(link_a)
            second_links.append(link_b)
        self.rdk.setCollisionActivePairList(states, first, second, first_links, second_links)
        self._watched = wanted

    def _part_name(self, item, link=0):
        if item == self.robot:
            return f"the arm (link {link})" if link else "the arm base"
        if item in (self.gripper, self.tool):
            return "the gripper"
        return item.Name()

    def _stopped(self, error):
        if "collision" not in str(error).lower():
            return CellError(f"RoboDK stopped the robot ({error})")
        self.collided = True
        try:
            pairs = self.rdk.CollisionPairs()
        except Exception:  # noqa: BLE001 - the names only make the message clearer
            pairs = []
        hits = sorted({" with ".join(sorted((self._part_name(a, la), self._part_name(b, lb))))
                       for a, b, la, lb in pairs})
        self.hits += hits
        held = f", with {self.holding} still on the tool" if self.holding else ""
        return CellError(f"collision of {', '.join(hits) or 'the robot'}. RoboDK stopped the robot where it hit{held}")

    # Motion

    def _solve(self, pose, reference=None, limits=True):
        """Joints for a tool pose, elbow up (robodk_program.ik_seed), with joint 6 as near to reference as
        its limits allow (the same pose repeats every 360 degrees of joint 6). limits False leaves joint 6
        unwound past its limits, for a series of turns that is shifted back as a whole."""
        # SolveIK from the seed alone gave another arm for some grips on 15 December 2026 (joint 1 at -200,
        # or the elbow down at a camera turn), so all solutions are asked and the one nearest the seed in
        # joints 1 to 5 is taken. Joint 6 follows below.
        joints = solve_near(self.robot, pose, seed(pose))
        if joints is None:
            raise CellError("a position cannot be reached")
        ref = self.robot.Joints().list()[5] if reference is None else reference
        options = [joints[5] + 360 * n for n in range(-3, 4) if not limits or -360 <= joints[5] + 360 * n <= 360]
        joints[5] = min(options, key=lambda j: abs(j - ref))
        return joints

    def _line_free(self, pose):
        """True when a straight move from here to pose keeps |joint 5| at the limit or more and RoboDK finds
        it reachable and free of collisions. RoboDK tests it by moving the arm, so it is put back after."""
        now = self.robot.Joints().list()
        joint5 = line_joint5(self.robot, self.robot.Pose(), pose, list(now))
        if joint5 is None or joint5 < self.min_joint5:
            return False
        try:
            free = self.robot.MoveL_Test(now, pose) == 0
        finally:
            self.robot.setJoints(now)
        return free

    def _safe_height(self, pose):
        """The safe height above a tool pose: the highest tool height up to heights.safe_z that a straight
        lift reaches there (see the module docstring), or None when that is below heights.lowest_safe_z."""
        heights = self.layout["heights"]
        z = pose.Pos()[2]
        top = z if z >= heights["safe_z"] else highest_above(self.robot, pose, heights["safe_z"], self.min_joint5)
        return top if top is not None and top >= heights["lowest_safe_z"] - 1 else None

    def _move(self, pose=None, linear=False, joints=None):
        """One move. linear: a straight move, which is never replaced by a joint move, because near the
        wrist singularity that swung a tilted cube sideways into the next cube on 15 December 2026. When the
        straight move would bring joint 5 under the limit, or RoboDK refuses it, the call stops with a
        CellError and the robot stays where it is. A joint move only starts and ends at the safe height of
        its own area (see _rotate for a turn in place)."""
        try:
            if linear:
                joint5 = line_joint5(self.robot, self.robot.Pose(), pose, self.robot.Joints().list())
                if joint5 is None:
                    raise CellError("a straight move has no solution all the way (out of reach, or the arm would "
                                    "jump to another solution), so the robot does not make it")
                if joint5 < self.min_joint5:
                    raise CellError(f"a straight move would bring joint 5 to {joint5:.1f} degrees (under "
                                    f"{self.min_joint5:g}), so the robot does not make it")
                try:
                    self.robot.MoveL(pose)
                except robolink.TargetReachError:
                    raise CellError("RoboDK refused a straight move (near a wrist singularity or out of reach), "
                                    "so the robot stopped rather than swing the cube sideways") from None
                return
            target = joints if joints is not None else self._solve(pose)
            end = self.robot.SolveFK(target) * self.robot.PoseTool()
            for where in (self.robot.Pose(), end):
                safe = self._safe_height(where)
                if safe is None or where.Pos()[2] < safe - 1:
                    raise CellError("a joint move below the safe height was asked for, the robot does not make it")
            self.robot.MoveJ(target)
        except robolink.TargetReachError:
            raise CellError("a position cannot be reached") from None
        except robolink.StoppedError as error:
            raise self._stopped(error) from None

    def _rotate(self, joints):
        """A turn in place: a joint move that only changes joint 6, so the held cube turns about the tool
        axis and does not move sideways. Allowed at any height."""
        now = self.robot.Joints().list()
        if any(abs(_wrap(now[i] - joints[i])) > 0.5 for i in range(5)):
            raise CellError("a turn in place would move more than joint 6, the robot does not make it")
        try:
            self.robot.MoveJ(now[:5] + [joints[5]])
        except robolink.StoppedError as error:
            raise self._stopped(error) from None

    def _lift(self):
        """Go straight up to the safe height where the arm is."""
        here = self.robot.Pose()
        top = self._safe_height(here)
        if top is None:
            raise CellError("there is no safe height above the arm, so it cannot leave")
        if here.Pos()[2] < top - 0.5:
            self._move(robomath.transl(0, 0, top - here.Pos()[2]) * here, linear=True)

    def _travel(self, pose):
        """Go to an approach pose. In a straight line when that line is reachable, keeps joint 5 clear and is
        free of collisions. Otherwise straight up to the safe height, across (straight when it can, else a
        joint move) to the safe height above the pose and straight down (proposal)."""
        if self._line_free(pose):
            self._move(pose, linear=True)
            return
        self._lift()
        top = self._safe_height(pose)
        if top is None:
            raise CellError("there is no safe height above the next position")
        above = robomath.transl(0, 0, top - pose.Pos()[2]) * pose
        if self._line_free(above):
            self._move(above, linear=True)
        else:
            self._move(above)
        self._move(pose, linear=True)

    def _set_gripper(self, value):
        if self.gripper:
            self.gripper.setJoints([value])
            time.sleep(GRIP_TIME)

    def _tool_pose(self, position, front, grip):
        return rest_pose(position, self.centres[position], front, self.layout) * grasp(grip)

    def _above(self, pose):
        return robomath.transl(0, 0, self.layout["heights"]["approach"]) * pose

    def _fits(self, position, front, grip):
        """True when grip may grip or set down a cube on position with face front towards the operator (see
        the module docstring). Kept, because the answer depends on the layout only."""
        key = (position, front, grip)
        if key not in self._fit_cache:
            pose = self._tool_pose(position, front, grip)
            self._fit_cache[key] = (fingers_fit(position, pose, self.layout) and tilt_fits(position, pose)
                               and grip_check(self.robot, pose, self.layout)["ok"])
        return self._fit_cache[key]

    def _choose(self, position, front, grips):
        """Of the grips that fit position, a straight one when there is one, else a tilted one, and of those
        the one whose joints are nearest to the arm now. None when none fits."""
        now = self.robot.Joints().list()
        for straight in (True, False):
            fitting = [g for g in grips if (g[1] == 0) == straight and self._fits(position, front, g)]
            if fitting:
                return min(fitting, key=lambda g: sum(abs(_wrap(a - b)) for a, b in zip(
                    self._solve(self._tool_pose(position, front, g)), now, strict=True)))
        return None

    def _go_down_and_grip(self, position, cube, grip):
        tool_pose = self._tool_pose(position, self.front[cube], grip)
        self._set_gripper(OPEN_ON_CUBE)
        self._watch()
        self._travel(self._above(tool_pose))
        self._watch(position)
        self._move(tool_pose, linear=True)
        self._set_gripper(CLOSED_ON_CUBE)
        self.cubes[cube].setParentStatic(self.tool)
        if position in self.at:
            self.at[position] = None
        self.holding, self.grip = cube, grip
        self._watch(position)
        self._move(self._above(tool_pose), linear=True)

    def _set_down(self, position, front):
        """Set the held cube down on position with face front towards the operator, open and go up."""
        cube = self.holding
        if not self._fits(position, front, self.grip):
            raise CellError(f"the grip in hand does not fit {position}")      # place() grips again first
        tool_pose = self._tool_pose(position, front, self.grip)
        self._watch()
        self._travel(self._above(tool_pose))
        self._watch(position)
        self._move(tool_pose, linear=True)
        self._set_gripper(OPEN_ON_CUBE)
        self.cubes[cube].setParentStatic(self.rdk.ActiveStation())
        self.cubes[cube].setPoseAbs(self.base.PoseAbs() * rest_pose(position, self.centres[position], front,
                                                                     self.layout))   # exactly on the spot
        self.at[position], self.front[cube] = cube, front
        self.holding, self.grip = None, None
        self._watch(position)
        self._move(self._above(tool_pose), linear=True)

    def _unused(self, position):
        """The reason a tray pocket is not used in this layout (cube_layout.unused_pocket), or None. With Daryl's
        positions TRAY_12 cannot be reached safely (see config/cube_layout.json)."""
        if unused_pocket(position, self.used_pockets):
            return (f"{position} is not used in this layout (cubes is {self.used_pockets} in config/cube_layout.json, "
                    f"so only TRAY_1 to TRAY_{self.used_pockets} hold cubes)")
        return None

    def _check_pick(self, cube, position):
        if position not in self.at:
            return f"unknown position {position}"
        if self._unused(position):
            return self._unused(position)
        if self.holding:
            return f"the gripper already holds {self.holding}"
        if self.at[position] != cube:
            return f"{cube} is not on {position} (it holds {self.at[position] or 'nothing'})"
        return None

    def _check_place(self, cube, position, turns):
        if position not in self.at or kind(position) == "REGRIP":
            return f"unknown position {position}"
        if self._unused(position):
            return self._unused(position)
        if self.holding != cube:
            return f"the gripper does not hold {cube}"
        if self.at[position]:
            return f"{position} is taken by {self.at[position]}"
        if not isinstance(turns, int):
            return f"turns must be a whole number, not {turns!r}"
        if self.at.get("REGRIP"):
            return f"the regrip pad is taken by {self.at['REGRIP']}"
        return None

    def pick(self, cube, position):
        reason = self._check_pick(cube, position)
        if reason:
            raise CellError(reason)
        print(f"  pick({cube}, {position})")
        grip = self._choose(position, self.front[cube], GRIPS)
        if grip is None:
            raise CellError(f"{cube} cannot be gripped on {position}: no grip is reachable with a safe height above "
                            f"it and joint 5 at {self.min_joint5:g} degrees or more (see scripts/cube_reach.py)")
        self._go_down_and_grip(position, cube, grip)

    def place(self, cube, position, turns=0):
        """Place the held cube on position, turned by turns quarter turns (counter-clockwise seen from
        above) from how it stood where it was picked. When the grip in hand does not fit there (the fingers
        hold the face that must show, close the wrong way or bring the wrist too near its singularity), the
        cube is first gripped again on REGRIP."""
        reason = self._check_place(cube, position, turns)
        if reason:
            raise CellError(reason)
        front = (self.front[cube] + turns) % 4
        print(f"  place({cube}, {position}, turns={turns % 4}): {self.letters[cube][front]} to the front")
        if not self._fits(position, front, self.grip):
            self.regrip(position, front)
        self._set_down(position, front)

    def regrip(self, position, front):
        """Set the held cube down on REGRIP and grip it again with a grip that fits position with face front
        towards the operator. The cube is set down on the pad with that face towards the operator when it can, so
        a gripper that leans for the rack leans away from the robot base there. Leaning towards it folded the
        elbow until the arm hit itself (link 1 with link 4, joint 3 at 137 degrees, 16 December 2026)."""
        cube, old = self.holding, self.grip
        if self.at.get("REGRIP"):
            raise CellError(f"the regrip pad is taken by {self.at['REGRIP']}")
        fronts = list(dict.fromkeys([front, self.front[cube], 0, 1, 2, 3]))
        for pad_front in fronts:
            if not self._fits("REGRIP", pad_front, old):
                continue
            new = self._choose(position, front, [g for g in GRIPS if g != old and self._fits("REGRIP", pad_front, g)])
            if new is not None:
                break
        else:
            raise CellError(f"no grip on REGRIP fits {position} for {cube}")
        print(f"    regrip {cube} on REGRIP (grip {old[0]}/{old[1]} to {new[0]}/{new[1]} for {position})")
        self.regrips += 1
        self._set_down("REGRIP", pad_front)
        self._go_down_and_grip("REGRIP", cube, new)

    def _turn_joints(self, front):
        """The joints at CAMERA for four quarter turns, and the way they turn: +1 shows front, front + 1, ...
        front + 4 (counter-clockwise seen from above), -1 the other way. Of the series whose joint 6 fits its
        limits, the one that starts nearest to joint 6 now is taken, so the arm does not spin on its way."""
        now = self.robot.Joints().list()[5]
        options = []
        for way in (1, -1):
            poses = [self._tool_pose("CAMERA", (front + way * k) % 4, self.grip) for k in range(5)]
            joints = [self._solve(poses[0], reference=now, limits=False)]
            for pose in poses[1:]:
                joints.append(self._solve(pose, reference=joints[-1][5], limits=False))
            for shift in (-720, -360, 0, 360, 720):
                if all(-360 <= j[5] + shift <= 360 for j in joints):
                    options.append((abs(joints[0][5] + shift - now), way, [j[:5] + [j[5] + shift] for j in joints]))
        if not options:
            raise CellError("the four quarter turns at CAMERA do not fit the limits of joint 6")
        _, way, joints = min(options, key=lambda option: option[0])
        return joints, way

    def read_camera(self):
        """The simulated camera: the letter on the face of the held cube that points at the lens. It reads
        the pose of the cube in RoboDK and the cube data, no image (proposal, the other group's vision
        model can take its place later)."""
        lens = self._local(self.lens).Pos() if self.lens is not None else lens_and_hold(self.layout)[0]
        cube = self.holding
        return self.letters[cube][face_towards(self._local(self.cubes[cube]), lens)]

    def scan_cube(self, position):
        """Pick the cube on position, show it to the camera, turn it four times by a quarter turn with the
        last joint, read each face and put it back as it stood. The turns go the way that keeps joint 6
        nearest to where it is (see _turn_joints). Returns the four letters in face order from the front
        letter, the order counter-clockwise quarter turns show them, as ssm3.cubes.scan records them."""
        cube = self.at.get(position)
        if not cube:
            raise CellError(f"there is no cube on {position}")
        self.pick(cube, position)
        front = self.front[cube]
        if not self._fits("CAMERA", front, self.grip):
            self.regrip("CAMERA", front)
        above = self._above(self._tool_pose("CAMERA", front, self.grip))
        # From above, so the move does not swing the cube through the camera (it did on 15 December 2026)
        self._watch()
        self._travel(above)
        joints, way = self._turn_joints(front)
        self._rotate(self._solve(above, reference=joints[0][5], limits=False))   # joint 6 ready for the turns
        self._move(self._tool_pose("CAMERA", front, self.grip), linear=True)
        seen = [self.read_camera()]
        for step in joints[1:]:
            self._rotate(step)
            seen.append(self.read_camera())
        if seen[4] != seen[0]:
            raise CellError(f"after four quarter turns the camera read {seen[4]} on {cube}, not {seen[0]}")
        self._move(above, linear=True)
        if not self._fits(position, front, self.grip):
            self.regrip(position, front)
        self._set_down(position, front)
        # Turned clockwise, the camera saw front, front - 1, front - 2, front - 3: give them in face order
        return seen[:4] if way == 1 else [seen[0], seen[3], seen[2], seen[1]]

    def home(self):
        if self.collided:
            print("The robot stays where it hit in RoboDK.")
            return
        self._watch()
        self._lift()
        self._move(joints=self.robot.JointsHome())


# The station

def open_station(rdk, path=STATION_FILE):
    for station in rdk.ItemList(robolink.ITEM_TYPE_STATION):
        if station.Name() == STATION_NAME:
            rdk.setActiveStation(station)
            return station
    if not Path(path).exists():
        raise CellError(f"the station file {path} is missing, build it with python -m ssm3.robodk_cubes --build")
    print("Opening", Path(path).name)
    return rdk.AddFile(str(path))


def connect(station=STATION_FILE, collisions=True, layout=None):
    rdk = robolink.Robolink()
    open_station(rdk, station)
    return Cell(rdk, collisions, layout=layout)


def target_centres(rdk):
    """The cube centre of every position target of the active station, in the robot base frame."""
    _, base = robot_and_base(rdk)
    return {t.Name(): tuple((robomath.invH(base.PoseAbs()) * t.PoseAbs() * robomath.transl(0, 0, HOLD)).Pos())
            for t in station_items(rdk, robolink.ITEM_TYPE_TARGET) if kind(t.Name()) in ("TRAY", "SHOW", "CAMERA",
                                                                                           "REGRIP")}


def reset(rdk, layout=None):
    """Put CUBE_n on TRAY_n with its first letter (face -y) to the front, and the gripper open."""
    layout = layout or load_layout()
    robot, base = robot_and_base(rdk)
    centres = target_centres(rdk)
    for cube in station_items(rdk, robolink.ITEM_TYPE_OBJECT):
        if not cube.Name().startswith("CUBE_"):
            continue
        position = "TRAY_" + str(int(cube.Name().split("_")[1]))
        cube.setParentStatic(rdk.ActiveStation())
        cube.setPoseAbs(base.PoseAbs() * rest_pose(position, centres[position], 0, layout))
    for gripper in station_items(rdk, robolink.ITEM_TYPE_ROBOT):
        if "2FG7" in gripper.Name():
            gripper.setJoints([OPEN_ON_CUBE])
    rdk.setCollisionActive(robolink.COLLISION_OFF)
    robot.setJoints(robot.JointsHome())


def mesh_points(item):
    """The points of an object's mesh in its own frame."""
    points, _ = item.GetPoints(robolink.FEATURE_OBJECT_MESH)
    return [p[:3] for p in points]


def position_centres(layout, tray_points, rack_points):
    """The cube centre of every position (robot base frame), with the pockets found in the holder meshes."""
    tray, rack = layout["tray"], layout["rack"]
    centres = {}
    floor = tray["z"] + tray["pocket_floor"] + CUBE / 2
    for name, (x, y) in name_tray_pockets(tray_pockets(tray_points, tray["pocket_floor"]), tray).items():
        centres[name] = (x, y, floor)
    middle = rack["z"] + rack["apex_z"] + CUBE / 2 * math.sqrt(2)
    show = name_show_pockets(rack_pockets(rack_points, rack["apex_z"]), rack, layout["operator"]["direction_deg"])
    for name, (x, y) in show.items():
        centres[name] = (x, y, middle)
    centres["CAMERA"] = lens_and_hold(layout)[1]
    pad = layout["regrip_pad"]
    centres["REGRIP"] = (pad["x"], pad["y"], layout["table"]["top_z"] + pad["height"] + CUBE / 2)
    return centres


SOURCE_HELP = ("It is Daryl's RoboDK station of the real cube cell (Letter_Sort_M0609.rdk), which is not in git: "
               "get it from the SSM3 team and copy it to robodk/Cube_Cell_Daryl_source.rdk, or set source_station in "
               "config/cube_layout.json.")


def _bounds(points):
    return [round(f(p[i] for p in points), 2) for i in range(3) for f in (min, max)]


def _pockets(points, layout, part):
    """The pockets the pocket finder gives for a holder's mesh (none for the cabinet and the camera tower)."""
    if part == "tray":
        return sorted((round(x, 2), round(y, 2)) for x, y in tray_pockets(points, layout["tray"]["pocket_floor"]))
    if part == "rack":
        return [round(x, 2) for x in rack_pockets(points, layout["rack"]["apex_z"])]
    return []


def plain_copy(rdk, item, layout, part):
    """Replace an object of the source station by a plain shape with the same name, parent, pose, colour and mesh.

    The object is saved to a temporary STL (in its own frame) and added again with AddShape, which stores no file
    path, so the built station holds no path of the computer the source was made on. The bounding box and the
    pockets of the copy must equal those of the original, else the build stops."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        stl = Path(folder) / "holder.stl"
        try:
            item.Save(str(stl))
            triangles = read_stl(stl)
        except Exception as error:  # noqa: BLE001 - any failure of RoboDK or the file stops the build plainly
            raise CellError(f"{item.Name()} could not be saved and read as STL ({error}), so the build stopped") \
                from None
    if not triangles:
        raise CellError(f"{item.Name()} gave an empty STL, so the build stopped")
    before = mesh_points(item)
    copy = shape(rdk, [(triangles, item.Color())], item.Name() + "_copy")
    copy.setParent(item.Parent())
    copy.setPose(item.Pose())
    after = mesh_points(copy)
    pockets_before, pockets_after = _pockets(before, layout, part), _pockets(after, layout, part)
    if (_bounds(before) != _bounds(after) or len(pockets_before) != len(pockets_after)
            or pockets_before != pockets_after):
        copy.Delete()
        raise CellError(f"the plain copy of {item.Name()} differs from the original, so the build stopped")
    name = item.Name()
    item.Delete()
    copy.setName(name)
    return copy


def target_grip(robot, position, centre, layout):
    """The grip a target is built with: one that passes grip_check if there is one, with the gripper straight
    down when it can."""
    fitting = []
    for grip in GRIPS:
        pose = rest_pose(position, centre, 0, layout) * grasp(grip)
        if fingers_fit(position, pose, layout) and tilt_fits(position, pose):
            fitting.append((not grip_check(robot, pose, layout)["ok"], -pose.VZ()[2] < 0.999, grip))
    if not fitting:
        raise CellError(f"no grip fits {position}")
    return min(fitting)[2]


def build(rdk, layout_file=LAYOUT_FILE, path=STATION_FILE, models=MODELS, force=False, source=None):
    """Build the cube station from Daryl's station and the layout file, and save it to path.

    The source station is opened as a new station and only that copy changes: his blocks go, his cabinet,
    tray, rack and camera tower move to the poses of the layout file (his own poses, until the cell is
    measured), and the pocket targets, the regrip pad, the camera lens and the cubes are added. The source
    file is never saved. It is kept out of git (see SOURCE_HELP).

    The four holders are copied as plain shapes (plain_copy), so the saved station keeps their meshes but not
    the file paths of the computer they were modelled on. The pockets and the sizes of each copy are checked
    against the original before it takes its place.
    """
    layout = load_layout(layout_file)
    source = Path(source) if source else ROOT / layout["source_station"]
    path, models = Path(path), Path(models)
    if not source.exists():
        raise CellError(f"the source station {source} is missing. {SOURCE_HELP}")
    if path.resolve() == source.resolve():
        raise CellError("the cube station must not replace the source station")
    if path.exists() and not force:
        raise CellError(f"{path} exists already, use --force to build it again")
    needed = [f"cube_{n:02d}_{part}" for n in range(1, layout["cubes"] + 1) for part in ("body", "letters")]
    absent = [name for name in needed if not (models / f"{name}.stl").exists()]
    if absent:
        raise CellError(f"{len(absent)} models are missing in {models}, run scripts/cube_models.py first")
    for old in rdk.ItemList(robolink.ITEM_TYPE_STATION):
        if old.Name() == STATION_NAME:   # an earlier cube station, closed so open_station finds the new one
            rdk.setActiveStation(old)
            rdk.CloseStation()
    station = rdk.AddFile(str(source))
    rdk.setActiveStation(station)
    station.setName(STATION_NAME)
    for item in station_items(rdk):
        name = item.Name()
        if (item.Type() == robolink.ITEM_TYPE_OBJECT and name.lower().startswith("block_")) or \
                (item.Type() == robolink.ITEM_TYPE_TARGET and kind(name) in ("TRAY", "SHOW", "CAMERA", "REGRIP")):
            print("Removed", name)
            item.Delete()
    robot, base = robot_and_base(rdk)
    tool = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == robot][0]
    robot.setPoseFrame(base)
    robot.setPoseTool(tool)
    here = base.PoseAbs()

    def put(item, pose):
        item.setPoseAbs(here * pose)
        return item

    holders = {}
    for part in ("table", "tray", "rack", "camera"):
        item = find(rdk, layout[part]["object"], robolink.ITEM_TYPE_OBJECT)
        if item is None:
            raise CellError(f"the source station has no object {layout[part]['object']} ({part} in the layout)")
        holders[part] = plain_copy(rdk, item, layout, part)
    table = layout["table"]
    table_top = max(p[2] for p in mesh_points(holders["table"]))
    put(holders["table"], robomath.transl(table["x"], table["y"], table["top_z"] - table_top)
        * robomath.rotz(math.radians(table["turn_deg"])))
    for part in ("tray", "rack", "camera"):
        h = layout[part]
        before = robomath.invH(here) * holders[part].PoseAbs()
        after = robomath.transl(h["x"], h["y"], h["z"]) * robomath.rotz(math.radians(h["turn_deg"]))
        if _distance(before, after) > 0.5:
            print(f"Moved {h['object']} to the layout pose (it differed from the source station)")
        put(holders[part], after)

    pad = layout["regrip_pad"]
    half = pad["size"] / 2
    put(shape(rdk, [(box(-half, -half, 0, half, half, pad["height"]), [0.45, 0.65, 0.9, 1])], PAD_NAME),
        robomath.transl(pad["x"], pad["y"], table["top_z"]))
    lens, _ = lens_and_hold(layout)
    side = math.atan2(SIDES[layout["camera"]["lens_side"]][1], SIDES[layout["camera"]["lens_side"]][0])
    facing = robomath.transl(*lens) * robomath.rotz(side)       # x points away from the tower, to the cube
    put(shape(rdk, [(box(0, -20, -15, 20, 20, 15), [0.08, 0.08, 0.08, 1])], CAMERA_BODY), facing)
    lens_frame = rdk.AddFrame(LENS_NAME, base)
    # The frame of the lens looks along its z axis towards the cube, as RoboDK cameras do
    lens_frame.setPose(facing * robomath.roty(math.pi / 2) * robomath.rotz(math.pi / 2))

    centres = position_centres(layout, mesh_points(holders["tray"]), mesh_points(holders["rack"]))
    for name, centre in centres.items():
        if kind(name) == "TRAY" and int(name.split("_")[1]) > layout["cubes"]:
            continue      # no target for a pocket the layout does not use, so the Cell does not know it
        grip = target_grip(robot, name, centre, layout)
        pose = rest_pose(name, centre, 0, layout) * grasp(grip)
        target = rdk.AddTarget(name, base, robot)
        target.setPose(pose)
        check = grip_check(robot, pose, layout)
        if not check["ok"]:
            print(f"Warning: {name} does not pass the reach check with its target grip, "
                  f"see python scripts/cube_reach.py")
    home = rdk.AddTarget("HOME", base, robot)
    home.setAsJointTarget()
    home.setJoints(robot.JointsHome())

    for n in range(1, layout["cubes"] + 1):
        body = read_stl(models / f"cube_{n:02d}_body.stl")
        letters = read_stl(models / f"cube_{n:02d}_letters.stl")
        cube = shape(rdk, [(body, BLUE), (letters, WHITE)], CUBE_NAME.format(n))
        put(cube, rest_pose(f"TRAY_{n}", centres[f"TRAY_{n}"], 0, layout))
    reset(rdk, layout)
    hide_axes(rdk)
    rdk.Save(str(path), station)
    print("Saved", path)
    return station


def main():
    parser = argparse.ArgumentParser(description="The cube cell in RoboDK: build the station or reset the cubes.",
                                     usage="python -m ssm3.robodk_cubes (--build [--force] | --reset)")
    parser.add_argument("--build", action="store_true", help="build robodk/Cube_Word_M0609.rdk from the layout file "
                                                             "and the station it names (only read)")
    parser.add_argument("--layout", default=str(LAYOUT_FILE), help="for --build: the layout file "
                                                                   "(default config/cube_layout.json)")
    parser.add_argument("--models", default=str(MODELS), help="for --build: the STL folder of scripts/cube_models.py")
    parser.add_argument("--force", action="store_true", help="optional, for --build: replace an existing station")
    parser.add_argument("--reset", action="store_true", help="put CUBE_n back on TRAY_n, first letter to the front")
    args = parser.parse_args()
    rdk = robolink.Robolink()
    if args.build:
        build(rdk, args.layout, STATION_FILE, args.models, args.force)
    elif args.reset:
        open_station(rdk)
        reset(rdk)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
