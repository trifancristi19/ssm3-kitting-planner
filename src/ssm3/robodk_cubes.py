"""The cube cell in RoboDK: the station and the fixed robot routines (proposal of 15 December 2026).

A second RoboDK cell next to the letter cell (Project/Meetings/Cube_Cell_Design_2026-12-15.md in the
course folder). Twelve letter cubes of 60 mm, CUBE_01 to CUBE_12, stand in a storage tray of 2 x 6
pockets. A camera next to the tray reads the letter in front of a cube that the robot holds at
CAMERA, and the robot puts cubes in a show rack, SHOW_1 to SHOW_6, with the wanted letter facing the
operator. The cubes, the tray and the rack are the 3D models of the other project group, used with
their permission (scripts/cube_models.py converts them to STL, which stays out of git for now).
The robot is the Doosan M0609 with the OnRobot 2FG7, taken from robodk/Letter_Sort_M0609.rdk, which
this module only reads.

The layout (all in mm from the robot base, x towards the operator, who stands opposite the robot as
in the letter cell, so -y is on the operator's left). The holder sizes are measured from the 3MF
files. Where they stand on the table is our choice until the other group shares theirs (proposal).
    Tray       two halves joined at y 0, so the pockets are 68 apart along y and the rows 80 apart along x.
               TRAY_1 to TRAY_6 are the row nearer the operator (x 460), TRAY_7 to TRAY_12 the row nearer
               the robot (x 380), both numbered from left to right for the operator (y -170 to 170).
               The tray stands on the table (z 0), so the pocket floor is at z 5 and the rim at z 20.
    Show rack  two halves joined at y 0, SHOW_1 to SHOW_6 at x 600 and y -200 to 200 (80 apart), read
               from left to right by the operator, on a plinth of 125 mm. Each pocket is a 45 degree
               V-groove along y with its apex 7.5 and its rim 43.5 above the bottom of the rack (so at
               z 132.5 and 168.5), and a cube rests on one edge, tilted 45 degrees, with its front face up
               towards the operator. The plinth keeps the wrist away from its singularity: on the table
               (z 0) joint 5 crossed 0 on the way down to SHOW_3 and SHOW_4, RoboDK refused the straight
               move and the cube hit the next one (15 December 2026). On the plinth joint 5 stays at 19.9
               degrees or more on every descent into the rack (computed in RoboDK). Moving the rack
               sideways by y 360 or more also kept joint 5 above 15, but then SHOW_6 is at the edge of
               reach and cannot be reached at SAFE_Z, and no x from 440 to 760 kept it above 12.
    Camera     a block of 60 x 60 x 100 at x 530, y -330 with a camera body on it that looks along -x,
               towards the operator side of a cube held at CAMERA (x 420, y -330, cube centre at z 125),
               so the camera sees the face that faces the operator when the cube is set down.
    REGRIP     a flat pad at x 420, y 330 where the robot sets a cube down to grip it again (see below).

The gripper (measured in RoboDK on 15 December 2026). The 2FG7 joint runs from 0 to 55, and the
gap between the fingers, 20 to 30 mm below the tool point, is the joint value plus 27.8 mm, so the
widest opening is about 82.8 mm and a 60 mm cube fits. The fingers meet the cube faces at 32 (gap
59.8). The fingers are about 7 mm thick and 33 mm wide and reach 34.5 mm below the tool point.

Gripping (our choices from those numbers, all proposal). Between two cubes along a tray row there are
only 8 mm, about one finger, so in the tray the fingers close along x, between the rows (20 mm). In
the show rack the cube tilts about y, so the fingers must hold the two faces at the ends of the
groove and close along y. So a cube held as it was picked from the tray can show only the two letters
that are not under the fingers. For the other two, place() first sets the cube down on REGRIP, turns
the gripper a quarter turn and grips it again. The plan-level calls do not change. The tool point is
78 mm above the cube's bottom face (18 mm above its top), so the fingers hold the top 16.5 mm of the
cube and their lowest corner stays above the rack rim when the cube is tilted. The gripper opens to
40 (gap 67.8), not to 55, so an open finger stays clear of the next cube.

Only three routines exist, with names, never coordinates:
    pick(cube, position)    place(cube, position, turns)    scan_cube(position)
turns is the number of quarter turns about the vertical axis, counter-clockwise seen from above, which
brings the next letter of the face order [-y, -x, +y, +x] to the front, as in ssm3.cubes. Face k
faces the operator when the cube stands k quarter turns from the way it was modelled turned with -y
to the operator. Collision checking is on by default, as in the letter cell (DD51).

This module imports robodk, so only scripts/cube_robodk_run.py imports it. No test does.

Build the station (RoboDK open, models converted):
    python -m ssm3.robodk_cubes --build      # writes robodk/Cube_Word_M0609.rdk
Put the cubes back in TRAY_1 to TRAY_12 with their first letter to the front:
    python -m ssm3.robodk_cubes --reset
"""

import argparse
import math
import struct
import time
from itertools import combinations
from pathlib import Path

from robodk import robolink, robomath
from ssm3.cubes import load_cube_letters
from ssm3.robodk_cell import box, find, hide_axes, robot_and_base, station_items
from ssm3.robodk_program import ik_seed, robot_pairs

ROOT = Path(__file__).resolve().parents[2]
SOURCE_STATION = ROOT / "robodk" / "Letter_Sort_M0609.rdk"   # only read, never saved
STATION_FILE = ROOT / "robodk" / "Cube_Word_M0609.rdk"
STATION_NAME = "Cube Word M0609"
MODELS = ROOT / "robodk" / "models" / "cubes"

# Measured from the 3MF files of the other project group (mm)
CUBE = 60.0               # cube edge
TRAY_PITCH = 68.0         # pocket to pocket along a tray row
TRAY_ROW = 40.0           # a tray row is 40 from the middle of the tray
TRAY_FLOOR = 5.0          # pocket floor above the bottom of the tray (the tray is 20 high)
TRAY_HALF_JOIN = 100.0    # x of the joint face in a tray half's own frame
SHOW_PITCH = 80.0         # pocket to pocket in the show rack
RACK_HALF_JOIN = 129.0    # x of the joint face in the frame of the left rack half (the right one at -129)
APEX_Z = 7.5              # where the two 45 degree walls of a V-groove meet, above the bottom of the rack
RACK_RIM = 43.5           # top of the rack, above its bottom

# Our layout on the table (proposal)
TRAY_X = 420.0            # middle of the tray, between its two rows
SHOW_X = 600.0            # line of the show rack
PLINTH_H = 125.0          # the show rack stands on a plinth this high, see the docstring
CAMERA_XY = (420.0, -330.0)     # where the robot holds a cube for the camera
CAMERA_Z = 125.0                # height of the cube centre and the lens there
STAND_X = 530.0                 # middle of the camera block
REGRIP_XY = (420.0, 330.0)
PAD_H = 5.0               # the regrip pad is as high as the tray floor, so a cube stands as it does in the tray

# Measured on the 2FG7 in RoboDK (15 December 2026)
GAP_AT_ZERO = 27.8        # finger gap at joint value 0, the gap grows 1 mm per unit
CLOSED_ON_CUBE = 32.0     # gap 59.8: the fingers meet the faces of a 60 mm cube
OPEN_ON_CUBE = 40.0       # gap 67.8, about 4 mm beside each face (proposal)
FINGER_REACH = 34.5       # the fingertips reach this far below the tool point

GRIP_H = 78.0             # tool point above the cube's bottom face while it is held (proposal, see the docstring)
APPROACH = 120.0          # lift above a place before going down
SAFE_Z = 380.0            # tool height for a joint move across the cell, a held cube is then above 300
GRIP_TIME = 0.3
READ_TOLERANCE = 20.0     # a cube whose centre is within this many mm of a position stands on it

FACES = ("-y", "-x", "+y", "+x")
FACE_NORMALS = ((0, -1, 0), (-1, 0, 0), (0, 1, 0), (1, 0, 0))

BLUE, WHITE = [0.1, 0.3, 0.75, 1], [0.97, 0.97, 0.97, 1]
CUBE_NAME = "CUBE_{:02d}"


class CellError(RuntimeError):
    """A call that does not fit the cell (the robot does not move), or a move that RoboDK stopped."""


# Positions and poses

def tray_xy(n):
    """TRAY_1 to TRAY_6: the row nearer the operator, TRAY_7 to TRAY_12 the row nearer the robot,
    each from the operator's left (-y) to the right."""
    row, i = divmod(n - 1, 6)
    return (TRAY_X + TRAY_ROW if row == 0 else TRAY_X - TRAY_ROW, (i - 2.5) * TRAY_PITCH)


def show_xy(n):
    return (SHOW_X, (n - 3.5) * SHOW_PITCH)


def kind(position):
    return position.split("_")[0] if "_" in position else position


def yaw(front):
    """The turn of a cube about z that puts face index front (0 is -y) towards the operator (+x)."""
    return math.radians(90 + 90 * front)


def rest_pose(position, x, y, front):
    """The pose of a cube (its model frame: bottom centre, as modelled) standing on a position."""
    k = kind(position)
    if k == "SHOW":
        centre = PLINTH_H + APEX_Z + CUBE / 2 * math.sqrt(2)
        return (robomath.transl(x, y, centre) * robomath.roty(math.radians(-45)) * robomath.rotz(yaw(front))
                * robomath.transl(0, 0, -CUBE / 2))
    if k == "CAMERA":
        return robomath.transl(x, y, CAMERA_Z - CUBE / 2) * robomath.rotz(yaw(front))
    return robomath.transl(x, y, TRAY_FLOOR) * robomath.rotz(yaw(front))


def grasp(g):
    """The tool pose relative to the cube for grip g: g 0 or 180 closes the fingers along the cube's
    own x axis, 90 or 270 along its y axis."""
    return robomath.transl(0, 0, GRIP_H) * robomath.rotx(math.pi) * robomath.rotz(math.radians(g))


def fingers_fit(position, tool_pose):
    """True when the fingers close along the direction this kind of position needs (see the docstring)."""
    fx, fy = tool_pose.VX()[0], tool_pose.VX()[1]
    k = kind(position)
    if k == "TRAY":
        return abs(fx) > 0.9
    if k == "SHOW":
        return abs(fy) > 0.9
    return True


def front_face(pose):
    """The side face of a cube with this pose that points most towards the operator (+x)."""
    rot = [pose.VX(), pose.VY()]
    scores = []
    for nx, ny, _ in FACE_NORMALS:
        scores.append(nx * rot[0][0] + ny * rot[1][0])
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


# The robot side

class Cell:
    """The robot side of the cube cell. Like ssm3.robodk_cell.Cell it reads which cube stands on which
    position (and which face is in front) from the station when it starts, checks every call before
    the robot moves and keeps that record up to date.

    With collisions on (the default), RoboDK checks every move of the arm, the gripper and the held
    cube against the table, the tray halves, the rack halves, the camera stand, the regrip pad and the
    other cubes, and the arm against itself (robodk_program.robot_pairs). The gripper is checked against
    the tray and the rack at all times, also while it goes straight down into a pocket, because the
    fingers must never touch them. Only the held cube may touch the holder it is set into during that
    last straight move. A collision stops the robot where it hit and the call ends with a CellError.
    """

    def __init__(self, rdk, collisions=True, letters=None):
        self.rdk = rdk
        self.letters = letters or load_cube_letters()
        self.robot, self.base = robot_and_base(rdk)
        tools = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == self.robot]
        if not tools:
            raise CellError("the M0609 has no tool")
        self.tool = tools[0]
        grippers = [g for g in station_items(rdk, robolink.ITEM_TYPE_ROBOT) if "2FG7" in g.Name()]
        self.gripper = grippers[0] if grippers else None
        self.positions = {t.Name(): t for t in station_items(rdk, robolink.ITEM_TYPE_TARGET)
                          if kind(t.Name()) in ("TRAY", "SHOW", "CAMERA", "REGRIP")}
        missing = [name for name in ("CAMERA", "REGRIP") if name not in self.positions]
        if missing:
            raise CellError(f"the station has no target {', '.join(missing)}, open {STATION_FILE.name}")
        self.cubes = {o.Name(): o for o in station_items(rdk, robolink.ITEM_TYPE_OBJECT)
                      if o.Name().startswith("CUBE_")}
        self.lens = find(rdk, "Camera_Lens", robolink.ITEM_TYPE_FRAME)
        self.robot.setPoseFrame(self.base)
        self.robot.setPoseTool(self.tool)
        self.robot.setSpeed(300, 90)
        held = [name for name, cube in self.cubes.items() if cube.Parent() == self.tool]
        self.holding, self.grip = (held[0], self._grip_of(self.cubes[held[0]])) if held else (None, None)
        self.front = {}
        self.at = self._read_state()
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

    def _xy(self, position):
        """Where the centre of a cube on position is, seen from above. A target holds the tool pose, which in
        the show rack is tilted and so about 34 mm off the cube centre, so the centre is worked out from it."""
        x, y, _ = (self.positions[position].Pose() * robomath.transl(0, 0, GRIP_H - CUBE / 2)).Pos()
        return x, y

    def _read_state(self):
        at = {p: None for p in self.positions if kind(p) in ("TRAY", "SHOW", "REGRIP")}
        for name, cube in self.cubes.items():
            pose = self._local(cube)
            self.front[name] = front_face(pose)
            if name == self.holding:
                continue
            cx, cy, _ = (pose * robomath.transl(0, 0, CUBE / 2)).Pos()
            for position in at:
                x, y = self._xy(position)
                if math.hypot(cx - x, cy - y) < READ_TOLERANCE:
                    if at[position]:
                        raise CellError(f"{at[position]} and {name} both stand on {position}, put one back")
                    at[position] = name
        return at

    def _grip_of(self, cube):
        """The grip of a held cube, read from where it hangs on the tool."""
        relative = robomath.invH(self.tool.PoseAbs()) * cube.PoseAbs()
        return min((0, 90, 180, 270), key=lambda g: _distance(robomath.invH(grasp(g)), relative))

    def front_letter(self, cube):
        return self.letters[cube][self.front[cube]]

    def show_word(self):
        """The letters the show rack shows from SHOW_1, with _ for an empty pocket."""
        names = sorted((p for p in self.at if kind(p) == "SHOW"), key=lambda p: int(p.split("_")[1]))
        return "".join(self.front_letter(self.at[p]) if self.at[p] else "_" for p in names)

    # Collisions

    def _collision_parts(self):
        names = ("Table", "Tray_Half_1", "Tray_Half_2", "Show_Rack_Left", "Show_Rack_Right", "Show_Plinth",
                 "Camera_Stand", "Regrip_Pad")
        objects = [({item.Name()}, item, 0) for item in station_items(self.rdk, robolink.ITEM_TYPE_OBJECT)
                   if item.Name() in names or item.Name().startswith("CUBE_")]
        missing = sorted(set(names) - {next(iter(n)) for n, _, _ in objects})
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

    def _holder(self, position):
        """The object a position belongs to."""
        k = kind(position)
        if k == "REGRIP":
            return "Regrip_Pad"
        if k == "CAMERA":
            return None
        _, y = self._xy(position)
        if k == "TRAY":
            return "Tray_Half_1" if y < 0 else "Tray_Half_2"
        return "Show_Rack_Left" if y < 0 else "Show_Rack_Right"

    def wanted_pairs(self, near=None):
        """The (moving part, obstacle) pairs to check in the next move. near: the position the gripper
        goes straight down to or up from, whose holder the held cube may touch."""
        movers = ["arm", "gripper"] + ([self.holding] if self.holding else [])
        obstacles = ["Table", "Tray_Half_1", "Tray_Half_2", "Show_Rack_Left", "Show_Rack_Right", "Show_Plinth",
                     "Camera_Stand", "Regrip_Pad"] + sorted(c for c in self.cubes if c != self.holding)
        touched = {(self.holding, self._holder(near))} if near and self.holding else set()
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
        x, y = pose.Pos()[:2]
        seed = ik_seed(x, y)
        # SolveIK from the seed alone gave another arm for some grips on 15 December 2026 (joint 1 at -200,
        # or the elbow down at a camera turn), so all solutions are asked and the one nearest the seed in
        # joints 1 to 5 is taken. Joint 6 follows below.
        found = self.robot.SolveIK_All(pose, self.robot.PoseTool(), self.robot.PoseFrame())
        solutions = [[found[i, j] for i in range(6)] for j in range(found.size(1))] if found.size(0) >= 6 else []
        if not solutions:
            raise CellError("a position cannot be reached")
        joints = min(solutions, key=lambda s: sum(abs(_wrap(s[i] - seed[i])) for i in range(5)))
        joints[:5] = [seed[i] + _wrap(joints[i] - seed[i]) for i in range(5)]
        ref = self.robot.Joints().list()[5] if reference is None else reference
        options = [joints[5] + 360 * n for n in range(-3, 4) if not limits or -360 <= joints[5] + 360 * n <= 360]
        joints[5] = min(options, key=lambda j: abs(j - ref))
        return joints

    def _move(self, pose=None, linear=False, joints=None):
        """One move. linear: a straight move, which is never replaced by a joint move, because near the
        wrist singularity that swung a tilted cube sideways into the next cube on 15 December 2026. When
        RoboDK refuses the straight move, the call stops with a CellError and the robot stays where it
        is. A joint move is only allowed from and to SAFE_Z or higher (see _rotate for a turn in place)."""
        try:
            if linear:
                try:
                    self.robot.MoveL(pose)
                except robolink.TargetReachError:
                    raise CellError("RoboDK refused a straight move (near a wrist singularity or out of reach), "
                                    "so the robot stopped rather than swing the cube sideways") from None
                return
            target = joints if joints is not None else self._solve(pose)
            end = self.robot.SolveFK(target) * self.robot.PoseTool()
            if min(self.robot.Pose().Pos()[2], end.Pos()[2]) < SAFE_Z - 1:
                raise CellError("a joint move below SAFE_Z was asked for, the robot does not make it")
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

    def _travel(self, pose):
        """Go to an approach pose in a straight line when the arm can, so a held cube stays at the approach
        height. When there is no straight line, the arm goes straight up to SAFE_Z (unless it is higher
        already, as at home), makes the joint move to SAFE_Z above the pose and comes straight down (proposal)."""
        try:
            self.robot.MoveL(pose)
            return
        except robolink.TargetReachError:
            pass
        except robolink.StoppedError as error:
            raise self._stopped(error) from None
        here = self.robot.Pose()     # the tool pose in the robot base frame
        if here.Pos()[2] < SAFE_Z:
            self._move(robomath.transl(0, 0, SAFE_Z - here.Pos()[2]) * here, linear=True)
        self._move(robomath.transl(0, 0, SAFE_Z - pose.Pos()[2]) * pose)
        self._move(pose, linear=True)

    def _set_gripper(self, value):
        if self.gripper:
            self.gripper.setJoints([value])
            time.sleep(GRIP_TIME)

    def _tool_pose(self, position, front, g):
        x, y = self._xy(position)
        return rest_pose(position, x, y, front) * grasp(g)

    @staticmethod
    def _above(pose):
        return robomath.transl(0, 0, APPROACH) * pose

    def _go_down_and_grip(self, position, cube, g):
        tool_pose = self._tool_pose(position, self.front[cube], g)
        self._set_gripper(OPEN_ON_CUBE)
        self._watch()
        self._travel(self._above(tool_pose))
        self._watch(position)
        self._move(tool_pose, linear=True)
        self._set_gripper(CLOSED_ON_CUBE)
        self.cubes[cube].setParentStatic(self.tool)
        if position in self.at:
            self.at[position] = None
        self.holding, self.grip = cube, g
        self._watch(position)
        self._move(self._above(tool_pose), linear=True)

    def _set_down(self, position, front):
        """Set the held cube down on position with face front towards the operator, open and go up."""
        cube = self.holding
        tool_pose = self._tool_pose(position, front, self.grip)
        if not fingers_fit(position, tool_pose):
            raise CellError(f"the fingers would close the wrong way for {position}")  # place() regrips first
        self._watch()
        self._travel(self._above(tool_pose))
        self._watch(position)
        self._move(tool_pose, linear=True)
        self._set_gripper(OPEN_ON_CUBE)
        self.cubes[cube].setParentStatic(self.rdk.ActiveStation())
        x, y = self._xy(position)
        self.cubes[cube].setPoseAbs(self.base.PoseAbs() * rest_pose(position, x, y, front))   # exactly on the spot
        self.at[position], self.front[cube] = cube, front
        self.holding, self.grip = None, None
        self._watch(position)
        self._move(self._above(tool_pose), linear=True)

    def _best_grip(self, position, cube, grips):
        """Of the grips that fit position, the one whose joints are nearest to the arm now."""
        fitting = [g for g in grips if fingers_fit(position, self._tool_pose(position, self.front[cube], g))]
        now = self.robot.Joints().list()

        def cost(g):
            try:
                joints = self._solve(self._tool_pose(position, self.front[cube], g))
            except CellError:
                return math.inf
            return sum(abs(a - b) for a, b in zip(joints, now, strict=True))

        best = min(fitting, key=cost) if fitting else None
        if best is None or cost(best) == math.inf:
            raise CellError(f"{cube} cannot be gripped on {position}")
        return best

    def _check_pick(self, cube, position):
        if position not in self.at:
            return f"unknown position {position}"
        if self.holding:
            return f"the gripper already holds {self.holding}"
        if self.at[position] != cube:
            return f"{cube} is not on {position} (it holds {self.at[position] or 'nothing'})"
        return None

    def _check_place(self, cube, position, turns):
        if position not in self.at or kind(position) == "REGRIP":
            return f"unknown position {position}"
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
        self._go_down_and_grip(position, cube, self._best_grip(position, cube, (0, 90, 180, 270)))

    def place(self, cube, position, turns=0):
        """Place the held cube on position, turned by turns quarter turns (counter-clockwise seen from
        above) from how it stood where it was picked. When the fingers hold the face that must face
        the operator, or close the wrong way for the position, the cube is first gripped again on REGRIP."""
        reason = self._check_place(cube, position, turns)
        if reason:
            raise CellError(reason)
        front = (self.front[cube] + turns) % 4
        print(f"  place({cube}, {position}, turns={turns % 4}): {self.letters[cube][front]} to the front")
        if not fingers_fit(position, self._tool_pose(position, front, self.grip)):
            self.regrip()
        self._set_down(position, front)

    def regrip(self):
        """Set the held cube down on REGRIP as it stands, and grip it again a quarter turn further."""
        cube = self.holding
        print(f"    regrip {cube} on REGRIP (the fingers held the face that must show)")
        self.regrips += 1
        old = self.grip
        self._set_down("REGRIP", self.front[cube])
        self._go_down_and_grip("REGRIP", cube, self._best_grip("REGRIP", cube, ((old + 90) % 360, (old + 270) % 360)))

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
        lens = self._local(self.lens).Pos() if self.lens is not None else (STAND_X, CAMERA_XY[1], CAMERA_Z)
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
        self._set_down(position, front)
        # Turned clockwise, the camera saw front, front - 1, front - 2, front - 3: give them in face order
        return seen[:4] if way == 1 else [seen[0], seen[3], seen[2], seen[1]]

    def home(self):
        if self.collided:
            print("The robot stays where it hit in RoboDK.")
            return
        self._watch()
        here = self.robot.Pose()
        if here.Pos()[2] < SAFE_Z:
            self._move(robomath.transl(0, 0, SAFE_Z - here.Pos()[2]) * here, linear=True)
        self._move(joints=self.robot.JointsHome())


def _wrap(angle):
    """An angle in degrees brought into -180 to 180."""
    return (angle + 180) % 360 - 180


def _distance(a, b):
    return sum(abs(a[i, j] - b[i, j]) for i in range(3) for j in range(4))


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


def connect(station=STATION_FILE, collisions=True):
    rdk = robolink.Robolink()
    open_station(rdk, station)
    return Cell(rdk, collisions)


def reset(rdk):
    """Put CUBE_n on TRAY_n with its first letter (face -y) to the front, and the gripper open."""
    robot, base = robot_and_base(rdk)
    targets = {t.Name(): t for t in station_items(rdk, robolink.ITEM_TYPE_TARGET)}
    for cube in station_items(rdk, robolink.ITEM_TYPE_OBJECT):
        if not cube.Name().startswith("CUBE_"):
            continue
        position = "TRAY_" + str(int(cube.Name().split("_")[1]))
        x, y, _ = targets[position].Pose().Pos()
        cube.setParentStatic(rdk.ActiveStation())
        cube.setPoseAbs(base.PoseAbs() * rest_pose(position, x, y, 0))
    for gripper in station_items(rdk, robolink.ITEM_TYPE_ROBOT):
        if "2FG7" in gripper.Name():
            gripper.setJoints([OPEN_ON_CUBE])
    rdk.setCollisionActive(robolink.COLLISION_OFF)
    robot.setJoints(robot.JointsHome())


def camera_stand_parts():
    """The camera stand from simple boxes (proposal): a block about 100 high, a camera body on it and a
    lens that looks along -x at CAMERA. In the frame of the stand (middle of the block on the table)."""
    lens_x = CAMERA_XY[0] + CUBE / 2 + 40 - STAND_X     # the lens 40 mm in front of the face it reads
    return [
        (box(-30, -30, 0, 30, 30, 100), [0.35, 0.35, 0.38, 1]),
        (box(-25, -25, 100, 20, 25, 150), [0.08, 0.08, 0.08, 1]),
        (box(lens_x, -10, CAMERA_Z - 10, -25, 10, CAMERA_Z + 10), [0.15, 0.25, 0.55, 1]),
    ], lens_x


def build(rdk, source=SOURCE_STATION, path=STATION_FILE, models=MODELS, force=False):
    """Build the cube station from a station that holds the M0609 with the 2FG7, and save it to path.

    The source is opened as a new station and only that copy changes: its Table, pads, letter tiles and
    TRAY_ and KIT_ targets are removed, and the source file is never saved.
    """
    source, path, models = Path(source), Path(path), Path(models)
    if not source.exists():
        raise CellError(f"the source station {source} is missing")
    if path.resolve() == source.resolve():
        raise CellError("the cube station must not replace the source station")
    if path.exists() and not force:
        raise CellError(f"{path} exists already, use --force to build it again")
    needed = ["tray_half_1", "tray_half_2", "show_rack_left", "show_rack_right"] + \
             [f"cube_{n:02d}_{part}" for n in range(1, 13) for part in ("body", "letters")]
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
        if (item.Type() == robolink.ITEM_TYPE_OBJECT and (name in ("Table", "Basket", "Apple")
                                                          or name.startswith(("Pad_", "LETTER_")))) \
                or (item.Type() == robolink.ITEM_TYPE_TARGET and name.startswith(("TRAY_", "KIT_"))):
            item.Delete()
    robot, base = robot_and_base(rdk)
    tool = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == robot][0]
    robot.setPoseFrame(base)
    robot.setPoseTool(tool)
    here = base.PoseAbs()

    def put(item, pose):
        item.setPoseAbs(here * pose)
        return item

    table = shape(rdk, [(box(300, -420, -20, 700, 420, 0), [0.75, 0.65, 0.5, 1])], "Table")
    put(table, robomath.eye(4))
    tray_colour, rack_colour = [0.55, 0.55, 0.58, 1], [0.92, 0.92, 0.9, 1]
    half_h = 10.0   # a tray half runs from z -10 to 10 in its own frame
    put(shape(rdk, [(read_stl(models / "tray_half_1.stl"), tray_colour)], "Tray_Half_1"),
        robomath.transl(TRAY_X, -TRAY_HALF_JOIN, half_h) * robomath.rotz(math.pi / 2))
    put(shape(rdk, [(read_stl(models / "tray_half_2.stl"), tray_colour)], "Tray_Half_2"),
        robomath.transl(TRAY_X, TRAY_HALF_JOIN, half_h) * robomath.rotz(-math.pi / 2))
    put(shape(rdk, [(read_stl(models / "show_rack_left.stl"), rack_colour)], "Show_Rack_Left"),
        robomath.transl(SHOW_X, -RACK_HALF_JOIN, PLINTH_H) * robomath.rotz(math.pi / 2))
    put(shape(rdk, [(read_stl(models / "show_rack_right.stl"), rack_colour)], "Show_Rack_Right"),
        robomath.transl(SHOW_X, RACK_HALF_JOIN, PLINTH_H) * robomath.rotz(math.pi / 2))
    plinth = shape(rdk, [(box(-45, -280, 0, 45, 280, PLINTH_H), [0.4, 0.4, 0.43, 1])], "Show_Plinth")
    put(plinth, robomath.transl(SHOW_X, 0, 0))
    parts, lens_x = camera_stand_parts()
    put(shape(rdk, parts, "Camera_Stand"), robomath.transl(STAND_X, CAMERA_XY[1], 0))
    lens = rdk.AddFrame("Camera_Lens", base)
    # The frame of the lens looks along its z axis towards -x (the cube), with y down, as RoboDK cameras do
    lens.setPose(robomath.transl(STAND_X + lens_x, CAMERA_XY[1], CAMERA_Z) * robomath.roty(-math.pi / 2)
                 * robomath.rotz(math.pi / 2))
    put(shape(rdk, [(box(-35, -35, 0, 35, 35, PAD_H), [0.45, 0.65, 0.9, 1])], "Regrip_Pad"),
        robomath.transl(*REGRIP_XY, 0))

    positions = {f"TRAY_{n}": tray_xy(n) for n in range(1, 13)}
    positions.update({f"SHOW_{n}": show_xy(n) for n in range(1, 7)})
    positions.update({"CAMERA": CAMERA_XY, "REGRIP": REGRIP_XY})
    for name, (x, y) in positions.items():
        g = 90 if kind(name) == "SHOW" else 0     # fingers along y in the rack, along x elsewhere (front face 0)
        pose = rest_pose(name, x, y, 0) * grasp(g)
        if not fingers_fit(name, pose):
            g = 90 - g
            pose = rest_pose(name, x, y, 0) * grasp(g)
        target = rdk.AddTarget(name, base, robot)
        target.setPose(pose)
        for check in (pose, robomath.transl(0, 0, APPROACH) * pose):
            joints = robot.SolveIK(check, ik_seed(x, y), robot.PoseTool(), robot.PoseFrame()).list()
            if len(joints) < 6:
                print(f"Warning: {name} may be out of reach")
    home = rdk.AddTarget("HOME", base, robot)
    home.setAsJointTarget()
    home.setJoints(robot.JointsHome())

    for n in range(1, 13):
        body = read_stl(models / f"cube_{n:02d}_body.stl")
        letters = read_stl(models / f"cube_{n:02d}_letters.stl")
        cube = shape(rdk, [(body, BLUE), (letters, WHITE)], CUBE_NAME.format(n))
        x, y = positions[f"TRAY_{n}"]
        put(cube, rest_pose(f"TRAY_{n}", x, y, 0))
    reset(rdk)
    hide_axes(rdk)
    rdk.Save(str(path), station)
    print("Saved", path)
    return station


def main():
    parser = argparse.ArgumentParser(description="The cube cell in RoboDK: build the station or reset the cubes.")
    parser.add_argument("--build", action="store_true", help="build robodk/Cube_Word_M0609.rdk")
    parser.add_argument("--source", default=str(SOURCE_STATION), help="for --build: a station with the M0609 and "
                                                                     "the 2FG7 (default the letter station, only read)")
    parser.add_argument("--models", default=str(MODELS), help="for --build: the STL folder of scripts/cube_models.py")
    parser.add_argument("--force", action="store_true", help="for --build: replace an earlier cube station")
    parser.add_argument("--reset", action="store_true", help="put CUBE_n back on TRAY_n, first letter to the front")
    args = parser.parse_args()
    rdk = robolink.Robolink()
    if args.build:
        build(rdk, args.source, STATION_FILE, args.models, args.force)
    elif args.reset:
        open_station(rdk)
        reset(rdk)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
