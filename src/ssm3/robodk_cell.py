"""The letter cell in RoboDK: fixed code for the robot side (DD27).

Moved from the letter sorting demo of 23 November 2026 (outside the repository).
Letter tiles stand on preset positions: a tray with TRAY_1 to TRAY_n, where the tiles
start in random order, and a kit with KIT_1 to KIT_n, read from KIT_1 (left) to
KIT_n (right) by an operator who stands opposite the robot. The kit row is the one
nearest to the operator. The positions are RoboDK targets in the station
robodk/Letter_Sort_M0609.rdk, so they are preset (no camera, as asked on 23 November
2026), and they can be re-taught by moving a target in RoboDK. The robot is the
Doosan M0609 with the OnRobot 2FG7.

After the clients' request of 23 November 2026, DD27 makes this letter cell the main use
case and running checked plans in RoboDK a Must (FR14), next to the simulated cell of
Chapter 12. Choices the Design Document does not settle are marked as a proposal.

Only two robot calls exist, both with names, never coordinates:
    pick(piece, position)     place(piece, position)
A program written by ssm3.robodk_program is a list of these calls. The Cell checks
every call against the station before the robot moves (robodk_program.call_problem).

This module imports robodk, so only the generated programs and scripts/robodk_run.py
import it. No test and no CI step does (tests/test_robodk_program.py checks that).

Shuffle the tiles back into the tray in a random order (RoboDK open):
    python -m ssm3.robodk_cell --shuffle
Build a station with other letters, from a RoboDK station that holds the M0609 and the 2FG7:
    python -m ssm3.robodk_cell --build --source path/to/station.rdk --word KITS   # writes robodk/Letter_Sort_KITS.rdk
"""

import argparse
import math
import random
import time
from itertools import combinations
from pathlib import Path

from robodk import robolink, robomath
from ssm3.robodk_program import call_problem, collision_pairs, ik_seed, kit_word, robot_pairs

STATION_FILE = Path(__file__).resolve().parents[2] / "robodk" / "Letter_Sort_M0609.rdk"
STATION_NAME = "Letter Sort M0609"

TILE = 44.0          # tile width in mm
BASE_H = 20.0        # tile thickness in mm
LETTER_H = 6.0       # height of the raised letter in mm
PIX = 8.0            # one pixel of the 5 x 5 letter in mm
SPACING = 80.0       # distance between two positions in mm
TRAY_X = 430.0       # row of the tray, in mm from the robot base
KIT_X = 640.0        # row of the kit
GRIP_Z = 36.0        # height of the gripper point above the robot base while holding a tile. The 2FG7
                     # fingertips reach 33.5 to 34 mm below it: they cleared the table top (z -1) at 33 and
                     # touched it at 32.5 (measured 7 December 2026). At 36 they stay 2 to 2.5 mm above the
                     # pads (top at z 0) and 3 to 3.5 mm above the table
APPROACH = 120.0     # height above a position before going down
CLOSED_ON_TILE = 19.0   # 2FG7 joint value where the fingers touch a tile (looked up in snapshots)
YAW = 0.0            # turn of the gripper about its axis: 0 closes the fingers along x, away from the next tiles
GRIP_TIME = 0.3
READ_TOLERANCE = 15.0   # a tile within this many mm of a position stands on it

DOWN = robomath.rotx(math.pi) * robomath.rotz(YAW)

FONT = {
    "A": [" ### ", "#   #", "#####", "#   #", "#   #"], "B": ["#### ", "#   #", "#### ", "#   #", "#### "],
    "C": [" ####", "#    ", "#    ", "#    ", " ####"], "D": ["#### ", "#   #", "#   #", "#   #", "#### "],
    "E": ["#####", "#    ", "#### ", "#    ", "#####"], "F": ["#####", "#    ", "#### ", "#    ", "#    "],
    "G": [" ####", "#    ", "#  ##", "#   #", " ### "], "H": ["#   #", "#   #", "#####", "#   #", "#   #"],
    "I": ["#####", "  #  ", "  #  ", "  #  ", "#####"], "J": ["#####", "   # ", "   # ", "#  # ", " ##  "],
    "K": ["#   #", "#  # ", "###  ", "#  # ", "#   #"], "L": ["#    ", "#    ", "#    ", "#    ", "#####"],
    "M": ["#   #", "## ##", "# # #", "#   #", "#   #"], "N": ["#   #", "##  #", "# # #", "#  ##", "#   #"],
    "O": [" ### ", "#   #", "#   #", "#   #", " ### "], "P": ["#### ", "#   #", "#### ", "#    ", "#    "],
    "Q": [" ### ", "#   #", "# # #", "#  # ", " ## #"], "R": ["#### ", "#   #", "#### ", "#  # ", "#   #"],
    "S": [" ####", "#    ", " ### ", "    #", "#### "], "T": ["#####", "  #  ", "  #  ", "  #  ", "  #  "],
    "U": ["#   #", "#   #", "#   #", "#   #", " ### "], "V": ["#   #", "#   #", "#   #", " # # ", "  #  "],
    "W": ["#   #", "#   #", "# # #", "## ##", "#   #"], "X": ["#   #", " # # ", "  #  ", " # # ", "#   #"],
    "Y": ["#   #", " # # ", "  #  ", "  #  ", "  #  "], "Z": ["#####", "   # ", "  #  ", " #   ", "#####"],
}


# Shapes

def box(x0, y0, z0, x1, y1, z1):
    p = [[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
         [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]]
    tris = []
    for a, b, c, d in [(0, 3, 2, 1), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)]:
        tris += [p[a], p[b], p[c], p[a], p[c], p[d]]
    return tris


def tile_shapes(letter):
    """Two shapes for one tile: the base and the raised letter. The letter reads correctly for an
    operator who stands opposite the robot: its top points to the robot (-x), left to right is -y to +y."""
    h = TILE / 2
    base = box(-h, -h, 0, h, h, BASE_H)
    raised = []
    for r, row in enumerate(FONT[letter]):
        for c, ch in enumerate(row):
            if ch == "#":
                x, y = (r - 2) * PIX, (c - 2) * PIX
                raised += box(x - PIX / 2, y - PIX / 2, BASE_H, x + PIX / 2, y + PIX / 2, BASE_H + LETTER_H)
    return [robomath.Mat(base).tr(), [0.95, 0.93, 0.85, 1], robomath.Mat(raised).tr(), [0.1, 0.2, 0.55, 1]]


def piece_names(word):
    """LETTER_S, LETTER_O and so on. A letter that occurs twice gets a number: LETTER_O_1, LETTER_O_2."""
    names = []
    for i, ch in enumerate(word):
        if word.count(ch) > 1:
            names.append(f"LETTER_{ch}_{word[:i + 1].count(ch)}")
        else:
            names.append(f"LETTER_{ch}")
    return names


def row_y(i, n):
    """Position 1 is on the left of an operator who stands opposite the robot (-y)."""
    return (i - (n - 1) / 2) * SPACING


# Station items

def station_items(rdk, item_type=None):
    out, todo = [], list(rdk.ActiveStation().Childs())
    while todo:
        item = todo.pop(0)
        if item_type is None or item.Type() == item_type:
            out.append(item)
        todo += item.Childs()
    return out


def find(rdk, name, item_type=None):
    for item in station_items(rdk, item_type):
        if item.Name() == name:
            return item
    return None


def open_station(rdk, path=STATION_FILE):
    """Make the letter station the active one, and open it from its file if it is not open."""
    for station in rdk.ItemList(robolink.ITEM_TYPE_STATION):
        if station.Name() == STATION_NAME:
            rdk.setActiveStation(station)
            return station
    if not Path(path).exists():
        raise CellError(f"the station file {path} is missing")
    print("Opening", Path(path).name)
    return rdk.AddFile(str(path))


def robot_and_base(rdk):
    robots = [r for r in station_items(rdk, robolink.ITEM_TYPE_ROBOT) if "M0609" in r.Name()]
    if not robots:
        raise CellError(f"no Doosan M0609 in the active station, open {STATION_FILE.name} in RoboDK first")
    return robots[0], robots[0].Parent()


class CellError(RuntimeError):
    """A call that does not fit the cell (the robot does not move), or a move that RoboDK stopped."""


class Cell:
    """The robot side. It keeps its own record of which tile is on which position, read from the
    station when it starts, so every call is checked against the station before the robot moves.

    Writing a Doosan robot program through RoboDK's post processor did not work on 23 November
    2026 (it wrote no file), so this Cell only moves the robot in RoboDK.

    With collisions on (the default, DD51), RoboDK checks every move for a collision of
    the arm, the gripper or the held tile with the table, a pad or a tile, see
    robodk_program.collision_pairs. Contacts that belong to the work, such as the gripper on its
    own arm or a tile on its pad, are left out, so they do not stop the robot. A collision stops
    the robot where it hit, the call ends with a CellError and the robot stays there, so it can
    be seen. The first move of the next run takes it home first, so connecting alone (as for
    --dry-run or before --confirm) never moves the robot.
    """

    def __init__(self, rdk, collisions=True):
        self.rdk = rdk
        self.robot, self.base = robot_and_base(rdk)
        tools = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == self.robot]
        if not tools:
            raise CellError("the M0609 has no tool")
        self.tool = tools[0]
        grippers = [g for g in station_items(rdk, robolink.ITEM_TYPE_ROBOT) if "2FG7" in g.Name()]
        self.gripper = grippers[0] if grippers else None
        self.open_value = float(self.gripper.JointLimits()[1].list()[0]) if self.gripper else 0
        self.positions = {t.Name(): t for t in station_items(rdk, robolink.ITEM_TYPE_TARGET)
                          if t.Name().startswith(("TRAY_", "KIT_"))}
        self.pieces = {o.Name(): o for o in station_items(rdk, robolink.ITEM_TYPE_OBJECT)
                       if o.Name().startswith("LETTER_")}
        # A program that stopped between a pick and its place leaves the tile on the tool.
        held = [name for name, piece in self.pieces.items() if piece.Parent() == self.tool]
        self.holding = held[0] if held else None
        self.at = self._read_state()          # position -> tile or None
        self.robot.setPoseFrame(self.base)
        self.robot.setPoseTool(self.tool)
        self.robot.setSpeed(300, 90)
        self.collisions, self.collided, self.stuck, self._watched = collisions, False, False, None
        if not collisions:
            self.rdk.setCollisionActive(robolink.COLLISION_OFF)
            return
        self._parts = self._collision_parts()
        self._watch()
        self.rdk.setCollisionActive(robolink.COLLISION_ON)
        # The robot may still stand where an earlier run hit something. The first move takes it home then.
        self.stuck = bool(self.rdk.Collisions())

    # State

    def _xy(self, item):
        return (robomath.invH(self.base.PoseAbs()) * item.PoseAbs()).Pos()[:2]

    def _read_state(self):
        at = {p: None for p in self.positions}
        for name, piece in self.pieces.items():
            if name == self.holding:
                continue  # a held tile is above a position, not on it
            px, py = self._xy(piece)
            for pos, target in self.positions.items():
                tx, ty = target.Pose().Pos()[:2]
                if math.hypot(px - tx, py - ty) < READ_TOLERANCE:
                    if at[pos]:
                        raise CellError(f"{at[pos]} and {name} both stand on {pos}, put one back in RoboDK")
                    at[pos] = name
        return at

    def kit_word(self):
        return kit_word({pos: [tile] if tile else [] for pos, tile in self.at.items()})

    # Collisions

    def _collision_parts(self):
        """Every part with a shape, as (its names in collision_pairs and robot_pairs, item, link id).
        Link 0 of a robot is its base."""
        objects = [({item.Name()}, item, 0) for item in station_items(self.rdk, robolink.ITEM_TYPE_OBJECT)
                   if item.Name() == "Table" or item.Name().startswith(("Pad_", "LETTER_"))]
        if not objects:
            raise CellError("the station has no table, pads or tiles")
        links = self._links(self.robot, objects[0][1])
        self._arm_links = len(links)
        parts = [({"arm" if link else "arm base", f"arm_{link}"}, self.robot, link) for link in links]
        if self.gripper:
            parts += [({"gripper"}, self.gripper, link) for link in self._links(self.gripper, objects[0][1])]
        return parts + [({"gripper"}, self.tool, 0)] + objects

    def _links(self, robot, other):
        """The link ids RoboDK accepts for robot, 0 being its base. The 2FG7 has three (body and two
        fingers) but only one joint, so the links are asked from RoboDK, not counted from the joints.
        Asking switches the pair with other off, and _watch then sets every pair anyway."""
        count = 0
        while count < 20 and self.rdk.setCollisionActivePair(robolink.COLLISION_OFF, robot, other, count, 0):
            count += 1
        return list(range(count))

    def _watch(self, near=None):
        """Tell RoboDK which pairs to check during the next move. near: see robodk_program.collision_pairs."""
        if not self.collisions:
            return
        on_positions = set(self.at.values()) | {self.holding}
        loose = [name for name in self.pieces if name not in on_positions]
        wanted = collision_pairs(self.at, self.holding, near, loose=loose) | robot_pairs(self._arm_links)
        if wanted == self._watched:
            return
        known = set().union(*(names for names, _, _ in self._parts))
        missing = sorted({name for pair in wanted for name in pair} - known)
        if missing:
            # A pair whose part has another name in the station would stay unchecked without a word.
            raise CellError(f"the station has no part named {', '.join(missing)}, so it cannot be checked "
                            "for collisions")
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
        """The CellError for a move that RoboDK stopped."""
        if "collision" not in str(error).lower():
            return CellError(f"RoboDK stopped the robot ({error})")
        self.collided = True
        try:
            pairs = self.rdk.CollisionPairs()
        except Exception:  # noqa: BLE001 - the names only make the message clearer
            pairs = []
        hits = sorted({" with ".join(sorted((self._part_name(a, link_a), self._part_name(b, link_b))))
                       for a, b, link_a, link_b in pairs})
        held = f", with {self.holding} still on the tool" if self.holding else ""
        return CellError(f"collision of {', '.join(hits) or 'the robot'}. RoboDK stopped the robot where it hit{held}")

    # Motion

    def _pose(self, position, height):
        x, y, _ = self.positions[position].Pose().Pos()
        return robomath.transl(x, y, height) * DOWN

    def _unstick(self):
        """Take the robot home without checks, when it still stands where an earlier run hit something."""
        if self.stuck:
            self.stuck = False
            self.rdk.setCollisionActive(robolink.COLLISION_OFF)
            self.robot.MoveJ(self.robot.JointsHome())
            self.rdk.setCollisionActive(robolink.COLLISION_ON)

    def _joints(self, pose):
        """The arm pose for a tool pose above the table, solved from robodk_program.ik_seed."""
        x, y = pose.Pos()[:2]
        joints = self.robot.SolveIK(pose, ik_seed(x, y), self.robot.PoseTool(), self.robot.PoseFrame())
        if len(joints.list()) < 6:
            raise CellError("a position cannot be reached")
        return joints

    def _move(self, pose, linear=False):
        self._unstick()
        try:
            if linear:
                try:
                    self.robot.MoveL(pose)
                    return
                except robolink.TargetReachError:
                    pass
            self.robot.MoveJ(self._joints(pose))
        except robolink.TargetReachError:
            raise CellError("a position cannot be reached") from None
        except robolink.StoppedError as error:
            raise self._stopped(error) from None

    def _grip(self, close):
        if self.gripper:
            self.gripper.setJoints([CLOSED_ON_TILE if close else self.open_value])
            time.sleep(GRIP_TIME)

    def _check(self, function, piece, position):
        reason = call_problem(function, piece, position, self.at, self.holding)
        if reason:
            raise CellError(reason)

    def pick(self, piece, position):
        self._check("pick", piece, position)
        print(f"  pick({piece}, {position})")
        self._grip(False)
        self._watch()
        self._move(self._pose(position, GRIP_Z + APPROACH))
        self._watch(position)
        self._move(self._pose(position, GRIP_Z), linear=True)
        self._grip(True)
        self.pieces[piece].setParentStatic(self.tool)
        self.at[position], self.holding = None, piece
        self._watch(position)
        self._move(self._pose(position, GRIP_Z + APPROACH), linear=True)

    def place(self, piece, position):
        self._check("place", piece, position)
        print(f"  place({piece}, {position})")
        self._watch()
        self._move(self._pose(position, GRIP_Z + APPROACH))
        self._watch(position)
        self._move(self._pose(position, GRIP_Z), linear=True)
        self._grip(False)
        self.pieces[piece].setParentStatic(self.rdk.ActiveStation())
        x, y, _ = self.positions[position].Pose().Pos()      # set it down exactly on the preset spot
        self.pieces[piece].setPoseAbs(self.base.PoseAbs() * robomath.transl(x, y, 0))
        self.at[position], self.holding = piece, None
        self._watch(position)
        self._move(self._pose(position, GRIP_Z + APPROACH), linear=True)

    def home(self):
        """Move home. After a collision the robot stays where it hit, so the collision can be seen.
        A collision on the way home ends the program with exit code 1, because the run did not finish
        (both DD51, for the simulation only)."""
        if self.collided:
            print("The robot stays where it hit in RoboDK. The next run moves it home first.")
            return
        self._unstick()
        self._watch()
        try:
            self.robot.MoveJ(self.robot.JointsHome())
        except robolink.StoppedError as error:
            print("Stopped on the way home:", self._stopped(error))
            raise SystemExit(1) from None

    def finish(self):
        self.home()
        print("Kit reads:", self.kit_word())


def connect(station=STATION_FILE, collisions=True):
    """Connect to RoboDK, open the letter station if needed and return the Cell."""
    rdk = robolink.Robolink()
    open_station(rdk, station)
    return Cell(rdk, collisions)


# Building and shuffling

def shuffle(rdk):
    """Put every tile on a tray position in a random order."""
    pieces = sorted((o for o in station_items(rdk, robolink.ITEM_TYPE_OBJECT) if o.Name().startswith("LETTER_")),
                    key=lambda o: o.Name())
    targets = [t for t in station_items(rdk, robolink.ITEM_TYPE_TARGET) if t.Name().startswith("TRAY_")]
    _, base = robot_and_base(rdk)
    random.shuffle(targets)
    for piece, target in zip(pieces, targets, strict=False):
        piece.setParentStatic(rdk.ActiveStation())
        x, y, _ = target.Pose().Pos()
        piece.setPoseAbs(base.PoseAbs() * robomath.transl(x, y, 0))
    order = sorted(pieces, key=lambda p: (robomath.invH(base.PoseAbs()) * p.PoseAbs()).Pos()[1])
    print("Tray:", " ".join(p.Name().split("_")[1] for p in order))


def hide_axes(rdk):
    """Hide the arrows of the targets and frames. The preset positions stay in the station."""
    mesh_only = robolink.VISIBLE_ROBOT_DEFAULT & ~robolink.VISIBLE_ROBOT_ALL_REFS & ~robolink.VISIBLE_ROBOT_FLANGE
    for item in station_items(rdk):
        if item.Type() in (robolink.ITEM_TYPE_TARGET, robolink.ITEM_TYPE_FRAME):
            item.setVisible(0)
        elif item.Type() == robolink.ITEM_TYPE_ROBOT:
            item.setVisible(1, mesh_only)
        elif item.Type() in (robolink.ITEM_TYPE_TOOL, robolink.ITEM_TYPE_OBJECT):
            item.setVisible(1, 0)


def build(rdk, word, source, path):
    """Build a letter station from a station that holds the M0609 with the 2FG7, and save it to path.

    The demo station was built from Apple_Basket_M0609.rdk (Project/Simulation/RoboDK/Apple_Demo,
    outside the repository). Its Table, Basket and Apple objects are removed. An existing file is
    never replaced, so the station in robodk/ only changes on purpose.
    """
    word = word.upper()
    if any(ch not in FONT for ch in word) or not 2 <= len(word) <= 8:
        raise CellError("use 2 to 8 letters A to Z")
    if not Path(source).exists():
        raise CellError(f"the source station {source} is missing")
    if Path(path).exists():
        raise CellError(f"{path} exists already, choose another --out")
    station = rdk.AddFile(str(source))
    station.setName(STATION_NAME)
    for name in ("Table", "Basket", "Apple"):
        item = find(rdk, name, robolink.ITEM_TYPE_OBJECT)
        if item is not None:
            item.Delete()
    robot, base = robot_and_base(rdk)
    tool = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == robot][0]
    robot.setPoseFrame(base)
    robot.setPoseTool(tool)
    n = len(word)
    half = n / 2 * SPACING + 60
    table = rdk.AddShape(box(TRAY_X - 110, -half, -21, KIT_X + 110, half, -1))
    table.setName("Table")
    table.setColor([0.75, 0.65, 0.5, 1])
    table.setPoseAbs(base.PoseAbs())
    for row, x, colour in (("TRAY", TRAY_X, [0.55, 0.55, 0.55, 1]), ("KIT", KIT_X, [0.45, 0.65, 0.9, 1])):
        for i in range(n):
            y = row_y(i, n)
            pad = rdk.AddShape(box(-28, -28, -1, 28, 28, 0))
            pad.setName(f"Pad_{row}_{i + 1}")
            pad.setColor(colour)
            pad.setPoseAbs(base.PoseAbs() * robomath.transl(x, y, 0))
            target = rdk.AddTarget(f"{row}_{i + 1}", base, robot)
            target.setPose(robomath.transl(x, y, GRIP_Z) * DOWN)
            for z in (GRIP_Z, GRIP_Z + APPROACH):
                j = robot.SolveIK(robomath.transl(x, y, z) * DOWN, tool=robot.PoseTool(), reference=robot.PoseFrame())
                if sum(len(r) for r in j.rows) < 6:
                    print(f"Warning: {row}_{i + 1} may be out of reach")
    for name, ch in zip(piece_names(word), word, strict=True):
        piece = rdk.AddShape(tile_shapes(ch))
        piece.setName(name)
    shuffle(rdk)
    hide_axes(rdk)
    rdk.Save(str(path), station)
    print("Saved", path)


def main():
    parser = argparse.ArgumentParser(description="The letter cell in RoboDK: shuffle the tiles or build a station.")
    parser.add_argument("--shuffle", action="store_true", help="put the tiles back in the tray in a random order")
    parser.add_argument("--build", action="store_true", help="build a station with other letters")
    parser.add_argument("--source", help="for --build: a RoboDK station with the M0609 and the 2FG7")
    parser.add_argument("--word", default="SORTING", help="for --build: the letters of the kit (2 to 8, A to Z)")
    parser.add_argument("--out", help="for --build: the new station file (default robodk/Letter_Sort_<WORD>.rdk)")
    args = parser.parse_args()
    rdk = robolink.Robolink()
    if args.build:
        if not args.source:
            parser.error("--build needs --source")
        out = args.out or STATION_FILE.with_name(f"Letter_Sort_{args.word.upper()}.rdk")
        build(rdk, args.word, args.source, out)
    elif args.shuffle:
        open_station(rdk)
        shuffle(rdk)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
