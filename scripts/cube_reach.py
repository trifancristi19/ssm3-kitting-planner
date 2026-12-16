"""Check the reach of the cube cell in RoboDK, for Cristian to rerun after measuring the cell (proposal).

It opens robodk/Cube_Word_M0609.rdk (build it first with python -m ssm3.robodk_cubes --build --force
after a change of config/cube_layout.json) and prints, for every position and every pose the routines
use there, whether the arm reaches it and how far joint 5 stays from the wrist singularity on the
straight move from the approach down to it. The poses:

    straight      the gripper straight down (tray, regrip pad, camera, and in the rack a cube that
                  was gripped tilted on the regrip pad)
    tilted        the gripper leaning 45 degrees about the finger axis, named after the side the
                  flange leans to (in the rack this holds a cube gripped straight, the letter towards
                  the operator)
    turns         at CAMERA: the four quarter turns of joint 6 that the scan makes

Columns: reach (the pose), approach (heights.approach above it), joint 5 (the smallest distance of
joint 5 from 0 or 180 degrees on the straight move down, in degrees), safe (the safe height above
the approach: the highest tool height up to heights.safe_z that a straight lift reaches, see
ssm3.robodk_cubes) and ok (all within the limits of the layout file). Nothing moves, and collisions are
not part of this check: on 16 December 2026 TRAY_12 passed it with a tilted grip, but with collisions on
that grip hit the cubes on TRAY_11 and TRAY_7, so a run with collisions on has the last word.

    python scripts/cube_reach.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from robodk import robolink  # noqa: E402
from ssm3 import robodk_cubes as rc  # noqa: E402
from ssm3.cube_layout import load_layout  # noqa: E402
from ssm3.robodk_cell import robot_and_base, station_items  # noqa: E402


def label(pose):
    """straight, or the side the flange leans to, seen in the robot base frame."""
    vz = pose.VZ()
    if -vz[2] > 0.999:
        return "straight"
    x, y = -vz[0], -vz[1]          # the flange is on the side opposite to where the tool axis points
    side = ("+x" if x > 0 else "-x") if abs(x) > abs(y) else ("+y" if y > 0 else "-y")
    return f"tilted, flange to {side}"


def number(value):
    return "-" if value is None else f"{value:.1f}"


def rows(robot, position, centre, layout):
    """One row per kind of pose at a position: the first grip of that kind that passes, else the first."""
    kinds = {}
    for grip in rc.GRIPS:
        pose = rc.rest_pose(position, centre, 0, layout) * rc.grasp(grip)
        if not (rc.fingers_fit(position, pose, layout) and rc.tilt_fits(position, pose)):
            continue
        name = label(pose)
        if name in kinds and kinds[name][1]["ok"]:
            continue
        kinds[name] = (grip, rc.grip_check(robot, pose, layout))
    return [(name, grip, check) for name, (grip, check) in sorted(kinds.items())]


def camera_turns(robot, centre, layout, grip):
    """Whether the four quarter turns at CAMERA are reachable, and the smallest joint 5 margin there."""
    margins = []
    for front in range(4):
        joints = rc.solve_near(robot, rc.rest_pose("CAMERA", centre, front, layout) * rc.grasp(grip),
                               rc.seed(rc.rest_pose("CAMERA", centre, front, layout) * rc.grasp(grip)))
        if joints is None:
            return False, None
        margins.append(rc.wrist_margin(joints))
    return True, min(margins)


def main():
    layout = load_layout()
    rdk = robolink.Robolink()
    rc.open_station(rdk)
    robot, base = robot_and_base(rdk)
    tool = [t for t in station_items(rdk, robolink.ITEM_TYPE_TOOL) if t.Parent() == robot][0]
    robot.setPoseFrame(base)
    robot.setPoseTool(tool)
    centres = rc.target_centres(rdk)
    heights, limit = layout["heights"], layout["wrist"]["min_joint5_deg"]
    print(f"Limits: joint 5 at least {limit:g} degrees from 0 and 180, safe height {heights['safe_z']:g} or the "
          f"highest reachable but not under {heights['lowest_safe_z']:g}, approach {heights['approach']:g} above.")
    print("Reach only: collisions with the cubes and the holders show in a run (scripts/cube_robodk_run.py).")
    print(f"{'position':9} {'x':>7} {'y':>7} {'z':>6}  {'pose':24} {'reach':5} {'approach':8} {'joint 5':>7} "
          f"{'safe':>6}  ok")
    order = sorted(centres, key=lambda p: (("TRAY", "SHOW", "CAMERA", "REGRIP").index(rc.kind(p)),
                                           int(p.split("_")[1]) if "_" in p else 0))
    problems = []
    for position in order:
        centre = centres[position]
        usable = False
        for name, grip, check in rows(robot, position, centre, layout):
            usable |= check["ok"]
            print(f"{position:9} {centre[0]:7.1f} {centre[1]:7.1f} {centre[2]:6.1f}  {name:24} "
                  f"{'yes' if check['reach'] else 'NO':5} {'yes' if check['approach'] else 'NO':8} "
                  f"{number(check['joint5']):>7} {number(check['safe']):>6}  {'yes' if check['ok'] else 'no'}")
            if position == "CAMERA" and name == "straight":
                reach, margin = camera_turns(robot, centre, layout, grip)
                print(f"{'':9} {'':7} {'':7} {'':6}  {'turns':24} {'yes' if reach else 'NO':5} {'':8} "
                      f"{number(margin):>7}")
                usable &= reach
        if not usable:
            problems.append(position)
    if problems:
        print("No usable pose at:", ", ".join(problems))
        return 1
    print("Every position has a usable pose.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
