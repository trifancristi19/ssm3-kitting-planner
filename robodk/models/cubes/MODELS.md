# 3D models of the cube cell

The cubes in this folder are the 3D models of the other project group, used with their permission. They were converted from that group's 3MF print files to STL with `scripts/cube_models.py`, one file for the blue body and one for the white letters of each cube. The station `robodk/Cube_Word_M0609.rdk` holds these cube models plus Daryl's own conversions of the tray, the show rack, the camera block and the cabinet, taken from his RoboDK station of the real cell.

The script also writes two tray halves and two show-rack halves (`tray_half_1.stl`, `tray_half_2.stl`, `show_rack_left.stl`, `show_rack_right.stl`). The build no longer uses them, and `.gitignore` keeps these four files out of the repository, so they are not published.

The cabinet and camera block meshes come from Daryl's station. Their origin is unconfirmed.

These models remain the work of that group. They are not covered by the MIT licence of this repository. Permission to use them outside this project goes through the SSM3 team, which asks the other group.
