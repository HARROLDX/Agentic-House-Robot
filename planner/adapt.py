"""Remove upstream's unit-speed and unit-acceleration assumptions for Fetch."""
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
for axis,trig in [(0,"cos"),(1,"sin")]:
    s=s.replace(f"start_vel[{axis}] = {trig}(cur_pose_.z)", f"start_vel[{axis}] = 0.18 * {trig}(cur_pose_.z)")
    s=s.replace(f"start_acc[{axis}] =  {trig}(cur_pose_.z)", f"start_acc[{axis}] = 0.0")
Path(sys.argv[2]).write_text(s)
