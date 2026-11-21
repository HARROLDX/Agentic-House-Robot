"""Record synchronized public RGB-D during an isolated equal-height survey."""
import hashlib
import math

import numpy as np
from PIL import Image

from household.navigation import angle
from household.robot import Robot
from scripts.benchmark import write

OFFSETS = (0, -45, 45, -90, 90)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class SurveyRobot(Robot):
    """Only used as the socket server in the data-acquisition checkout."""

    def record_view(self, slot, x):
        folder = self.ep / "level-views"
        folder.mkdir(exist_ok=True)
        name = f"view-{slot}"
        image, packet = folder / (name + ".png"), folder / (name + ".npz")
        if image.exists() or packet.exists():
            raise ValueError("survey view already recorded")
        Image.fromarray(x["rgb"]).save(image)
        np.savez_compressed(packet, **{key: x[key] for key in ("depth", "K", "cam_xyz", "cam_R")})
        status = self.status()
        meta = dict(slot=slot, offset_deg=OFFSETS[slot], original_frame=self.rgb_seq,
                    image=image.name, packet=packet.name, image_sha256=sha(image), packet_sha256=sha(packet),
                    pose_stamp=self.map.last, image_stamp=float(x["start"])+.10,
                    xy=status["xy"], yaw=status["yaw"])
        write(folder / (name + ".json"), meta)
        return meta

    def observe(self, x, label, grasp=False, passive=False, expected=None):
        # The exact sensor exposure the unmodified initial search passes to DINO.
        if label == "bottle" and not passive and not hasattr(self, "survey_initial_yaw"):
            self.survey_initial_yaw = self.record_view(0, x)["yaw"]
        return super().observe(x, label, grasp, passive, expected)

    def dispatch(self, cmd):
        if cmd["skill"] != "level_view":
            return super().dispatch(cmd)
        slot = cmd["slot"]
        if type(slot) is not int or not 0 <= slot < len(OFFSETS):
            raise ValueError("unexpected survey offset")
        if not hasattr(self, "survey_initial_yaw"):
            raise ValueError("first bottle-search exposure is missing")
        goal = self.survey_initial_yaw + math.radians(OFFSETS[slot])
        delta = angle(goal-self.status()["yaw"])
        status = super().dispatch(dict(skill="look", radians=delta, tilt_deg=30))
        if slot == 0:  # restore the initial heading before searching for the shared desk
            return status
        return self.record_view(slot, self.frame)
