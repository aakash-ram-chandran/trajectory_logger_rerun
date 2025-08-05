import math
from pathlib import Path
import tkinter as tk

import numpy as np
import rerun as rr

from urdf_logger import URDFLogger

# ------------------- Constants -------------------

URDF_PATH = "iiwa_description/kukaIiwa14.urdf"
APP_TITLE = "KUKA iiwa14 Joint Control"
RR_APP_NAME = "urdf_viwer_kuka_iiwa14"

# Joint limits for KUKA iiwa14, from URDF in radians
JOINT_LIMITS = {
    "iiwa_joint_1": (-2.96705972839, 2.96705972839),
    "iiwa_joint_2": (-2.09439510239, 2.09439510239),
    "iiwa_joint_3": (-2.96705972839, 2.96705972839),
    "iiwa_joint_4": (-2.09439510239, 2.09439510239),
    "iiwa_joint_5": (-2.96705972839, 2.96705972839),
    "iiwa_joint_6": (-2.09439510239, 2.09439510239),
    "iiwa_joint_7": (-3.05432619099, 3.05432619099),
}

# ------------------- Utility Functions -------------------

def rad2deg(rad: float) -> float:
    return rad * 180.0 / math.pi

def deg2rad(deg: float) -> float:
    return deg * math.pi / 180.0

# ------------------- Rerun & URDF Setup -------------------

prefix = Path(URDF_PATH).stem

rr.init(RR_APP_NAME, spawn=True)
recording = rr.get_global_data_recording()

urdf_logger = URDFLogger(URDF_PATH)
urdf_logger.log_static(recording=recording)

movable_joints = [j.name for j in urdf_logger.urdf.joints if j.joint_type != 'fixed']
joint_values = {name: 0.0 for name in movable_joints}

print(f"Animating joints: {movable_joints}")
if urdf_logger.end_effector_name:
    print(f"End-effector identified as: '{urdf_logger.end_effector_name}'")

print("Logging animation to Rerun...")

# ------------------- Tkinter UI Setup -------------------

root = tk.Tk()
root.title(APP_TITLE)

slider_vars = {}
sliders = {}

def on_slider_change(joint_name: str, var: tk.DoubleVar):
    """Callback for slider change event."""
    joint_values[joint_name] = deg2rad(var.get())
    print(joint_values)

    # Log joint values (optional)
    # recording.log("joint_values", rr.TextLog(joint_values, level=rr.TextLogLevel.TRACE))

    for idx, name in enumerate(movable_joints):
        rr.log(f"joint_{idx+1}/{name}", rr.Scalars(joint_values[name]))

    # Log joint configuration and get the end-effector's pose
    ee_transform = urdf_logger.log_joint_configuration(joint_values, recording=recording)

    if ee_transform is not None:
        ee_position = ee_transform[:3, 3]

        # Log End-Effector Arrow Transform
        ee_entity_path = urdf_logger.link_entity_path(urdf_logger.end_effector_name)
        recording.log(
            f"{ee_entity_path}/frame",
            rr.Transform3D(clear=False, axis_length=0.1),
        )

        # Log End-Effector Trail
        urdf_logger.end_effector_trail.append(ee_position)
        if len(urdf_logger.end_effector_trail) > 1:
            recording.log(
                f"{prefix}/end_effector_trail",
                rr.LineStrips3D(
                    [np.array(urdf_logger.end_effector_trail)],
                    colors=[0, 255, 0]  # Green trail
                )
            )

for idx, joint_name in enumerate(movable_joints):
    min_deg = rad2deg(JOINT_LIMITS[joint_name][0])
    max_deg = rad2deg(JOINT_LIMITS[joint_name][1])
    slider_var = tk.DoubleVar(value=0.0)
    slider_vars[joint_name] = slider_var

    frame = tk.Frame(root)
    frame.pack(fill="x", padx=10, pady=5)

    label = tk.Label(frame, text=f"{joint_name} ({min_deg:.1f}° to {max_deg:.1f}°):")
    label.pack(side="left")

    slider = tk.Scale(
        frame,
        from_=min_deg,
        to=max_deg,
        orient="horizontal",
        resolution=0.1,
        variable=slider_var,
        length=400,
        command=lambda val, n=joint_name, v=slider_var: on_slider_change(n, v)
    )
    slider.pack(side="left")

    value_label = tk.Label(frame, textvariable=slider_var)
    value_label.pack(side="left", padx=10)

    sliders[joint_name] = slider

# Initial log
urdf_logger.log_joint_configuration(joint_values, recording=recording)

root.mainloop()
