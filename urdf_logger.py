#!/usr/bin/env python3
"""
Example of loading and animating a URDF file with the Rerun Viewer.

This script can be used as an executable data-loader plugin for Rerun.
To try it out, copy it in your $PATH as `rerun-loader-python-urdf`,
then open a URDF file with Rerun (`rerun example.urdf`).

This version includes:
- Non-recursive forward kinematics.
- An arrow visualization for the end-effector's transform.
- A trailing line showing the recent path of the end-effector.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import rerun as rr
import scipy.spatial.transform as st
import trimesh
import trimesh.visual
from PIL import Image
from urdf_parser_py import urdf as urdf_parser


def resolve_ros_path(path: str) -> str:
    """A basic stub for ROS path resolution."""
    if path.startswith("package://"):
        return "/".join(path.split("/")[1:])
    return path


class URDFLogger:
    """Class to log a URDF to Rerun."""

    def __init__(self, filepath: str, entity_path_prefix: str = "") -> None:
        """Initialize the logger by parsing the URDF and finding the end-effector."""
        with (
            contextlib.redirect_stdout(io.StringIO()),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            if str(filepath).lower().endswith("xacro"):
                try:
                    import xacro
                except ImportError:
                    print("The 'xacro' library is required. Please `pip install xacro`.", file=sys.stderr)
                    sys.exit(1)
                xacro_doc = xacro.parse(open(filepath, encoding="utf-8"))
                xacro.process_doc(xacro_doc)
                self.urdf = urdf_parser.URDF.from_xml_string(xacro_doc.toxml())
            else:
                self.urdf = urdf_parser.URDF.from_xml_file(filepath)

        self.filepath = filepath
        self.root_filepath = Path(filepath).parent
        self.entity_path_prefix = entity_path_prefix
        self.mat_name_to_mat = {mat.name: mat for mat in self.urdf.materials}

        # --- Find the end-effector and initialize the trail ---
        self.end_effector_name = self._find_end_effector()
        # A deque automatically keeps the list at a fixed size
        self.end_effector_trail = deque(maxlen=1000)

    def _find_end_effector(self) -> str | None:
        """Find the name of the last link (end-effector) in the kinematic chain."""
        parent_links = {j.parent for j in self.urdf.joints}
        child_links = {j.child for j in self.urdf.joints}
        tip_links = child_links - parent_links
        if tip_links:
            # Return the last link alphabetically for determinism if multiple exist
            return sorted(tip_links)[-1]
        return None  # No clear end-effector found

    def link_entity_path(self, link_name: str) -> str:
        """Return the entity path for a given link name."""
        return self.add_entity_path_prefix(link_name)

    def add_entity_path_prefix(self, entity_path: str) -> str:
        """Add prefix (if passed) to entity path."""
        if self.entity_path_prefix:
            return f"{self.entity_path_prefix}/{entity_path}"
        return entity_path

    def log_static(self, recording: rr.RecordingStream) -> None:
        """Log the static visual components of the robot to Rerun."""
        for link in self.urdf.links:
            entity_path = self.link_entity_path(link.name)
            for i, visual in enumerate(link.visuals):
                visual_entity_path = f"{entity_path}/visual_{i}"
                self.log_visual(visual_entity_path, visual, recording=recording)

    def log_joint_configuration(self, joint_values: dict[str, float], recording: rr.RecordingStream) -> np.ndarray | None:
        """
        Log the robot's state using an ITERATIVE (non-recursive) approach.

        This performs forward kinematics to compute the pose of each link and logs
        it to Rerun. It also returns the final transform of the end-effector.
        """
        root_link_name = self.urdf.get_root()
        end_effector_transform = None

        # Stack for iterative traversal: (link_name, parent_world_transform)
        stack = [(root_link_name, np.identity(4))]

        while stack:
            link_name, parent_transform_mat = stack.pop()

            link = self.urdf.link_map[link_name]
            parent_joint = next((j for j in self.urdf.joints if j.child == link.name), None)

            if parent_joint is None:  # Root link
                link_transform_in_parent_frame = np.identity(4)
            else:
                static_transform = origin_to_matrix(parent_joint.origin)
                variable_transform = np.identity(4)
                if parent_joint.joint_type == "revolute":
                    angle = joint_values.get(parent_joint.name, 0.0)
                    axis = parent_joint.axis if parent_joint.axis else [1, 0, 0]
                    rotation = st.Rotation.from_rotvec(np.array(axis) * angle).as_matrix()
                    variable_transform[:3, :3] = rotation
                elif parent_joint.joint_type == 'prismatic':
                    distance = joint_values.get(parent_joint.name, 0.0)
                    axis = parent_joint.axis if parent_joint.axis else [1, 0, 0]
                    variable_transform[:3, 3] = np.array(axis) * distance
                link_transform_in_parent_frame = static_transform @ variable_transform

            world_transform_mat = parent_transform_mat @ link_transform_in_parent_frame

            # Log the transform for the current link
            entity_path = self.link_entity_path(link.name)
            translation = world_transform_mat[:3, 3]
            rotation_quat = st.Rotation.from_matrix(world_transform_mat[:3, :3]).as_quat()
            recording.log(entity_path, rr.Transform3D(translation=translation, quaternion=rotation_quat))

            # If this is the end-effector, store its transform
            if link.name == self.end_effector_name:
                end_effector_transform = world_transform_mat

            # Add children to the stack to continue traversal
            if link.name in self.urdf.child_map:
                for child_joint_name, child_link_name in self.urdf.child_map[link.name]:
                    stack.append((child_link_name, world_transform_mat))

        return end_effector_transform

    def log_visual(self, entity_path: str, visual: urdf_parser.Visual, recording: rr.RecordingStream) -> None:
        """Log a URDF visual to Rerun. This logs the mesh and its material as static data."""
        material = None
        if visual.material is not None:
            # Use globally defined material if the visual's material is just a name reference
            if visual.material.color is None and visual.material.texture is None:
                material = self.mat_name_to_mat.get(visual.material.name)
            else:
                material = visual.material

        # The visual's origin is a static transform relative to its parent link.
        transform = origin_to_rerun_transform(visual.origin)
        if transform is not None:
             recording.log(entity_path, transform, static=True)

        if isinstance(visual.geometry, urdf_parser.Mesh):
            resolved_path = self.root_filepath / resolve_ros_path(visual.geometry.filename)
            try:
                mesh_or_scene = trimesh.load_mesh(resolved_path, force='mesh')
            except Exception as e:
                recording.log("", rr.TextLog(f"Failed to load mesh '{resolved_path}': {e}", level=rr.LogLevel.WARN))
                return
        elif isinstance(visual.geometry, urdf_parser.Box):
            mesh_or_scene = trimesh.creation.box(extents=visual.geometry.size)
        elif isinstance(visual.geometry, urdf_parser.Cylinder):
            mesh_or_scene = trimesh.creation.cylinder(radius=visual.geometry.radius, height=visual.geometry.length)
        elif isinstance(visual.geometry, urdf_parser.Sphere):
            mesh_or_scene = trimesh.creation.icosphere(radius=visual.geometry.radius)
        else:
            recording.log("", rr.TextLog(f"Unsupported geometry type: {type(visual.geometry)}", level=rr.LogLevel.WARN))
            return

        mesh = mesh_or_scene if isinstance(mesh_or_scene, trimesh.Trimesh) else trimesh.util.concatenate(mesh_or_scene.dump())
        if visual.geometry.scale is not None:
            mesh.apply_scale(visual.geometry.scale)

        if material and not isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
            if material.color:
                mesh.visual = trimesh.visual.ColorVisuals()
                mesh.visual.vertex_colors = material.color.rgba
            elif material.texture:
                texture_path = self.root_filepath / resolve_ros_path(material.texture.filename)
                try:
                    mesh.visual = trimesh.visual.texture.TextureVisuals(image=Image.open(texture_path))
                except Exception as e:
                    recording.log("", rr.TextLog(f"Could not load texture '{texture_path}': {e}", level=rr.LogLevel.WARN))

        log_trimesh(entity_path, mesh, recording=recording)


def origin_to_rerun_transform(origin: urdf_parser.Origin | None) -> rr.Transform3D | None:
    """Convert a URDF origin to a Rerun transform."""
    if origin is None:
        return None
    translation = origin.xyz if origin.xyz is not None else [0, 0, 0]
    rotation = st.Rotation.from_euler("xyz", origin.rpy).as_quat() if origin.rpy is not None else [0, 0, 0, 1]
    return rr.Transform3D(translation=translation, quaternion=rotation)


def origin_to_matrix(origin: urdf_parser.Origin | None) -> np.ndarray:
    """Convert a URDF origin to a 4x4 numpy transform matrix."""
    if origin is None:
        return np.identity(4)
    translation = origin.xyz if origin.xyz is not None else [0, 0, 0]
    rotation_matrix = st.Rotation.from_euler("xyz", origin.rpy).as_matrix() if origin.rpy is not None else np.identity(3)
    mat = np.identity(4)
    mat[:3, :3] = rotation_matrix
    mat[:3, 3] = translation
    return mat


def log_trimesh(entity_path: str, mesh: trimesh.Trimesh, recording: rr.RecordingStream) -> None:
    """Logs a trimesh object to Rerun."""
    vertex_colors = albedo_texture = vertex_texcoords = None
    if isinstance(mesh.visual, trimesh.visual.color.ColorVisuals):
        vertex_colors = mesh.visual.vertex_colors
    elif isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
        if mesh.visual.uv is not None:
            vertex_texcoords = mesh.visual.uv
            vertex_texcoords[:, 1] = 1.0 - vertex_texcoords[:, 1]  # Flip V for Rerun's convention
        
        if hasattr(mesh.visual.material, "image") and mesh.visual.material.image is not None:
            albedo_texture = pil_image_to_albedo_texture(mesh.visual.material.image)
        elif hasattr(mesh.visual.material, "baseColorFactor") and mesh.visual.material.baseColorFactor is not None:
            vertex_colors = mesh.visual.material.baseColorFactor

    recording.log(
        entity_path,
        rr.Mesh3D(
            vertex_positions=mesh.vertices,
            triangle_indices=mesh.faces,
            vertex_normals=mesh.vertex_normals,
            vertex_colors=vertex_colors,
            albedo_texture=albedo_texture,
            vertex_texcoords=vertex_texcoords,
        ),
        static=True,  # The mesh geometry itself is static
    )


def pil_image_to_albedo_texture(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to a Rerun-compatible albedo texture."""
    albedo_texture = np.asarray(image)
    if albedo_texture.ndim == 2: # Grayscale
        albedo_texture = np.stack([albedo_texture] * 3, axis=-1)
    return albedo_texture[:, :, :3] # Keep only RGB, drop alpha if present


def main() -> None:
    parser = argparse.ArgumentParser(description="Example Rerun data-loader for URDF files.")
    parser.add_argument("filepath", type=str, help="Path to the URDF or XACRO file")
    args = parser.parse_args()

    app_id = f"urdf_{Path(args.filepath).stem}"
    rr.init("urdf_viwer_kuka_iiwa14", spawn=True)
    
    recording = rr.get_global_data_recording()

    prefix = Path(args.filepath).stem
    urdf_logger = URDFLogger(args.filepath, prefix)
    
    # Log static model definition once on a timeless timeline
    urdf_logger.log_static(recording=recording)

    movable_joints = [j.name for j in urdf_logger.urdf.joints if j.joint_type != 'fixed']
    joint_values = {name: 0.0 for name in movable_joints}
    print(f"Animating joints: {movable_joints}")
    if urdf_logger.end_effector_name:
        print(f"End-effector identified as: '{urdf_logger.end_effector_name}'")

    print("Logging animation to Rerun...")
    for i in range(720):
        recording.set_time_sequence("frame", i)

        # Update joint angles for animation
        for j, name in enumerate(movable_joints):
            joint_values[name] = math.sin(math.radians(i * (j * 0.5 + 1)) * 2) * 1.5

        # Log joint configuration and get the end-effector's pose
        ee_transform = urdf_logger.log_joint_configuration(joint_values, recording=recording)

        if ee_transform is not None:
            ee_position = ee_transform[:3, 3]
            
            # --- Log End-Effector Arrow Transform ---
            ee_entity_path = urdf_logger.link_entity_path(urdf_logger.end_effector_name)
            recording.log(
            f"{ee_entity_path}/frame",
            rr.Transform3D(clear=False, axis_length=0.1),
            )

            # --- Log End-Effector Trail ---
            urdf_logger.end_effector_trail.append(ee_position)
            if len(urdf_logger.end_effector_trail) > 1:
                recording.log(
                    f"{prefix}/end_effector_trail",
                    rr.LineStrips3D(
                        [np.array(urdf_logger.end_effector_trail)],
                        colors=[0, 255, 0] # Green trail
                    )
                )

        time.sleep(0.01)

    print(f"Finished logging. Rerun viewer is active at app_id='{app_id}'.")


if __name__ == "__main__":
    main()