"""Geometry utilities: coordinate transforms, rotation helpers."""

import numpy as np


def rotation_matrix_from_yaw(yaw):
    """Create a 3x3 rotation matrix from a yaw angle (rotation around z-axis).

    Args:
        yaw: Yaw angle in radians

    Returns:
        3x3 numpy rotation matrix
    """
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([
        [c, -s, 0.0],
        [s,  c, 0.0],
        [0.0, 0.0, 1.0],
    ])


def yaw_from_rotation_matrix(R):
    """Extract yaw angle from a 3x3 rotation matrix.

    Args:
        R: 3x3 rotation matrix

    Returns:
        Yaw angle in radians
    """
    return np.arctan2(R[1, 0], R[0, 0])


def transform_points_to_ego(points, ego_position, ego_rotation):
    """Transform world-frame points to ego (robot) frame.

    Args:
        points: (N, 3) world-frame coordinates
        ego_position: (3,) ego position in world frame
        ego_rotation: (3, 3) ego rotation matrix (world-to-ego)

    Returns:
        (N, 3) points in ego frame
    """
    R_inv = ego_rotation.T
    return (points - ego_position) @ R_inv.T
