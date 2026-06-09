import numpy as np


class CoordinateConverter:
    """
    A pure mathematical utility class that handles 3D spatial transformations
    for Hex-Piderix. None of these functions change robot state; they simply
    receive raw vectors and return transformed vectors.
    """

    # ==========================================
    #   WORLD (GLOBAL) <--> ROBOT (THORAX CENTER)
    # ==========================================

    @staticmethod
    def global_to_robot(p_global, body_pos, body_rot_matrix):
        """
        Transforms a point from the global world frame to the center of the robot frame.
        Formula: P_robot = R_body^T * (P_global - Position_body)
        """
        p_translated = p_global - body_pos
        return body_rot_matrix.T @ p_translated

    @staticmethod
    def robot_to_global(p_robot, body_pos, body_rot_matrix):
        """
        Transforms a point from the center of the robot frame back to the global world frame.
        Formula: P_global = R_body * P_robot + Position_body
        """
        return body_rot_matrix @ p_robot + body_pos

    # ==========================================
    #   ROBOT (THORAX CENTER) <--> LEG FRAME
    # ==========================================

    @staticmethod
    def robot_to_leg(p_robot, body_radius, leg_mount_angle):
        """
        Transforms a point from the robot center to an individual leg's hip origin,
        aligned outward with that leg's specific mounting direction.
        """
        # 1. Structural translation to the specific hip attachment node
        hip_offset_robot = np.array(
            [
                body_radius * np.cos(leg_mount_angle),
                body_radius * np.sin(leg_mount_angle),
                0.0,
            ]
        )
        p_relative_to_hip = p_robot - hip_offset_robot

        # 2. Twist the space around Z so the leg's local X-axis points straight out
        R_leg_alignment = np.array(
            [
                [np.cos(leg_mount_angle), np.sin(leg_mount_angle), 0],
                [-np.sin(leg_mount_angle), np.cos(leg_mount_angle), 0],
                [0, 0, 1],
            ]
        )

        return R_leg_alignment @ p_relative_to_hip

    @staticmethod
    def leg_to_robot(p_leg, body_radius, leg_mount_angle):
        """
        Transforms a point from an individual leg's hip origin back to the
        robot center frame.
        """
        # 1. Reverse the mounting twist angle using matrix transposition (inverse)
        R_leg_alignment = np.array(
            [
                [np.cos(leg_mount_angle), np.sin(leg_mount_angle), 0],
                [-np.sin(leg_mount_angle), np.cos(leg_mount_angle), 0],
                [0, 0, 1],
            ]
        )
        p_relative_to_hip = R_leg_alignment.T @ p_leg

        # 2. Re-add the structural hip radius distance offset
        hip_offset_robot = np.array(
            [
                body_radius * np.cos(leg_mount_angle),
                body_radius * np.sin(leg_mount_angle),
                0.0,
            ]
        )
        return p_relative_to_hip + hip_offset_robot

    # ==========================================
    #   WORLD (GLOBAL) <--> LEG FRAME (THE CHAINS)
    # ==========================================

    @classmethod
    def global_to_leg(
        cls, p_global, body_pos, body_rot_matrix, body_radius, leg_mount_angle
    ):
        """
        Directly down-maps an absolute global coordinate target to a local vector
        ready for Leg Inverse Kinematics.
        """
        p_robot = cls.global_to_robot(p_global, body_pos, body_rot_matrix)
        p_leg = cls.robot_to_leg(p_robot, body_radius, leg_mount_angle)
        return p_leg

    @classmethod
    def leg_to_global(
        cls, p_leg, body_pos, body_rot_matrix, body_radius, leg_mount_angle
    ):
        """
        Directly up-maps a local joint position (like from Forward Kinematics)
        all the way back into the global room coordinates for 3D plotting.
        """
        p_robot = cls.leg_to_robot(p_leg, body_radius, leg_mount_angle)
        p_global = cls.robot_to_global(p_robot, body_pos, body_rot_matrix)
        return p_global
