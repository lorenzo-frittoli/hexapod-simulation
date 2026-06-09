import time
import numpy as np
import matplotlib.pyplot as plt

from leg import Leg
from coordinate_converter import CoordinateConverter


class Robot:
    def __init__(self, body_radius) -> None:
        self.body_radius = body_radius

        self.body_pos = np.array([0.0, 0.0, 0.0])
        self.body_rot = np.eye(3)

        # Init 6 legs in a hex shape
        self.legs = [Leg(d1=1.5, d2=4.0, d3=5.0, leg_id=i) for i in range(6)]
        self.leg_mount_angles = np.radians([30, 90, 150, 210, 270, 330])
        self.leg_target_positions_global = [np.zeros(3) for _ in range(6)]

        self.initialize_world_stance()

    def initialize_world_stance(self) -> None:
        # Init legs at ground level
        for i in range(6):
            angle = self.leg_mount_angles[i]
            p_robot = [
                (self.body_radius + 5.5) * np.cos(angle),
                (self.body_radius + 5.5) * np.sin(angle),
                -6.0,
            ]
            self.leg_target_positions_global[i] = self.robot_to_global(p_robot)
            self.move_ith_leg_to_robot(i, p_robot)

    def robot_to_ith_leg(self, i: int, p_robot: np.ndarray) -> np.ndarray:
        """Converts robot frame of reference to leg frame of reference"""
        # Protect against out-of-bounds indexing
        if not (0 <= i < len(self.legs)):
            raise IndexError(f"Leg index {i} is out of bounds for a 6-legged robot.")

        return CoordinateConverter.robot_to_leg(
            p_robot=p_robot,
            body_radius=self.body_radius,
            leg_mount_angle=self.leg_mount_angles[i],
        )

    def ith_leg_to_global(self, i: int, p_leg: np.ndarray) -> np.ndarray:
        if not (0 <= i < len(self.legs)):
            raise IndexError(f"Leg index {i} is out of bounds for Hex-Piderix.")

        # Utilizing the classmethod chain we built in the CoordinateConverter matrix engine
        return CoordinateConverter.leg_to_global(
            p_leg=p_leg,
            body_pos=self.body_pos,
            body_rot_matrix=self.body_rot,
            body_radius=self.body_radius,
            leg_mount_angle=self.leg_mount_angles[i],
        )

    def robot_to_global(self, p_robot: np.ndarray) -> np.ndarray:
        """Converts robot frame of reference to global of reference"""
        # Protect against out-of-bounds indexing
        return CoordinateConverter.robot_to_global(
            p_robot=p_robot,
            body_pos=self.body_pos,
            body_rot_matrix=self.body_rot,
        )

    def global_to_ith_leg(self, i, p_global):
        """Convert global position to a position in the i-th leg's frame of reference"""
        return CoordinateConverter.global_to_leg(
            p_global,
            self.body_pos,
            self.body_rot,
            self.body_radius,
            self.leg_mount_angles[i],
        )

    def move_ith_leg_to_global(self, i, p_global) -> None:
        """Move i-th leg to pos"""
        p_leg = self.global_to_ith_leg(i, p_global)
        self.legs[i].inverse_kinematics(p_leg)

    def move_ith_leg_to_robot(self, i, p_robot) -> None:
        """Move i-th leg to pos"""
        p_leg = self.robot_to_ith_leg(i, p_robot)
        self.legs[i].inverse_kinematics(p_leg)

    def take_step_forward(self, step_distance, step_time, ax) -> None:
        number_of_positions = 10

        # =======================================================
        # PHASE 1: Group A swings, Group B stands
        # =======================================================
        for pos_idx in range(number_of_positions):
            self.body_pos[0] += 0.5 * step_distance / number_of_positions

            for idx in [0, 2, 4]:
                initial_p_global = self.leg_target_positions_global[idx]
                final_p_global = initial_p_global + np.array([step_distance, 0.0, 0.0])
                initial_p_leg = self.global_to_ith_leg(idx, initial_p_global)
                final_p_leg = self.global_to_ith_leg(idx, final_p_global)
                p_leg = self.legs[idx].get_local_timestep_point(
                    initial_p_leg,
                    final_p_leg,
                    pos_idx,
                    number_of_positions,
                )
                self.legs[idx].inverse_kinematics(p_leg)

            for idx in [1, 3, 5]:
                p_global = self.leg_target_positions_global[idx]
                self.move_ith_leg_to_global(idx, p_global)

            self.render(ax, pos_idx, number_of_positions, step_time)

        # ─── CRITICAL HANDSHAKE 1: LOCK GROUP A TO THEIR LANDING SPOTS ───
        for idx in [0, 2, 4]:
            # 1. Grab where the foot is locally right now at touchdown
            p_leg_current = self.legs[idx].get_local_joint_positions()[3]
            # 2. Map it up to absolute global room coordinates
            p_global_landing = self.ith_leg_to_global(idx, p_leg_current)
            # 3. Save it! Group A will now stand still right here during Phase 2
            self.leg_target_positions_global[idx] = p_global_landing

        # =======================================================
        # PHASE 2: Group B swings, Group A stands
        # =======================================================
        # (This block you wrote to capture Group B's starting footprint is perfect!)
        initial_positions_leg = [
            self.legs[i].get_local_joint_positions()[3] for i in range(6)
        ]
        for idx in [1, 3, 5]:
            p_leg = self.legs[idx].get_local_joint_positions()[
                3
            ]  # Cleaned up to use your new method
            p_global = self.ith_leg_to_global(idx, p_leg)
            self.leg_target_positions_global[idx] = p_global

        for pos_idx in range(number_of_positions):
            self.body_pos[0] += 0.5 * step_distance / number_of_positions

            for idx in [1, 3, 5]:
                initial_p_global = self.leg_target_positions_global[idx]
                final_p_global = initial_p_global + np.array([step_distance, 0.0, 0.0])
                initial_p_leg = self.global_to_ith_leg(idx, initial_p_global)
                final_p_leg = self.global_to_ith_leg(idx, final_p_global)
                p_leg = self.legs[idx].get_local_timestep_point(
                    initial_p_leg,
                    final_p_leg,
                    pos_idx,
                    number_of_positions,
                )
                self.legs[idx].inverse_kinematics(p_leg)

            for idx in [0, 2, 4]:
                # Now Group A smoothly tracks their fresh landing coordinates!
                p_global = self.leg_target_positions_global[idx]
                self.move_ith_leg_to_global(idx, p_global)

            self.render(ax, pos_idx, number_of_positions, step_time)

        # ─── CRITICAL HANDSHAKE 2: LOCK GROUP B TO THEIR LANDING SPOTS ───
        # Ensures that if you press 'r' or chain another step, Group B doesn't teleport either!
        for idx in [1, 3, 5]:
            p_leg_current = self.legs[idx].get_local_joint_positions()[3]
            p_global_landing = self.ith_leg_to_global(idx, p_leg_current)
            self.leg_target_positions_global[idx] = p_global_landing

    def render(self, ax, pos_idx: int, total_positions: int, step_time: float) -> None:
        """
        Handles the full Matplotlib lifecycle for a single animation frame:
        Clearing the canvas, drawing the skeleton, centering the camera, and pacing the speed.
        """
        import matplotlib.pyplot as plt

        # 1. Clear the canvas so the previous frame's lines vanish
        ax.clear()

        # 2. Call your already present plot_3d method to draw the chassis and links
        self.plot_3d(ax)

        # 3. Apply persistent environment labels and text properties
        ax.set_xlabel("X Global Space")
        ax.set_ylabel("Y Global Space")
        ax.set_zlabel("Z Global Space")
        ax.set_title(f"Hex-Piderix Stride Progress: {pos_idx + 1} / {total_positions}")

        # 4. Floating Isotropic View: Keep the camera centered on the moving body
        center_x = self.body_pos[0]
        ax.set_xlim([center_x - 12, center_x + 12])
        ax.set_ylim([-12, 12])
        ax.set_zlim([-10, 10])

        # 5. Maintain the chart legend without duplication
        ax.legend(loc="upper left")

        # 6. Force the live graphical canvas window thread to paint and hold the frame
        plt.pause(step_time / total_positions)

    def plot_3d(self, ax) -> None:
        """
        Renders the entire robot by pulling local leg frames and up-mapping
        them to global coordinates in real-time.
        """
        hip_vertices_x = []
        hip_vertices_y = []
        hip_vertices_z = []

        # Iterate through every leg appendage
        for i, leg in enumerate(self.legs):
            mount_angle = self.leg_mount_angles[i]

            # 1. Grab the local 3D nodes from the leg's internal forward kinematics
            local_joints = leg.get_local_joint_positions()

            # 2. Map every single joint node from local space up to global room space
            global_joints = []
            for p_local in local_joints:
                p_global = CoordinateConverter.leg_to_global(
                    p_leg=p_local,
                    body_pos=self.body_pos,
                    body_rot_matrix=self.body_rot,
                    body_radius=self.body_radius,
                    leg_mount_angle=mount_angle,
                )
                global_joints.append(p_global)

            # 3. Extract coordinates for plotting this specific leg skeleton
            leg_x = [pt[0] for pt in global_joints]
            leg_y = [pt[1] for pt in global_joints]
            leg_z = [pt[2] for pt in global_joints]

            # Draw the leg lines
            ax.plot(leg_x, leg_y, leg_z, "-o", linewidth=3, markersize=4)
            # Highlight the suction cup tip in green
            ax.scatter(leg_x[-1], leg_y[-1], leg_z[-1], color="green", s=30)

            # Save the global hip position (joint 0) to draw the chassis hexagon loop later
            hip_vertices_x.append(leg_x[0])
            hip_vertices_y.append(leg_y[0])
            hip_vertices_z.append(leg_z[0])

        # Close the loop of the hexagon chassis back to Leg 0
        hip_vertices_x.append(hip_vertices_x[0])
        hip_vertices_y.append(hip_vertices_y[0])
        hip_vertices_z.append(hip_vertices_z[0])

        # Draw the main thorax platform lines (Chassis)
        ax.plot(
            hip_vertices_x,
            hip_vertices_y,
            hip_vertices_z,
            "-k",
            linewidth=4,
            label="Thorax Chassis",
        )
