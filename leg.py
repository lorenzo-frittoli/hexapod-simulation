import numpy as np
import matplotlib.pyplot as plt


class Leg:
    def __init__(self, d1, d2, d3, leg_id=1):
        """
        Initializes a single leg of the Hex-Piderix robot.

        Parameters:
        - d1: Length of the Coxa (hip)
        - d2: Length of the Femur (thigh)
        - d3: Length of the Tibia (shin)
        - leg_id: Numeric identifier for the leg (1 to 6)
        """
        self.d1 = d1
        self.d2 = d2
        self.d3 = d3
        self.leg_id = leg_id

        # Internal state to hold current joint angles (in radians)
        self.q1 = 0.0
        self.q2 = 0.0
        self.q3 = 0.0

        # Internal state to hold calculated joint positions in 3D space
        self.p0 = np.array([0.0, 0.0, 0.0])  # Thorax mount/origin
        self.p1 = np.array([0.0, 0.0, 0.0])  # End of coxa
        self.p2 = np.array([0.0, 0.0, 0.0])  # End of femur (knee)
        self.p3 = np.array([0.0, 0.0, 0.0])  # End of tibia (foot tip)

    def set_joint_angles(self, q1, q2, q3):
        """Updates the current joint angles (expects radians)."""
        self.q1 = q1
        self.q2 = q2
        self.q3 = q3
        # Automatically update positions whenever angles change
        self.forward_kinematics()

    def forward_kinematics(self):
        """
        Computes the 3D positions of the leg segments based on current angles.
        Updates internal position attributes.
        """
        # Joint 0: The Hip Base (Origin of this leg frame)
        self.p0 = np.array([0.0, 0.0, 0.0])

        # Joint 1: End of Coxa link (moves out by d1 along q1 direction)
        self.p1 = np.array([self.d1 * np.cos(self.q1), self.d1 * np.sin(self.q1), 0.0])

        # Joint 2: Knee (End of Femur link)
        self.p2 = np.array(
            [
                (self.d1 + self.d2 * np.cos(self.q2)) * np.cos(self.q1),
                (self.d1 + self.d2 * np.cos(self.q2)) * np.sin(self.q1),
                self.d2 * np.sin(self.q2),
            ]
        )

        # Joint 3: Suction Cup Tip (End of Tibia link)
        # Note the compound angle (q2 + q3) relative to the horizon
        self.p3 = np.array(
            [
                (
                    self.d1
                    + self.d2 * np.cos(self.q2)
                    + self.d3 * np.cos(self.q2 + self.q3)
                )
                * np.cos(self.q1),
                (
                    self.d1
                    + self.d2 * np.cos(self.q2)
                    + self.d3 * np.cos(self.q2 + self.q3)
                )
                * np.sin(self.q1),
                self.d2 * np.sin(self.q2) + self.d3 * np.sin(self.q2 + self.q3),
            ]
        )

        return self.p3

    def inverse_kinematics(self, pos):
        """
        Calculates required q1, q2, q3 based on Eq 12 and 13.
        Updates internal angles and triggers forward_kinematics().
        """
        target_x, target_y, target_z = pos
        # Step 1: Compute q1 using Eq 12 (Crucial: Y goes first in atan2!)
        computed_q1 = np.arctan2(target_y, target_x)

        # Horizontal reach baseline
        r_horizontal = np.sqrt(target_x**2 + target_y**2) - self.d1

        # Step 2: Set up a, b, c variables using target positions and link offsets
        a = 2 * self.d2 * r_horizontal
        b = 2 * target_z * self.d2

        # Note the minus sign for d3^2 matching the paper text
        c = (r_horizontal**2) + (target_z**2) + (self.d2**2) - (self.d3**2)

        # Step 3: Compute q2 from Eq 13 (Using '+' for spider-like knee-up configuration)
        # Form: atan2(numerator, denominator) -> atan2(c, sqrt(a^2 + b^2 - c^2))
        detector = a**2 + b**2 - c**2
        if detector < 0:
            raise ValueError("Target coordinate is out of physical leg reach!")

        computed_q2 = np.arctan2(c, -np.sqrt(detector)) - np.arctan2(a, b)

        # Step 4: Compute q3 from the paper's final cosine equation
        numerator_q3 = (r_horizontal**2) + (target_z**2) - (self.d2**2) - (self.d3**2)
        denominator_q3 = 2 * self.d2 * self.d3

        # Prevent clipping errors if float math hits 1.0000001
        cos_q3 = np.clip(numerator_q3 / denominator_q3, -1.0, 1.0)
        computed_q3 = np.arccos(cos_q3)

        # NOTE: Because q3 folds backwards relative to the femur, you may need to
        # invert its sign depending on your specific joint orientation mapping:
        computed_q3 = -computed_q3

        # Step 5: set computed joints
        self.set_joint_angles(computed_q1, computed_q2, computed_q3)

    def get_local_timestep_point(
        self,
        initial_position_leg,
        final_position_leg,
        pos_idx,
        total_positions,
        step_height=1.5,
    ):
        """
        Calculates the target position in the local leg frame for a given timestep.
        Linearly interpolates X and Y between start and final, while arching Z.
        """
        # 1. Progress ratio safely moving strictly from 0.0 to 1.0
        t = pos_idx / (total_positions - 1)

        # 2. Linear interpolation for X and Y travel paths
        current_x = (
            initial_position_leg[0]
            + (final_position_leg[0] - initial_position_leg[0]) * t
        )
        current_y = (
            initial_position_leg[1]
            + (final_position_leg[1] - initial_position_leg[1]) * t
        )

        # 3. Parabolic curve for Z height clearance
        # Form: 4 * height * t * (1 - t) creates a neat arc peaking at t = 0.5
        height_offset = 4 * step_height * t * (1 - t)

        # We start at the initial Z height (ground) and add the upward arc offset
        current_z = initial_position_leg[2] + height_offset

        return np.array([current_x, current_y, current_z])

    def get_local_joint_positions(self):
        """
        Computes forward kinematics purely in the leg's local coordinate frame.

        Returns:
        - A list of four 3D NumPy arrays representing the nodes:
          [Hip, Coxa_End, Knee, Foot_Tip]
        """
        # Joint 0: The Hip Base Origin (Where it connects to the chassis)
        p0_loc = np.array([0.0, 0.0, 0.0])

        # Joint 1: End of Coxa link (moves out by d1 along q1 direction)
        p1_loc = np.array([self.d1 * np.cos(self.q1), self.d1 * np.sin(self.q1), 0.0])

        # Joint 2: Knee (End of Femur link)
        p2_loc = np.array(
            [
                (self.d1 + self.d2 * np.cos(self.q2)) * np.cos(self.q1),
                (self.d1 + self.d2 * np.cos(self.q2)) * np.sin(self.q1),
                self.d2 * np.sin(self.q2),
            ]
        )

        # Joint 3: Suction Cup Tip (End of Tibia link)
        # Note the compound angle (q2 + q3) relative to the local horizon
        p3_loc = np.array(
            [
                (
                    self.d1
                    + self.d2 * np.cos(self.q2)
                    + self.d3 * np.cos(self.q2 + self.q3)
                )
                * np.cos(self.q1),
                (
                    self.d1
                    + self.d2 * np.cos(self.q2)
                    + self.d3 * np.cos(self.q2 + self.q3)
                )
                * np.sin(self.q1),
                self.d2 * np.sin(self.q2) + self.d3 * np.sin(self.q2 + self.q3),
            ]
        )

        return [p0_loc, p1_loc, p2_loc, p3_loc]
