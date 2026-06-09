import numpy as np
import matplotlib.pyplot as plt

# --- HELPER OR DEPENDENCY IMPORTS ---
# Make sure your separate files are named exactly like this, or keep them above:
from coordinate_converter import CoordinateConverter
from leg import Leg
from robot import Robot

# --- CONFIGURATION CONSTANTS ---
STRIDE_LENGTH = 2.0
DURATION_PER_STEP = 1.2
TOTAL_STEPS = 10

BODY_RADIUS = 4.0


def run_walking_sequence(robot_instance, axes_object):
    """Resets the robot posture parameters and executes the step sequence."""
    print("\nResetting robot to initial starting positions...")

    # Safely reset the parameters on the existing robot reference
    robot_instance.body_pos = np.array([0.0, 0.0, 0.0])
    robot_instance.body_rot = np.eye(3)
    robot_instance.initialize_world_stance()

    # Fire initial frame paint refresh to draw the starting layout state
    robot_instance.render(axes_object, pos_idx=0, total_positions=10, step_time=1.0)
    print("Initial stance reloaded successfully.")

    # Master Sequential Walking Thread Execution loop
    print("Starting Walking Sequence...")
    try:
        for step_idx in range(TOTAL_STEPS):
            print(f"Executing Step Phase {step_idx + 1} of {TOTAL_STEPS}...")

            robot_instance.take_step_forward(
                step_distance=STRIDE_LENGTH, step_time=DURATION_PER_STEP, ax=axes_object
            )

        print("Walking sequence finished! Press 'r' to restart, or 'c' to close.")

    except ValueError as e:
        print(f"\n[Inverse Kinematics Limit Triggered]: {e}")


def on_key_press(event, robot_instance, axes_object, figure_object):
    """Listens for specific keyboard shortcut inputs inside the window frame."""
    # RESTART command
    if event.key in ["r", "R"]:
        run_walking_sequence(robot_instance, axes_object)

    # CLOSE command
    elif event.key in ["c", "C"]:
        print("\nClosing animation window...")
        plt.close(figure_object)


if __name__ == "__main__":
    # Activate Matplotlib real-time interactive plotting thread engine
    plt.ion()

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Instantiate your Robot class
    hexpiderix = Robot(body_radius=BODY_RADIUS)

    # --- INTERACTIVE EVENT BINDING LINK ---
    # We now pass 'fig' into the lambda function so the key press can shut it down
    fig.canvas.mpl_connect(
        "key_press_event", lambda event: on_key_press(event, hexpiderix, ax, fig)
    )

    # Automatically trigger the first simulation run right when the window opens
    run_walking_sequence(hexpiderix, ax)

    # Hold the graphical window loop interface open
    plt.ioff()
    print("\n--- CONTROLS ---")
    print("Click on the plot window and press:")
    print("  'r' -> RESTART the stride sequence.")
    print("  'c' -> CLOSE the window programmatically.")
    plt.show()
