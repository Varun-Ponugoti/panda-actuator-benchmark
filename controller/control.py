import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCENE_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "franka_emika_panda", "scene.xml")
ARM = 7
GRIP_OPEN = 255.0
GRIP_CLOSED = 0.0
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])
HOVER_HEIGHT = 0.12
GRASP_DEPTH = -0.005
LIFT_HEIGHT = 0.15
APPROACH_TIME = 2.0
DESCEND_TIME = 1.0
GRASP_TIME = 0.8
LIFT_TIME = 1.5

class IKSolver:

    def __init__(self, model, hand_id):

        self.model = model
        self.data = mujoco.MjData(model)
        self.hand_id = hand_id
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.lower_limits = model.jnt_range[:ARM, 0]
        self.upper_limits = model.jnt_range[:ARM, 1]


    def tcp(self, data):

        hand_pos = data.xpos[self.hand_id]
        hand_rot = data.xmat[self.hand_id].reshape(3, 3)
        return hand_pos + hand_rot @ TCP_OFFSET

    def solve(
        self,
        q_init,
        target_pos,
        target_quat,
        iterations=200,
        tolerance=1e-4,
        damping=1e-3
    ):

        model = self.model
        data = self.data
        hand_id = self.hand_id

        # Start from previous joint configuration
        data.qpos[:ARM] = q_init

        error_norm = float("inf")

        for _ in range(iterations):

            mujoco.mj_forward(model, data)
            current_pos = self.tcp(data)
            error_pos = target_pos - current_pos
            current_quat = data.xquat[hand_id].copy()
            neg_quat = np.zeros(4)
            quat_error = np.zeros(4)
            error_rot = np.zeros(3)

            mujoco.mju_negQuat(neg_quat, current_quat)

            mujoco.mju_mulQuat(
                quat_error,
                target_quat,
                neg_quat
            )

            if quat_error[0] < 0:
                quat_error = -quat_error

            mujoco.mju_quat2Vel(
                error_rot,
                quat_error,
                1.0
            )

            error = np.concatenate([
                error_pos,
                error_rot
            ])

            error_norm = np.linalg.norm(error)

            if error_norm < tolerance:
                break

            mujoco.mj_jac(
                model,
                data,
                self.jacp,
                self.jacr,
                current_pos,
                hand_id
            )

            # position and rotation Jacobians
            J = np.vstack([
                self.jacp[:, :ARM],
                self.jacr[:, :ARM]
            ])

            # Damped least-squares inverse
            dq = J.T @ np.linalg.solve(
                J @ J.T + damping**2 * np.eye(6),
                error
            )

            # Update joint positions while respecting limits
            data.qpos[:ARM] = np.clip(
                data.qpos[:ARM] + dq,
                self.lower_limits,
                self.upper_limits
            )

        return data.qpos[:ARM].copy(), error_norm

def min_jerk(s):        # trajectory for min jerk

    s = np.clip(s, 0.0, 1.0)

    return (
        10 * s**3
        - 15 * s**4
        + 6 * s**5
    )


CUBE_COLORS = {
    "blue":   [0.05, 0.25, 1.0, 1.0],
    "red":    [1.0, 0.05, 0.05, 1.0],
    "green":  [0.05, 0.8, 0.1, 1.0],
    "yellow": [1.0, 0.85, 0.0, 1.0],
}

TARGET_BODIES = {
    "blue": "blue_target",
    "red": "red_target",
    "green": "green_target",
    "yellow": "yellow_target",
}


def load_model(scene_path=SCENE_PATH):

    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)

    home_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "custom_home")
    if home_key < 0:
        raise ValueError("Keyframe 'custom_home' not found in scene.xml")

    return model, data


def reset_robot(model, data):

    home_key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "custom_home")
    mujoco.mj_resetDataKeyframe(model, data, home_key)
    mujoco.mj_forward(model, data)


def sample_cube_xy():
    while True:
        x = np.random.uniform(0.30, 0.62)
        y = np.random.uniform(-0.42, 0.42)
        r = np.hypot(x, y)
        if not (0.32 <= r <= 0.62):
            continue
        if 0.33 <= x <= 0.81 and -0.21 <= y <= 0.27:   # pad keep-out
            continue
        return x, y


def reset_cube(model, data):
    cube_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")

    color_name = np.random.choice(list(CUBE_COLORS.keys()))
    x, y = sample_cube_xy()
    z = 0.52

    joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    
    qpos_addr = model.jnt_qposadr[joint_id]
    data.qpos[qpos_addr:qpos_addr + 7] = [x, y, z, 1, 0, 0, 0]
    
    dof_addr = model.jnt_dofadr[joint_id]
    data.qvel[dof_addr:dof_addr + 6] = 0
    
    model.geom_rgba[cube_geom_id] = CUBE_COLORS[color_name]
    mujoco.mj_forward(model, data)

    return color_name


class PickPlaceController:

    def __init__(self, model, data, cube_color, verbose=True):

        hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODIES[cube_color])

        if target_id < 0:
            raise ValueError("Could not find target body.")

        if hand_id < 0 or cube_id < 0:
            raise ValueError("Could not find Panda hand or cube body.")

        self.ik = IKSolver(model, hand_id)
        initial_q = data.qpos[:ARM].copy()
        home_tcp = self.ik.tcp(data).copy()
        self.down_quat = data.xquat[hand_id].copy()
        cube_pos = data.xpos[cube_id].copy()
        target_pos = data.xpos[target_id].copy()

        hover_pos = cube_pos + np.array([0.0, 0.0, HOVER_HEIGHT])
        grasp_pos = cube_pos + np.array([0.0, 0.0, GRASP_DEPTH])
        lift_pos = cube_pos + np.array([0.0, 0.0, LIFT_HEIGHT])
        place_cube_pos = target_pos + np.array([0.0, 0.0, 0.022])

        tcp_to_cube_offset = grasp_pos - cube_pos
        place_pos = place_cube_pos + tcp_to_cube_offset

        target_hover_pos = place_pos + np.array([0.0, 0.0, 0.18])
        safe_lift_pos = lift_pos + np.array([0.0, 0.0, 0.10])

        if verbose:
            print("Cube position:", cube_pos)
            print("Home TCP:", home_tcp)
            print("Hover position:", hover_pos)
            print("Grasp position:", grasp_pos)
            print("Lift position:", lift_pos)

        self.plan = [
            ("Approach", home_tcp, hover_pos, APPROACH_TIME, GRIP_OPEN),
            ("Descend", hover_pos, grasp_pos, DESCEND_TIME, GRIP_OPEN),
            ("Grasp", grasp_pos, grasp_pos, GRASP_TIME, GRIP_CLOSED),
            ("Lift", grasp_pos, lift_pos, LIFT_TIME, GRIP_CLOSED),
            ("Raise for clearance", lift_pos, safe_lift_pos, 0.8, GRIP_CLOSED),
            ("Move above target", safe_lift_pos, target_hover_pos, 2.0, GRIP_CLOSED),
            ("Lower into target", target_hover_pos, place_pos, 1.5, GRIP_CLOSED),
            ("Release", place_pos, place_pos, 0.8, GRIP_OPEN),
            ("Retreat", place_pos, target_hover_pos, 1.0, GRIP_OPEN),
        ]

        q_check = initial_q.copy()

        for name, start, end, duration, grip in self.plan:

            q_check, error = self.ik.solve(q_check, end, self.down_quat, iterations=300)
            if error > 1e-2:
                print(
                    f"WARNING: {name} waypoint may be unreachable."
                )

        # Start joint command from actual simulation state
        self.q_cmd = data.qpos[:ARM].copy()

        self.segment = 0
        self.segment_start = data.time
        self.verbose = verbose

        # exposed for data recording
        self.phase_names = [p[0] for p in self.plan] + ["Hold"]
        self.phase = 0
        self.tcp_target = home_tcp.copy()

    @property
    def done(self):
        return self.segment >= len(self.plan)

    def step(self, data):
        
        if self.segment < len(self.plan):

            name, start, end, duration, grip = self.plan[self.segment]
            u = (data.time - self.segment_start) / duration

            s = min_jerk(u)

            target_pos = start + s * (end - start)
            self.phase = self.segment
            self.tcp_target = target_pos.copy()

            self.q_cmd, error = self.ik.solve(
                self.q_cmd,
                target_pos,
                self.down_quat
            )

            data.ctrl[:ARM] = self.q_cmd
            data.ctrl[ARM] = grip

            if u >= 1.0:

                self.segment += 1
                self.segment_start = data.time

                if self.segment >= len(self.plan) and self.verbose:
                    print("\nPick-and-lift sequence completed.")

        else:

            self.phase = len(self.plan)
            data.ctrl[:ARM] = self.q_cmd
            data.ctrl[ARM] = GRIP_CLOSED

        return self.done


def main():

    model, data = load_model()
    reset_robot(model, data)

    cube_color = reset_cube(model, data)

    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    print("Selected cube:", cube_color)
    print("Cube position:", data.xpos[cube_id].copy())

    controller = PickPlaceController(model, data, cube_color)

    print("\nStarting pick-and-lift sequence...")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():

            step_start = time.time()

            controller.step(data)

            mujoco.mj_step(model, data)

            viewer.sync()
            elapsed = time.time() - step_start

            remaining = model.opt.timestep - elapsed

            if remaining > 0:
                time.sleep(remaining)


if __name__ == "__main__":
    main()