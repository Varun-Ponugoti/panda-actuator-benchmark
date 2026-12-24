import os
import sys
import csv
import json
import time
import argparse
import numpy as np
import mujoco
import mujoco.viewer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from controller.control import (
    load_model,
    reset_robot,
    reset_cube,
    PickPlaceController,
    TARGET_BODIES,
    ARM,
)
import plot

SETTLE_TIME = 0.5       # sim seconds to wait after the plan ends before checking success
TRIAL_TIMEOUT = 20.0    # sim seconds; a trial that hasn't succeeded by then is marked failed
PAD_HALF_SIZE = 0.08    # matches target_pad geom size in scene.xml
MAX_CUBE_Z = 0.54       # cube must be resting on the pad, not held or stuck in the air

# Franka Emika Panda joint velocity limits (these values are taken from real panda datasheet)
VEL_LIMITS = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])

# phases where the cube is held by the gripper (used for slip detection)
CARRY_PHASES = ["Lift", "Raise for clearance", "Move above target", "Lower into target"]

DATA_ROOT = os.path.join(ROOT, "data")
PLOT_ROOT = os.path.join(ROOT, "analysis")

def next_run_name(prefix="baseline_"):

    highest = 0
    for root in (DATA_ROOT, PLOT_ROOT):
        if not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            num = name[len(prefix):]
            if name.startswith(prefix) and num.isdigit():
                highest = max(highest, int(num))

    return f"{prefix}{highest + 1:03d}"


# Actuator and joint parameters of the model as used in this run
def model_metadata(model, args):

    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")

    return {
        "condition": "baseline",
        "trials": args.trials,
        "seed": args.seed,
        "timestep": model.opt.timestep,
        "integrator": int(model.opt.integrator),
        "kp": model.actuator_gainprm[:ARM, 0].tolist(),
        "kv": (-model.actuator_biasprm[:ARM, 2]).tolist(),
        "force_limit": model.actuator_forcerange[:ARM, 1].tolist(),
        "gripper_force_limit": model.actuator_forcerange[ARM, 1].item(),
        "joint_damping": model.dof_damping[:ARM].tolist(),
        "joint_armature": model.dof_armature[:ARM].tolist(),
        "joint_frictionloss": model.dof_frictionloss[:ARM].tolist(),
        "joint_range": model.jnt_range[:ARM].tolist(),
        "vel_limit": VEL_LIMITS.tolist(),
        "cube_mass": model.body_mass[cube_id].item(),
        "pad_half_size": PAD_HALF_SIZE,
        "spawn_region": {"x": [0.30, 0.62], "y": [-0.42, 0.42], "r": [0.32, 0.62],
                         "pad_keepout": {"x": [0.33, 0.81], "y": [-0.21, 0.27]}},
        "targets": {c: None for c in TARGET_BODIES},
    }

# stores per timestep signals of one trial
class TrialRecorder:

    def __init__(self, model):

        self.model = model
        self.kp = model.actuator_gainprm[:ARM, 0].copy()
        self.kv = -model.actuator_biasprm[:ARM, 2].copy()
        self.force_limit = model.actuator_forcerange[:ARM, 1].copy()
        self.cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.log = {k: [] for k in [
            "t", "phase", "q_cmd", "q", "qd", "qdd", "tau", "at_limit", "tau_kp", "tau_kv",
            "tau_passive", "tau_bias", "power", "grip_cmd", "grip_pos", "grip_force",
            "tcp", "tcp_target", "cube_pos",
        ]}

    def record(self, data, controller):

        q_cmd = data.ctrl[:ARM].copy()
        q = data.qpos[:ARM].copy()
        qd = data.qvel[:ARM].copy()
        tau = data.actuator_force[:ARM].copy()

        L = self.log
        L["t"].append(data.time)
        L["phase"].append(controller.phase)
        L["q_cmd"].append(q_cmd)
        L["q"].append(q)
        L["qd"].append(qd)
        L["qdd"].append(data.qacc[:ARM].copy())
        L["tau"].append(tau)
        L["at_limit"].append(np.abs(tau) >= self.force_limit - 1e-6)
        L["tau_kp"].append(self.kp * (q_cmd - q))
        L["tau_kv"].append(-self.kv * qd)
        L["tau_passive"].append(data.qfrc_passive[:ARM].copy())
        L["tau_bias"].append(data.qfrc_bias[:ARM].copy())
        L["power"].append(tau * qd)
        L["grip_cmd"].append(data.ctrl[ARM])
        L["grip_pos"].append(data.qpos[ARM:ARM + 2].copy())
        L["grip_force"].append(data.actuator_force[ARM])
        L["tcp"].append(controller.ik.tcp(data).copy())
        L["tcp_target"].append(controller.tcp_target.copy())
        L["cube_pos"].append(data.xpos[self.cube_id].copy())

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.log.items()}


def cube_on_target(model, data, cube_color):

    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "cube")
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODIES[cube_color])

    cube_pos = data.xpos[cube_id]
    target_pos = data.xpos[target_id]

    in_xy = np.all(np.abs(cube_pos[:2] - target_pos[:2]) <= PAD_HALF_SIZE)
    on_surface = cube_pos[2] <= MAX_CUBE_Z

    return bool(in_xy and on_surface)


def run_trial(model, data, viewer=None):
    
    reset_robot(model, data)
    cube_color = reset_cube(model, data)

    controller = PickPlaceController(model, data, cube_color, verbose=False)
    recorder = TrialRecorder(model)
    done_time = None

    while data.time < TRIAL_TIMEOUT:

        if viewer is not None and not viewer.is_running():
            return None, cube_color, data.time, recorder, controller

        step_start = time.time()

        if controller.step(data) and done_time is None:
            done_time = data.time

        # compute forces/accelerations for the current state and command, then record
        mujoco.mj_forward(model, data)
        recorder.record(data, controller)

        mujoco.mj_step(model, data)

        if viewer is not None:
            viewer.sync()
            remaining = model.opt.timestep - (time.time() - step_start)
            if remaining > 0:
                time.sleep(remaining)

        if done_time is not None and data.time - done_time >= SETTLE_TIME:
            return cube_on_target(model, data, cube_color), cube_color, data.time, recorder, controller

    return False, cube_color, data.time, recorder, controller


def trial_metrics(trial, success, cube_color, model, data, log, controller):

    dt = model.opt.timestep
    target_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TARGET_BODIES[cube_color])
    pad = data.xpos[target_id]
    force_limit = model.actuator_forcerange[:ARM, 1]

    err = log["q_cmd"] - log["q"]
    tau = log["tau"]
    qd = log["qd"]

    plan_len = len(controller.plan)
    done_idx = np.where(log["phase"] >= plan_len)[0]
    completion_time = log["t"][done_idx[0]] if len(done_idx) else np.nan

    # slip: change of cube position relative to TCP while carrying
    carry_ids = [controller.phase_names.index(p) for p in CARRY_PHASES]
    carry = np.isin(log["phase"], carry_ids)
    if carry.any():
        rel = log["cube_pos"][carry] - log["tcp"][carry]
        slip = np.max(np.linalg.norm(rel - rel[0], axis=1))
    else:
        slip = np.nan

    row = {
        "trial": trial,
        "success": int(success),
        "cube_color": cube_color,
        "spawn_x": log["cube_pos"][0, 0],
        "spawn_y": log["cube_pos"][0, 1],
        "completion_time": completion_time,
        "placement_error": float(np.linalg.norm(log["cube_pos"][-1, :2] - pad[:2])),
        "max_slip": slip,
        "max_tcp_error": float(np.max(np.linalg.norm(log["tcp"] - log["tcp_target"], axis=1))),
    }

    for j in range(ARM):
        n = j + 1
        row[f"j{n}_rms_err"] = float(np.sqrt(np.mean(err[:, j] ** 2)))
        row[f"j{n}_peak_err"] = float(np.max(np.abs(err[:, j])))
        row[f"j{n}_peak_tau"] = float(np.max(np.abs(tau[:, j])))
        row[f"j{n}_rms_tau"] = float(np.sqrt(np.mean(tau[:, j] ** 2)))
        row[f"j{n}_peak_tau_pct"] = 100.0 * row[f"j{n}_peak_tau"] / force_limit[j]
        row[f"j{n}_pct_time_at_limit"] = 100.0 * float(np.mean(log["at_limit"][:, j]))
        row[f"j{n}_mech_energy"] = float(np.sum(np.abs(log["power"][:, j])) * dt)
        row[f"j{n}_tau2_integral"] = float(np.sum(tau[:, j] ** 2) * dt)
        row[f"j{n}_peak_vel"] = float(np.max(np.abs(qd[:, j])))
        row[f"j{n}_peak_vel_pct"] = 100.0 * row[f"j{n}_peak_vel"] / VEL_LIMITS[j]

    phase_rows = []
    for p, name in enumerate(controller.phase_names):
        m = log["phase"] == p
        if not m.any():
            continue
        for j in range(ARM):
            phase_rows.append({
                "trial": trial,
                "phase": name,
                "joint": j + 1,
                "rms_err": float(np.sqrt(np.mean(err[m, j] ** 2))),
                "peak_err": float(np.max(np.abs(err[m, j]))),
                "peak_tau": float(np.max(np.abs(tau[m, j]))),
                "rms_tau": float(np.sqrt(np.mean(tau[m, j] ** 2))),
            })

    return row, phase_rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=10, help="number of trials to run")
    parser.add_argument("--seed", type=int, default=0, help="random seed for cube spawns/colours")
    args = parser.parse_args()

    np.random.seed(args.seed)
    run_name = next_run_name()
    DATA_DIR = os.path.join(DATA_ROOT, run_name)
    PLOT_DIR = os.path.join(PLOT_ROOT, run_name)
    os.makedirs(os.path.join(DATA_DIR, "trials"), exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    model, data = load_model()

    meta = model_metadata(model, args)
    mujoco.mj_forward(model, data)
    for c, body in TARGET_BODIES.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body)
        meta["targets"][c] = data.xpos[bid][:2].tolist()

    summary_rows, phase_rows = [], []
    successes = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:

        for trial in range(1, args.trials + 1):

            success, cube_color, sim_time, recorder, controller = run_trial(model, data, viewer)

            if success is None:
                print("Viewer closed, stopping.")
                break

            log = recorder.arrays()
            np.savez_compressed(os.path.join(DATA_DIR, "trials", f"trial_{trial:03d}.npz"),
                                phase_names=np.array(controller.phase_names), **log)

            row, prows = trial_metrics(trial, success, cube_color, model, data, log, controller)
            summary_rows.append(row)
            phase_rows.extend(prows)

            successes += int(success)
            status = "SUCCESS" if success else "FAILED"
            print(f"Trial {trial}/{args.trials}: {cube_color:<6} {status}  ({sim_time:.2f} s)")

        viewer.close()

    print(f"\n{successes}/{args.trials} trials succeeded.")

    if not summary_rows:
        return

    write_csv(os.path.join(DATA_DIR, "summary.csv"), summary_rows)
    write_csv(os.path.join(DATA_DIR, "phase_metrics.csv"), phase_rows)
    with open(os.path.join(DATA_DIR, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    plot.make_all_plots(DATA_DIR, PLOT_DIR)
    print(f"Data saved to {DATA_DIR}\nPlots saved to {PLOT_DIR}")


if __name__ == "__main__":
    main()