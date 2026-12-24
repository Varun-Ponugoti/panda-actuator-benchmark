import os
import csv
import glob
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ARM = 7
JOINTS = [f"J{j}" for j in range(1, ARM + 1)]
PHASEcolORS = plt.cm.tab10.colors


# loading

def num(v):
    try:
        return float(v)
    except ValueError:
        return v


def load_csv(path):
    with open(path) as f:
        return [{k: num(v) for k, v in row.items()} for row in csv.DictReader(f)]


def load_run(data_dir):
    with open(os.path.join(data_dir, "metadata.json")) as f:
        meta = json.load(f)
    summary = load_csv(os.path.join(data_dir, "summary.csv"))
    phases = load_csv(os.path.join(data_dir, "phase_metrics.csv"))
    trial_files = sorted(glob.glob(os.path.join(data_dir, "trials", "trial_*.npz")))
    return meta, summary, phases, trial_files


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def save(fig, out_dir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name), dpi=130)
    plt.close(fig)


def shade_phases(ax, t, phase, names):
    starts = np.r_[0, np.where(np.diff(phase) != 0)[0] + 1]
    ends = np.r_[starts[1:], len(t) - 1]
    for s, e in zip(starts, ends):
        p = int(phase[s])
        ax.axvspan(t[s], t[e], color=PHASEcolORS[p % 10], alpha=0.12, lw=0,
                   label=names[p])


def joint_grid(title):
    fig, axes = plt.subplots(ARM, 1, figsize=(11, 14), sharex=True)
    fig.suptitle(title)
    return fig, axes


def phase_legend(fig, axes):
    h, l = axes[0].get_legend_handles_labels()
    uniq = dict(zip(l, h))
    fig.legend(uniq.values(), uniq.keys(), loc="lower center", ncol=5, fontsize=8)
    fig.subplots_adjust(bottom=0.09)


# Plots commanded vs actual position, tracking error, torque and velocity for one trialCommanded vs actual position, tracking error, torque and velocity for one trial

def plot_joint_timeseries(npz_path, meta, out_dir):

    d = np.load(npz_path)
    t, phase, names = d["t"], d["phase"], [str(n) for n in d["phase_names"]]
    tag = os.path.splitext(os.path.basename(npz_path))[0]
    lim = np.array(meta["force_limit"])
    vlim = np.array(meta["vel_limit"])

    # position
    fig, axes = joint_grid(f"Joint position: commanded vs actual ({tag})")
    for j, ax in enumerate(axes):
        shade_phases(ax, t, phase, names)
        ax.plot(t, d["q_cmd"][:, j], "k--", lw=1, label="q_cmd")
        ax.plot(t, d["q"][:, j], lw=1.2, label="q")
        ax.set_ylabel(f"{JOINTS[j]} [rad]")
    axes[-1].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_position.png")

    # tracking error
    fig, axes = joint_grid(f"Joint tracking error q_cmd - q ({tag})")
    for j, ax in enumerate(axes):
        shade_phases(ax, t, phase, names)
        ax.plot(t, 1e3 * (d["q_cmd"][:, j] - d["q"][:, j]), lw=1)
        ax.set_ylabel(f"{JOINTS[j]} [mrad]")
    axes[-1].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_tracking_error.png")

    # actuator torque against limits and the loads it works against
    fig, axes = joint_grid(f"Joint torque ({tag})")
    for j, ax in enumerate(axes):
        shade_phases(ax, t, phase, names)
        ax.plot(t, d["tau"][:, j], "k", lw=1.2, label="tau (actuator)")
        ax.plot(t, d["tau_bias"][:, j], lw=0.9, label="bias (gravity+Coriolis)")
        ax.plot(t, d["tau_passive"][:, j], lw=0.9, label="passive (joint damping)")
        ax.axhline(lim[j], color="r", ls=":", lw=1)
        ax.axhline(-lim[j], color="r", ls=":", lw=1)
        ax.set_ylabel(f"{JOINTS[j]} [Nm]")
    axes[-1].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_torque.png")

    # PD components of the actuator law
    fig, axes = joint_grid(f"Actuator PD components ({tag})")
    for j, ax in enumerate(axes):
        shade_phases(ax, t, phase, names)
        ax.plot(t, d["tau_kp"][:, j], lw=0.9, label="Kp(q_cmd-q)")
        ax.plot(t, d["tau_kv"][:, j], lw=0.9, label="-Kv qd")
        ax.plot(t, d["tau"][:, j], "k", lw=1.2, label="tau (actuator, clipped)")
        ax.axhline(lim[j], color="r", ls=":", lw=1)
        ax.axhline(-lim[j], color="r", ls=":", lw=1)
        ax.set_ylabel(f"{JOINTS[j]} [Nm]")
    axes[-1].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_torque_components.png")

    # velocity
    fig, axes = joint_grid(f"Joint velocity ({tag})")
    for j, ax in enumerate(axes):
        shade_phases(ax, t, phase, names)
        ax.plot(t, d["qd"][:, j], lw=1)
        ax.axhline(vlim[j], color="r", ls=":", lw=1)
        ax.axhline(-vlim[j], color="r", ls=":", lw=1)
        ax.set_ylabel(f"{JOINTS[j]} [rad/s]")
    axes[-1].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_velocity.png")

    # gripper and TCP
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    fig.suptitle(f"Gripper and TCP ({tag})")
    for ax in axes:
        shade_phases(ax, t, phase, names)
    axes[0].plot(t, 1e3 * d["grip_pos"].sum(axis=1), lw=1)
    axes[0].set_ylabel("finger opening [mm]")
    axes[1].plot(t, d["grip_force"], lw=1)
    axes[1].set_ylabel("gripper force [N]")
    axes[2].plot(t, 1e3 * np.linalg.norm(d["tcp"] - d["tcp_target"], axis=1), lw=1)
    axes[2].set_ylabel("TCP error [mm]")
    axes[2].set_xlabel("time [s]")
    phase_legend(fig, axes)
    save(fig, out_dir, f"{tag}_gripper_tcp.png")


# Plots torque-speed operating points of every trial against the actuator limit envelope

def plot_torque_speed(trial_files, meta, out_dir):


    lim = np.array(meta["force_limit"])
    vlim = np.array(meta["vel_limit"])
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()

    for path in trial_files:
        d = np.load(path)
        for j in range(ARM):
            axes[j].scatter(d["qd"][::5, j], d["tau"][::5, j], s=1, alpha=0.3)

    for j in range(ARM):
        ax = axes[j]
        ax.add_patch(Rectangle((-vlim[j], -lim[j]), 2 * vlim[j], 2 * lim[j],
                               fill=False, ec="r", ls="--", lw=1))
        ax.set_title(JOINTS[j])
        ax.set_xlabel("qd [rad/s]")
        ax.set_ylabel("tau [Nm]")
        ax.set_xlim(-1.1 * vlim[j], 1.1 * vlim[j])
        ax.set_ylim(-1.1 * lim[j], 1.1 * lim[j])
        ax.grid(alpha=0.3)

    axes[-1].axis("off")
    axes[-1].text(0.05, 0.5, "red box: force limit (xml)\nx velocity limit (datasheet)",
                  fontsize=10)
    fig.suptitle(f"Torque-speed operating points, all trials ({len(trial_files)})")
    save(fig, out_dir, "torque_speed.png")

# Plots per joint load statistics across trials (mean with min-max range)

def plot_joint_load(summary, meta, out_dir):

    metrics = [
        ("peak_tau_pct", "peak torque [% of limit]"),
        ("rms_tau", "RMS torque [Nm]"),
        ("tau2_integral", "heating proxy [Nm^2 s]"), # integral tau^2 dt [Nm^2 s]
        ("mech_energy", "mech energy [J]"), # integral |tau qd| dt [J]
        ("pct_time_at_limit", "time at force limit [%]"),
        ("peak_vel_pct", "peak velocity [% of limit]"),
        ("rms_err", "RMS tracking error [rad]"),
        ("peak_err", "peak tracking error [rad]"),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    x = np.arange(ARM)

    for ax, (key, label) in zip(axes.ravel(), metrics):
        vals = np.array([col(summary, f"j{j + 1}_{key}") for j in range(ARM)])
        mean = vals.mean(axis=1)
        err = np.vstack([mean - vals.min(axis=1), vals.max(axis=1) - mean])
        ax.bar(x, mean, yerr=err, capsize=3)
        ax.set_xticks(x, JOINTS)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Per-joint load across {len(summary)} trials (bar = mean, whiskers = min/max)")
    save(fig, out_dir, "joint_load.png")

# Plots Mean RMS tracking error and mean peak torque per plan phase and joint

def plot_phase_tracking(phases, out_dir):

    names = list(dict.fromkeys(r["phase"] for r in phases))
    for key, label, fname in [("rms_err", "mean RMS tracking error [mrad]", "phase_tracking_error.png"),
                              ("peak_tau", "mean peak torque [Nm]", "phase_peak_torque.png")]:
        grid = np.zeros((len(names), ARM))
        for i, n in enumerate(names):
            for j in range(ARM):
                v = [r[key] for r in phases if r["phase"] == n and r["joint"] == j + 1]
                grid[i, j] = np.mean(v)
        if key == "rms_err":
            grid *= 1e3

        fig, ax = plt.subplots(figsize=(9, 6))
        im = ax.imshow(grid, aspect="auto", cmap="viridis")
        ax.set_xticks(range(ARM), JOINTS)
        ax.set_yticks(range(len(names)), names)
        for i in range(len(names)):
            for j in range(ARM):
                ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7, color="w")
        fig.colorbar(im, ax=ax, label=label)
        ax.set_title(label + " by phase")
        save(fig, out_dir, fname)

# Plots success rate, placement error, completion time, spawn positions

def plot_task_results(summary, meta, out_dir):

    success = col(summary, "success").astype(bool)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    ax = axes[0]
    ax.bar(["success", "failed"], [success.sum(), (~success).sum()], color=["tab:green", "tab:red"])
    ax.set_title(f"Success rate: {100 * success.mean():.1f}% ({success.sum()}/{len(success)})")

    ax = axes[1]
    ax.hist(1e3 * col(summary, "placement_error"), bins=15)
    ax.axvline(1e3 * meta["pad_half_size"], color="r", ls=":", label="pad half-size")
    ax.set_xlabel("cube-to-pad-centre distance [mm]")
    ax.set_title("Placement error")
    ax.legend()

    ax = axes[2]
    ax.hist(col(summary, "completion_time"), bins=15)
    ax.set_xlabel("plan completion time [s]")
    ax.set_title("Completion time")

    ax = axes[3]
    reg = meta["spawn_region"]
    ko = reg["pad_keepout"]
    gx, gy = np.meshgrid(np.linspace(-0.1, 0.9, 500), np.linspace(-0.6, 0.6, 600))
    gr = np.hypot(gx, gy)
    allowed = ((gx >= reg["x"][0]) & (gx <= reg["x"][1]) & (np.abs(gy) <= reg["y"][1])
               & (gr >= reg["r"][0]) & (gr <= reg["r"][1])
               & ~((gx >= ko["x"][0]) & (gx <= ko["x"][1]) & (gy >= ko["y"][0]) & (gy <= ko["y"][1])))
    ax.contourf(gx, gy, allowed, levels=[0.5, 1.5], colors=["0.85"])
    ax.contour(gx, gy, allowed, levels=[0.5], colors="gray", linewidths=0.8)
    h = meta["pad_half_size"]
    for c, (px, py) in meta["targets"].items():
        ax.add_patch(Rectangle((px - h, py - h), 2 * h, 2 * h, color=c, alpha=0.4))
    x, y = col(summary, "spawn_x"), col(summary, "spawn_y")
    ax.scatter(x[success], y[success], c="tab:green", s=20, alpha=0.6, label="success")
    for t, xi, yi in zip(col(summary, "trial"), x, y):
        ax.annotate(str(int(t)), (xi, yi), xytext=(3, 3), textcoords="offset points", fontsize=7)
    ax.scatter(x[~success], y[~success], c="tab:red", marker="x", s=30, label="failed")
    ax.plot(0, 0, "ks", label="robot base")
    ax.set_xlim(-0.1, 0.9)
    ax.set_ylim(-0.6, 0.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("Spawn positions (grey = spawn region)")
    ax.legend(fontsize=8, loc="lower left")

    fig.suptitle("Task results")
    save(fig, out_dir, "task_results.png")


# entry point

def make_all_plots(data_dir, out_dir):

    os.makedirs(out_dir, exist_ok=True)
    meta, summary, phases, trial_files = load_run(data_dir)

    # time series for every trial, each in its own folder: <out_dir>/trials/trial_00N/
    trials_dir = os.path.join(out_dir, "trials")
    for f in trial_files:
        tag = os.path.splitext(os.path.basename(f))[0]
        trial_dir = os.path.join(trials_dir, tag)
        os.makedirs(trial_dir, exist_ok=True)
        plot_joint_timeseries(f, meta, trial_dir)

    plot_torque_speed(trial_files, meta, out_dir)
    plot_joint_load(summary, meta, out_dir)
    plot_phase_tracking(phases, out_dir)
    plot_task_results(summary, meta, out_dir)