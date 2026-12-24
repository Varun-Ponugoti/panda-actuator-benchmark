# panda-actuator-benchmark

A MuJoCo simulation framework for studying the **actuator load and joint behaviour of a Franka Emika Panda arm** during a repeated pick-and-place task.

The robot picks up a randomly placed, randomly coloured cube and places it on the pad of the matching colour. While it does this, every joint's command, position, velocity, torque, power and gripper state is recorded at each simulation step. The recordings are then turned into per-joint metrics and plots that show how hard each actuator works, how well it tracks its command, and how close it gets to its torque and velocity limits.

<p align="center">
  <img src="franka_emika_panda/panda_pick_place.gif" width="500" alt="Panda picking up a cube and placing it on the matching pad">
</p>

## Features

**Simulation scene.** A Panda arm on a table with a free-moving cube and four coloured target pads (blue, red, green, yellow), built on the MuJoCo Menagerie Panda model.

**Pick-and-place controller.** A damped least-squares inverse kinematics solver computes joint targets for the tool centre point (TCP), while minimum-jerk trajectories give smooth motion between waypoints. The task is split into nine phases: Approach, Descend, Grasp, Lift, Raise for clearance, Move above target, Lower into target, Release and Retreat.

**Randomised, reproducible trials.** Each trial spawns the cube at a random reachable position with a random colour. A seed makes the sequence of spawns repeatable, so different configurations can be compared on identical tasks.

**Detailed actuator logging.** Joint commands and states, actuator torque, PD controller components, gravity/Coriolis and passive torques, mechanical power, torque saturation, gripper opening and force, TCP position vs. target, and cube position are all recorded each timestep.

**Per-joint metrics.** RMS and peak tracking error, peak and RMS torque, peak torque as a percentage of the actuator limit, time spent at the force limit, mechanical energy, an integral of torque squared as a motor heating proxy, and peak velocity against the real Panda's datasheet limits. Error and torque metrics are also broken down per task phase.

**Task metrics.** Success, completion time, placement error, cube slip in the gripper during carrying, and maximum TCP error.

**Automatic plots.** Per-trial time series and summary plots across all trials of a run.

**Numbered runs.** Each run is saved in its own folder (`baseline_001`, `baseline_002`, …) so earlier results are never overwritten.

## Project structure

```
panda-actuator-benchmark/
├── run.py                   # runs the trials, records data, computes metrics, saves results
├── plot.py                  # generates all plots from a run's saved data
├── controller/
│   └── control.py           # IK solver, min-jerk trajectory, pick-and-place controller, scene helpers
├── franka_emika_panda/      # MuJoCo model of the Panda (MuJoCo Menagerie) and the task scene
│   ├── scene.xml            # table, cube, target pads and home keyframe
│   ├── panda.xml            # arm, hand and actuator definitions
│   └── assets/              # meshes
├── data/                    # created by run.py: recorded data for each run
└── analysis/                # created by run.py: plots for each run
```

## Requirements

Python 3.10 or later, with:

```bash
pip install mujoco numpy matplotlib
```

MuJoCo 2.3.3 or later is required by the Panda model.

## Usage

Clone the repository and run from the project folder:

```bash
git clone https://github.com/Varun-Ponugoti/panda-actuator-benchmark.git
cd panda-actuator-benchmark
python run.py
```

A MuJoCo viewer window opens and the trials run one after another in real time. When they finish (or the viewer is closed), the metrics are written and the plots are generated.

### Options

| Option | Default | Description |
|---|---|---|
| `--trials` | `10` | Number of pick-and-place trials to run |
| `--seed` | `0` | Random seed for cube positions and colours |

Example:

```bash
python run.py --trials 25 --seed 1
```

Running the same seed with the same configuration reproduces exactly the same cube spawns, so changes to the model or controller can be compared on identical tasks.

### Re-plotting a saved run

Plots can be regenerated from saved data without running the simulation again:

```bash
python -c "import plot; plot.make_all_plots('data/baseline_001', 'analysis/baseline_001')"
```

## Output

Each run gets the next free number, and its data and plots share that number:

```
data/baseline_00N/
├── metadata.json            # model and actuator parameters, seed, trial count, spawn region, target positions
├── summary.csv              # one row per trial: task metrics and per-joint metrics
├── phase_metrics.csv        # tracking error and torque per trial, phase and joint
└── trials/
    └── trial_00N.npz        # full per-timestep recording of each trial

analysis/baseline_00N/
├── task_results.png         # success rate, placement error, completion time, spawn positions
├── joint_load.png           # per-joint torque, heating, energy, saturation, velocity and tracking error
├── torque_speed.png         # torque vs. velocity operating points for each joint
├── phase_tracking_error.png # tracking error per phase and joint
├── phase_peak_torque.png    # peak torque per phase and joint
└── trials/
    └── trial_00N/           # time-series plots for each trial: position, tracking error,
                             # torque, PD torque components, velocity, gripper and TCP
```

The raw per-trial `.npz` recordings are large and are excluded from the repository by `.gitignore`; they are regenerated by running `run.py`.

### Loading a trial recording

```python
import numpy as np

d = np.load("data/baseline_001/trials/trial_001.npz")
print(d.files)          # names of all logged signals
t, tau = d["t"], d["tau"]   # time [s] and actuator torque [N·m], shape (N, 7)
```

## Configuration

Task and controller settings are constants at the top of the source files.

In `controller/control.py`: hover, grasp and lift heights, phase durations, TCP offset and gripper commands.

In `run.py`: trial timeout, settle time before checking success, success criteria and the Panda's joint velocity limits.

Actuator gains and force limits are defined in `franka_emika_panda/panda.xml`.

## Acknowledgements

The Panda robot model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) by Google DeepMind, licensed under the Apache License 2.0 (see `franka_emika_panda/LICENSE`). The scene was modified for this project to add the table, cube and target pads.

Built with [MuJoCo](https://mujoco.org/).