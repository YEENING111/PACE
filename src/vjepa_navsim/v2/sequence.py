"""Causal NavTest selection. No score files, tokens or route annotations are needed."""
import numpy as np
from scipy.special import expit


def chord25(xy):
    """Heading for each 0.5 s waypoint. Use the previous heading at low displacement."""
    x = np.asarray(xy, dtype=np.float64)
    if x.ndim != 3 or x.shape[1:] != (8, 2) or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite [K, 8, 2] proposals")
    d = np.diff(x, axis=1, prepend=np.zeros_like(x[:, :1]))
    mid = d[:, 1:] + d[:, :-1]
    mid[:, 0] = x[:, 1]
    angle = np.arctan2(mid[..., 1], mid[..., 0])
    good = .5 * np.linalg.norm(mid, axis=-1) >= .25
    out = np.empty(x.shape[:2])
    for k in range(7):
        out[:, k] = np.where(good[:, k], angle[:, k], out[:, k-1] if k else 0.)
    extrapolate = good[:, 5] & good[:, 6] & (np.linalg.norm(d[:, 7], axis=-1) >= .25)
    out[:, 7] = np.where(extrapolate, 2 * angle[:, 6] - angle[:, 5], out[:, 6])
    return out


def choose(logits, utility, compatible):
    """Rank by the scorer at stream start and include EC once a plan is committed."""
    u = np.asarray(utility, dtype=np.float64)
    if u.ndim != 1 or not u.size or not np.isfinite(u).all():
        raise ValueError("Invalid log scores")
    if compatible is None:
        return int(u.argmax())
    gates = np.asarray(logits, dtype=np.float64)
    ok = np.asarray(compatible)
    if gates.shape != (len(u), 8) or not np.isfinite(gates).all():
        raise ValueError("Expected eight finite logits per trajectory")
    if ok.shape != u.shape or not np.isin(ok, (0, 1)).all():
        raise ValueError("Invalid compatibility mask")
    multi = expit(gates[:, :4]).prod(-1)
    return int((.875 * np.exp(u) + .125 * multi * ok).argmax())


def simulate(xy, heading, va):
    """Ego-only tracker in current rear-axle coordinates, sampled at 10 Hz."""
    from scipy.interpolate import interp1d
    from nuplan.common.actor_state.ego_state import EgoState
    from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator

    initial = EgoState.build_from_rear_axle(
        StateSE2(0., 0., 0.), tire_steering_angle=0., vehicle_parameters=get_pacifica_parameters(),
        time_point=TimePoint(0), rear_axle_velocity_2d=StateVector2D(*va[:2]),
        rear_axle_acceleration_2d=StateVector2D(*va[2:]))
    knots = np.zeros((len(xy), 9, 3))
    knots[:, 1:, :2] = xy
    knots[:, 1:, 2] = heading
    knots[:, :, 2] = np.unwrap(knots[:, :, 2], axis=1)
    traj = np.zeros((len(xy), 41, 11))
    traj[:, :, :3] = interp1d(np.arange(9)*5, knots, axis=1)(np.arange(41))
    traj[:, :, 2] = (traj[:, :, 2] + np.pi) % (2*np.pi) - np.pi
    return PDMSimulator(TrajectorySampling(num_poses=40, interval_length=.1)).simulate_proposals(traj, initial)


def overlap_ec(states, previous):
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import ego_is_two_frame_extended_comfort
    cur = states[:, :-5]
    prev = np.broadcast_to(previous[None, 5:], cur.shape)
    return np.asarray(ego_is_two_frame_extended_comfort(cur, prev, np.arange(36)*.1)).astype(bool)


class CausalSelector:
    """Give each ordered stream its own instance. Retains only the committed rollout."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None

    def select(self, log_id, time_us, va, xy, logits, utility):
        time_us = int(time_us)
        va = np.asarray(va, dtype=float)
        if va.shape != (4,) or not np.isfinite(va).all():
            raise ValueError("Expected current [vx, vy, ax, ay]")
        if len(xy) != len(utility):
            raise ValueError("Inconsistent candidate count")
        previous = None
        if self.last is not None and self.last[0] == log_id:
            dt = time_us - self.last[1]
            if dt <= 0:
                raise ValueError("Expected strictly increasing timestamps within a log")
            if dt <= 550000:
                if dt < 450000:
                    raise ValueError("Only 0.5 s NavTest frame spacing is supported")
                previous = self.last[2]
        h = chord25(xy)
        if previous is None:
            index = choose(logits, utility, None)
            state = simulate(xy[index:index+1], h[index:index+1], va)[0]
            ok = None
        else:
            states = simulate(xy, h, va)
            ok = overlap_ec(states, previous)
            index = choose(logits, utility, ok)
            state = states[index]
        self.last = (log_id, time_us, state.copy())
        return index, ok
