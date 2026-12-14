"""RL-0002. One state per Isaac environment, independent of terrain curriculum."""

import torch


def turn_score(load, height, lateral, prev, active, dt, target):
    """Columns are FL, HR, FR, HL. Track recently lifted pairs without a phase clock."""
    contact = load > 5
    grounded = contact.reshape(-1, 2, 2).all(-1)
    free = (~contact).reshape(-1, 2, 2).all(-1)
    z = height.reshape(-1, 2, 2)
    gap = z.amin(-1) - z.mean(-1).flip(1)
    lift = free * grounded.flip(1) * (gap / target).clamp(0, 1)
    # Lifting the other pair is worth more than repeatedly unloading the same one.
    history = prev * active[:, None]
    alternate = (lift * history.flip(1)).sum(-1)
    recent = history.lerp(lift, min(dt / 0.25, 1.0))
    slip = (lateral.abs().clamp(max=0.5) * contact).mean(-1)
    score = 0.45 * lift.sum(-1) + 1.5 * alternate - 2 * slip - 0.5 * (~grounded.any(-1)).float()
    return score * active, recent * active[:, None]


def rotation(
    env,
    command_name,
    sensor_cfg,
    asset_cfg,
    group_a_body_names,
    group_b_body_names,
    target_height,
    lin_vel_threshold,
    ang_vel_threshold,
):
    sensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    if not hasattr(env, "_wf_turn"):
        names = [*group_a_body_names, *group_b_body_names]

        def ids(obj):
            return [obj.find_bodies(name)[0][0] for name in names]

        env._wf_turn = (ids(sensor), ids(robot), cmd.new_zeros((env.num_envs, 2)))
    si, ri, prev = env._wf_turn
    load = sensor.data.net_forces_w[:, si, 2].abs()
    height = robot.data.body_pos_w[:, ri, 2]
    # Project onto horizontal wheel axle. Wheel spin leaves the local Y axis unchanged.
    w, x, y, z = robot.data.body_quat_w[:, ri].unbind(-1)
    axis = torch.stack((2 * (x * y - w * z), 1 - 2 * (x * x + z * z)), dim=-1)
    lateral = (
        robot.data.body_lin_vel_w[:, ri, :2] * torch.nn.functional.normalize(axis, dim=-1)
    ).sum(-1)
    active = (cmd[:, :2].norm(dim=-1) < lin_vel_threshold) & (cmd[:, 2].abs() > ang_vel_threshold)
    prev[env.episode_length_buf <= 1] = 0
    score, recent = turn_score(load, height, lateral, prev, active, env.step_dt, target_height)
    prev.copy_(recent)
    return score
