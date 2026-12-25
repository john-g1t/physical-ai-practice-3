"""Ручное телеуправление Franka Panda с записью эпизодов.

Запуск:
    # Запись в NPZ
    python3 teleop.py --save_dir dataset/manual
    # Запись в LeRobotDataset
    python3 teleop.py --save_dir dataset/manual_lerobot --format lerobot
    python3 teleop.py --demo
"""
import argparse
import os
import signal
import sys
import time
from queue import Empty, SimpleQueue

import mujoco
import mujoco.viewer
import numpy as np

from env import PandaPickCubeEnv, NUM_ARM_JOINTS

signal.signal(signal.SIGINT, lambda *_: sys.exit(0))


def parse_args():
    parser = argparse.ArgumentParser(description="Телеуправление PandaPickCube")
    parser.add_argument(
        "--save_dir", type=str, default="dataset/manual",
        help="Папка для сохранения эпизодов",
    )
    parser.add_argument(
        "--format", choices=["npz", "lerobot"], default="npz",
        help="Формат сохраняемого датасета",
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Демо-режим: случайные действия, без сохранения",
    )
    parser.add_argument("--seed", type=int, help="Начальная конфигурация сцены")
    return parser.parse_args()


class TeleopController:
    """Обработка клавиатурного ввода для управления гриппером."""

    def __init__(self):
        self.keys = SimpleQueue()
        self.reset()

    def reset(self):
        self.gripper_open = True
        self.save_requested = False
        self.cancel_requested = False

    def key_callback(self, key):
        self.keys.put(key)

    def displacement(self):
        delta = np.zeros(3)
        moves = {265: (0, 1), 264: (0, -1), 263: (1, 1),
                 262: (1, -1), 266: (2, 1), 267: (2, -1)}
        while True:
            try:
                key = self.keys.get_nowait()
            except Empty:
                return delta
            if key in moves:
                axis, direction = moves[key]
                delta[axis] += direction * 0.01
            elif key == 32:   # Space - toggle gripper
                self.gripper_open = not self.gripper_open
            elif key == 257:  # Enter - save
                self.save_requested = True
            elif key == 256:  # Escape - cancel
                self.cancel_requested = True


class CartesianGripper:
    """Преобразовать декартову цель в приращения суставов Panda."""

    def __init__(self, model, data, hand_id):
        self.model = model
        self.data = data
        self.hand_id = hand_id

    def pose(self):
        rotation = self.data.xmat[self.hand_id].reshape(3, 3)
        point = self.data.xpos[self.hand_id] + 0.103 * rotation[:, 2]
        return point, rotation

    def action(self, target, orientation, gripper_open):
        point, rotation = self.pose()
        position_jacobian = np.zeros((3, self.model.nv))
        rotation_jacobian = np.zeros_like(position_jacobian)
        mujoco.mj_jac(self.model, self.data, position_jacobian, rotation_jacobian, point, self.hand_id)
        jacobian = np.vstack((position_jacobian, rotation_jacobian))[:, :NUM_ARM_JOINTS]
        relative = orientation @ rotation.T
        rotation_error = 0.5 * (relative - relative.T)
        angular = rotation_error[[2, 0, 1], [1, 2, 0]]
        error = np.concatenate((2.5 * (target - point), 0.6 * angular))
        joint_delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + 0.12**2 * np.eye(6), error)
        arm = slice(NUM_ARM_JOINTS)
        new_position = self.data.qpos[arm] + joint_delta
        command = (new_position - self.data.ctrl[arm]) / 0.05
        return np.append(np.clip(command, -1.0, 1.0), 1.0 if gripper_open else -1.0).astype(np.float32)


def save_npz_episode(save_dir, obs_list, action_list, success):
    """Сохранить ручной эпизод в исходном учебном формате NPZ."""
    os.makedirs(save_dir, exist_ok=True)
    index = len([name for name in os.listdir(save_dir) if name.endswith(".npz")])
    filename = os.path.join(save_dir, f"episode_{index:04d}.npz")

    obs_arr = np.stack(obs_list).astype(np.uint8)
    act_arr = np.stack(action_list).astype(np.float32)
    dones = np.zeros(len(act_arr), dtype=np.float32)
    dones[-1] = 1.0
    np.savez(
        filename,
        obs=obs_arr,
        actions=act_arr,
        dones=dones,
        success=int(success),
    )
    print(f"Эпизод сохранён: {filename} ({len(act_arr)} шагов)")


def save_lerobot_episode(writer, obs_list, state_list, action_list):
    obs_arr = np.stack(obs_list).astype(np.uint8)
    state_arr = np.stack(state_list).astype(np.float32)
    act_arr = np.stack(action_list).astype(np.float32)
    writer.add_episode(obs_arr, state_arr, act_arr)
    print(f"Эпизод сохранён в LeRobotDataset ({len(action_list)} шагов)")


def run_demo(env):
    """Демо-режим: случайные действия в MuJoCo viewer."""
    print("Демо-режим: робот выполняет случайные движения.")
    print("Закройте окно для выхода.")

    mj_data = mujoco.MjData(env.model)
    mj_data.qpos[:] = env.data.qpos[:]
    mj_data.qvel[:] = env.data.qvel[:]
    mujoco.mj_forward(env.model, mj_data)

    with mujoco.viewer.launch_passive(env.model, mj_data) as viewer:
        env.reset(seed=42)
        mj_data.qpos[:] = env.data.qpos[:]
        mj_data.qvel[:] = env.data.qvel[:]

        while viewer.is_running():
            action = np.random.uniform(-0.3, 0.3, size=8).astype(np.float32)
            action[7] = 1.0

            _, _, done = env.step(action)

            mj_data.qpos[:] = env.data.qpos[:]
            mj_data.qvel[:] = env.data.qvel[:]
            mujoco.mj_forward(env.model, mj_data)
            viewer.sync()
            time.sleep(0.05)

            if done:
                env.reset()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]


def run_teleop(env, save_dir, output_format, seed=None):
    """Интерактивный режим: управление с клавиатуры."""
    controller = TeleopController()
    gripper = CartesianGripper(env.model, env.data, env.model.body("hand").id)
    writer = None
    if output_format == "lerobot":
        # LeRobot не требуется для записи в NPZ.
        from collect_data import LeRobotWriter
        writer = LeRobotWriter(save_dir)

    print("Телеуправление Franka Panda")
    print("  Стрелки ← → ↑ ↓: перемещение в плоскости")
    print("  PageUp / PageDown: вверх/вниз")
    print("  Пробел: открыть/закрыть гриппер")
    print("  Enter: проверить достижение цели")
    print("  Esc: отменить текущую попытку")
    print(f"  Формат записи: {output_format}")
    print()

    mj_data = mujoco.MjData(env.model)

    try:
        viewer_context = mujoco.viewer.launch_passive(
            env.model, mj_data, key_callback=controller.key_callback
        )
        with viewer_context as viewer:
            while viewer.is_running():
                obs = env.reset(seed=seed)
                seed = None
                target, orientation = gripper.pose()
                orientation = orientation.copy()
                mj_data.qpos[:] = env.data.qpos[:]
                mj_data.qvel[:] = env.data.qvel[:]
                mujoco.mj_forward(env.model, mj_data)
                viewer.sync()

                obs_list = [obs]
                state_list = [env.get_privileged_state()[:8].copy()]
                action_list = []
                controller.reset()

                print("Новый эпизод. Управляйте роботом...")

                while viewer.is_running():
                    target += controller.displacement()
                    action = gripper.action(target, orientation, controller.gripper_open)
                    action_list.append(action)

                    obs, success, done = env.step(action)
                    obs_list.append(obs)
                    state_list.append(env.get_privileged_state()[:8].copy())

                    mj_data.qpos[:] = env.data.qpos[:]
                    mj_data.qvel[:] = env.data.qvel[:]
                    mujoco.mj_forward(env.model, mj_data)
                    viewer.sync()
                    time.sleep(0.05)

                    if controller.save_requested and not success:
                        print("Цель ещё не достигнута. Продолжайте попытку.")
                        controller.save_requested = False

                    if controller.cancel_requested:
                        print("Попытка отменена.")
                        break

                    if done:
                        if success:
                            if writer is None:
                                save_npz_episode(
                                    save_dir, obs_list[:-1], action_list, success=True
                                )
                            else:
                                save_lerobot_episode(
                                    writer, obs_list[:-1], state_list[:-1], action_list
                                )
                        else:
                            print("Таймаут. Попробуйте снова.")
                        break
    finally:
        if writer is not None:
            writer.finalize()


def main():
    args = parse_args()
    env = PandaPickCubeEnv()
    env.reset(seed=0)

    try:
        if args.demo:
            run_demo(env)
        else:
            run_teleop(env, args.save_dir, args.format, seed=args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
