"""Play an RP1 AMP checkpoint in MuJoCo with teleop_twist_keyboard controls.

A key press latches the velocity until the next key. Focus the MuJoCo window
or this terminal.

  u    i    o
  j    k    l
  m    ,    .

Hold Shift to strafe instead of yaw:

  U    I    O
  J    K    L
  M    <    >

Hold Control for lateral-only (vx=0, wz=0); same grid, vy only:

  Ctrl+J    Ctrl+K    Ctrl+L    (left / stop / right)
  (u/i/o and m/,/. also map to vy on that layer)

a/d : strafe speed ±10% (lateral cap, independent of w/x)
q/z : linear and angular speed ±10%
w/x : forward/back speed ±10%
e/c : angular speed ±10%
any other key : stop

Linear vx/vy and wz ramp toward the latched target (see --lin-accel, --strafe-accel, --ang-accel).

Example:
  python scripts/gamepad_amp_play.py RP1-AMP-Flat \\
    --checkpoint-file logs/rsl_rl/rp1_24dof_amp/<run>/model_2500.pt
"""

from __future__ import annotations

import ctypes
import ctypes.util
import shutil
import sys
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(_REPO_ROOT))

import torch
import tyro

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.utils.torch import configure_torch_backends
from mjlab.viewer import NativeMujocoViewer
from mjlab.viewer.native.keys import KEY_COMMA, KEY_PERIOD
from mjlab.viewer.native.viewer import compute_viewports
from scripts._tasks import register_tasks

# (vx, vy, yaw) multipliers. Same layout as teleop_twist_keyboard moveBindings.
_MOVE: dict[str, tuple[int, int, int]] = {
  "u": (1, 0, 1),
  "i": (1, 0, 0),
  "o": (1, 0, -1),
  "j": (0, 0, 1),
  "k": (0, 0, 0),
  "l": (0, 0, -1),
  "m": (-1, 0, -1),
  "comma": (-1, 0, 0),
  "period": (-1, 0, 1),
}
# Shift: strafe (linear.y) instead of yaw.
_HOLONOMIC: dict[str, tuple[int, int, int]] = {
  "u": (1, 1, 0),
  "i": (1, 0, 0),
  "o": (1, -1, 0),
  "j": (0, 1, 0),
  "k": (0, 0, 0),
  "l": (0, -1, 0),
  "m": (-1, 1, 0),
  "comma": (-1, 0, 0),
  "period": (-1, -1, 0),
}
# Control: pure lateral (body y); forward / yaw unchanged until another key is pressed.
_STRAFE: dict[str, tuple[int, int, int]] = {
  "u": (0, 1, 0),
  "i": (0, 0, 0),
  "o": (0, -1, 0),
  "j": (0, 1, 0),
  "k": (0, 0, 0),
  "l": (0, -1, 0),
  "m": (0, 1, 0),
  "comma": (0, 0, 0),
  "period": (0, -1, 0),
}
_SPEED: dict[str, tuple[float, float]] = {
  "q": (1.1, 1.1),
  "z": (0.9, 0.9),
  "w": (1.1, 1.0),
  "x": (0.9, 1.0),
  "e": (1.0, 1.1),
  "c": (1.0, 0.9),
}
_STRAFE_SPEED: dict[str, float] = {
  "a": 1.1,
  "d": 0.9,
}
_MODIFIERS = (
  "Shift_L",
  "Shift_R",
  "Control_L",
  "Control_R",
  "Alt_L",
  "Alt_R",
  "Super_L",
  "Super_R",
  "Caps_Lock",
  "ISO_Level3_Shift",
)
_KEYSYMS = tuple(_MOVE) + tuple(_SPEED) + tuple(_STRAFE_SPEED) + _MODIFIERS


@dataclass
class GamepadPlayConfig:
  checkpoint_file: str
  task_id: str = "RP1-AMP-Flat"
  num_envs: int = 1
  device: str | None = None
  speed: float = 0.3
  """Initial linear speed (m/s), same scale for forward and strafe."""
  turn: float = 0.2
  """Initial yaw rate (rad/s)."""
  strafe_speed: float | None = None
  """Lateral speed cap (m/s). Defaults to ``speed``."""
  lin_accel: float = 1.5
  """|dvx/dt| while ramping forward/back command (m/s²)."""
  strafe_accel: float | None = None
  """|dvy/dt| while ramping lateral command (m/s²). Defaults to ``lin_accel``."""
  ang_accel: float = 2.0
  """|dwz/dt| while ramping yaw command (rad/s²)."""


class _X11Keyboard:
  """Read the X keymap once per poll. Key state stays valid while MuJoCo is focused."""

  def __init__(self, extra_keys: tuple[str, ...] = ()) -> None:
    lib = ctypes.util.find_library("X11")
    if lib is None:
      raise RuntimeError("libX11 not found")
    x11 = ctypes.cdll.LoadLibrary(lib)
    x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
    x11.XOpenDisplay.restype = ctypes.c_void_p
    x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
    x11.XQueryKeymap.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    x11.XQueryKeymap.restype = ctypes.c_int
    x11.XStringToKeysym.argtypes = [ctypes.c_char_p]
    x11.XStringToKeysym.restype = ctypes.c_ulong
    x11.XKeysymToKeycode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    x11.XKeysymToKeycode.restype = ctypes.c_ubyte
    display = x11.XOpenDisplay(None)
    if not display:
      raise RuntimeError(
        "Could not open the X display. Run this on the machine that shows the MuJoCo window."
      )
    self._x11 = x11
    self._display = display
    self._buf = ctypes.create_string_buffer(32)
    self._code_to_name: dict[int, str] = {}
    for name in (*_KEYSYMS, *extra_keys):
      keysym_id = x11.XStringToKeysym(name.encode())
      code = int(x11.XKeysymToKeycode(display, keysym_id))
      if code == 0:
        raise RuntimeError(f"No keycode for X keysym {name!r}")
      self._code_to_name.setdefault(code, name)

  @property
  def code_to_name(self) -> dict[int, str]:
    return self._code_to_name

  def snapshot(self) -> set[int]:
    """Return every keycode that is currently down."""
    self._x11.XQueryKeymap(self._display, self._buf)
    raw = self._buf.raw
    return {code for code in range(256) if raw[code // 8] & (1 << (code % 8))}

  def close(self) -> None:
    if self._display:
      self._x11.XCloseDisplay(self._display)
      self._display = None


def _ramp_toward(current: float, target: float, max_delta: float) -> float:
  delta = target - current
  if abs(delta) <= max_delta:
    return target
  return current + max_delta if delta > 0 else current - max_delta


class _TeleopTwist:
  """Latch body-frame targets, then ramp vx/vy/wz each control step."""

  def __init__(
    self,
    speed: float,
    turn: float,
    *,
    strafe_speed: float | None = None,
    lin_accel: float = 1.5,
    strafe_accel: float | None = None,
    ang_accel: float = 2.0,
  ) -> None:
    self.x = 0
    self.y = 0
    self.th = 0
    self.speed = speed
    self.strafe_speed = speed if strafe_speed is None else strafe_speed
    self.turn = turn
    self.lin_accel = lin_accel
    self.strafe_accel = lin_accel if strafe_accel is None else strafe_accel
    self.ang_accel = ang_accel
    self.vx = 0.0
    self.vy = 0.0
    self.wz = 0.0
    self._prev: set[int] | None = None

  def update(self, down: set[int], code_to_name: dict[int, str]) -> bool:
    """Apply rising edges. Return True when targets or speed scales changed."""
    if self._prev is None:
      self._prev = set(down)
      return False
    rising = down - self._prev
    self._prev = set(down)
    shift = any(code_to_name.get(code) in ("Shift_L", "Shift_R") for code in down)
    control = any(code_to_name.get(code) in ("Control_L", "Control_R") for code in down)
    changed = False
    for code in sorted(rising):
      name = code_to_name.get(code)
      if name in _MODIFIERS:
        continue
      if shift:
        table = _HOLONOMIC
      elif control:
        table = _STRAFE
      else:
        table = _MOVE
      if name in table:
        self.x, self.y, self.th = table[name]
        changed = True
      elif name in _SPEED:
        scale_v, scale_w = _SPEED[name]
        self.speed *= scale_v
        self.turn *= scale_w
        changed = True
      elif name in _STRAFE_SPEED:
        self.strafe_speed *= _STRAFE_SPEED[name]
        changed = True
      else:
        self.x = self.y = self.th = 0
        changed = True
    return changed

  def target(self) -> tuple[float, float, float]:
    return self.x * self.speed, self.y * self.strafe_speed, self.th * self.turn

  def step(self, dt: float) -> bool:
    """Integrate toward latched targets. Return True if the output changed."""
    tx, ty, tw = self.target()
    prev = (self.vx, self.vy, self.wz)
    self.vx = _ramp_toward(self.vx, tx, self.lin_accel * dt)
    self.vy = _ramp_toward(self.vy, ty, self.strafe_accel * dt)
    self.wz = _ramp_toward(self.wz, tw, self.ang_accel * dt)
  # Snap tiny residuals to zero so standing is exact.
    if abs(self.vx) < 1e-4 and abs(tx) < 1e-6:
      self.vx = 0.0
    if abs(self.vy) < 1e-4 and abs(ty) < 1e-6:
      self.vy = 0.0
    if abs(self.wz) < 1e-4 and abs(tw) < 1e-6:
      self.wz = 0.0
    return (self.vx, self.vy, self.wz) != prev

  def command(self) -> tuple[float, float, float]:
    return self.vx, self.vy, self.wz


_VEL_TRACE = (
  ("vx", "m/s"),
  ("vy", "m/s"),
  ("wz", "rad/s"),
)
_VEL_HISTORY = 300


def _velocity_figure(title: str) -> mujoco.MjvFigure:
  fig = mujoco.MjvFigure()
  mujoco.mjv_defaultFigure(fig)
  fig.flg_legend = 1
  fig.flg_extend = 0
  fig.linewidth = 2.0
  fig.gridsize[0] = 3
  fig.gridsize[1] = 4
  fig.figurergba[3] = 0.55
  fig.title = title
  fig.linename[0] = "cmd"
  fig.linename[1] = "robot"
  fig.linergb[0][0] = 0.93
  fig.linergb[0][1] = 0.45
  fig.linergb[0][2] = 0.08
  fig.linergb[1][0] = 0.12
  fig.linergb[1][1] = 0.55
  fig.linergb[1][2] = 0.95
  fig.range[0][0] = -float(_VEL_HISTORY - 1)
  fig.range[0][1] = 0.0
  fig.range[1][0] = -0.2
  fig.range[1][1] = 0.2
  fig.linepnt[0] = 0
  fig.linepnt[1] = 0
  return fig


class _KeyboardViewer(NativeMujocoViewer):
  """MuJoCo window that keeps the keyboard map and draws twist tracking."""

  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self._vel_cmd: dict[str, deque[float]] = {
      name: deque(maxlen=_VEL_HISTORY) for name, _unit in _VEL_TRACE
    }
    self._vel_now: dict[str, deque[float]] = {
      name: deque(maxlen=_VEL_HISTORY) for name, _unit in _VEL_TRACE
    }
    self._vel_figures = {
      name: _velocity_figure(f"{name} ({unit})") for name, unit in _VEL_TRACE
    }
    self._vel_readout = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

  def _safe_key_callback(self, key: int) -> None:
    # Comma and period are reverse / reverse-turn, not env switching.
    if key in (KEY_COMMA, KEY_PERIOD):
      return
    super()._safe_key_callback(key)

  def _set_status_overlay(self, viewer: mujoco.viewer.Handle) -> None:
    status = self.get_status()
    capped = " [CAPPED]" if status.capped else ""
    status_1 = "Env\nStep\nStatus\nSpeed\nTarget RT\nActual RT"
    status_2 = (
      f"{self.env_idx + 1}/{self.env.num_envs}\n"
      f"{status.step_count}\n"
      f"{'PAUSED' if status.paused else 'RUNNING'}{capped}\n"
      f"{status.speed_label}\n"
      f"{status.target_realtime:.2f}x\n"
      f"{status.actual_realtime:.2f}x ({status.smoothed_fps:.0f} FPS)"
    )
    cvx, cvy, cwz, vvx, vvy, vwz = self._vel_readout
    twist_1 = "vx\nvy\nwz"
    twist_2 = (
      f"cmd {cvx:+.2f}   now {vvx:+.2f}   err {vvx - cvx:+.2f} m/s\n"
      f"cmd {cvy:+.2f}   now {vvy:+.2f}   err {vvy - cvy:+.2f} m/s\n"
      f"cmd {cwz:+.2f}   now {vwz:+.2f}   err {vwz - cwz:+.2f} rad/s"
    )
    font = mujoco.mjtFontScale.mjFONTSCALE_150.value
    viewer.set_texts(
      [
        (font, mujoco.mjtGridPos.mjGRID_TOPLEFT.value, status_1, status_2),
        (font, mujoco.mjtGridPos.mjGRID_TOP.value, twist_1, twist_2),
      ]
    )

  def _update_reward_figures(self, viewer: mujoco.viewer.Handle) -> None:
    self._record_velocity()
    figures = list(self._velocity_figure_pairs(viewer))
    if self._show_plots and self._term_names:
      terms = list(
        self.env.unwrapped.reward_manager.get_active_iterable_terms(self.env_idx)
      )
      if not self._is_paused:
        for name, arr in terms:
          if name in self._histories:
            self._append_point(name, float(arr[0]))
            self._write_history_to_figure(name)
      viewports = compute_viewports(len(self._term_names), viewer.viewport, self._plot_cfg)
      figures.extend(
        (viewports[i], self._figures[self._term_names[i]])
        for i in range(min(len(viewports), len(self._term_names), self._plot_cfg.max_viewports))
      )
    viewer.set_figures(figures)
    self._figures_dirty = True

  def _record_velocity(self) -> None:
    env = self.env.unwrapped
    robot = env.scene["robot"]
    cmd = env.command_manager.get_term("twist").vel_command_b[0]
    lin = robot.data.root_link_lin_vel_b[0]
    yaw = robot.data.root_link_ang_vel_b[0, 2]
    commanded = (float(cmd[0]), float(cmd[1]), float(cmd[2]))
    actual = (float(lin[0]), float(lin[1]), float(yaw))
    self._vel_readout = (*commanded, *actual)
    if self._is_paused:
      return
    for (name, _unit), c, v in zip(_VEL_TRACE, commanded, actual, strict=True):
      self._vel_cmd[name].append(c)
      self._vel_now[name].append(v)
      self._write_velocity_figure(name)

  def _write_velocity_figure(self, name: str) -> None:
    fig = self._vel_figures[name]
    cmd = self._vel_cmd[name]
    now = self._vel_now[name]
    n = len(cmd)
    fig.linepnt[0] = n
    fig.linepnt[1] = n
    for i in range(n):
      x = float(-i)
      fig.linedata[0][2 * i] = x
      fig.linedata[0][2 * i + 1] = float(cmd[-1 - i])
      fig.linedata[1][2 * i] = x
      fig.linedata[1][2 * i + 1] = float(now[-1 - i])
    samples = (*cmd, *now)
    lo = min(samples)
    hi = max(samples)
    span = max(hi - lo, 0.2)
    pad = 0.15 * span
    fig.range[0][0] = float(-(max(n, 2) - 1))
    fig.range[0][1] = 0.0
    fig.range[1][0] = float(lo - pad)
    fig.range[1][1] = float(hi + pad)

  def _velocity_figure_pairs(self, viewer: mujoco.viewer.Handle):
    rect = viewer.viewport
    if rect is None or rect.width <= 0 or rect.height <= 0:
      return
    height = max(int(rect.height * 0.22), 140)
    width = rect.width // len(_VEL_TRACE)
    bottom = rect.bottom + rect.height - height
    for index, (name, _unit) in enumerate(_VEL_TRACE):
      viewport = mujoco.MjrRect(
        left=rect.left + index * width,
        bottom=bottom,
        width=width,
        height=height,
      )
      yield viewport, self._vel_figures[name]


def _wire_keyboard(env: ManagerBasedRlEnv, keys: _X11Keyboard, cfg: GamepadPlayConfig) -> None:
  term = env.command_manager.get_term("twist")
  teleop = _TeleopTwist(
    cfg.speed,
    cfg.turn,
    strafe_speed=cfg.strafe_speed,
    lin_accel=cfg.lin_accel,
    strafe_accel=cfg.strafe_accel,
    ang_accel=cfg.ang_accel,
  )

  def compute(dt: float, env_ids: torch.Tensor | None = None) -> None:
    del env_ids
    target_changed = teleop.update(keys.snapshot(), keys.code_to_name)
    teleop.step(dt)
    if target_changed:
      vx, vy, yaw = teleop.command()
      tx, ty, tw = teleop.target()
      print(
        f"[cmd] speed={teleop.speed:.3f} strafe={teleop.strafe_speed:.3f} "
        f"turn={teleop.turn:.3f} | "
        f"vx={vx:+.2f} vy={vy:+.2f} wz={yaw:+.2f} "
        f"(tgt {tx:+.2f} {ty:+.2f} {tw:+.2f})"
      )
    vx, vy, yaw = teleop.command()
    term.vel_command_b[:, 0] = vx
    term.vel_command_b[:, 1] = vy
    term.vel_command_b[:, 2] = yaw
    term.is_standing_env[:] = abs(vx) < 1e-6 and abs(vy) < 1e-6 and abs(yaw) < 1e-6
    term.time_left[:] = 1.0e6
    term._update_metrics()

  term.compute = compute  # type: ignore[method-assign]


def _save_mujoco_log(dest_dir: Path) -> None:
  """Move the log MuJoCo writes into the working directory."""
  src = Path.cwd() / "MUJOCO_LOG.TXT"
  dest = dest_dir / "MUJOCO_LOG.TXT"
  if not src.is_file() or src.resolve() == dest.resolve():
    return
  dest.parent.mkdir(parents=True, exist_ok=True)
  shutil.move(src, dest)
  print(f"[log] MuJoCo log saved to {dest.resolve()}")


def main() -> None:
  configure_torch_backends()
  register_tasks()
  all_tasks = list_tasks()
  if len(sys.argv) > 1 and sys.argv[1] in all_tasks:
    task_id, remaining = sys.argv[1], sys.argv[2:]
  else:
    task_id, remaining = "RP1-AMP-Flat", sys.argv[1:]

  cfg = tyro.cli(
    GamepadPlayConfig,
    args=remaining,
    prog=f"{sys.argv[0]} {task_id}",
  )
  if task_id not in all_tasks:
    task_id = cfg.task_id
  if task_id not in all_tasks:
    raise ValueError(f"Unknown task {task_id!r}. Known: {all_tasks}")

  ckpt = Path(cfg.checkpoint_file).expanduser().resolve()
  if not ckpt.is_file():
    raise FileNotFoundError(ckpt)
  out_dir = ckpt.parent

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)
  env_cfg.scene.num_envs = cfg.num_envs
  env_cfg.episode_length_s = 1.0e9
  cmd = env_cfg.commands["twist"]
  if not isinstance(cmd, UniformVelocityCommandCfg):
    raise TypeError(f"Unexpected command cfg: {type(cmd)}")
  cmd.rel_standing_envs = 0.0
  cmd.resampling_time_range = (1.0e9, 1.0e9)

  keys = _X11Keyboard()
  env: ManagerBasedRlEnv | None = None
  try:
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    _wire_keyboard(env, keys, cfg)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(task_id)
    if runner_cls is None:
      raise RuntimeError(f"Task {task_id} has no runner class.")
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    print(f"[INFO] Loaded {ckpt.name} | task={task_id}")
    print(
      "\n".join(
        [
          "u    i    o",
          "j    k    l",
          "m    ,    .",
          "",
          "Shift + those keys strafes (U I O / J K L / M < >).",
          "Control + J K L (or u i o …): lateral only.",
          "q/z speed ±10%, w/x linear ±10%, a/d strafe ±10%, e/c yaw ±10%.",
          "any other key stops. vx/vy/wz ramp with --lin-accel / --strafe-accel / --ang-accel.",
          f"speed={cfg.speed:.2f} m/s   strafe="
          f"{cfg.speed if cfg.strafe_speed is None else cfg.strafe_speed:.2f} m/s   "
          f"turn={cfg.turn:.2f} rad/s   "
          f"accel lin={cfg.lin_accel:.1f} strafe="
          f"{cfg.lin_accel if cfg.strafe_accel is None else cfg.strafe_accel:.1f} "
          f"ang={cfg.ang_accel:.1f}",
          "Enter resets the robot.",
          "The window top shows command, body-frame velocity, and their curves.",
          f"Outputs: {out_dir}",
        ]
      )
    )
    _KeyboardViewer(wrapped, policy).run()
  finally:
    keys.close()
    if env is not None:
      env.close()
    _save_mujoco_log(out_dir)


if __name__ == "__main__":
  main()
