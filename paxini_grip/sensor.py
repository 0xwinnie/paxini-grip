"""Tactile sensor readers for the press rig.

Two interchangeable hardware backends feed the same ``SensorBatch`` format:

* ``backend="paxini-sdk"`` -> ``PaxiniSensorReader`` (community paxini-sdk,
  verified on PXSR-STDOTO4B + DP-S2015-Elite hardware by its author)
* ``backend="inhouse"``    -> ``InhouseSensorReader`` (this repo's own GEN3 SDK:
  ``paxini_grip.boards.HighSpeedBoard`` / ``SerialBoard``)
* ``backend="auto"``       -> paxini-sdk if installed, else in-house

Details:

* ``PaxiniSensorReader`` — real hardware via paxini-sdk
  (https://github.com/Jingyi-Z/paxini-sdk, ``pip install paxini-sdk``).
  Default backend is the High-Speed Communication Board (PXSR-STDOTO4B)
  using ``HighSpeedHandBoard.stream_auto_push()``; a ``serial-converter``
  backend polls one ``SingleSensorBoard`` per port instead.
* ``MockSensorReader`` — runs ``BreadModel`` against the ``MockRig``
  trajectory so the whole pipeline works without hardware.

paxini-sdk API used (verified against paxini-sdk 0.1.0 source):
  HighSpeedHandBoard(port, baudrate=921600).open()/.close()
  .read_version() -> str
  .calibrate()                     zero baseline at current load (no auto-push running)
  .read_auto_push_config() -> AutoPushConfig(active_modules=[idx...], point_counts={idx: n})
  .stream_auto_push(config=..., duration=None) -> Iterator[AutoPushFrame]
  AutoPushFrame.resultant_forces_newtons   {module_name: (fx, fy, fz)}  N
  AutoPushFrame.distributed_forces_newtons {module_name: [(fx, fy, fz), ...]}  N
  paxini_sdk.registers.MODULE_NAMES[idx] -> e.g. "Index-Tip"
  SingleSensorBoard(port, sensor="PXSR-STDDP03G").calibrate()
  .read_resultant_force() -> (fx, fy, fz) counts; .read_distributed_force() -> [DistributedPoint(fx, fy, fz)] counts
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Sequence

import numpy as np

from .bread_model import BreadModel, frame_times
from .config import FORCE_LSB_N, N_SENSORS, SENSOR_BAUD, SENSOR_PART_CODE
from .gen import active_profile, get_profile


@dataclass
class SensorBatch:
    """A block of frames. Shapes: t (n,), fx/fy/fz (n, S), taxels_fz (n, S, n_taxels).

    ``n_taxels`` is 52 for the GEN3 DP-S2015-Elite and 85 for the GEN4 one (see :mod:`paxini_grip.gen`).
    """

    t: np.ndarray
    fx: np.ndarray
    fy: np.ndarray
    fz: np.ndarray
    taxels_fz: np.ndarray
    modules: List[str] = field(default_factory=list)

    @property
    def n_sensors(self) -> int:
        return self.fz.shape[1]

    def __len__(self) -> int:
        return len(self.t)

    @staticmethod
    def empty(n_sensors: int, modules=None, n_taxels: Optional[int] = None) -> "SensorBatch":
        z = np.zeros((0, n_sensors))
        nt = active_profile().n_taxels if n_taxels is None else n_taxels
        return SensorBatch(np.zeros(0), z, z.copy(), z.copy(), np.zeros((0, n_sensors, nt)), list(modules or []))

    @staticmethod
    def from_rows(rows: Sequence[tuple], modules: List[str]) -> "SensorBatch":
        if not rows:
            return SensorBatch.empty(len(modules), modules)
        t = np.array([r[0] for r in rows])
        res = np.stack([r[1] for r in rows])          # (n, S, 3)
        tax = np.stack([r[2] for r in rows])          # (n, S, 52)
        return SensorBatch(t, res[:, :, 0], res[:, :, 1], res[:, :, 2], tax, list(modules))


def frame_to_row(frame, modules: Sequence[str], t: Optional[float] = None) -> tuple:
    """Convert a paxini-sdk ``AutoPushFrame`` into (t, resultant (S,3), taxel_fz (S,n_taxels))."""
    res = frame.resultant_forces_newtons
    dist = frame.distributed_forces_newtons
    n_tax = active_profile().n_taxels
    r = np.full((len(modules), 3), np.nan)
    tx = np.full((len(modules), n_tax), np.nan)
    for i, name in enumerate(modules):
        if name in res:
            r[i] = res[name]
        pts = dist.get(name)
        if pts:
            fz = np.array([p[2] for p in pts[:n_tax]], dtype=float)
            tx[i, : len(fz)] = fz
    return (time.monotonic() if t is None else t, r, tx)


class _ThreadedReader:
    """Shared ring-buffer/capture machinery for hardware readers."""

    def __init__(self):
        self.modules: List[str] = []
        self._ring: Deque[tuple] = deque(maxlen=2000)
        self._capture: Optional[list] = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[BaseException] = None

    def _push(self, row: tuple):
        with self._lock:
            self._ring.append(row)
            if self._capture is not None:
                self._capture.append(row)

    def start_capture(self):
        with self._lock:
            self._capture = []

    def stop_capture(self) -> SensorBatch:
        with self._lock:
            rows, self._capture = self._capture or [], None
        return SensorBatch.from_rows(rows, self.modules)

    def latest(self, seconds: float = 2.0) -> SensorBatch:
        now = time.monotonic()
        with self._lock:
            rows = [r for r in self._ring if r[0] >= now - seconds]
        return SensorBatch.from_rows(rows, self.modules)

    def read_static_fz(self, duration: float = 0.15) -> np.ndarray:
        time.sleep(duration)
        b = self.latest(duration)
        if len(b) == 0:
            raise RuntimeError("no sensor frames received" + (f": {self.error}" if self.error else ""))
        return np.nanmean(b.fz, axis=0)

    def rate_hz(self) -> float:
        b = self.latest(2.0)
        return (len(b) - 1) / (b.t[-1] - b.t[0]) if len(b) > 2 else 0.0

    def _start_thread(self, target):
        self._stop.clear()
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()

    def _join(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None


def quiesce_high_speed_board(
    board,
    *,
    attempts: int = 4,
    quiet_s: float = 0.08,
    force_disable: bool = False,
) -> bool:
    """Stop lingering GEN4 auto-push traffic and confirm the serial RX buffer is idle.

    Checks whether the serial bus is already silent before sending
    ``disable_auto_push()``, avoiding stray ``0x10`` write-ACK frames on a freshly
    plugged board. When auto-push is active (~100 KB/s with 4 fingertips),
    sends ``disable_auto_push()`` and drains the RX buffer until ``in_waiting == 0``.
    """
    disable = getattr(board, "disable_auto_push", None)
    transport = getattr(board, "transport", None)
    if not callable(disable) and transport is None:
        return True

    if transport is not None and not force_disable:
        try:
            transport.reset_input()
        except Exception:
            pass
        if quiet_s > 0:
            time.sleep(min(quiet_s, 0.04))
        try:
            if int(transport.ser.in_waiting) == 0:
                return True
        except Exception:
            return True

    for _ in range(max(1, attempts)):
        if callable(disable):
            try:
                disable()
            except Exception:
                pass
        if transport is None:
            return True
        if quiet_s > 0:
            time.sleep(quiet_s)
        try:
            transport.reset_input()
        except Exception:
            pass
        if quiet_s > 0:
            time.sleep(min(quiet_s, 0.05))
        try:
            waiting = int(transport.ser.in_waiting)
        except Exception:
            return True
        if waiting == 0:
            return True
        try:
            transport.reset_input()
        except Exception:
            pass
    return False


def board_call_with_retry(
    board,
    fn,
    *args,
    retries: int = 3,
    quiet_s: float = 0.08,
    **kwargs,
):
    """Execute a High-Speed board register call, draining stale ACKs or auto-push on error."""
    last_exc: Optional[BaseException] = None
    transport = getattr(board, "transport", None)
    for attempt in range(max(1, retries)):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= max(1, retries):
                raise
            # A stale 0x10 write-ACK (FrameError) only needs an RX flush, not another 0x10 write.
            if "func code 0x10" in str(exc) and transport is not None:
                try:
                    time.sleep(0.05)
                    transport.reset_input()
                except Exception:
                    pass
            else:
                quiesce_high_speed_board(board, attempts=3, quiet_s=quiet_s, force_disable=True)
    raise last_exc  # pragma: no cover


def read_high_speed_board_info(
    board,
    *,
    calibrate: bool = False,
    retries: int = 3,
):
    """Safely quiesce a High-Speed board and read ``(firmware, AutoPushConfig)``."""
    quiesce_high_speed_board(board, attempts=4, quiet_s=0.06)
    firmware = board_call_with_retry(board, board.read_version, retries=retries)
    config = board_call_with_retry(board, board.read_auto_push_config, retries=retries)
    if calibrate:
        board_call_with_retry(board, board.calibrate, retries=retries)
        # GEN4 4-finger calibration can emit a trailing 0x17 response / busy window;
        # settle briefly and flush RX so enable_auto_push() never reads stale 0x17 bytes.
        time.sleep(0.18)
        transport = getattr(board, "transport", None)
        if transport is not None:
            try:
                transport.reset_input()
            except Exception:
                pass
    return firmware, config


def stream_auto_push_resilient(
    board,
    *,
    config=None,
    duration: Optional[float] = None,
    per_frame_timeout: float = 0.5,
):
    """Stream GEN4/GEN3 auto-push frames even if one fingertip reports a health flag (e.g. 0x17).

    Delegates to ``board.stream_auto_push(config=config, ...)`` on healthy boards. In ``paxini-sdk``,
    ``enable_auto_push()`` inspects the *first* streaming ``AA 56`` frame and raises
    ``DeviceError("auto-push reg write failed, code 0x..")`` whenever ``error_code != 0``
    (for instance, if a single fingertip FPC cable is loose or pegged at 25.5 N saturation).
    When that happens, the board is already actively streaming valid 91 Hz frames for the
    healthy fingers, so this generator falls back cleanly to reading the live ``AA 56`` stream.
    """
    from paxini_sdk import AutoPushFrame
    from paxini_sdk.exceptions import DeviceError, FrameError, TimeoutError as PaxiniTimeoutError
    from paxini_sdk.protocol import parse_auto_push

    if config is None:
        config = board.read_auto_push_config()

    yielded_any = False
    start_t = time.monotonic()
    stream_kwargs = {"config": config}
    if duration is not None:
        stream_kwargs["duration"] = duration
    try:
        for frame in board.stream_auto_push(**stream_kwargs):
            yielded_any = True
            yield frame
        return
    except DeviceError as exc:
        if yielded_any or "auto-push reg write failed" not in str(exc):
            raise
        code_hex = f"0x{getattr(exc, 'code', 0):02X}"
        print(
            f"  [WARN] GEN4 board reported sensor warning {code_hex} on auto-push start "
            "(likely a loose/saturated fingertip cable) — streaming healthy fingers anyway!",
            flush=True,
        )

    # Note: board.stream_auto_push's finally block did not run enable->disable cleanly,
    # or if it did, re-send the raw REG_AUTO_PUSH=1 write without aborting on non-zero error_code.
    from paxini_sdk import registers
    from paxini_sdk.protocol import FUNC_WRITE_SIMPLE, RESP_HEAD_AUTO_PUSH, build_simple_request

    req = build_simple_request(FUNC_WRITE_SIMPLE, registers.REG_AUTO_PUSH, data=b"\x01")
    try:
        board.transport.transaction(
            req,
            expected_head=RESP_HEAD_AUTO_PUSH,
            response_delay=0.05,
            timeout=getattr(board, "response_timeout", 1.0),
        )
    except Exception:
        pass

    try:
        while True:
            if duration is not None and (time.monotonic() - start_t) >= duration:
                return
            try:
                raw = board.transport.read_auto_push_frame(timeout=per_frame_timeout)
            except PaxiniTimeoutError:
                continue
            try:
                parsed = parse_auto_push(raw)
            except FrameError:
                continue
            yield AutoPushFrame(
                config=config,
                error_code=parsed.error_code,
                valid_data=parsed.valid_data,
                raw=parsed.raw,
            )
    finally:
        try:
            board.disable_auto_push()
        except Exception:
            pass


class PaxiniSensorReader(_ThreadedReader):
    """Real Paxini fingertips through the High-Speed Communication Board.

    ASSUMPTION: the three fingertips are plugged into three module slots of the
    PXSR-STDOTO4B and show up as active modules. Pass ``modules=[...]`` with
    the names from ``paxini_sdk.registers.MODULE_NAMES`` to pin the order
    (sensor 0/1/2 = left/centre/right on the probe head); otherwise the first
    ``n_sensors`` active modules are used in board order.
    """

    def __init__(self, port: str, modules: Optional[List[str]] = None, n_sensors: int = N_SENSORS,
                 calibrate: bool = True, baud: int = SENSOR_BAUD):
        super().__init__()
        self.port, self.req_modules, self.n_sensors = port, modules, n_sensors
        self.do_calibrate, self.baud = calibrate, baud
        self.board = None
        self.version = ""
        self.config = None

    def open(self) -> "PaxiniSensorReader":
        from paxini_sdk import HighSpeedHandBoard
        from paxini_sdk import registers

        self.board = HighSpeedHandBoard(self.port, self.baud)
        self.board.open()
        try:
            self.version, self.config = read_high_speed_board_info(
                self.board, calibrate=self.do_calibrate
            )
            active = [registers.MODULE_NAMES[m] for m in self.config.active_modules]
            if self.req_modules:
                missing = [m for m in self.req_modules if m not in active]
                if missing:
                    raise RuntimeError(f"modules {missing} not active; board reports {active}")
                self.modules = list(self.req_modules)
            else:
                if not active:
                    raise RuntimeError("High-Speed board reports no active modules (check sensor cables)")
                self.modules = active[: self.n_sensors]
        except Exception:
            self.board.close()
            self.board = None
            raise
        self._start_thread(self._run)
        return self

    def _run(self):
        gen = stream_auto_push_resilient(self.board, config=self.config)
        try:
            for frame in gen:
                if self._stop.is_set():
                    break
                self._push(frame_to_row(frame, self.modules))
        except BaseException as e:  # surface errors to the UI instead of dying silently
            self.error = e
        finally:
            gen.close()  # runs the SDK's disable_auto_push()

    def recalibrate(self):
        """Stop streaming, re-zero (probe in free air!), restart."""
        self._join()
        quiesce_high_speed_board(self.board, attempts=2, quiet_s=0.05)
        board_call_with_retry(self.board, self.board.calibrate, retries=3)
        self._start_thread(self._run)

    def close(self):
        self._join()
        if self.board:
            quiesce_high_speed_board(self.board, attempts=2, quiet_s=0.04)
            self.board.close()
            self.board = None


class SerialConverterReader(_ThreadedReader):
    """Fallback: one Serial Converter Board per fingertip, polled round-robin."""

    def __init__(self, ports: Sequence[str], calibrate: bool = True, baud: int = SENSOR_BAUD):
        super().__init__()
        self.ports, self.do_calibrate, self.baud = list(ports), calibrate, baud
        self.boards = []

    def open(self):
        from paxini_sdk import SingleSensorBoard

        for p in self.ports:
            b = SingleSensorBoard(p, self.baud, sensor=SENSOR_PART_CODE)
            b.open()
            if self.do_calibrate:
                b.calibrate()
            self.boards.append(b)
        self.modules = [f"port:{p}" for p in self.ports]
        self._start_thread(self._run)
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                r = np.zeros((len(self.boards), 3))
                n_tax = active_profile().n_taxels
                tx = np.full((len(self.boards), n_tax), np.nan)
                for i, b in enumerate(self.boards):
                    r[i] = np.array(b.read_resultant_force(), float) * FORCE_LSB_N
                    pts = b.read_distributed_force()
                    tx[i, : len(pts)] = [p.fz * FORCE_LSB_N for p in pts[:n_tax]]
                self._push((time.monotonic(), r, tx))
        except BaseException as e:
            self.error = e

    def close(self):
        self._join()
        for b in self.boards:
            b.close()


class InhouseSensorReader(_ThreadedReader):
    """Real fingertips through this repo's in-house SDK (``paxini_grip.boards``).

    Uses ``HighSpeedBoard.read_layout()`` / ``.calibrate()`` / ``.stream()``
    (yielding ``HandFrame`` with ``ModuleReading(fx, fy, fz, distributed)`` in N),
    or ``SerialBoard`` (one per port) when ``board="serial"``. Optional host-side
    software tare via ``HighSpeedBoard.capture_software_tare()``.
    """

    def __init__(self, port, modules: Optional[List[str]] = None, n_sensors: int = N_SENSORS,
                 calibrate: bool = True, board: Optional[str] = None, software_tare: bool = False,
                 baud: Optional[int] = None, generation: Optional[int] = None):
        super().__init__()
        self.prof = active_profile() if generation is None else get_profile(generation)
        # GEN4: the High-Speed board's GEN4 firmware is undocumented, so default to the request/response board
        board = board or ("serial" if self.prof.gen == 4 else "high-speed")
        baud = baud or self.prof.baud
        self.ports = [port] if isinstance(port, str) else list(port)
        self.req_modules, self.n_sensors = modules, n_sensors
        self.do_calibrate, self.board_kind = calibrate, board
        self.software_tare, self.baud = software_tare, baud
        self.boards: list = []
        self.version = ""

    def open(self) -> "InhouseSensorReader":
        from .boards import HighSpeedBoard, SerialBoard
        from .protocol import MODULE_NAMES

        if self.board_kind == "serial":
            for p in self.ports:
                b = SerialBoard(p, baudrate=self.baud, sensor=self.prof.part_code or self.prof.model,
                                generation=self.prof.gen)
                b.open()
                if self.do_calibrate:
                    b.calibrate()
                self.boards.append(b)
            self.modules = [f"port:{p}" for p in self.ports]
            self._start_thread(self._run_serial)
            return self
        b = HighSpeedBoard(self.ports[0], self.baud)
        b.open()
        self.boards = [b]
        self.version = b.read_version()
        if self.do_calibrate:
            b.calibrate()  # probe must be in free air
        layout = b.read_layout()
        active = [MODULE_NAMES[m] for m in layout.active_modules]
        if self.req_modules:
            missing = [m for m in self.req_modules if m not in active]
            if missing:
                raise RuntimeError(f"modules {missing} not active; board reports {active}")
            self.modules = list(self.req_modules)
        else:
            if not active:
                raise RuntimeError("High-Speed board reports no active modules (check sensor cables)")
            self.modules = active[: self.n_sensors]
        if self.software_tare:
            b.capture_software_tare()
        self._start_thread(self._run_hs)
        return self

    def _hand_frame_row(self, frame) -> tuple:
        r = np.full((len(self.modules), 3), np.nan)
        n_tax = self.prof.n_taxels
        tx = np.full((len(self.modules), n_tax), np.nan)
        for i, name in enumerate(self.modules):
            m = frame.modules.get(name)
            if m is None:
                continue
            r[i] = (m.fx, m.fy, m.fz)
            if m.n_points:
                fz = np.asarray(m.distributed[:n_tax, 2], dtype=float)
                tx[i, : len(fz)] = fz
        return (time.monotonic(), r, tx)

    def _run_hs(self):
        from .exceptions import PaxiniError

        board = self.boards[0]
        while not self._stop.is_set():
            gen = board.stream()
            try:
                for frame in gen:
                    if self._stop.is_set():
                        break
                    self._push(self._hand_frame_row(frame))
            except PaxiniError as e:  # bad frame / timeout: note it and restart the stream
                self.error = e
            except BaseException as e:
                self.error = e
                break
            finally:
                gen.close()  # runs disable_auto_push()

    def _run_serial(self):
        try:
            while not self._stop.is_set():
                rows = [b.read_once() for b in self.boards]
                r = np.array([[f.first_module().fx, f.first_module().fy, f.first_module().fz] for f in rows])
                n_tax = self.prof.n_taxels
                tx = np.full((len(rows), n_tax), np.nan)
                for i, f in enumerate(rows):
                    d = f.first_module().distributed
                    tx[i, : min(len(d), n_tax)] = d[:n_tax, 2]
                self._push((time.monotonic(), r, tx))
        except BaseException as e:
            self.error = e

    def recalibrate(self):
        self._join()
        for b in self.boards:
            b.calibrate()
        self._start_thread(self._run_serial if self.board_kind == "serial" else self._run_hs)

    def close(self):
        self._join()
        for b in self.boards:
            b.close()


def paxini_sdk_available() -> bool:
    try:
        import paxini_sdk  # noqa: F401

        return True
    except ImportError:
        return False


def detect_paxini_port(default: str = "/dev/ttyUSB1") -> str:
    """Return the first attached USB serial port (macOS usbmodem/usbserial or Linux ttyACM/ttyUSB)."""
    import glob

    candidates = sorted(
        glob.glob("/dev/cu.usbmodem*")
        + glob.glob("/dev/cu.usbserial*")
        + glob.glob("/dev/ttyACM*")
        + glob.glob("/dev/ttyUSB*")
    )
    return candidates[0] if candidates else default


def open_sensor_reader(port: str, backend: str = "auto", modules: Optional[List[str]] = None,
                       calibrate: bool = True, n_sensors: int = N_SENSORS, gen: Optional[int] = None,
                       board: Optional[str] = None, baud: Optional[int] = None):
    """Open a hardware reader. backend: auto | paxini-sdk | inhouse.

    ``gen`` (3 or 4, default = the active generation) selects the sensor generation.
    Both GEN3 and GEN4 High-Speed Communication Boards (e.g. ADAPTER_FW02.40, 2x85 taxels @ ~91 Hz)
    are supported via ``paxini-sdk``; pass ``board="serial"`` (or comma-separated ports) to use
    the in-house single-channel request/response ``SerialBoard``.
    """
    prof = active_profile() if gen is None else get_profile(gen)
    multi_port = isinstance(port, str) and "," in port
    if backend == "auto":
        if board == "serial" or multi_port:
            backend = "inhouse"
        else:
            backend = "paxini-sdk" if paxini_sdk_available() else "inhouse"
    if backend == "paxini-sdk":
        if board == "serial" or multi_port:
            raise ValueError("paxini-sdk HighSpeedHandBoard expects a single high-speed port; use --sensor-backend inhouse for serial boards")
        return PaxiniSensorReader(port, modules=modules, n_sensors=n_sensors, calibrate=calibrate,
                                  baud=baud or SENSOR_BAUD).open()
    if backend == "inhouse":
        ports = port.split(",") if multi_port else port
        return InhouseSensorReader(ports, modules=modules, n_sensors=n_sensors, calibrate=calibrate,
                                   board=board, baud=baud, generation=prof.gen).open()
    raise ValueError(f"unknown sensor backend {backend!r}")


class MockSensorReader:
    """Simulated fingertips. Needs the ``MockRig`` (for depth) and a ``BreadModel``."""

    def __init__(self, rig, model: BreadModel, hz: float = 80.0, quantize: bool = True):
        self.rig, self.model, self.hz, self.quantize = rig, model, hz, quantize
        self.modules = [f"mock-{i}" for i in range(model.n)]
        self._t0: Optional[float] = None
        self._rng = np.random.default_rng(None if model.spec.seed is None else model.spec.seed + 1)
        self.error = None

    def open(self):
        return self

    def close(self):
        pass

    def set_model(self, model: BreadModel):
        self.model = model

    def start_capture(self):
        self._t0 = self.rig.t

    def stop_capture(self) -> SensorBatch:
        t0, t1 = self._t0 if self._t0 is not None else self.rig.t, self.rig.t
        self._t0 = None
        if t1 <= t0:
            return SensorBatch.empty(self.model.n, self.modules)
        t = frame_times(t0, t1, self._rng, self.hz)
        tt, pp = self.rig.trajectory(t0, t1)
        pos = np.interp(t, tt, pp)
        o = self.model.simulate(t, pos, quantize=self.quantize)
        return SensorBatch(t, o["fx"], o["fy"], o["fz"], o["taxels_fz"], self.modules)

    def read_static_fz(self, duration: float = 0.15) -> np.ndarray:
        f = self.model.static_fz(self.rig.position())
        f = f + self._rng.normal(0, 0.03, size=f.shape) * (f > 0.02)
        lsb = self.model.prof.resultant_lsb_n
        return np.round(f / lsb) * lsb if self.quantize else f

    def rate_hz(self) -> float:
        return self.hz
