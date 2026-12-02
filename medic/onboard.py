"""The on-board loop: camera frames in, stored records out (SG-14, SG-15).

    camera -> bounded queue -> worker: pair with telemetry, send to the backend

The backend, the same code running on the Pi, does the detection and the
storage. This loop only has to keep up with the camera without ever
blocking it:

- frames arrive at a fixed rate and wait in a queue of at most 10
- when the queue is full the new frame is skipped and the skip is logged
- every frame gets an ID before it is sent, so sending it again after a
  timeout cannot store it twice
- a frame that still cannot be delivered is written to a spool folder and
  sent later, so a backend restart does not lose it
- every 5 s a line goes to the processing log: frames in, processed and
  skipped, queue depth, latency, memory and CPU

Nothing here imports Flask or the database. The sender is a plain function,
which is how the tests run the loop against an in-process backend.
"""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from medic.geo import TelemetryLog, TelemetrySample

log = logging.getLogger("medic.onboard")

IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp")
LOG_COLUMNS = ("time", "elapsed_s", "frames_in", "processed", "failed", "skipped", "spooled",
               "queue_depth", "fps_in", "fps_out", "latency_ms_mean", "latency_ms_max",
               "process_mb", "ram_percent", "cpu_percent")


class Rejected(Exception):
    """The backend looked at the frame and refused it (a broken image, an
    unknown inspection). Sending it again would get the same answer, so it is
    logged and dropped instead of retried or spooled."""


@dataclass
class Frame:
    captured_at: float
    name: str
    data: bytes  # encoded image, as it will be stored

    @property
    def frame_uuid(self) -> str:
        """The same frame always gets the same ID, also after a restart."""
        digest = hashlib.sha256(self.data).hexdigest()
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"medic-frame:{digest}:{self.captured_at:.3f}"))


# ------------------------------------------------------------- frame sources


class FolderSource:
    """Plays the images in a folder at a fixed rate. Used on the bench to
    feed the loop a known load (SG-14 asks for 10 frames/s)."""

    def __init__(self, folder, fps: float = 10.0, loop: bool = False):
        self.files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_TYPES)
        if not self.files:
            raise FileNotFoundError(f"no images in {folder}")
        self.period = 1.0 / fps
        self.loop = loop

    def frames(self, stop: threading.Event):
        due = time.monotonic()
        while not stop.is_set():
            for path in self.files:
                if stop.wait(max(0.0, due - time.monotonic())):
                    return
                due += self.period
                yield Frame(time.time(), path.name, path.read_bytes())
            if not self.loop:
                return


class CameraSource:
    """A camera index, video file or stream URL through OpenCV. If the camera
    stops answering it is reopened, and the gap is logged as a fault."""

    def __init__(self, device, fps: float = 10.0, width: int = 1920, height: int = 1080,
                 jpeg_quality: int = 90):
        self.device = int(device) if str(device).isdigit() else device
        self.period = 1.0 / fps
        self.size = (width, height)
        self.jpeg_quality = jpeg_quality

    def _open(self):
        cap = cv2.VideoCapture(self.device)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])
        return cap

    def frames(self, stop: threading.Event):
        cap, count, due = self._open(), 0, time.monotonic()
        try:
            while not stop.is_set():
                if stop.wait(max(0.0, due - time.monotonic())):
                    return
                due = max(due + self.period, time.monotonic())
                ok, image = cap.read()
                captured_at = time.time()
                if not ok:
                    if isinstance(self.device, str) and not self.device.startswith(("rtsp", "http", "udp")):
                        return  # a video file that has ended
                    log.error("camera %s gave no frame, reopening it", self.device)
                    cap.release()
                    if stop.wait(1.0):
                        return
                    cap = self._open()
                    continue
                ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
                if ok:
                    count += 1
                    yield Frame(captured_at, f"frame_{count:06d}.jpg", buf.tobytes())
        finally:
            cap.release()


# ---------------------------------------------------------------- telemetry


class JsonlTelemetry:
    """Follows a file that gets one JSON object per line, for example
    {"timestamp": 1800000000.0, "lat": 40.7449, "lon": -74.0256, "alt_m": 8.0,
     "heading_deg": 13.0, "tilt_deg": 0.0, "fix": true}
    Whatever reads the flight controller only has to append lines like that."""

    def __init__(self, path, keep: int = 2000):
        self.path = Path(path)
        self.keep = keep
        self.samples = TelemetryLog()
        self._offset = 0

    def _read_new(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                f.seek(self._offset)
                while True:
                    line = f.readline()
                    if not line.endswith("\n"):
                        break  # a line still being written, read it next time
                    self._offset = f.tell()
                    try:
                        self.samples.add(TelemetrySample.from_dict(json.loads(line)))
                    except (ValueError, TypeError, KeyError):
                        log.warning("skipped a telemetry line that could not be read")
        except OSError:
            return
        extra = len(self.samples.samples) - self.keep
        if extra > 0:
            self.samples = TelemetryLog(self.samples.samples[extra:])

    def sample_for(self, t: float) -> TelemetrySample | None:
        self._read_new()
        sample, _ = self.samples.nearest(t)
        return sample


class MavlinkTelemetry:
    """Position and heading straight from the flight controller.

    Needs pymavlink (pip install pymavlink). Written from the MAVLink message
    definitions and not yet tried against the Pixhawk, so check the values
    on the bench before trusting them (the test plan lists MAVLink as subject
    to verification). Altitude is relative to the home position, which is
    only height above the road on level ground.
    """

    def __init__(self, connection: str, tilt_deg: float = 0.0, keep: int = 2000):
        from pymavlink import mavutil  # imported here so the rest works without it
        self.link = mavutil.mavlink_connection(connection)
        self.tilt_deg = tilt_deg
        self.keep = keep
        self.samples = TelemetryLog()
        self.fix = False
        self._lock = threading.Lock()
        threading.Thread(target=self._listen, name="mavlink", daemon=True).start()

    def _listen(self) -> None:
        while True:
            msg = self.link.recv_match(type=["GLOBAL_POSITION_INT", "GPS_RAW_INT"], blocking=True, timeout=5)
            if msg is None:
                continue
            if msg.get_type() == "GPS_RAW_INT":
                self.fix = msg.fix_type >= 3
                continue
            sample = TelemetrySample(
                timestamp=time.time(), lat=msg.lat / 1e7, lon=msg.lon / 1e7,
                alt_m=msg.relative_alt / 1000.0,
                heading_deg=(msg.hdg / 100.0) if msg.hdg != 65535 else 0.0,
                tilt_deg=self.tilt_deg, fix=self.fix)
            with self._lock:
                self.samples.add(sample)
                if len(self.samples.samples) > self.keep:
                    self.samples = TelemetryLog(self.samples.samples[-self.keep // 2:])

    def sample_for(self, t: float) -> TelemetrySample | None:
        with self._lock:
            sample, _ = self.samples.nearest(t)
        return sample


def upload_fields(frame: Frame, sample: TelemetrySample | None) -> dict:
    """Form fields for POST /inspections/<id>/images."""
    fields = {"captured_at": f"{frame.captured_at:.3f}", "frame_uuid": frame.frame_uuid}
    if sample is not None:
        fields["telemetry_timestamp"] = f"{sample.timestamp:.3f}"
        fields["gps_fix"] = "1" if sample.fix else "0"
        fields["heading_deg"] = f"{sample.heading_deg:.1f}"
        if sample.alt_m is not None:
            fields["altitude_m"] = f"{sample.alt_m:.2f}"
        if sample.tilt_deg is not None:
            fields["tilt_deg"] = f"{sample.tilt_deg:.1f}"
        if sample.lat is not None and sample.lon is not None:
            fields["latitude"] = f"{sample.lat:.8f}"
            fields["longitude"] = f"{sample.lon:.8f}"
    return fields


# -------------------------------------------------------------------- spool


class Spool:
    """Frames that could not be delivered, kept on disk until they can be."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def put(self, frame: Frame, fields: dict) -> None:
        stem = self.folder / fields["frame_uuid"]
        stem.with_suffix(".jpg").write_bytes(frame.data)
        # the JSON goes last: a frame only counts as spooled once both files exist
        stem.with_suffix(".json").write_text(json.dumps({"name": frame.name, "fields": fields}))

    def __len__(self) -> int:
        return sum(1 for _ in self.folder.glob("*.json"))

    def drain(self, send) -> int:
        """Try to send everything waiting. Stops at the first failure."""
        sent = 0
        for meta_path in sorted(self.folder.glob("*.json")):
            image_path = meta_path.with_suffix(".jpg")
            try:
                meta = json.loads(meta_path.read_text())
                send(meta["fields"], meta["name"], image_path.read_bytes())
            except Exception as exc:
                log.warning("spooled frame %s still cannot be sent: %s", meta_path.stem[:8], exc)
                break
            image_path.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            sent += 1
        return sent


# ------------------------------------------------------------------- runner


def _resources() -> tuple[float | None, float | None, float | None]:
    """(this process in MB, system RAM in percent, CPU in percent)."""
    try:
        import psutil
    except ImportError:
        return None, None, None
    return (round(psutil.Process().memory_info().rss / 1e6, 1), psutil.virtual_memory().percent,
            psutil.cpu_percent(interval=None))


@dataclass
class OnboardRunner:
    """Runs one source to the end (or until stop is set) and returns totals.

    send(fields, name, data) delivers one frame and raises if it could not.
    """
    source: object
    send: object
    telemetry: object = None
    log_path: Path | None = None
    spool: Spool | None = None
    queue_size: int = 10
    report_every: float = 5.0
    retries: int = 2
    retry_wait: float = 0.5
    stop: threading.Event = field(default_factory=threading.Event)

    def __post_init__(self):
        self.queue: queue.Queue = queue.Queue(maxsize=self.queue_size)
        self.counts = {"frames_in": 0, "processed": 0, "failed": 0, "skipped": 0, "spooled": 0}
        self.max_queue_depth = 0
        self.latencies: list[float] = []
        self._window: list[float] = []
        self._lock = threading.Lock()
        self._capturing = True

    def _capture(self) -> None:
        try:
            for frame in self.source.frames(self.stop):
                with self._lock:
                    self.counts["frames_in"] += 1
                try:
                    self.queue.put_nowait(frame)
                    self.max_queue_depth = max(self.max_queue_depth, self.queue.qsize())
                except queue.Full:
                    with self._lock:
                        self.counts["skipped"] += 1
                    log.warning("skipped %s: the queue is full (%d waiting)", frame.name, self.queue_size)
        except Exception:
            log.exception("the frame source stopped with an error")
        finally:
            self._capturing = False

    def _deliver(self, frame: Frame) -> None:
        sample = self.telemetry.sample_for(frame.captured_at) if self.telemetry is not None else None
        fields = upload_fields(frame, sample)
        error = None
        for attempt in range(self.retries + 1):
            try:
                self.send(fields, frame.name, frame.data)
                taken = (time.time() - frame.captured_at) * 1000
                with self._lock:
                    self.counts["processed"] += 1
                    self.latencies.append(taken)
                    self._window.append(taken)
                return
            except Rejected as exc:
                with self._lock:
                    self.counts["failed"] += 1
                log.error("the backend refused %s: %s", frame.name, exc)
                return
            except Exception as exc:  # backend down, timeout, storage error
                error = exc
                if attempt < self.retries and self.stop.wait(self.retry_wait * (attempt + 1)):
                    break
        with self._lock:
            self.counts["failed"] += 1
        if self.spool is not None:
            self.spool.put(frame, fields)
            with self._lock:
                self.counts["spooled"] += 1
            log.error("could not deliver %s (%s), kept it in the spool", frame.name, error)
        else:
            log.error("could not deliver %s (%s) and there is no spool, the frame is lost", frame.name, error)

    def _report(self, writer, started: float, last: dict, final: bool = False) -> dict:
        with self._lock:
            now = dict(self.counts)
            window, self._window = self._window, []
        period = max(1e-6, time.monotonic() - last["at"])
        process_mb, ram, cpu = _resources()
        if writer is not None:
            writer.writerow([
                time.strftime("%Y-%m-%dT%H:%M:%S"), round(time.monotonic() - started, 1),
                now["frames_in"], now["processed"], now["failed"], now["skipped"], now["spooled"],
                self.queue.qsize(),
                round((now["frames_in"] - last["frames_in"]) / period, 2),
                round((now["processed"] - last["processed"]) / period, 2),
                round(sum(window) / len(window), 1) if window else "",
                round(max(window), 1) if window else "", process_mb, ram, cpu])
        return {"at": time.monotonic(), **now}

    def run(self) -> dict:
        started = time.monotonic()
        log_file = writer = None
        if self.log_path is not None:
            Path(self.log_path).parent.mkdir(parents=True, exist_ok=True)
            log_file = open(self.log_path, "w", newline="", encoding="utf-8")
            writer = csv.writer(log_file)
            writer.writerow(LOG_COLUMNS)
        _resources()  # the first CPU reading only starts the counter
        if self.spool is not None and len(self.spool):
            log.info("sent %d frame(s) left in the spool by an earlier run", self.spool.drain(self.send))

        capture = threading.Thread(target=self._capture, name="capture", daemon=True)
        capture.start()
        last = {"at": started, "frames_in": 0, "processed": 0}
        try:
            while self._capturing or not self.queue.empty():
                try:
                    frame = self.queue.get(timeout=0.1)
                except queue.Empty:
                    frame = None
                if frame is not None:
                    self._deliver(frame)
                if time.monotonic() - last["at"] >= self.report_every:
                    last = self._report(writer, started, last)
                    if log_file is not None:
                        log_file.flush()
                if self.stop.is_set() and not self._capturing and frame is None:
                    break
        finally:
            self.stop.set()
            capture.join(timeout=5)
            self._report(writer, started, last, final=True)
            if log_file is not None:
                log_file.close()

        elapsed = time.monotonic() - started
        times = sorted(self.latencies)
        return {
            **self.counts,
            "elapsed_s": round(elapsed, 1),
            "fps_out": round(self.counts["processed"] / elapsed, 2) if elapsed else None,
            "max_queue_depth": self.max_queue_depth,
            "latency_ms_mean": round(sum(times) / len(times), 1) if times else None,
            "latency_ms_p95": round(times[int(0.95 * (len(times) - 1))], 1) if times else None,
            "waiting_in_spool": len(self.spool) if self.spool is not None else 0,
            "log": str(self.log_path) if self.log_path else None,
        }
