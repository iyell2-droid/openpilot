#!/usr/bin/env python3
"""CarrotNavi (TMAP) map video -> small image for the C3X onroad map panel.

carrot_navi already publishes the app's MAP MAIN H.264 stream on the
carrotNaviMedia service (Carrot Web and the cluster HUD consume it too).
This process only runs work while ShowNavMap > 0: it decodes the stream in
software on the little cores and writes the newest picture to /dev/shm (RAM) as
raw YUV 4:2:0 planes at native resolution, at a bounded rate. No colour
conversion happens on the CPU: the UI uploads the planes as textures and a GPU
shader turns them into RGB. Nothing here feeds driving or the model.

The app's lane guidance and junction view images (PNG, sent only when they
change) are written next to the map as raw RGBA for the UI to draw on the map.

The map is only shown while CarrotNavi reports active route guidance
(carrotNavi.navigationStatus.guidanceActive). Without guidance, or when the app
is not connected, the preview is removed and decoding pauses.

File format: 8-byte header (uint16 width, uint16 height, uint32 pixel format,
little endian) followed by the pixels: FMT_RGB (w*h*3), FMT_I420 / FMT_I420_FULL
(Y w*h, then U and V (w/2)*(h/2) each; limited / full colour range) or FMT_RGBA (w*h*4).
"""
import os
import struct
import time
from pathlib import Path
from typing import Any

TMAP_PREVIEW_PATH = Path('/dev/shm/carrot_tmap_map.rgb')
FMT_RGB, FMT_I420, FMT_I420_FULL, FMT_RGBA = 0, 1, 2, 3
# CarrotNavi images drawn on the map panel: lane guidance and junction view.
NAV_IMAGE_NAMES = ('lane_bottom', 'crossroad_expanded', 'crossroad_minimized')
TMAP_PREVIEW_MAX_AGE = 1.5
MAP_KEY = ('render', 'map_main')
RAW_HEADER = struct.Struct('<HHI')
MAX_DIMENSION = 1920
WRITE_INTERVAL = 0.33  # about 3 Hz to /dev/shm
PREVIEW_MAX_WIDTH = 960  # keep the app's 960x540 size (no downscale)
PARAM_INTERVAL = 1.0
GUIDANCE_STALE_S = 3.0  # carrotNavi is published at 2 Hz; older status counts as "not guiding"
H264_FLAG_KEYFRAME = 1
MSG_IMAGE, MSG_CONFIG, MSG_FRAME, MSG_CLEAR = 1, 2, 3, 4


def tmap_preview_fresh(path: Path = TMAP_PREVIEW_PATH, max_age: float = TMAP_PREVIEW_MAX_AGE) -> bool:
  try:
    return 0 <= time.time() - path.stat().st_mtime < max_age  # noqa: TID251 - filesystem mtime is wall clock
  except OSError:
    return False


def nav_image_path(name: str) -> Path:
  return Path(f'/dev/shm/carrot_tmap_{name}.rgba')


def _frame_size(width: int, height: int, fmt: int) -> int:
  if fmt == FMT_RGB:
    return width * height * 3
  if fmt in (FMT_I420, FMT_I420_FULL):
    return width * height * 3 // 2 if width % 2 == 0 and height % 2 == 0 else -1
  if fmt == FMT_RGBA:
    return width * height * 4
  return -1


def read_tmap_preview(path: Path = TMAP_PREVIEW_PATH) -> tuple[int, int, int, bytes] | None:
  """Returns (width, height, pixel format, pixel bytes) or None if missing/invalid."""
  try:
    data = path.read_bytes()
  except OSError:
    return None
  if len(data) < RAW_HEADER.size:
    return None
  width, height, fmt = RAW_HEADER.unpack_from(data)
  pixels = data[RAW_HEADER.size:]
  if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION) or len(pixels) != _frame_size(width, height, fmt):
    return None
  return width, height, fmt, pixels


def clear_tmap_preview(path: Path = TMAP_PREVIEW_PATH) -> None:
  try:
    path.unlink()
  except OSError:
    pass


def clear_nav_images() -> None:
  for name in NAV_IMAGE_NAMES:
    clear_tmap_preview(nav_image_path(name))


def _write_raw(path: Path, width: int, height: int, fmt: int, pixels: bytes) -> None:
  temporary = path.with_suffix('.tmp')
  with open(temporary, 'wb') as f:
    f.write(RAW_HEADER.pack(width, height, fmt))
    f.write(pixels)
  os.replace(temporary, path)


def _field(data: Any, name: str, default: Any) -> Any:
  if isinstance(data, dict):
    return data.get(name, default)
  try:
    return getattr(data, name)
  except Exception:
    return default


def _preview_size(width: int, height: int) -> tuple[int, int]:
  if width <= PREVIEW_MAX_WIDTH or width <= 0:
    return width, height
  scaled = max(2, int(round(height * PREVIEW_MAX_WIDTH / width)) // 2 * 2)
  return PREVIEW_MAX_WIDTH, scaled


class TmapPreview:
  """Decode MAP MAIN access units; write the newest picture at a bounded rate."""

  def __init__(self, path: Path = TMAP_PREVIEW_PATH, write_interval: float = WRITE_INTERVAL) -> None:
    import av
    self._av = av
    self._path = path
    self._write_interval = write_interval
    self._codec = None
    self._config = b''
    self._session = ''
    self._waiting_keyframe = True
    self._next_write = 0.0
    self._guiding = True
    self._image_payloads: dict[str, bytes] = {}
    self.written = 0
    self.errors = 0

  def set_guidance(self, guiding: bool) -> None:
    """Only show the map during CarrotNavi route guidance."""
    if guiding == self._guiding:
      return
    self._guiding = guiding
    if not guiding:
      self.reset()  # resume from the next keyframe
      clear_tmap_preview(self._path)
      self.clear_images()

  def clear_images(self) -> None:
    self._image_payloads.clear()
    clear_nav_images()

  def reset(self) -> None:
    self._codec = None
    self._waiting_keyframe = True

  def consume(self, data: Any, now: float) -> bool:
    """Returns True when a new preview image was written."""
    if int(_field(data, 'schemaVersion', 0)) != 1:
      return False
    key = (str(_field(data, 'kind', '')), str(_field(data, 'name', '')))
    is_nav_image = key[0] == 'image' and key[1] in NAV_IMAGE_NAMES
    if key != MAP_KEY and not is_nav_image:
      return False
    if not self._guiding:
      return False
    session = str(_field(data, 'sessionId', '') or '')
    if session and session != self._session:
      self._session = session
      self._config = b''
      self.reset()
      self.clear_images()
    message_type = int(_field(data, 'messageType', 0))
    if is_nav_image:
      return self._consume_image(key[1], data, message_type)
    if not bool(_field(data, 'present', False)) or message_type == MSG_CLEAR:
      self.reset()
      clear_tmap_preview(self._path)
      return False
    payload = bytes(_field(data, 'payload', b'') or b'')
    if message_type == MSG_CONFIG:
      if payload != self._config:
        self._config = payload
        self.reset()
      return False
    if message_type == MSG_IMAGE:
      # JPEG/PNG still frame (codec=jpeg). Re-encode only to the shared size/format.
      return self._write_still(payload, now)
    if message_type != MSG_FRAME:
      return False
    keyframe = bool(int(_field(data, 'flags', 0)) & H264_FLAG_KEYFRAME)
    if self._waiting_keyframe and not keyframe:
      return False
    return self._decode(self._config + payload, now)

  def _decode(self, access_unit: bytes, now: float) -> bool:
    av = self._av
    if self._codec is None:
      self._codec = av.CodecContext.create('h264', 'r')
      self._codec.thread_count = 1
    try:
      frames = self._codec.decode(av.Packet(access_unit))
    except av.FFmpegError:
      self.errors += 1
      self.reset()
      return False
    self._waiting_keyframe = False
    # Every access unit must be decoded to keep the reference chain; only
    # scale/encode the newest picture when the write slot is open.
    if not frames or now < self._next_write:
      return False
    frame = frames[-1]
    width, height = _preview_size(frame.width, frame.height)
    width, height = width // 2 * 2, height // 2 * 2
    fmt_name = frame.format.name
    full_range = fmt_name == 'yuvj420p' or int(getattr(frame, 'color_range', 0) or 0) == 2
    if fmt_name in ('yuv420p', 'yuvj420p') and (width, height) == (frame.width, frame.height):
      planes = frame.to_ndarray()  # (h*3/2, w): Y, U, V packed without row padding; no conversion
    else:
      planes = frame.reformat(width=width, height=height, format='yuv420p').to_ndarray()
    fmt = FMT_I420_FULL if full_range else FMT_I420
    return self._write(width, height, planes.tobytes(), now, fmt)

  def _consume_image(self, name: str, data: Any, message_type: int) -> bool:
    path = nav_image_path(name)
    if not bool(_field(data, 'present', False)) or message_type == MSG_CLEAR:
      if self._image_payloads.pop(name, None) is not None or path.exists():
        clear_tmap_preview(path)
      return False
    if message_type != MSG_IMAGE:
      return False
    payload = bytes(_field(data, 'payload', b'') or b'')
    if not payload or self._image_payloads.get(name) == payload:
      return False  # unchanged image (the app re-sends on reconnect)
    from io import BytesIO
    from PIL import Image
    try:
      image = Image.open(BytesIO(payload)).convert('RGBA')
    except Exception:
      self.errors += 1
      return False
    if not (0 < image.width <= MAX_DIMENSION and 0 < image.height <= MAX_DIMENSION):
      self.errors += 1
      return False
    _write_raw(path, image.width, image.height, FMT_RGBA, image.tobytes())
    self._image_payloads[name] = payload
    return True

  def _write_still(self, payload: bytes, now: float) -> bool:
    if now < self._next_write or not payload:
      return False
    from io import BytesIO
    from PIL import Image
    try:
      image = Image.open(BytesIO(payload)).convert('RGB')
      size = _preview_size(image.width, image.height)
      if size != image.size:
        image = image.resize(size, Image.BILINEAR)
    except Exception:
      self.errors += 1
      return False
    return self._write(image.width, image.height, image.tobytes(), now)

  def _write(self, width: int, height: int, pixels: bytes, now: float, fmt: int = FMT_RGB) -> bool:
    if not (0 < width <= MAX_DIMENSION and 0 < height <= MAX_DIMENSION) or len(pixels) != _frame_size(width, height, fmt):
      self.errors += 1
      return False
    _write_raw(self._path, width, height, fmt, pixels)
    self._next_write = now + self._write_interval
    self.written += 1
    return True


def main() -> None:
  import openpilot.cereal.messaging as messaging
  from openpilot.common.params import Params

  # Auxiliary display work: little cores only, and SCHED_IDLE so it only runs on
  # CPU time nothing else wants (car/CAN/control processes always go first).
  if hasattr(os, 'sched_setaffinity'):
    allowed = os.sched_getaffinity(0) & {0, 1, 2, 3}
    if allowed:
      os.sched_setaffinity(0, allowed)
    try:
      os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    except (AttributeError, OSError):
      os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    try:
      os.nice(19)
    except OSError:
      pass

  params = Params()
  sock = None
  status_sock = None
  preview = None
  guidance_at = -1e9
  next_param = 0.0
  enabled = False
  try:
    while True:
      now = time.monotonic()
      if now >= next_param:
        next_param = now + PARAM_INTERVAL
        try:
          enabled = params.get_int('ShowNavMap') > 0
        except Exception:
          enabled = False
        if enabled and sock is None:
          sock = messaging.sub_sock('carrotNaviMedia', conflate=False, timeout=100)
          status_sock = messaging.sub_sock('carrotNavi', conflate=True)
          preview = TmapPreview()
          guidance_at = -1e9
        elif not enabled and sock is not None:
          sock = status_sock = preview = None
          clear_tmap_preview()
          clear_nav_images()
      if sock is None or preview is None:
        time.sleep(PARAM_INTERVAL)
        continue
      status = messaging.recv_one_or_none(status_sock)
      if status is not None:
        try:
          if bool(status.carrotNavi.navigationStatus.guidanceActive):
            guidance_at = time.monotonic()
        except Exception:
          pass
      preview.set_guidance(time.monotonic() - guidance_at < GUIDANCE_STALE_S)
      msg = messaging.recv_one(sock)  # blocks up to the socket timeout
      if msg is None:
        continue
      events = [msg] + messaging.drain_sock(sock)
      now = time.monotonic()
      for event in events:
        try:
          preview.consume(event.carrotNaviMedia, now)
        except Exception:
          preview.errors += 1
          preview.reset()
  finally:
    clear_tmap_preview()
    clear_nav_images()


if __name__ == '__main__':
  main()
