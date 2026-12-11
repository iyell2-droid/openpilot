"""C3X onroad navigation map panel.

Source: CarrotNavi (TMAP) MAP MAIN video, decoded by selfdrive/carrot/tmap_preview.py
into /dev/shm as raw YUV 4:2:0 planes at native resolution. The planes are uploaded
straight into three textures and a shader converts them to RGB on the GPU (no image
decoding or colour conversion on the CPU here). The picture is cropped (never stretched)
to the panel shape. Without fresh CarrotNavi video nothing is drawn and no touches are taken.
CarrotNavi's lane guidance and junction view images are drawn on top of the map.

ShowNavMap: 0 off, 1 small (bottom-right), 2 large (right), 3 tall (right, full height)
Double-tap the map: toggle full screen. Double-tap again to return.
Drag the map left/right with a finger to resize it; the width is saved in
ShowNavMapWidth (percent of the onroad width, 0 = default size for the mode).
Tall and full-screen maps are drawn under the HUD so turn info, speed and alerts stay visible.
"""
import time

import platform

import pyray as rl

from openpilot.selfdrive.carrot.tmap_preview import (TMAP_PREVIEW_PATH, FMT_RGB, FMT_I420, FMT_I420_FULL, FMT_RGBA,
                                                     NAV_IMAGE_NAMES, nav_image_path, read_tmap_preview,
                                                     tmap_preview_fresh)

PARAM_INTERVAL = 1.0
CHECK_INTERVAL = 0.1
DOUBLE_TAP_S = 0.5
DRAG_START_PX = 25           # finger movement before a touch becomes a resize
MIN_WIDTH_PCT, MAX_WIDTH_PCT = 15, 70
MARGIN = 30
ROUNDNESS = 0.06
TALL_ASPECT = 0.62          # width / height of the tall panel
TALL_MAX_WIDTH_RATIO = 0.36  # of the onroad content width
# Tall panel: keep the picture above the HUD's bottom-right turn-info box, otherwise
# TMAP's own vehicle marker (low in the picture) ends up hidden behind it.
TALL_BOTTOM_RESERVE = 0.19   # of the panel height
BG_COLOR = rl.Color(0, 0, 0, 170)
FRAME_COLOR = rl.Color(255, 255, 255, 90)
# Vertical crop anchor: TMAP keeps the vehicle low in the picture (screen_center_y_ratio ~0.8),
# so when the top/bottom must be trimmed, trim mostly from the top.
VERTICAL_ANCHOR = 0.75

LAYER_UNDER_HUD, LAYER_OVER_HUD = 0, 1
LANE_IMAGE_HEIGHT = 190.0   # lane guidance image height in the camera view
LANE_IMAGE_TOP = 50.0
LANE_IMAGE_MARGIN = 40.0
HUD_TOP_RESERVE = 230       # px at the top of the screen used by the HUD's speed/logo circle
IMAGE_BG = rl.Color(0, 0, 0, 150)

_GLSL_VERSION = "#version 330 core\n" if platform.system() == "Darwin" else "#version 300 es\nprecision mediump float;\n"
YUV_VERTEX_SHADER = _GLSL_VERSION + """
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec4 vertexColor;
uniform mat4 mvp;
out vec2 fragTexCoord;
out vec4 fragColor;
void main() {
  fragTexCoord = vertexTexCoord;
  fragColor = vertexColor;
  gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"""
# I420 planes -> RGB (BT.601). fullRange 0: video range Y 16..235, 1: full range.
YUV_FRAGMENT_SHADER = _GLSL_VERSION + """
in vec2 fragTexCoord;
in vec4 fragColor;
uniform sampler2D texture0;
uniform sampler2D texture1;
uniform sampler2D texture2;
uniform float fullRange;
out vec4 finalColor;
void main() {
  float y = texture(texture0, fragTexCoord).r;
  float u = texture(texture1, fragTexCoord).r - 0.5;
  float v = texture(texture2, fragTexCoord).r - 0.5;
  if (fullRange < 0.5) {
    y = 1.164 * (y - 0.0625);
    finalColor = vec4(y + 1.596 * v, y - 0.392 * u - 0.813 * v, y + 2.017 * u, 1.0) * fragColor;
  } else {
    finalColor = vec4(y + 1.402 * v, y - 0.344 * u - 0.714 * v, y + 1.772 * u, 1.0) * fragColor;
  }
}
"""


def _gray_texture(width: int, height: int):
  image = rl.Image(None, width, height, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_GRAYSCALE)
  texture = rl.load_texture_from_image(image)
  rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
  rl.set_texture_wrap(texture, rl.TextureWrap.TEXTURE_WRAP_CLAMP)
  return texture


def fit_rect(src_w: float, src_h: float, box: rl.Rectangle, align_y: float = 1.0) -> rl.Rectangle:
  """Largest rectangle with the source aspect inside box (no cropping), centred horizontally."""
  if src_w <= 0 or src_h <= 0 or box.width <= 0 or box.height <= 0:
    return rl.Rectangle(box.x, box.y, 0, 0)
  scale = min(box.width / src_w, box.height / src_h)
  w, h = src_w * scale, src_h * scale
  return rl.Rectangle(box.x + (box.width - w) / 2, box.y + (box.height - h) * align_y, w, h)


def cover_source_rect(tex_w: float, tex_h: float, panel_aspect: float) -> rl.Rectangle:
  """Largest source rectangle with the panel's aspect ratio (crop to fill, no stretching)."""
  if tex_w <= 0 or tex_h <= 0 or panel_aspect <= 0:
    return rl.Rectangle(0, 0, max(tex_w, 0), max(tex_h, 0))
  if tex_w / tex_h > panel_aspect:
    width = tex_h * panel_aspect
    return rl.Rectangle((tex_w - width) / 2, 0, width, tex_h)
  height = tex_w / panel_aspect
  return rl.Rectangle(0, (tex_h - height) * VERTICAL_ANCHOR, tex_w, height)


class NavMapOverlay:
  def __init__(self, params):
    self._params = params
    self._mode = 0
    self._fullscreen = False
    self._last_tap = 0.0
    self._width_pct = 0         # saved ShowNavMapWidth; 0 = mode default
    self._drag_width = None     # live width (px) while resizing
    self._press_pos = None
    self._press_width = 0.0
    self._dragging = False
    self._content = rl.Rectangle(0, 0, 0, 0)
    self._panel = rl.Rectangle(0, 0, 0, 0)
    self._param_next_t = 0.0
    self._check_next_t = 0.0
    self._fresh = False
    self._mtime = 0
    self._texture = None       # RGB picture, or the Y plane of a YUV picture
    self._texture_u = None
    self._texture_v = None
    self._full_range = False
    self._shader = None
    self._shader_locs = (-1, -1, -1)
    self._shader_failed = False
    self._images: dict[str, tuple] = {}  # name -> (texture, mtime_ns)
    self._showing = False

  @property
  def mode(self) -> int:
    return self._mode

  @property
  def fullscreen(self) -> bool:
    return self._fullscreen

  @property
  def fullscreen_showing(self) -> bool:
    """Full screen with a map actually drawn (CarrotNavi video present)."""
    return self._fullscreen and self._mode != 0 and self._showing

  def camera_shift(self) -> float:
    """Pixels to move the camera view left so it is centred beside a tall map panel."""
    if self._mode != 3 or self._fullscreen or not self._showing:
      return 0.0
    return round(self._panel.width / 2)

  # ----- input -----
  def handle_press(self, pos) -> bool:
    """Returns True when the touch belongs to the map (caller must not use it)."""
    if self._mode == 0 or not self._showing:
      return False
    if not self._fullscreen and not rl.check_collision_point_rec(pos, self._panel):
      return False
    self._press_pos = pos
    self._press_width = self._panel.width
    self._dragging = False
    return True

  def handle_move(self, pos) -> None:
    if self._press_pos is None or self._fullscreen:
      return
    dx = self._press_pos.x - pos.x  # dragging left grows the right-anchored panel
    if not self._dragging and abs(dx) < DRAG_START_PX:
      return
    self._dragging = True
    self._drag_width = self._clamp_width(self._press_width + dx)

  def handle_release(self, pos) -> None:
    if self._press_pos is None:
      return
    if self._dragging and self._drag_width is not None and self._content.width > 0:
      self._width_pct = int(round(100 * self._drag_width / self._content.width))
      self._save_width()
    elif not self._dragging:
      now = time.monotonic()
      if now - self._last_tap <= DOUBLE_TAP_S:
        self._fullscreen = not self._fullscreen
        self._last_tap = 0.0
      else:
        self._last_tap = now
    self._press_pos = None
    self._dragging = False
    self._drag_width = None

  def _clamp_width(self, width: float) -> float:
    content = self._content
    low, high = content.width * MIN_WIDTH_PCT / 100, content.width * MAX_WIDTH_PCT / 100
    return min(max(width, low), high)

  def _save_width(self) -> None:
    try:
      self._params.put_int_nonblocking("ShowNavMapWidth", self._width_pct)
    except Exception:
      pass
    self._param_next_t = time.monotonic() + PARAM_INTERVAL  # do not read back the old value before the write lands

  # ----- state -----
  def _refresh_mode(self, now: float) -> None:
    if now < self._param_next_t:
      return
    self._param_next_t = now + PARAM_INTERVAL
    try:
      self._mode = min(max(self._params.get_int("ShowNavMap"), 0), 3)
    except Exception:
      self._mode = 0
    if self._press_pos is None:
      try:
        width_pct = self._params.get_int("ShowNavMapWidth")
        self._width_pct = width_pct if MIN_WIDTH_PCT <= width_pct <= MAX_WIDTH_PCT else 0
      except Exception:
        self._width_pct = 0
    if self._mode == 0:
      self._fullscreen = False
      self._showing = False
      self._panel = rl.Rectangle(0, 0, 0, 0)
      self._unload()
      for name in list(self._images):
        self._drop_image(name)

  def _refresh_texture(self, now: float) -> None:
    if now < self._check_next_t:
      return
    self._check_next_t = now + CHECK_INTERVAL
    self._fresh = tmap_preview_fresh()
    if not self._fresh:
      return
    try:
      mtime = TMAP_PREVIEW_PATH.stat().st_mtime_ns
    except OSError:
      self._fresh = False
      return
    self._refresh_images()
    if mtime == self._mtime and self._texture is not None:
      return
    if self._load_tmap():
      self._mtime = mtime
    else:
      self._fresh = False

  def _ensure_shader(self) -> bool:
    if self._shader is not None:
      return True
    if self._shader_failed:
      return False
    shader = rl.load_shader_from_memory(YUV_VERTEX_SHADER, YUV_FRAGMENT_SHADER)
    if not shader.id or shader.id == rl.rl_get_shader_id_default():
      self._shader_failed = True
      return False
    self._shader = shader
    self._shader_locs = tuple(rl.get_shader_location(shader, n) for n in ("texture1", "texture2", "fullRange"))
    return True

  def _load_tmap(self) -> bool:
    frame = read_tmap_preview()
    if frame is None:
      return False
    width, height, fmt, pixels = frame
    if fmt in (FMT_I420, FMT_I420_FULL):
      return self._load_yuv(width, height, fmt, pixels)
    if fmt != FMT_RGB:
      return False
    data = rl.ffi.cast("void *", rl.ffi.from_buffer(pixels))
    texture = self._texture
    if texture is not None and self._texture_u is None and texture.width == width and texture.height == height:
      rl.update_texture(texture, data)
      return True
    image = rl.Image(data, width, height, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8)
    texture = rl.load_texture_from_image(image)  # copies the pixels to the GPU
    if not texture.id:
      return False
    rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    self._unload()
    self._texture = texture
    return True

  def _load_yuv(self, width: int, height: int, fmt: int, pixels: bytes) -> bool:
    if not self._ensure_shader():
      return False
    y_size, c_size = width * height, (width // 2) * (height // 2)
    textures = (self._texture, self._texture_u, self._texture_v)
    if any(t is None for t in textures) or self._texture.width != width or self._texture.height != height:
      self._unload()
      self._texture = _gray_texture(width, height)
      self._texture_u = _gray_texture(width // 2, height // 2)
      self._texture_v = _gray_texture(width // 2, height // 2)
      if not (self._texture.id and self._texture_u.id and self._texture_v.id):
        self._unload()
        return False
    buf = rl.ffi.from_buffer(pixels)
    rl.update_texture(self._texture, rl.ffi.cast("void *", buf))
    rl.update_texture(self._texture_u, rl.ffi.cast("void *", buf + y_size))
    rl.update_texture(self._texture_v, rl.ffi.cast("void *", buf + y_size + c_size))
    self._full_range = fmt == FMT_I420_FULL
    return True

  def _refresh_images(self) -> None:
    for name in NAV_IMAGE_NAMES:
      path = nav_image_path(name)
      try:
        mtime = path.stat().st_mtime_ns
      except OSError:
        self._drop_image(name)
        continue
      current = self._images.get(name)
      if current is not None and current[1] == mtime:
        continue
      frame = read_tmap_preview(path)
      if frame is None or frame[2] != FMT_RGBA:
        self._drop_image(name)
        continue
      width, height, _, pixels = frame
      data = rl.ffi.cast("void *", rl.ffi.from_buffer(pixels))
      if current is not None and current[0].width == width and current[0].height == height:
        rl.update_texture(current[0], data)
        self._images[name] = (current[0], mtime)
        continue
      texture = rl.load_texture_from_image(rl.Image(data, width, height, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8A8))
      if not texture.id:
        continue
      rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
      self._drop_image(name)
      self._images[name] = (texture, mtime)

  def _drop_image(self, name: str) -> None:
    current = self._images.pop(name, None)
    if current is not None:
      rl.unload_texture(current[0])

  # ----- layout -----
  def _user_width(self, rect: rl.Rectangle) -> float | None:
    if self._drag_width is not None:
      return self._drag_width
    if self._width_pct:
      return rect.width * self._width_pct / 100
    return None

  def _panel_rect(self, rect: rl.Rectangle) -> rl.Rectangle:
    if self._fullscreen:
      return rl.Rectangle(rect.x, rect.y, rect.width, rect.height)
    user_width = self._user_width(rect)
    if self._mode == 3:
      width = user_width if user_width is not None else min(rect.height * TALL_ASPECT, rect.width * TALL_MAX_WIDTH_RATIO)
      return rl.Rectangle(rect.x + rect.width - width, rect.y, width, rect.height)
    aspect = 16 / 9
    max_height = rect.height - 2 * MARGIN
    if self._mode == 2:
      width = user_width if user_width is not None else rect.width * 0.48
      width = min(width, max_height * aspect)
      height = width / aspect
      return rl.Rectangle(rect.x + rect.width - width - MARGIN, rect.y + (rect.height - height) / 2, width, height)
    if user_width is not None:
      width = min(user_width, max_height * aspect)
      height = width / aspect
    else:
      height = min(rect.height * 0.40, rect.width * 0.30 / aspect)
      width = height * aspect
    return rl.Rectangle(rect.x + rect.width - width - MARGIN, rect.y + rect.height - height - MARGIN, width, height)

  def _layer(self) -> int:
    return LAYER_UNDER_HUD if self._fullscreen or self._mode == 3 else LAYER_OVER_HUD

  # ----- drawing -----
  def render(self, rect: rl.Rectangle, layer: int) -> None:
    now = time.monotonic()
    if layer == LAYER_UNDER_HUD:  # first call of the frame
      self._refresh_mode(now)
    if self._mode == 0 or layer != self._layer():
      return
    self._refresh_texture(now)
    showing = self._fresh and self._texture is not None
    self._showing = showing
    if not showing:
      self._panel = rl.Rectangle(0, 0, 0, 0)
      return  # CarrotNavi not connected/sending: no window at all
    self._content = rect
    panel = self._panel_rect(rect)
    self._panel = panel
    square = not self._fullscreen and self._mode != 3
    if not self._fullscreen:
      rl.draw_rectangle_rounded(panel, ROUNDNESS if square else 0.0, 10, rl.BLACK if self._mode == 3 else BG_COLOR)
    dest = panel
    if self._mode == 3 and not self._fullscreen:
      dest = rl.Rectangle(panel.x, panel.y, panel.width, panel.height * (1 - TALL_BOTTOM_RESERVE))
    source = cover_source_rect(self._texture.width, self._texture.height, dest.width / max(dest.height, 1))
    if self._texture_u is not None and self._shader is not None:
      loc_u, loc_v, loc_range = self._shader_locs
      rl.begin_shader_mode(self._shader)
      rl.set_shader_value_texture(self._shader, loc_u, self._texture_u)
      rl.set_shader_value_texture(self._shader, loc_v, self._texture_v)
      full = rl.ffi.new("float *", 1.0 if self._full_range else 0.0)
      rl.set_shader_value(self._shader, loc_range, full, rl.ShaderUniformDataType.SHADER_UNIFORM_FLOAT)
      rl.draw_texture_pro(self._texture, source, dest, rl.Vector2(0, 0), 0, rl.WHITE)
      rl.end_shader_mode()
    else:
      rl.draw_texture_pro(self._texture, source, dest, rl.Vector2(0, 0), 0, rl.WHITE)
    self._draw_nav_images(rect, dest)
    if square:
      rl.draw_rectangle_rounded_lines_ex(panel, ROUNDNESS, 10, 3, FRAME_COLOR)

  def _draw_image(self, texture, box, align_y: float):
    target = fit_rect(texture.width, texture.height, box, align_y)
    if target.width < 8 or target.height < 8:
      return None
    pad = 8
    rl.draw_rectangle_rounded(rl.Rectangle(target.x - pad, target.y - pad, target.width + 2 * pad, target.height + 2 * pad),
                              0.12, 8, IMAGE_BG)
    rl.draw_texture_pro(texture, rl.Rectangle(0, 0, texture.width, texture.height), target, rl.Vector2(0, 0), 0, rl.WHITE)
    return target

  def _draw_nav_images(self, content: rl.Rectangle, dest: rl.Rectangle) -> None:
    """Junction view, then lane guidance, stacked at the top of the map.

    TMAP keeps the vehicle low in the picture, so the top is the free area. Below the
    HUD's top-right speed/logo circle, which sits over a right-anchored map.
    """
    if not self._images:
      return
    margin, gap = 16, 18
    y = max(dest.y + margin, content.y + HUD_TOP_RESERVE)
    max_ratio = 0.45 if self._fullscreen else 1.0  # full screen: keep the images map-sized
    junction = self._images.get("crossroad_expanded") or self._images.get("crossroad_minimized")
    if junction is not None:
      expanded = "crossroad_expanded" in self._images
      w = dest.width * min(0.92 if expanded else 0.45, max_ratio)
      box = rl.Rectangle(dest.x + (dest.width - w) / 2, y, w, dest.height * (0.5 if expanded else 0.35))
      drawn = self._draw_image(junction[0], box, 0.0)
      if drawn is not None:
        y = drawn.y + drawn.height + gap
    lane = self._images.get("lane_bottom")
    if lane is not None:
      # Lane guidance goes big over the sky area of the camera view (top, right of the clock,
      # next to the map) when there is a camera view beside the map; otherwise on the map.
      cam_w = self._panel.x - content.x
      if not self._fullscreen and self._panel.width > 0 and cam_w >= 700:
        w, height = min(760.0, cam_w * 0.55), LANE_IMAGE_HEIGHT
        box = rl.Rectangle(self._panel.x - LANE_IMAGE_MARGIN - w, content.y + LANE_IMAGE_TOP, w, height)
        self._draw_image(lane[0], box, 0.0)
      else:
        w = dest.width * min(0.85, max_ratio)
        height = min(130.0, dest.height * 0.25, dest.y + dest.height - margin - y)
        self._draw_image(lane[0], rl.Rectangle(dest.x + (dest.width - w) / 2, y, w, height), 0.0)

  def _unload(self) -> None:
    for attr in ("_texture", "_texture_u", "_texture_v"):
      texture = getattr(self, attr)
      if texture is not None:
        rl.unload_texture(texture)
        setattr(self, attr, None)
    self._mtime = 0

  def close(self) -> None:
    self._unload()
    for name in list(self._images):
      self._drop_image(name)
    if self._shader is not None:
      rl.unload_shader(self._shader)
      self._shader = None
