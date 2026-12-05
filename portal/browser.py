"""Persistent Chromium automation backed by its native DevTools protocol.

The browser opens on the signed-in desktop so the person beside the machine can
see and take over the same page. It never silently substitutes a headless
session: GUI browser work without an attached graphical desktop is an explicit
capability failure.
CDP is used instead of ChromeDriver because the Flatpak Chromium build and the
distribution chromedriver are not version locked on the target Jetson.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from PIL import Image

from qwen_omni_adapters.memory import MemoryGovernor, MemoryPressure

try:
    from portal.browser_ui import semantic_state
    from portal.desktop import desktop_subprocess_environment
except ModuleNotFoundError:  # Direct script execution from portal/.
    from browser_ui import semantic_state
    from desktop import desktop_subprocess_environment

logger = logging.getLogger(__name__)

# An idle visible browser yields to another session after this many seconds.
BROWSER_HANDOFF_IDLE_S = float(os.environ.get("OMNI_BROWSER_HANDOFF_IDLE_S", "30"))


class BrowserAutomationError(RuntimeError):
    """A visible-browser action could not be completed."""


class BrowserDesktopUnavailable(BrowserAutomationError):
    """The service could not join the signed-in graphical desktop."""


def _session_key(session_id: str) -> str:
    return hashlib.sha256(session_id.encode("utf-8")).hexdigest()


def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _snap_chromium(binary: str) -> bool:
    resolved = Path(shutil.which(binary) or binary)
    if resolved.parent == Path("/snap/bin") or resolved.resolve() == Path("/usr/bin/snap"):
        return True
    # Ubuntu's transitional package leaves a shell launcher in /usr/bin even
    # when the service PATH omits /snap/bin. It still needs Snap's lifecycle.
    if resolved.name == "chromium-browser":
        try:
            with resolved.open("rb") as stream:
                launcher = stream.read(8192)
        except OSError:
            return False
        return launcher.startswith(b"#!") and b'exec /snap/bin/chromium "$@"' in launcher.splitlines()
    return False


def _find_chromium() -> str:
    """Keep installed native/custom launchers ahead of the Snap fallback."""

    snap_launcher = ""
    for name in ("/usr/local/bin/chromium", "chromium", "chromium-browser", "google-chrome"):
        candidate = shutil.which(name)
        if candidate:
            if not _snap_chromium(candidate):
                return candidate
            snap_launcher = snap_launcher or candidate
    # Use the executable path even when the service manager's PATH excludes it;
    # bypass the transitional wrapper's unrelated desktop preference migration.
    return shutil.which("/snap/bin/chromium") or snap_launcher or "/usr/local/bin/chromium"


def _restricted_linux_caller(proc_root: Path = Path("/proc")) -> bool:
    """Identify inherited restrictions that prevent Snap's confinement setup."""

    try:
        status = (proc_root / "self" / "status").read_text(encoding="utf-8")
        if any(line.split() == ["NoNewPrivs:", "1"] for line in status.splitlines()):
            return True
        return (proc_root / "self" / "ns" / "mnt").stat().st_ino != (
            proc_root / "1" / "ns" / "mnt"
        ).stat().st_ino
    except OSError:
        return False


def _profile_user_unit(profile: Path) -> str:
    suffix = profile.name.removeprefix("omni-visible-chromium-")
    if not profile.name.startswith("omni-visible-chromium-") or re.fullmatch(r"[a-zA-Z0-9_-]+", suffix) is None:
        raise BrowserAutomationError("Invalid owned Chromium profile")
    return f"omni-browser-{suffix}.service"


def _stop_browser_user_unit(unit: str) -> None:
    if re.fullmatch(r"omni-browser-[a-zA-Z0-9_-]+\.service", unit) is None:
        raise BrowserAutomationError("Invalid owned Chromium user unit")
    subprocess.run(
        ["systemctl", "--user", "stop", unit], check=False,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        env=desktop_subprocess_environment(),
    )


def _profile_unit_owner(profile: Path, process_ids: list[int], proc_root: Path = Path("/proc")) -> str:
    unit = _profile_user_unit(profile)
    for pid in process_ids:
        try:
            paths = (proc_root / str(pid) / "cgroup").read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        if any("user.slice" in line.split(":", 2)[-1].split("/")
               and unit in line.split(":", 2)[-1].split("/") for line in paths):
            return unit
    return ""


class _BrowserStartupLog:
    """Drain stderr; retain only a bounded startup window, never later page logs."""

    def __init__(self, stream: Any) -> None:
        self.buffer = bytearray()
        self.lock = threading.Lock()
        self.finished = False
        self.thread: threading.Thread | None = None
        if stream is not None:
            self.thread = threading.Thread(target=self._drain, args=(stream,), daemon=True)
            self.thread.start()

    def _drain(self, stream: Any) -> None:
        try:
            while block := stream.read(1024):
                with self.lock:
                    if not self.finished:
                        self.buffer.extend(block)
                        del self.buffer[:-4096]
        except (OSError, ValueError):
            pass
        finally:
            stream.close()

    def finish(self, environment: dict[str, str], *, failed: bool = False) -> str:
        if failed and self.thread is not None:
            self.thread.join(timeout=0.2)
        with self.lock:
            self.finished = True
            text = self.buffer.decode("utf-8", errors="replace")
            self.buffer.clear()
        for key in ("OMNI_PORTAL_TOKEN", "OLLAMA_UNIFY_GPU_LEASE"):
            if environment.get(key):
                text = text.replace(environment[key], "[credential]")
        text = re.sub(r"(?:https?|wss?)://\S+", "[URL]", text)
        text = re.sub(r"(?i)\bbearer\s+\S+", "Bearer [credential]", text)
        return " ".join(text.split())[-1000:]


def _profile_process_ids(profile: Path, proc_root: Path = Path("/proc")) -> list[int]:
    """Return processes carrying this store-created Chromium profile argument."""

    if not profile.name.startswith("omni-visible-chromium-"):
        return []
    needle = f"--user-data-dir={profile}".encode()
    matches: list[int] = []
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return matches
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        executable = arguments[0].split(b" ", 1)[0].rsplit(b"/", 1)[-1]
        if executable not in {b"bwrap", b"chrome", b"chromium", b"chromium-browser"}:
            continue
        # Chromium inside Flatpak can expose its complete command as one
        # space-delimited argv[0] instead of ordinary NUL-delimited arguments.
        if any(needle in argument.split() for argument in arguments):
            matches.append(int(entry.name))
    return sorted(matches)


def _owned_profile_processes(
    proc_root: Path = Path("/proc"),
    temp_root: Path | None = None,
) -> dict[Path, list[int]]:
    """Find Chromium processes using profiles created by this runtime only."""

    root = (temp_root or Path(tempfile.gettempdir())).resolve()
    profiles: dict[Path, list[int]] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return profiles
    for entry in entries:
        if not entry.name.isdigit():
            continue
        try:
            arguments = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        executable = arguments[0].split(b" ", 1)[0].rsplit(b"/", 1)[-1]
        if executable not in {b"bwrap", b"chrome", b"chromium", b"chromium-browser"}:
            continue
        for argument in arguments:
            for token in argument.split():
                if not token.startswith(b"--user-data-dir="):
                    continue
                try:
                    profile = Path(
                        os.fsdecode(token.removeprefix(b"--user-data-dir="))
                    ).resolve()
                except (OSError, ValueError):
                    continue
                if (
                    profile.parent == root
                    and profile.name.startswith("omni-visible-chromium-")
                ):
                    profiles.setdefault(profile, []).append(int(entry.name))
    return {
        profile: sorted(set(process_ids))
        for profile, process_ids in profiles.items()
    }


def _page_target_id(socket_url: str) -> str:
    return urlsplit(socket_url).path.rstrip("/").rsplit("/", 1)[-1]


def _challenge_metadata(title: str, url: str, visible_text: str) -> dict[str, Any]:
    combined = f"{title}\n{url}\n{visible_text}".lower()
    markers = {
        "recaptcha": ("recaptcha", "prove your humanity", "i'm not a robot"),
        "cloudflare": ("cf-chl-", "checking your browser", "verify you are human"),
    }
    for kind, candidates in markers.items():
        if any(candidate in combined for candidate in candidates):
            return {
                "challenge": True,
                "challenge_kind": kind,
                "task_blocked": False,
                "interaction_mode": "browser_viewport_visual",
                "next_action": (
                    "Continue in this same visible Chromium viewport with "
                    "browser_interact action=visual_click and normalized_1000 "
                    "coordinates from the fresh screenshot. Do not treat the "
                    "challenge page as source evidence."
                ),
            }
    return {}


def _navigation_error_metadata(
    url: str, visible_text: str, http_status: object = None,
) -> dict[str, Any]:
    """Identify network and HTTP errors in rendered navigation receipts."""

    http_error = type(http_status) is int and 400 <= http_status <= 599
    if not http_error and not url.casefold().startswith("chrome-error://"):
        return {}
    detail = " ".join(visible_text.split())[:500]
    message = detail or "Chromium rendered a navigation error page."
    if http_error:
        message = f"The document returned HTTP {http_status}. {detail}".strip()
    return {
        "error": "browser_navigation_error",
        "message": message,
        **({"http_status": http_status} if http_error else {}),
        "failure_scope": "target_state",
        "task_blocked": False,
        "retryable": False,
    }


def _visual_only_metadata(
    visible_text: str,
    elements: list[dict[str, Any]],
    url: str = "",
) -> dict[str, Any]:
    """Hand rendered-only pages to the pixel-capable desktop executor."""

    if visible_text.strip() or elements:
        return {}
    if str(url).strip().casefold() in {"", "about:blank"}:
        return {
            "visual_only": True,
            "empty_browser_page": True,
            "task_progress": False,
            "task_blocked": False,
            "interaction_mode": "browser_navigation",
            "next_action": (
                "No HTTP page is loaded in this browser session. Call "
                "browser_interact action=navigate with the exact grounded target URL; "
                "do not click or resnapshot the blank viewport."
            ),
        }
    return {
        "visual_only": True,
        "task_blocked": False,
        "interaction_mode": "browser_viewport_visual",
        "next_action": (
            "The page rendered no actionable DOM elements or text. Continue in the "
            "same visible Chromium viewport with browser_interact action=visual_click "
            "and normalized_1000 coordinates from this fresh screenshot."
        ),
    }


def _read_exact(connection: socket.socket, length: int) -> bytes:
    output = bytearray()
    while len(output) < length:
        chunk = connection.recv(length - len(output))
        if not chunk:
            raise BrowserAutomationError("Chromium closed the DevTools connection")
        output.extend(chunk)
    return bytes(output)


class _WebSocket:
    """Small RFC 6455 client sufficient for Chromium's local JSON CDP socket."""

    def __init__(self, url: str, timeout_s: float) -> None:
        parsed = urlsplit(url)
        if parsed.scheme != "ws" or not parsed.hostname:
            raise BrowserAutomationError("Chromium returned an invalid DevTools URL")
        self._socket = socket.create_connection(
            (parsed.hostname, parsed.port or 80), timeout=timeout_s
        )
        self._socket.settimeout(timeout_s)
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        path = parsed.path or "/"
        if parsed.query:
            path += f"?{parsed.query}"
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {parsed.hostname}:{parsed.port or 80}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self._socket.sendall(request.encode("ascii"))
        response = bytearray()
        while b"\r\n\r\n" not in response and len(response) < 16_384:
            response.extend(self._socket.recv(4096))
        if not response.startswith(b"HTTP/1.1 101"):
            self.close()
            raise BrowserAutomationError("Chromium rejected the DevTools connection")
        self._buffer = bytes(response.split(b"\r\n\r\n", 1)[1])

    def close(self) -> None:
        try:
            self._socket.close()
        except OSError:
            pass

    def _receive(self, length: int) -> bytes:
        if len(self._buffer) >= length:
            value, self._buffer = self._buffer[:length], self._buffer[length:]
            return value
        initial, self._buffer = self._buffer, b""
        return initial + _read_exact(self._socket, length - len(initial))

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        first = 0x80 | opcode
        length = len(payload)
        if length < 126:
            header = bytes((first, 0x80 | length))
        elif length < 65_536:
            header = bytes((first, 0x80 | 126)) + struct.pack("!H", length)
        else:
            header = bytes((first, 0x80 | 127)) + struct.pack("!Q", length)
        mask = secrets.token_bytes(4)
        masked = bytes(value ^ mask[index % 4] for index, value in enumerate(payload))
        self._socket.sendall(header + mask + masked)

    def send_json(self, value: dict[str, Any]) -> None:
        self._send_frame(0x1, json.dumps(value, separators=(",", ":")).encode())

    def receive_json(self) -> dict[str, Any]:
        combined = bytearray()
        message_opcode: int | None = None
        while True:
            head = self._receive(2)
            final = bool(head[0] & 0x80)
            opcode = head[0] & 0x0F
            masked = bool(head[1] & 0x80)
            length = head[1] & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._receive(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._receive(8))[0]
            mask = self._receive(4) if masked else b""
            payload = self._receive(length)
            if masked:
                payload = bytes(
                    value ^ mask[index % 4] for index, value in enumerate(payload)
                )
            if opcode == 0x8:
                raise BrowserAutomationError("Chromium closed the DevTools connection")
            if opcode == 0x9:
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:
                continue
            if opcode in {0x1, 0x2}:
                message_opcode = opcode
                combined = bytearray(payload)
            elif opcode == 0x0 and message_opcode is not None:
                combined.extend(payload)
            else:
                continue
            if final:
                try:
                    value = json.loads(combined.decode("utf-8"))
                except (UnicodeDecodeError, ValueError) as exc:
                    raise BrowserAutomationError(
                        "Chromium returned malformed DevTools data"
                    ) from exc
                if isinstance(value, dict):
                    return value


class _Cdp:
    def __init__(self, url: str, timeout_s: float) -> None:
        self._socket = _WebSocket(url, timeout_s)
        self._next_id = 0

    def close(self) -> None:
        self._socket.close()

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        request_id = self._next_id
        self._socket.send_json(
            {"id": request_id, "method": method, "params": params or {}}
        )
        while True:
            message = self._socket.receive_json()
            if message.get("id") != request_id:
                continue
            if "error" in message:
                error = message.get("error")
                detail = error.get("message") if isinstance(error, dict) else error
                raise BrowserAutomationError(f"Chromium {method} failed: {detail}")
            result = message.get("result")
            return dict(result) if isinstance(result, dict) else {}


@dataclass
class _BrowserSession:
    process: subprocess.Popen[bytes]
    profile: Path
    port: int
    page_socket: str
    visible_on_desktop: bool
    user_unit: str = ""
    target_id: str = ""
    last_seen: float = field(default_factory=time.monotonic)
    elements: dict[str, dict[str, Any]] = field(default_factory=dict)
    visual_frame: dict[str, Any] = field(default_factory=dict)
    visual_sample: bytes = b""
    visual_revision: int = 0
    visual_grounding: dict[str, Any] = field(default_factory=dict)


_SNAPSHOT_SCRIPT = r"""
(() => {
  const visible = (el) => {
    const s = getComputedStyle(el), r = el.getBoundingClientRect();
    return s.visibility !== 'hidden' && s.display !== 'none' &&
           Number(s.opacity || 1) > 0 && r.width > 1 && r.height > 1 &&
           r.bottom >= 0 && r.right >= 0 && r.top <= innerHeight && r.left <= innerWidth;
  };
  const identity = window.__omniElementIdentity || {
    next: 1,
    ids: new WeakMap(),
    generation: Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16)).join('-')
  };
  window.__omniElementIdentity = identity;
  const allCandidates = [...document.querySelectorAll(
    'a[href],button,input,textarea,select,summary,[role="button"],[role="link"],[tabindex],'+
    '[draggable="true"],[role="listbox"],[role="option"],[role="region"]'
  )].filter(visible);
  const candidates = allCandidates.slice(0, 120);
  const elements = candidates.map((el) => {
    let id = identity.ids.get(el);
    if (!id) {
      id = `e${identity.next++}`;
      identity.ids.set(el, id);
    }
    const r = el.getBoundingClientRect();
    const type = (el.getAttribute('type') || '').slice(0, 40);
    const labels = el.labels ? [...el.labels].map(label => {
      const copy = label.cloneNode(true);
      for (const child of copy.querySelectorAll('input,textarea,select,button')) child.remove();
      return (copy.textContent || '').replace(/\s+/g, ' ').trim();
    }).filter(Boolean) : [];
    const label = (labels.join(' ') || el.getAttribute('aria-label') ||
                   el.getAttribute('title') || el.getAttribute('placeholder') || '').trim();
    const safeValue = type.toLowerCase() === 'password' ? '' : (el.value || '');
    const sensitive = type.toLowerCase() === 'password' ||
      ['current-password', 'new-password', 'one-time-code'].includes(el.autocomplete);
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || ({button:'button', a:'link', textarea:'textbox',
      select:'combobox', summary:'button'}[tag]) ||
      (tag === 'input' ? ({checkbox:'checkbox', radio:'radio', button:'button',
        submit:'button', reset:'button'}[type.toLowerCase()] || 'textbox') : 'generic');
    el.setAttribute('data-omni-id', id);
    return {
      id,
      generation: identity.generation,
      role,
      sensitive,
      value: sensitive ? '' : safeValue.slice(0, 4096),
      checked: !!el.checked,
      focused: document.activeElement === el,
      read_only: !!el.readOnly,
      draggable: !!el.draggable,
      text_selectable: !sensitive && Number.isInteger(el.selectionStart) && Number.isInteger(el.selectionEnd),
      text_selection: !sensitive && Number.isInteger(el.selectionStart) &&
        el.selectionEnd > el.selectionStart ? {start:el.selectionStart,end:el.selectionEnd} : null,
      selected: tag === 'select' ? [...el.selectedOptions].map(o => o.value) : [],
      tag,
      type,
      name: (el.getAttribute('name') || '').slice(0, 120),
      label: label.slice(0, 240),
      text: (sensitive ? label : (el.innerText || safeValue || el.getAttribute('aria-label') ||
             el.getAttribute('title') || el.getAttribute('placeholder') || '')).trim().slice(0, 240),
      options: el.tagName.toLowerCase() === 'select' ? [...el.options].slice(0, 64).map(option => ({
        value: option.value.slice(0, 240), text: option.text.trim().slice(0, 240), selected: option.selected
      })) : [],
      href: (el.href || '').slice(0, 800),
      disabled: !!el.disabled || el.getAttribute('aria-disabled') === 'true',
      x: Math.round(r.left), y: Math.round(r.top),
      width: Math.round(r.width), height: Math.round(r.height)
    };
  });
  return {
    title: document.title,
    document_generation: identity.generation,
    truncated: allCandidates.length > 120 || (document.body?.innerText || '').length > 12000,
    url: location.href,
    ready_state: document.readyState,
    http_status: globalThis.performance?.getEntriesByType('navigation')[0]?.responseStatus ?? null,
    viewport: {width: innerWidth, height: innerHeight, scroll_y: Math.round(scrollY)},
    visible_text: (document.body?.innerText || '').replace(/\s+/g, ' ').trim().slice(0, 12000),
    elements
  };
})()
"""


class BrowserAutomationStore:
    """One persistent visible Chromium session per authenticated portal session."""

    def __init__(
        self,
        *,
        ttl_s: float = 900.0,
        chromium_bin: str | None = None,
        timeout_s: float = 15.0,
        memory_governor: MemoryGovernor | None = None,
        launch_reserve_gib: float | None = None,
        pointing_url: str | None = None,
        upload_roots: list[Path] | None = None,
    ) -> None:
        self.ttl_s = max(30.0, float(ttl_s))
        self.timeout_s = max(2.0, float(timeout_s))
        self.chromium_bin = chromium_bin or os.environ.get("OMNI_CHROMIUM_BIN") or _find_chromium()
        self.memory_governor = memory_governor
        self.launch_reserve_gib = launch_reserve_gib
        configured_pointing = (
            pointing_url
            if pointing_url is not None
            else os.environ.get("OMNI_POINTING_URL", "")
        ).strip()
        if configured_pointing:
            parsed_pointing = urlsplit(configured_pointing)
            if (
                parsed_pointing.scheme != "http"
                or parsed_pointing.hostname not in {"127.0.0.1", "localhost", "::1"}
                or not parsed_pointing.port
            ):
                raise BrowserAutomationError(
                    "OMNI_POINTING_URL must be an explicit loopback HTTP endpoint"
                )
        self.pointing_url = configured_pointing.rstrip("/")
        configured_upload_roots = upload_roots
        if configured_upload_roots is None:
            raw_roots = os.environ.get("OMNI_BROWSER_UPLOAD_ROOTS", "").strip()
            configured_upload_roots = (
                [Path(item) for item in raw_roots.split(os.pathsep) if item.strip()]
                if raw_roots
                else [Path("runtime-data/browser-uploads")]
            )
        self.upload_roots = tuple(
            root.expanduser().resolve() for root in configured_upload_roots
        )
        self._lock = threading.RLock()
        self._sessions: dict[str, _BrowserSession] = {}

    def _point_target(
        self,
        image: Image.Image,
        target: str,
        proposed_x: int,
        proposed_y: int,
    ) -> tuple[int, int, dict[str, Any]]:
        """Resolve one referring expression through the dedicated point head."""

        normalized_target = " ".join(target.split())
        if not self.pointing_url or not normalized_target:
            raise BrowserAutomationError("structured visual pointing is unavailable")
        if len(normalized_target) > 240:
            raise BrowserAutomationError("visual target description is too long")
        # The conversational vision model supplies a coarse region proposal,
        # not executable pixels. Pointing inside that bounded region both
        # magnifies small targets and removes distant duplicate labels (for
        # example, instruction text naming the object to click).
        crop_width = min(image.width, 400)
        crop_height = min(image.height, 300)
        center_x = round(proposed_x * max(0, image.width - 1) / 1000)
        center_y = round(proposed_y * max(0, image.height - 1) / 1000)
        crop_left = max(
            0, min(image.width - crop_width, center_x - crop_width // 2)
        )
        crop_top = max(
            0, min(image.height - crop_height, center_y - crop_height // 2)
        )
        searched_regions: list[tuple[int, int]] = []
        result: dict[str, Any] = {}

        def query_region(left: int, top: int) -> list[dict[str, Any]]:
            nonlocal result
            origin = (left, top)
            if origin in searched_regions:
                return []
            searched_regions.append(origin)
            point_image = image.crop(
                (left, top, left + crop_width, top + crop_height)
            )
            buffer = io.BytesIO()
            point_image.save(buffer, format="PNG")
            payload = json.dumps(
                {
                    "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
                    "target": normalized_target,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            request = Request(
                f"{self.pointing_url}/point",
                data=payload,
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Content-Length": str(len(payload)),
                    "User-Agent": "omni-visible-browser/1",
                },
            )
            try:
                with urlopen(  # noqa: S310
                    request, timeout=max(5.0, self.timeout_s)
                ) as response:
                    decoded = json.loads(response.read(256 * 1024))
            except (OSError, URLError, TimeoutError, ValueError) as exc:
                raise BrowserAutomationError(
                    f"structured visual pointing failed: {type(exc).__name__}"
                ) from exc
            result = decoded if isinstance(decoded, dict) else {}
            points = result.get("points")
            found: list[dict[str, Any]] = []
            if not isinstance(points, list):
                return found
            for point in points[:32]:
                if not isinstance(point, dict):
                    continue
                try:
                    local_x = float(point["x"])
                    local_y = float(point["y"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not 0.0 <= local_x <= 1.0 or not 0.0 <= local_y <= 1.0:
                    continue
                pixel_x = left + local_x * max(0, crop_width - 1)
                pixel_y = top + local_y * max(0, crop_height - 1)
                x = round(pixel_x * 1000 / max(1, image.width - 1))
                y = round(pixel_y * 1000 / max(1, image.height - 1))
                if 0 <= x <= 1000 and 0 <= y <= 1000:
                    found.append(
                        {
                            "x": x,
                            "y": y,
                            "region": {
                                "origin_x": left,
                                "origin_y": top,
                                "width": crop_width,
                                "height": crop_height,
                                "parent_width": image.width,
                                "parent_height": image.height,
                            },
                        }
                    )
            return found

        candidates = query_region(crop_left, crop_top)
        horizontal_origins = list(
            range(
                0,
                max(1, image.width - crop_width + 1),
                max(1, crop_width * 3 // 4),
            )
        )
        if horizontal_origins[-1] != image.width - crop_width:
            horizontal_origins.append(image.width - crop_width)
        if not candidates:
            # A coarse x proposal can be wrong even when its vertical band is
            # right. Search that band first so instruction text in a distant
            # band cannot beat the actual object merely because it has a label.
            for left in horizontal_origins:
                candidates.extend(query_region(left, crop_top))
        if not candidates:
            vertical_origins = list(
                range(
                    0,
                    max(1, image.height - crop_height + 1),
                    max(1, crop_height * 3 // 4),
                )
            )
            if vertical_origins[-1] != image.height - crop_height:
                vertical_origins.append(image.height - crop_height)
            for top in vertical_origins:
                for left in horizontal_origins:
                    candidates.extend(query_region(left, top))
        if not candidates:
            raise BrowserAutomationError(
                "the structured point head found no matching target in the current frame"
            )
        # A referring expression can legitimately match several items.  The
        # planner's coarse point is useful only as a disambiguating prior; the
        # dedicated point head remains authoritative for the executed pixels.
        selected = min(
            candidates,
            key=lambda point: (int(point["x"]) - proposed_x) ** 2
            + (int(point["y"]) - proposed_y) ** 2,
        )
        selected_x, selected_y = int(selected["x"]), int(selected["y"])
        return selected_x, selected_y, {
            "source": "dedicated_point_head",
            "model": str(result.get("model") or "")[:160],
            "revision": str(result.get("revision") or "")[:80],
            "target": normalized_target,
            "candidate_count": len(candidates),
            "searched_region_count": len(searched_regions),
            "fallback_search": len(searched_regions) > 1,
            "planner_prior": {"x": proposed_x, "y": proposed_y},
            "grounding_region": selected["region"],
            "executed": {"x": selected_x, "y": selected_y},
        }

    def _observe_frame(self, image: Image.Image) -> dict[str, Any]:
        """Read one exact browser frame through the resident visual worker."""

        if not self.pointing_url:
            raise BrowserAutomationError("dedicated visual observation is unavailable")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        payload = json.dumps(
            {"image": base64.b64encode(buffer.getvalue()).decode("ascii")},
            separators=(",", ":"),
        ).encode("utf-8")
        request = Request(
            f"{self.pointing_url}/observe",
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Content-Length": str(len(payload)),
                "User-Agent": "omni-visible-browser/1",
            },
        )
        try:
            with urlopen(request, timeout=max(5.0, self.timeout_s)) as response:  # noqa: S310
                result = json.loads(response.read(256 * 1024))
        except (OSError, URLError, TimeoutError, ValueError) as exc:
            raise BrowserAutomationError(
                f"dedicated visual observation failed: {type(exc).__name__}"
            ) from exc
        observation = result.get("observation") if isinstance(result, dict) else None
        if not isinstance(observation, str) or not observation.strip():
            raise BrowserAutomationError(
                "dedicated visual observation returned no current-frame reading"
            )
        return {
            "provenance": "current_browser_snapshot_visual_model",
            "observation": observation.strip()[:6000],
            "model": str(result.get("model") or "")[:160],
            "revision": str(result.get("revision") or "")[:80],
        }

    def _attach_verified_frame_observation(self, result: dict[str, Any]) -> None:
        """Attach durable semantic evidence for the exact returned frame."""

        screenshot = result.get("screenshot")
        encoded = screenshot.get("data") if isinstance(screenshot, dict) else None
        if not isinstance(encoded, str) or not encoded:
            result["verified_visual_observation_error"] = (
                "current snapshot contained no decodable image"
            )
            return
        try:
            result["verified_visual_observation"] = self._observe_frame(
                self._decode_screenshot(encoded)
            )
        except BrowserAutomationError as exc:
            # Keep the raw current screenshot available to the multimodal trunk,
            # but never silently turn a failed visual read into terminal evidence.
            result["verified_visual_observation_error"] = str(exc)

    def _admit_single_window(self) -> None:
        # One visible browser exists, but work moves between sessions: a voice
        # turn hands a browsing job to a background task with its own session.
        # Holding the window for the idle owner's full TTL locked that task out
        # for fifteen minutes. An owner idle past the handoff window yields it.
        now = time.monotonic()
        for key, session in list(self._sessions.items()):
            if (
                session.process.poll() is None
                and now - session.last_seen >= BROWSER_HANDOFF_IDLE_S
            ):
                self._sessions.pop(key, None)
                self._terminate(session)
        live = [
            key
            for key, session in self._sessions.items()
            if session.process.poll() is None
        ]
        if live:
            raise BrowserAutomationError(
                "another portal session already owns the single rendered browser on "
                "this constrained runtime"
            )

    def _reap_orphan_browsers(self) -> None:
        """Close prior runtime-owned Chromium trees absent from this store."""

        current_profiles = {
            session.profile.resolve()
            for session in self._sessions.values()
            if session.process.poll() is None
        }
        profile_parent = self._profile_parent()
        for profile, process_ids in _owned_profile_processes(temp_root=profile_parent).items():
            if profile in current_profiles:
                continue
            logger.warning(
                "closing stale visible-browser profile %s (%d processes)",
                profile.name,
                len(process_ids),
            )
            unit = _profile_unit_owner(profile, process_ids)
            if unit:
                try:
                    _stop_browser_user_unit(unit)
                except (OSError, subprocess.TimeoutExpired):
                    logger.warning("owned browser user unit did not stop within its deadline")
                # Unit shutdown may already have reaped these PIDs. Re-read
                # exact profile ownership before signaling any survivor.
                process_ids = _profile_process_ids(profile)
            for pid in process_ids:
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 3
            remaining = _profile_process_ids(profile)
            while remaining and time.monotonic() < deadline:
                time.sleep(0.05)
                remaining = _profile_process_ids(profile)
            for pid in remaining:
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            shutil.rmtree(profile, ignore_errors=True)

    def _terminate(self, session: _BrowserSession) -> None:
        if getattr(session, "user_unit", ""):
            try:
                _stop_browser_user_unit(session.user_unit)
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("owned browser user unit did not stop within its deadline")
        if session.process.poll() is None:
            try:
                os.killpg(session.process.pid, signal.SIGTERM)
                session.process.wait(timeout=3)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(session.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        # Flatpak's launcher may place bwrap/Chromium outside the wrapper's
        # process group. The random store-owned profile is present as one exact
        # argv item on every such child, so it is a safer ownership boundary
        # than executable-name matching. Close those escaped children before
        # removing their profile.
        profile_pids = _profile_process_ids(session.profile)
        for pid in profile_pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + 3
        while profile_pids and time.monotonic() < deadline:
            time.sleep(0.05)
            profile_pids = _profile_process_ids(session.profile)
        for pid in profile_pids:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        shutil.rmtree(session.profile, ignore_errors=True)

    def _expire_locked(self) -> None:
        now = time.monotonic()
        for key, session in list(self._sessions.items()):
            if now - session.last_seen >= self.ttl_s or session.process.poll() is not None:
                self._sessions.pop(key, None)
                self._terminate(session)
        if (
            self.memory_governor is not None
            and self.memory_governor.under_hard_pressure()
            and self._sessions
        ):
            logger.warning("closing visible browser sessions at the runtime memory floor")
            sessions, self._sessions = list(self._sessions.values()), {}
            for session in sessions:
                self._terminate(session)

    def clear(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(_session_key(session_id), None)
            if session is not None:
                self._terminate(session)
            else:
                # A portal restart can lose the in-memory session map while a
                # Flatpak Chromium child survives its launcher.  ``close`` is
                # also the cleanup operation used before each live fixture, so
                # reap only profiles carrying our exact private prefix when no
                # current session object can own them.  Tracked sessions from
                # other browser clients remain protected by the reaper's
                # current-profile set.
                self._reap_orphan_browsers()

    def close(self) -> None:
        with self._lock:
            sessions, self._sessions = list(self._sessions.values()), {}
            for session in sessions:
                self._terminate(session)

    def _json(self, port: int, path: str) -> Any:
        request = Request(
            f"http://127.0.0.1:{port}{path}",
            headers={"User-Agent": "omni-visible-browser/1"},
        )
        with urlopen(request, timeout=self.timeout_s) as response:  # noqa: S310
            return json.loads(response.read(2 * 1024 * 1024))

    def _page_socket(self, port: int, target_id: str = "") -> str:
        targets = self._json(port, "/json/list")
        if not isinstance(targets, list):
            raise BrowserAutomationError("Chromium returned no browser targets")
        pages = [
            target
            for target in targets
            if isinstance(target, dict)
            and target.get("type") == "page"
            and str(target.get("webSocketDebuggerUrl") or "")
        ]
        if target_id:
            for target in pages:
                if str(target.get("id") or "") == target_id:
                    return str(target["webSocketDebuggerUrl"])
        # If the tracked tab was closed manually, recover to an actual page
        # before Chromium's incidental extra about:blank tab.
        for target in pages:
            if str(target.get("url") or "") not in {"", "about:blank"}:
                return str(target["webSocketDebuggerUrl"])
        if pages:
            return str(pages[0]["webSocketDebuggerUrl"])
        raise BrowserAutomationError("Chromium has no visible page target")

    def _launch(self) -> _BrowserSession:
        if not shutil.which(self.chromium_bin):
            raise BrowserAutomationError(f"Chromium is unavailable at {self.chromium_bin}")
        environment = desktop_subprocess_environment()
        visible_on_desktop = bool(
            environment.get("DISPLAY") or environment.get("WAYLAND_DISPLAY")
        )
        if not visible_on_desktop:
            raise BrowserDesktopUnavailable(
                "No signed-in graphical desktop is available for visible Chromium; "
                "browser_interact did not launch a headless substitute."
            )
        self._admit_single_window()
        # Chromium/Flatpak children can outlive a cancelled fixture or a portal
        # process restart. The profile prefix is our exact ownership boundary;
        # reap those orphans before starting the one allowed visible browser.
        self._reap_orphan_browsers()
        if self.memory_governor is not None:
            if self.launch_reserve_gib is None:
                self.memory_governor.require("visible browser")
            else:
                self.memory_governor.require_capacity(
                    "visible browser", self.launch_reserve_gib
                )
        port = _free_loopback_port()
        profile_parent = self._profile_parent()
        profile_parent.mkdir(parents=True, exist_ok=True)
        profile = Path(tempfile.mkdtemp(prefix="omni-visible-chromium-", dir=profile_parent))
        command = [
            self.chromium_bin,
            "--no-sandbox",
            # The browser is owned by this run and uses a disposable profile.
            "--password-store=basic",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-session-crashed-bubble",
            "--disable-background-networking",
            "--disable-gpu",
            "--remote-allow-origins=*",
            "--remote-debugging-address=127.0.0.1",
            f"--remote-debugging-port={port}",
            f"--user-data-dir={profile}",
            "--window-size=1280,800",
            "about:blank",
        ]
        user_unit = ""
        if _snap_chromium(self.chromium_bin) and _restricted_linux_caller():
            if not shutil.which("systemd-run") or not environment.get("DBUS_SESSION_BUS_ADDRESS"):
                shutil.rmtree(profile, ignore_errors=True)
                raise BrowserDesktopUnavailable("Snap Chromium requires the signed-in user's systemd manager")
            user_unit = _profile_user_unit(profile)
            desktop_fields = ("DISPLAY", "WAYLAND_DISPLAY", "XAUTHORITY", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
            command = [
                "systemd-run", "--user", "--wait", "--pipe", "--collect", "--service-type=exec",
                f"--unit={user_unit}", "--property=TimeoutStopSec=5",
                *(f"--setenv={key}={environment[key]}" for key in desktop_fields if environment.get(key)),
                "--", *command,
            ]
        try:
            process = subprocess.Popen(  # noqa: S603
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
                env=environment,
            )
        except OSError:
            shutil.rmtree(profile, ignore_errors=True)
            raise
        startup_log = _BrowserStartupLog(getattr(process, "stderr", None))
        deadline = time.monotonic() + self.timeout_s
        last_error: Exception | None = None
        while time.monotonic() < deadline and process.poll() is None:
            try:
                socket_url = self._page_socket(port)
                startup_log.finish(environment)
                return _BrowserSession(
                    process,
                    profile,
                    port,
                    socket_url,
                    visible_on_desktop,
                    user_unit=user_unit,
                    target_id=_page_target_id(socket_url),
                )
            except (BrowserAutomationError, OSError, URLError, ValueError) as exc:
                last_error = exc
                time.sleep(0.1)
        session = _BrowserSession(
            process,
            profile,
            port,
            "",
            visible_on_desktop,
            user_unit=user_unit,
        )
        self._terminate(session)
        diagnostic = startup_log.finish(environment, failed=True)
        raise BrowserAutomationError(
            f"Chromium did not become controllable: {diagnostic or last_error or 'process exited'}"
        )

    def _profile_parent(self) -> Path:
        if _snap_chromium(self.chromium_bin):
            return Path.home() / "snap" / "chromium" / "common"
        return Path(tempfile.gettempdir())

    def _session_locked(self, session_id: str) -> _BrowserSession:
        self._expire_locked()
        key = _session_key(session_id)
        session = self._sessions.get(key)
        if session is None:
            session = self._launch()
            self._sessions[key] = session
        session.last_seen = time.monotonic()
        return session

    def _wait_rendered(self, cdp: _Cdp, wait_ms: int) -> None:
        deadline = time.monotonic() + max(0.2, min(5.0, wait_ms / 1000.0))
        while time.monotonic() < deadline:
            result = cdp.call(
                "Runtime.evaluate",
                {"expression": "document.readyState", "returnByValue": True},
            )
            value = result.get("result")
            if isinstance(value, dict) and value.get("value") in {"interactive", "complete"}:
                break
            time.sleep(0.05)
        if wait_ms:
            time.sleep(min(0.35, wait_ms / 1000.0))

    def _evaluate(self, cdp: _Cdp, expression: str) -> Any:
        result = cdp.call(
            "Runtime.evaluate",
            {"expression": expression, "returnByValue": True, "awaitPromise": True},
        )
        remote = result.get("result")
        if isinstance(remote, dict):
            return remote.get("value")
        return None

    @staticmethod
    def _decode_screenshot(encoded: str) -> Image.Image:
        try:
            raw = base64.b64decode(encoded, validate=True)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except (ValueError, OSError) as exc:
            raise BrowserAutomationError(
                "Chromium produced an invalid screenshot"
            ) from exc

    @staticmethod
    def _image_sample(image: Image.Image) -> bytes:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        reduced = image.resize((64, 64), resampling)
        pixels = (
            reduced.get_flattened_data()
            if hasattr(reduced, "get_flattened_data")
            else reduced.getdata()
        )
        return bytes(channel // 16 for pixel in pixels for channel in pixel)

    @classmethod
    def _screenshot_details(cls, encoded: str) -> tuple[int, int, bytes]:
        """Decode one CDP screenshot into exact dimensions and a coarse sample."""

        image = cls._decode_screenshot(encoded)
        return image.width, image.height, cls._image_sample(image)

    def _snapshot(self, session: _BrowserSession, cdp: _Cdp) -> dict[str, Any]:
        raw = self._evaluate(cdp, _SNAPSHOT_SCRIPT)
        if not isinstance(raw, dict):
            raise BrowserAutomationError("Could not inspect the rendered page")
        elements = raw.get("elements")
        element_items = elements if isinstance(elements, list) else []
        session.elements = {
            str(item.get("id")): dict(item)
            for item in element_items
            if isinstance(item, dict) and item.get("id")
        }
        shot = cdp.call(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
        ).get("data")
        if not isinstance(shot, str) or not shot:
            raise BrowserAutomationError("Chromium produced no screenshot")
        title = str(raw.get("title") or "")[:500]
        url = str(raw.get("url") or "")[:4096]
        visible_text = str(raw.get("visible_text") or "")[:12000]
        image_width, image_height, sample = self._screenshot_details(shot)
        viewport = raw.get("viewport") if isinstance(raw.get("viewport"), dict) else {}
        previous_frame = session.visual_frame
        previous_sample = session.visual_sample
        comparable = bool(
            previous_sample
            and previous_frame.get("url") == url
            and previous_frame.get("width") == image_width
            and previous_frame.get("height") == image_height
        )
        if comparable and len(previous_sample) == len(sample):
            changed = sum(
                1
                for before, after in zip(previous_sample, sample, strict=True)
                if before != after
            )
            visual_change: dict[str, Any] = {
                "comparable": True,
                "changed_sample_count": changed,
                "changed_sample_fraction": round(changed / len(sample), 4),
                "materially_changed": changed >= 2,
            }
        else:
            visual_change = {"comparable": False, "materially_changed": None}
        session.visual_revision += 1
        coordinate_space = {
            "name": "browser_viewport",
            "origin_x": 0,
            "origin_y": 0,
            "width": image_width,
            "height": image_height,
            "coordinate_units": ["normalized_1000"],
            "revision": session.visual_revision,
        }
        session.visual_frame = {
            **coordinate_space,
            "url": url,
            "css_width": int(viewport.get("width") or image_width),
            "css_height": int(viewport.get("height") or image_height),
            "root_css_width": int(viewport.get("width") or image_width),
            "root_css_height": int(viewport.get("height") or image_height),
            "origin_css_x": 0.0,
            "origin_css_y": 0.0,
            "pixel_origin_x": 0,
            "pixel_origin_y": 0,
            "full_pixel_width": image_width,
            "full_pixel_height": image_height,
            "refinement_depth": 0,
        }
        session.visual_sample = sample
        result = {
            "rendered": True,
            "browser_visible_on_desktop": session.visible_on_desktop,
            "title": title,
            "url": url,
            "ready_state": str(raw.get("ready_state") or ""),
            "viewport": viewport,
            "visible_text": visible_text,
            "elements": list(session.elements.values()),
            "coordinate_space": coordinate_space,
            "visual_change": visual_change,
            "screenshot": {
                "mime_type": "image/png",
                "encoding": "base64",
                "data": shot,
            },
        }
        result.update(
            _visual_only_metadata(
                visible_text,
                list(session.elements.values()),
                url,
            )
        )
        result.update(_challenge_metadata(title, url, visible_text))
        result.update(_navigation_error_metadata(url, visible_text, raw.get("http_status")))
        return result

    def _element(self, session: _BrowserSession, element_id: Any) -> dict[str, Any]:
        normalized = str(element_id or "").strip()
        element = session.elements.get(normalized)
        if element is None:
            raise BrowserAutomationError(
                f"Unknown element {normalized or '(empty)'}; take a new snapshot and use its id"
            )
        return element

    def _refresh_element(
        self,
        session: _BrowserSession,
        cdp: _Cdp,
        element_id: Any,
    ) -> dict[str, Any]:
        """Re-resolve an element and hit-test its current box before acting."""

        element = self._element(session, element_id)
        normalized = str(element.get("id") or "")
        expression = f"""
(() => {{
  const id = {json.dumps(normalized)};
  const el = document.querySelector('[data-omni-id="' + CSS.escape(id) + '"]');
  if (!el || !el.isConnected) return {{ok:false, reason:'missing'}};
  if (window.__omniElementIdentity?.ids.get(el) !== id)
    return {{ok:false, reason:'identity_changed'}};
  const s = getComputedStyle(el), r = el.getBoundingClientRect();
  const disabled = !!el.disabled || el.getAttribute('aria-disabled') === 'true';
  const x = r.left + r.width / 2, y = r.top + r.height / 2;
  const visible = s.visibility !== 'hidden' && s.display !== 'none' &&
    Number(s.opacity || 1) > 0 && s.pointerEvents !== 'none' &&
    r.width > 1 && r.height > 1 && r.bottom >= 0 && r.right >= 0 &&
    r.top <= innerHeight && r.left <= innerWidth &&
    x >= 0 && x <= innerWidth && y >= 0 && y <= innerHeight;
  if (!visible) return {{ok:false, reason:'not_visible'}};
  if (disabled) return {{ok:false, reason:'disabled'}};
  const hit = document.elementFromPoint(x, y);
  if (!hit || !(hit === el || el.contains(hit)))
    return {{ok:false, reason:'occluded'}};
  return {{ok:true, x:r.left, y:r.top, width:r.width, height:r.height}};
}})()
"""
        current = self._evaluate(cdp, expression)
        if isinstance(current, dict) and current.get("reason") == "not_visible":
            # Element IDs describe the full rendered document, not just the
            # current viewport. Match normal headed-browser automation by
            # visibly scrolling a known DOM control into view, then repeat the
            # complete visibility and hit-target check before acting.
            scrolled = self._evaluate(
                cdp,
                f"""
(() => {{
  const el = document.querySelector(
    '[data-omni-id="' + CSS.escape({json.dumps(normalized)}) + '"]'
  );
  if (!el || !el.isConnected) return false;
  el.scrollIntoView({{block:'center', inline:'nearest', behavior:'instant'}});
  return true;
}})()
""",
            )
            if scrolled is True:
                current = self._evaluate(cdp, expression)
        if not isinstance(current, dict) or current.get("ok") is not True:
            reason = (
                str(current.get("reason") or "stale")
                if isinstance(current, dict)
                else "stale"
            )
            raise BrowserAutomationError(
                f"Element {normalized} is no longer safely actionable ({reason}); "
                "take a new browser snapshot and select its current element id"
            )
        refreshed = dict(element)
        for key in ("x", "y", "width", "height"):
            refreshed[key] = float(current[key])
        session.elements[normalized] = refreshed
        return refreshed

    def _visual_click(
        self,
        session: _BrowserSession,
        cdp: _Cdp,
        arguments: dict[str, Any],
    ) -> str:
        """Click a normalized point in the exact last CDP viewport frame."""

        frame = session.visual_frame
        if not frame or not session.visual_sample:
            raise BrowserAutomationError(
                "A fresh browser screenshot is required before visual_click"
            )
        unit = str(arguments.get("coordinate_unit") or "normalized_1000").lower()
        if unit != "normalized_1000":
            raise BrowserAutomationError(
                "browser visual_click requires coordinate_unit=normalized_1000"
            )
        try:
            normalized_x = int(arguments.get("x"))
            normalized_y = int(arguments.get("y"))
        except (TypeError, ValueError) as exc:
            raise BrowserAutomationError("visual_click x and y must be integers") from exc
        if not 0 <= normalized_x <= 1000 or not 0 <= normalized_y <= 1000:
            raise BrowserAutomationError("visual_click x and y must be between 0 and 1000")
        target = " ".join(str(arguments.get("target") or "").split())
        if self.pointing_url and not target:
            raise BrowserAutomationError(
                "visual_click requires a concise target referring expression while "
                "the dedicated point head is active"
            )
        use_point_head = bool(self.pointing_url and target)
        session.visual_grounding = {}
        if int(frame.get("refinement_depth") or 0) == 0 and not use_point_head:
            # Treat the first full-viewport point as a region proposal, not an
            # executable click. Qwen-family grounding is trained in normalized
            # image space and becomes materially more accurate after the target
            # occupies a larger share of the perception frame. A configured
            # structured point head can act on the full viewport directly.
            return "refine"
        current = self._evaluate(
            cdp,
            "({url:location.href,width:innerWidth,height:innerHeight})",
        )
        if (
            not isinstance(current, dict)
            or str(current.get("url") or "") != str(frame.get("url") or "")
            or int(current.get("width") or 0) != int(frame.get("root_css_width") or 0)
            or int(current.get("height") or 0) != int(frame.get("root_css_height") or 0)
        ):
            raise BrowserAutomationError(
                "The browser viewport changed after the last screenshot; take a fresh "
                "browser snapshot before visual_click"
            )
        latest_shot = cdp.call(
            "Page.captureScreenshot",
            {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
        ).get("data")
        if not isinstance(latest_shot, str) or not latest_shot:
            raise BrowserAutomationError("Chromium produced no pre-action screenshot")
        current_image = self._decode_screenshot(latest_shot)
        left = int(frame.get("pixel_origin_x") or 0)
        top = int(frame.get("pixel_origin_y") or 0)
        width = int(frame.get("width") or current_image.width)
        height = int(frame.get("height") or current_image.height)
        current_region = current_image.crop((left, top, left + width, top + height))
        current_sample = self._image_sample(current_region)
        if len(current_sample) != len(session.visual_sample):
            return "stale"
        changed = sum(
            1
            for before, after in zip(
                session.visual_sample,
                current_sample,
                strict=True,
            )
            if before != after
        )
        # Re-observe a frame that changed while the model was deciding instead
        # of clicking stale pixels. A few quantized cells tolerate cursor hover
        # and raster jitter; larger changes invalidate the visual target.
        if changed >= 12:
            return "stale"
        if use_point_head:
            normalized_x, normalized_y, receipt = self._point_target(
                current_region,
                target,
                normalized_x,
                normalized_y,
            )
            # Point inference is bounded but not instantaneous. Re-capture the
            # same region once more so its result is never applied to pixels
            # that changed while the point head was running.
            execution_shot = cdp.call(
                "Page.captureScreenshot",
                {"format": "png", "fromSurface": True, "captureBeyondViewport": False},
            ).get("data")
            if not isinstance(execution_shot, str) or not execution_shot:
                raise BrowserAutomationError(
                    "Chromium produced no visual-point execution screenshot"
                )
            execution_image = self._decode_screenshot(execution_shot)
            if execution_image.size != current_image.size:
                return "stale"
            execution_region = execution_image.crop(
                (left, top, left + width, top + height)
            )
            execution_sample = self._image_sample(execution_region)
            if len(execution_sample) != len(current_sample):
                return "stale"
            inference_changes = sum(
                1
                for before, after in zip(
                    current_sample,
                    execution_sample,
                    strict=True,
                )
                if before != after
            )
            if inference_changes >= 12:
                return "stale"
            receipt["frame_changed_during_inference"] = inference_changes
            session.visual_grounding = receipt
        x = float(frame.get("origin_css_x") or 0.0) + (
            normalized_x * max(0.0, float(frame["css_width"]) - 1.0) / 1000
        )
        y = float(frame.get("origin_css_y") or 0.0) + (
            normalized_y * max(0.0, float(frame["css_height"]) - 1.0) / 1000
        )
        for event_type, buttons in (("mousePressed", 1), ("mouseReleased", 0)):
            cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": event_type,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "buttons": buttons,
                    "clickCount": 1,
                },
            )
        return "clicked"

    def _refine_visual_result(
        self,
        session: _BrowserSession,
        result: dict[str, Any],
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Replace a full browser frame with a bounded target-centered crop."""

        screenshot = result.get("screenshot")
        encoded = screenshot.get("data") if isinstance(screenshot, dict) else None
        if not isinstance(encoded, str) or not encoded:
            raise BrowserAutomationError("Visual refinement requires a browser screenshot")
        image = self._decode_screenshot(encoded)
        try:
            normalized_x = int(arguments.get("x"))
            normalized_y = int(arguments.get("y"))
        except (TypeError, ValueError) as exc:
            raise BrowserAutomationError("visual_click x and y must be integers") from exc
        center_x = round(normalized_x * max(0, image.width - 1) / 1000)
        center_y = round(normalized_y * max(0, image.height - 1) / 1000)
        crop_width = min(image.width, 400)
        crop_height = min(image.height, 300)
        left = max(0, min(image.width - crop_width, center_x - crop_width // 2))
        top = max(0, min(image.height - crop_height, center_y - crop_height // 2))
        crop = image.crop((left, top, left + crop_width, top + crop_height))
        buffer = io.BytesIO()
        crop.save(buffer, format="PNG")
        result["screenshot"] = {
            "mime_type": "image/png",
            "encoding": "base64",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii"),
        }
        root = dict(session.visual_frame)
        root_css_width = float(root.get("root_css_width") or image.width)
        root_css_height = float(root.get("root_css_height") or image.height)
        css_left = left * root_css_width / image.width
        css_top = top * root_css_height / image.height
        css_width = crop_width * root_css_width / image.width
        css_height = crop_height * root_css_height / image.height
        coordinate_space = {
            "name": "browser_viewport_region",
            "origin_x": left,
            "origin_y": top,
            "width": crop_width,
            "height": crop_height,
            "coordinate_units": ["normalized_1000"],
            "revision": root.get("revision"),
            "parent": "browser_viewport",
        }
        result["coordinate_space"] = coordinate_space
        result.update(
            {
                "action_executed": False,
                "visual_refinement_required": True,
                "next_action": (
                    "No click was sent. This is a target-centered refinement crop "
                    "from the same browser viewport. Re-locate the intended target "
                    "inside this crop, then call visual_click once with normalized_1000 "
                    "coordinates relative to this crop."
                ),
            }
        )
        session.visual_frame = {
            **coordinate_space,
            "url": root.get("url"),
            "css_width": css_width,
            "css_height": css_height,
            "root_css_width": root_css_width,
            "root_css_height": root_css_height,
            "origin_css_x": css_left,
            "origin_css_y": css_top,
            "pixel_origin_x": left,
            "pixel_origin_y": top,
            "full_pixel_width": image.width,
            "full_pixel_height": image.height,
            "refinement_depth": 1,
        }
        session.visual_sample = self._image_sample(crop)
        return result

    def _click(self, cdp: _Cdp, element: dict[str, Any], *, button: str = "left", count: int = 1) -> None:
        if button not in {"left", "right"} or type(count) is not int or count not in {1, 2}:
            raise BrowserAutomationError("Invalid bounded browser click gesture")
        x = float(element.get("x") or 0) + float(element.get("width") or 0) / 2
        y = float(element.get("y") or 0) + float(element.get("height") or 0) / 2
        for click_count in range(1, count + 1):
            for event_type, buttons in (("mousePressed", 1 if button == "left" else 2), ("mouseReleased", 0)):
                cdp.call("Input.dispatchMouseEvent", {
                    "type": event_type, "x": x, "y": y, "button": button,
                    "buttons": buttons, "clickCount": click_count,
                })

    def _drag(
        self,
        cdp: _Cdp,
        element: dict[str, Any],
        delta_x: float,
        delta_y: float,
    ) -> None:
        start_x = float(element.get("x") or 0) + float(element.get("width") or 0) / 2
        start_y = float(element.get("y") or 0) + float(element.get("height") or 0) / 2
        end_x = start_x + delta_x
        end_y = start_y + delta_y
        cdp.call(
            "Input.dispatchMouseEvent",
            {"type": "mouseMoved", "x": start_x, "y": start_y, "buttons": 0},
        )
        cdp.call(
            "Input.dispatchMouseEvent",
            {
                "type": "mousePressed",
                "x": start_x,
                "y": start_y,
                "button": "left",
                "buttons": 1,
                "clickCount": 1,
            },
        )
        for step in range(1, 13):
            fraction = step / 12
            cdp.call(
                "Input.dispatchMouseEvent",
                {
                    "type": "mouseMoved",
                    "x": start_x + delta_x * fraction,
                    "y": start_y + delta_y * fraction,
                    "button": "left",
                    "buttons": 1,
                },
            )
        cdp.call(
            "Input.dispatchMouseEvent",
            {
                "type": "mouseReleased",
                "x": end_x,
                "y": end_y,
                "button": "left",
                "buttons": 0,
                "clickCount": 1,
            },
        )

    def _focus_element(self, cdp: _Cdp, element: dict[str, Any]) -> None:
        result = self._evaluate(cdp, f"""
(() => {{
  const el = document.querySelector('[data-omni-id="' + CSS.escape({json.dumps(element['id'])}) + '"]');
  if (!el || !el.isConnected || el.disabled) return false;
  el.focus(); return document.activeElement === el;
}})()
""")
        if result is not True:
            raise BrowserAutomationError("Browser could not focus the current semantic target")

    def _drag_drop(self, cdp: _Cdp, source_id: str, destination_id: str) -> None:
        geometry = self._evaluate(cdp, f"""
(() => {{
  const resolve = id => {{
    const el = document.querySelector('[data-omni-id="' + CSS.escape(id) + '"]');
    if (!el || !el.isConnected || el.disabled || el.getAttribute('aria-disabled') === 'true' ||
        window.__omniElementIdentity?.ids.get(el) !== id) return null;
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    const x = r.left + r.width/2, y = r.top + r.height/2, hit = document.elementFromPoint(x,y);
    if (s.display === 'none' || s.visibility === 'hidden' || s.pointerEvents === 'none' ||
        Number(s.opacity) === 0 || r.width <= 1 || r.height <= 1 ||
        x < 0 || x >= innerWidth || y < 0 || y >= innerHeight ||
        !hit || !(hit === el || el.contains(hit))) return null;
    return {{x:r.left,y:r.top,width:r.width,height:r.height}};
  }};
  const source=resolve({json.dumps(source_id)}), destination=resolve({json.dumps(destination_id)});
  return source && destination ? {{ok:true,source,destination}} : {{ok:false}};
}})()
""")
        if not isinstance(geometry, dict) or geometry.get("ok") is not True:
            raise BrowserAutomationError("Both drag targets must remain visible and unoccluded")
        source, destination = geometry["source"], geometry["destination"]
        self._drag(cdp, source,
            destination["x"] + destination["width"] / 2 - source["x"] - source["width"] / 2,
            destination["y"] + destination["height"] / 2 - source["y"] - source["height"] / 2)

    def _select_text(self, cdp: _Cdp, element: dict[str, Any], start: int, end: int) -> None:
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= 1_000_000:
            raise BrowserAutomationError("Invalid bounded browser text selection")
        result = self._evaluate(cdp, f"""
(() => {{
  const el = document.querySelector('[data-omni-id="' + CSS.escape({json.dumps(element['id'])}) + '"]');
  if (!el || !el.isConnected || el.disabled || !['INPUT','TEXTAREA'].includes(el.tagName) ||
      !Number.isInteger(el.selectionStart) || {end} > el.value.length) return {{ok:false}};
  el.focus(); el.setSelectionRange({start}, {end});
  return {{ok:document.activeElement === el && el.selectionStart === {start} && el.selectionEnd === {end}}};
}})()
""")
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise BrowserAutomationError("Browser did not observe the requested text selection")

    @staticmethod
    def _key_chord(cdp: _Cdp, keys: Any) -> None:
        if not isinstance(keys, list) or not 1 <= len(keys) <= 4 or any(not isinstance(key, str) for key in keys):
            raise BrowserAutomationError("Expected one to four browser key names")
        modifier_names = {"ctrl": ("Control", "ControlLeft", 17, 2),
                          "control": ("Control", "ControlLeft", 17, 2),
                          "alt": ("Alt", "AltLeft", 18, 1),
                          "shift": ("Shift", "ShiftLeft", 16, 8),
                          "meta": ("Meta", "MetaLeft", 91, 4), "super": ("Meta", "MetaLeft", 91, 4)}
        modifiers = [modifier_names[key.casefold()] for key in keys if key.casefold() in modifier_names]
        main = [key for key in keys if key.casefold() not in modifier_names]
        if len(main) != 1 or len({item[3] for item in modifiers}) != len(modifiers):
            raise BrowserAutomationError("Browser chord requires one key and distinct modifiers")
        named = {"enter": ("Enter", 13), "return": ("Enter", 13), "tab": ("Tab", 9),
                 "escape": ("Escape", 27), "esc": ("Escape", 27), "backspace": ("Backspace", 8),
                 "delete": ("Delete", 46), "insert": ("Insert", 45), "home": ("Home", 36),
                 "end": ("End", 35), "pageup": ("PageUp", 33), "pagedown": ("PageDown", 34),
                 "left": ("ArrowLeft", 37), "arrowleft": ("ArrowLeft", 37),
                 "up": ("ArrowUp", 38), "arrowup": ("ArrowUp", 38),
                 "right": ("ArrowRight", 39), "arrowright": ("ArrowRight", 39),
                 "down": ("ArrowDown", 40), "arrowdown": ("ArrowDown", 40), "space": (" ", 32)}
        key = main[0]
        if len(key) == 1 and key.isascii() and key.isalnum():
            code, virtual = ("Digit" + key if key.isdigit() else "Key" + key.upper()), ord(key.upper())
        elif key.casefold() in named:
            key, virtual = named[key.casefold()]
            code = "Space" if key == " " else key
        elif re.fullmatch(r"F(?:[1-9]|1[0-2])", key, re.IGNORECASE):
            key, code, virtual = key.upper(), key.upper(), 111 + int(key[1:])
        else:
            raise BrowserAutomationError("Unsupported browser key name")
        mask = 0
        pressed = []
        try:
            for name, modifier_code, number, bit in modifiers:
                mask |= bit
                cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": name,
                         "code": modifier_code, "windowsVirtualKeyCode": number, "modifiers": mask})
                pressed.append((name, modifier_code, number, bit))
            event = {"key": key.upper() if mask & 8 and len(key) == 1 else key,
                     "code": code, "windowsVirtualKeyCode": virtual, "modifiers": mask}
            if len(key) == 1 and not mask & 7:
                event["text"] = event["key"]
            cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", **event})
            cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", **{k: v for k, v in event.items() if k != "text"}})
        finally:
            for name, modifier_code, number, bit in reversed(pressed):
                mask &= ~bit
                cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": name,
                         "code": modifier_code, "windowsVirtualKeyCode": number, "modifiers": mask})

    def _set_value(
        self,
        cdp: _Cdp,
        element: dict[str, Any],
        value: Any,
        *,
        semantic: bool = False,
    ) -> None:
        tag = str(element.get("tag") or "").lower()
        input_type = str(element.get("type") or "").lower()
        allowed_types = {
            "color",
            "date",
            "datetime-local",
            "month",
            "number",
            "range",
            "time",
            "week",
        }
        semantic_text = semantic and (tag == "textarea" or (
            tag == "input" and input_type in {"", "text", "email", "search", "tel", "url"}))
        if not semantic_text and (tag != "input" or input_type not in allowed_types):
            raise BrowserAutomationError(
                "set_value is limited to input types color, date, datetime-local, "
                "month, number, range, time, and week; use type, click, or select "
                "for other controls"
            )
        selector = json.dumps(
            f'[data-omni-id="{str(element.get("id") or "")}"]'
        )
        bounded_value = str(value)[:4096 if semantic else 240]
        result = self._evaluate(
            cdp,
            f"""
(() => {{
  const el = document.querySelector({selector});
  if (!el || !['input','textarea'].includes(el.tagName.toLowerCase()) ||
      el.disabled || el.readOnly) return {{ok:false}};
  const prototype = el.tagName.toLowerCase() === 'textarea' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  if ({json.dumps(semantic)})
    Object.getOwnPropertyDescriptor(prototype, 'value').set.call(el, {json.dumps(bounded_value)});
  else el.value = {json.dumps(bounded_value)};
  el.dispatchEvent(new Event('input', {{bubbles:true}}));
  el.dispatchEvent(new Event('change', {{bubbles:true}}));
  return {{ok:true, value:el.value}};
}})()
""",
        )
        if (
            not isinstance(result, dict)
            or result.get("ok") is not True
            or str(result.get("value") or "") != bounded_value
        ):
            raise BrowserAutomationError("Chromium could not set the form control value")

    def _select_values(
        self,
        cdp: _Cdp,
        element: dict[str, Any],
        values: Any,
    ) -> None:
        if str(element.get("tag") or "").lower() != "select":
            raise BrowserAutomationError("select requires a select element")
        if not isinstance(values, list) or not values or len(values) > 32:
            raise BrowserAutomationError("select requires one to 32 option values")
        normalized = [str(item)[:240] for item in values]
        selector = json.dumps(
            f'[data-omni-id="{str(element.get("id") or "")}"]'
        )
        result = self._evaluate(
            cdp,
            f"""
(() => {{
  const el = document.querySelector({selector});
  if (!el || el.tagName.toLowerCase() !== 'select') return {{ok:false}};
  const wanted = new Set({json.dumps(normalized)});
  for (const option of el.options) option.selected = wanted.has(option.value);
  const selected = [...el.selectedOptions].map(option => option.value);
  if (selected.length !== wanted.size || selected.some(value => !wanted.has(value)))
    return {{ok:false, selected}};
  el.dispatchEvent(new Event('input', {{bubbles:true}}));
  el.dispatchEvent(new Event('change', {{bubbles:true}}));
  return {{ok:true, selected}};
}})()
""",
        )
        if not isinstance(result, dict) or result.get("ok") is not True:
            raise BrowserAutomationError(
                "Chromium could not select the requested option values"
            )

    def _resolve_upload_files(self, paths: Any) -> list[Path]:
        if not isinstance(paths, list) or not paths or len(paths) > 4:
            raise BrowserAutomationError("upload requires one to four file paths")
        resolved: list[Path] = []
        for raw_path in paths:
            try:
                path = Path(str(raw_path)).expanduser().resolve(strict=True)
            except (OSError, RuntimeError) as exc:
                raise BrowserAutomationError("upload file does not exist") from exc
            if not any(path.is_relative_to(root) for root in self.upload_roots):
                raise BrowserAutomationError(
                    "upload file is outside the configured browser upload roots"
                )
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise BrowserAutomationError("upload file is not readable") from exc
            if not path.is_file() or size > 16 * 1024 * 1024:
                raise BrowserAutomationError(
                    "upload files must be regular files no larger than 16 MiB"
                )
            resolved.append(path)
        return resolved

    def _upload_files(
        self,
        cdp: _Cdp,
        element: dict[str, Any],
        paths: Any,
    ) -> None:
        if (
            str(element.get("tag") or "").lower() != "input"
            or str(element.get("type") or "").lower() != "file"
        ):
            raise BrowserAutomationError("upload requires an input type=file element")
        files = self._resolve_upload_files(paths)
        selector = json.dumps(
            f'[data-omni-id="{str(element.get("id") or "")}"]'
        )
        remote = cdp.call(
            "Runtime.evaluate",
            {"expression": f"document.querySelector({selector})", "returnByValue": False},
        ).get("result")
        object_id = remote.get("objectId") if isinstance(remote, dict) else None
        if not isinstance(object_id, str) or not object_id:
            raise BrowserAutomationError("Chromium could not resolve the file input")
        cdp.call(
            "DOM.setFileInputFiles",
            {"files": [str(path) for path in files], "objectId": object_id},
        )
        cdp.call(
            "Runtime.callFunctionOn",
            {
                "objectId": object_id,
                "functionDeclaration": (
                    "function(){this.dispatchEvent(new Event('input',{bubbles:true}));"
                    "this.dispatchEvent(new Event('change',{bubbles:true}));}"
                ),
            },
        )

    def _semantic_snapshot(
        self, session_id: str, session: _BrowserSession, cdp: _Cdp,
    ) -> dict[str, Any]:
        raw = self._evaluate(cdp, _SNAPSHOT_SCRIPT)
        if not isinstance(raw, dict) or not raw.get("document_generation"):
            raise BrowserAutomationError("Semantic browser observation unavailable")
        session.elements = {str(item["id"]): dict(item) for item in raw.get("elements", [])}
        return semantic_state(raw, session_id, session.target_id)

    def semantic_observe(self, session_id: str) -> dict[str, Any]:
        """Observe semantic state without a screenshot or inference call."""
        with self._lock:
            session = self._session_locked(session_id)
            session.page_socket = self._page_socket(session.port, session.target_id)
            session.target_id = _page_target_id(session.page_socket)
            cdp = _Cdp(session.page_socket, self.timeout_s)
            try:
                return self._semantic_snapshot(session_id, session, cdp)
            finally:
                cdp.close()

    def semantic_perform(self, session_id: str, action: dict[str, Any]) -> dict[str, Any]:
        """Revalidate and dispatch under the same browser ownership lock."""
        with self._lock:
            session = self._session_locked(session_id)
            session.page_socket = self._page_socket(session.port, session.target_id)
            session.target_id = _page_target_id(session.page_socket)
            cdp = _Cdp(session.page_socket, self.timeout_s)
            try:
                state = self._semantic_snapshot(session_id, session, cdp)
                node = next((item for item in state["nodes"] if item["id"] == action.get("node_id")), None)
                verb = action.get("verb")
                if (state["revision"] != action.get("revision")
                        or state["scope"]["id"] != action.get("scope_id") or node is None
                        or node["generation"] != action.get("generation")
                        or not node["enabled"] or node["sensitive"]
                        or verb not in node["operations"]):
                    return {"status": "rejected", "reason": "Browser target changed; observe again"}
                element = self._refresh_element(session, cdp, node["id"])
                args = action.get("args") or {}
                if verb in {"invoke", "click"}:
                    self._click(cdp, element)
                elif verb == "double_click":
                    self._click(cdp, element, count=2)
                elif verb == "right_click":
                    self._click(cdp, element, button="right")
                elif verb == "drag_drop":
                    destination = next((item for item in state["nodes"] if item["id"] == args["to_node_id"]), None)
                    if (destination is None or destination["id"] == node["id"]
                            or not destination["visible"] or not destination["enabled"] or destination["sensitive"]
                            or destination["scope_id"] != node["scope_id"]):
                        return {"status": "rejected", "reason": "Observed drop destination is unavailable"}
                    self._drag_drop(cdp, node["id"], destination["id"])
                elif verb == "select_text":
                    if args["end"] > len(node["value"]):
                        return {"status": "rejected", "reason": "Selection exceeds the observed text"}
                    self._select_text(cdp, element, args["start"], args["end"])
                elif verb == "key_chord":
                    self._focus_element(cdp, element)
                    self._key_chord(cdp, args["keys"])
                elif verb == "scroll":
                    direction = args["direction"]
                    if direction not in {"up", "down", "left", "right"}:
                        return {"status": "rejected", "reason": "Invalid scroll direction"}
                    cdp.call("Input.dispatchMouseEvent", {"type": "mouseWheel",
                        "x": element["x"] + element["width"] / 2,
                        "y": element["y"] + element["height"] / 2,
                        "deltaX": {"left": -400, "right": 400}.get(direction, 0),
                        "deltaY": {"up": -400, "down": 400}.get(direction, 0)})
                elif verb == "set_value":
                    self._set_value(cdp, element, args["value"], semantic=True)
                elif verb == "set_checked":
                    if node["checked"] != args["checked"]:
                        self._click(cdp, element)
                elif verb == "select":
                    self._select_values(cdp, element, [args["option"]])
                elif verb == "focus":
                    self._focus_element(cdp, element)
                else:
                    return {"status": "rejected", "reason": "Unsupported semantic action"}
                return {"status": "dispatched", "verb": verb, "node_id": node["id"],
                        "revision": state["revision"]}
            finally:
                cdp.close()

    @staticmethod
    def _semantic_capture(cdp: _Cdp) -> tuple[str, Image.Image]:
        encoded = cdp.call("Page.captureScreenshot", {
            "format": "png", "fromSurface": True, "captureBeyondViewport": False,
        }).get("data")
        if not isinstance(encoded, str) or not encoded:
            raise BrowserAutomationError("Visual candidate capture unavailable")
        image = BrowserAutomationStore._decode_screenshot(encoded)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        return digest, image

    def semantic_ground(self, session_id: str, target: str, role: str) -> dict[str, Any]:
        with self._lock:
            session = self._session_locked(session_id)
            cdp = _Cdp(self._page_socket(session.port, session.target_id), self.timeout_s)
            try:
                state = self._semantic_snapshot(session_id, session, cdp)
                digest, image = self._semantic_capture(cdp)
                x, y, receipt = self._point_target(image, target, 500, 500)
                current_digest, _ = self._semantic_capture(cdp)
                current = self._semantic_snapshot(session_id, session, cdp)
                if current_digest != digest or current["revision"] != state["revision"]:
                    raise BrowserAutomationError("Frame changed while grounding the visual candidate")
                node_id = "visual-" + hashlib.sha256(f"{digest}:{target}".encode()).hexdigest()[:24]
                node = {"id": node_id, "generation": state["scope"]["id"],
                        "scope_id": state["scope"]["id"], "role": role, "name": target,
                        "visible": True, "enabled": True, "sensitive": False,
                        "operations": ["invoke"], "provenance": "current_browser_frame_point_worker"}
                revision = hashlib.sha256(json.dumps({"base": state["revision"], "frame": digest,
                    "node": node, "x": x, "y": y}, sort_keys=True).encode()).hexdigest()
                return {"node": node, "revision": revision, "base_revision": state["revision"],
                        "frame_sha256": digest, "x": x, "y": y, "receipt": receipt}
            finally:
                cdp.close()

    def semantic_ground_is_current(
        self, session_id: str, visual: dict[str, Any], state: dict[str, Any],
    ) -> bool:
        if state["revision"] != visual["base_revision"]:
            return False
        with self._lock:
            session = self._session_locked(session_id)
            cdp = _Cdp(self._page_socket(session.port, session.target_id), self.timeout_s)
            try:
                digest, _ = self._semantic_capture(cdp)
                return digest == visual["frame_sha256"]
            finally:
                cdp.close()

    def semantic_visual_perform(
        self, session_id: str, action: dict[str, Any], visual: dict[str, Any],
    ) -> dict[str, Any]:
        with self._lock:
            session = self._session_locked(session_id)
            cdp = _Cdp(self._page_socket(session.port, session.target_id), self.timeout_s)
            try:
                state = self._semantic_snapshot(session_id, session, cdp)
                digest, image = self._semantic_capture(cdp)
                node = visual["node"]
                if (state["revision"] != visual["base_revision"]
                        or digest != visual["frame_sha256"] or action.get("revision") != visual["revision"]
                        or any(action.get(key) != node.get({"node_id": "id"}.get(key, key))
                               for key in ("node_id", "scope_id", "generation"))
                        or action.get("verb") != "invoke"):
                    return {"status": "rejected", "reason": "Visual source frame changed"}
                viewport = state["scope"]["viewport"]
                # Point-worker output is normalized in the exact captured image.
                # CDP mouse input uses CSS viewport pixels, independently of DPR.
                x = visual["x"] * max(0, image.width - 1) / 1000
                y = visual["y"] * max(0, image.height - 1) / 1000
                css_x = x * viewport["width"] / image.width
                css_y = y * viewport["height"] / image.height
                if not (0 <= css_x < viewport["width"] and 0 <= css_y < viewport["height"]):
                    return {"status": "rejected", "reason": "Visual point outside viewport"}
                self._click(cdp, {"x": css_x, "y": css_y, "width": 0, "height": 0})
                return {"status": "dispatched", "node_id": node["id"],
                        "source_frame_sha256": digest, "grounding": visual["receipt"]}
            finally:
                cdp.close()

    def act(self, session_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
        action = str(arguments.get("action") or "").strip().lower()
        if action not in {
            "navigate",
            "snapshot",
            "click",
            "visual_click",
            "drag",
            "type",
            "set_value",
            "select",
            "upload",
            "scroll",
            "back",
            "close",
        }:
            raise BrowserAutomationError(
                "action must be navigate, snapshot, click, visual_click, drag, type, "
                "set_value, select, upload, scroll, back, or close"
            )
        if action == "close":
            self.clear(session_id)
            return {"closed": True, "rendered": False}
        wait_value = arguments.get("wait_ms", 500)
        try:
            wait_ms = max(0, min(5000, int(wait_value)))
        except (TypeError, ValueError) as exc:
            raise BrowserAutomationError("wait_ms must be an integer") from exc

        with self._lock:
            session = self._session_locked(session_id)
            done = threading.Event()
            watcher = None
            tripped = threading.Event()
            if self.memory_governor is not None:
                watcher, tripped = self.memory_governor.watch(
                    "visible-browser", lambda: self._terminate(session), done
                )
            # Refresh the page target in case the user opened or closed a tab manually.
            try:
                session.page_socket = self._page_socket(
                    session.port, session.target_id
                )
                session.target_id = _page_target_id(session.page_socket)
                cdp = _Cdp(session.page_socket, self.timeout_s)
                cdp.call("Page.enable")
                cdp.call("Runtime.enable")
                visual_click_outcome: str | None = None
                acted_element: dict[str, Any] | None = None
                if action == "navigate":
                    url = str(arguments.get("url") or "").strip()
                    parsed = urlsplit(url)
                    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                        raise BrowserAutomationError(
                            "navigate requires an absolute HTTP(S) URL"
                        )
                    cdp.call("Page.navigate", {"url": url})
                elif action in {
                    "click",
                    "drag",
                    "type",
                    "set_value",
                    "select",
                    "upload",
                }:
                    element = self._refresh_element(
                        session,
                        cdp,
                        arguments.get("element_id"),
                    )
                    acted_element = element
                    if action == "drag":
                        try:
                            delta_x = max(-4000, min(4000, int(arguments.get("delta_x", 0))))
                            delta_y = max(-4000, min(4000, int(arguments.get("delta_y", 0))))
                        except (TypeError, ValueError) as exc:
                            raise BrowserAutomationError(
                                "delta_x and delta_y must be integers"
                            ) from exc
                        if delta_x == 0 and delta_y == 0:
                            raise BrowserAutomationError(
                                "drag requires a non-zero delta_x or delta_y"
                            )
                        self._drag(cdp, element, delta_x, delta_y)
                    elif action in {"click", "type"}:
                        self._click(cdp, element)
                    if action == "type":
                        if arguments.get("clear") is True:
                            cdp.call(
                                "Input.dispatchKeyEvent",
                                {
                                    "type": "keyDown",
                                    "key": "a",
                                    "code": "KeyA",
                                    "modifiers": 2,
                                },
                            )
                            cdp.call(
                                "Input.dispatchKeyEvent",
                                {
                                    "type": "keyUp",
                                    "key": "a",
                                    "code": "KeyA",
                                    "modifiers": 2,
                                },
                            )
                            cdp.call(
                                "Input.dispatchKeyEvent",
                                {"type": "keyDown", "key": "Backspace", "code": "Backspace"},
                            )
                            cdp.call(
                                "Input.dispatchKeyEvent",
                                {"type": "keyUp", "key": "Backspace", "code": "Backspace"},
                            )
                        cdp.call("Input.insertText", {"text": str(arguments.get("text") or "")[:8000]})
                        if arguments.get("submit") is True:
                            for event_type in ("keyDown", "keyUp"):
                                cdp.call(
                                    "Input.dispatchKeyEvent",
                                    {"type": event_type, "key": "Enter", "code": "Enter"},
                                )
                    elif action == "set_value":
                        self._set_value(cdp, element, arguments.get("value"))
                    elif action == "select":
                        self._select_values(cdp, element, arguments.get("values"))
                    elif action == "upload":
                        self._upload_files(cdp, element, arguments.get("paths"))
                elif action == "visual_click":
                    visual_click_outcome = self._visual_click(
                        session,
                        cdp,
                        arguments,
                    )
                elif action == "scroll":
                    try:
                        pixels = max(-4000, min(4000, int(arguments.get("pixels", 600))))
                    except (TypeError, ValueError) as exc:
                        raise BrowserAutomationError("pixels must be an integer") from exc
                    cdp.call(
                        "Input.dispatchMouseEvent",
                        {
                            "type": "mouseWheel",
                            "x": 640,
                            "y": 400,
                            "deltaX": 0,
                            "deltaY": pixels,
                        },
                    )
                elif action == "back":
                    self._evaluate(cdp, "history.back(); true")
                self._wait_rendered(cdp, wait_ms)
                result = self._snapshot(session, cdp)
                if acted_element is not None:
                    semantic_target = " ".join(
                        str(
                            acted_element.get("label")
                            or acted_element.get("name")
                            or acted_element.get("text")
                            or acted_element.get("type")
                            or acted_element.get("tag")
                            or "control"
                        ).split()
                    )[:240]
                    if semantic_target:
                        result["action_receipt"] = {
                            "action": action,
                            "target": semantic_target,
                        }
                elif action == "navigate":
                    result["action_receipt"] = {
                        "action": "navigate",
                        "target": str(arguments.get("url") or "")[:240],
                    }
                verify_returned_frame = action == "snapshot" or (
                    action == "visual_click" and visual_click_outcome == "clicked"
                )
                if verify_returned_frame and self.pointing_url:
                    self._attach_verified_frame_observation(result)
                if session.visual_grounding:
                    grounding = dict(session.visual_grounding)
                    result["visual_grounding"] = grounding
                    # Keep the model's next-step context and eventual report tied
                    # to what the executor actually grounded, not a fresh guess
                    # from the changed post-action screenshot.
                    result["action_receipt"] = {
                        "action": "visual_click",
                        "target": str(grounding.get("target") or "")[:240],
                        "executed": grounding.get("executed"),
                        "coordinate_unit": "normalized_1000",
                    }
                    session.visual_grounding = {}
                if visual_click_outcome == "refine":
                    result = self._refine_visual_result(
                        session,
                        result,
                        arguments,
                    )
                elif visual_click_outcome == "stale":
                    result.update(
                        {
                            "action_executed": False,
                            "visual_action_rejected": "stale_frame",
                            "next_action": (
                                "The browser pixels changed before execution, so no click "
                                "was sent. Re-ground the target in this fresh screenshot."
                            ),
                        }
                    )
                if tripped.is_set() and self.memory_governor is not None:
                    self._sessions.pop(_session_key(session_id), None)
                    raise MemoryPressure(
                        "visible browser",
                        self.memory_governor.available_gib(),
                        self.memory_governor.policy.hard_floor_gib,
                    )
                return result
            except (TimeoutError, OSError, URLError) as exc:
                if tripped.is_set() and self.memory_governor is not None:
                    self._sessions.pop(_session_key(session_id), None)
                    raise MemoryPressure(
                        "visible browser",
                        self.memory_governor.available_gib(),
                        self.memory_governor.policy.hard_floor_gib,
                    ) from exc
                raise BrowserAutomationError(f"Visible Chromium communication failed: {exc}") from exc
            finally:
                done.set()
                if watcher is not None:
                    watcher.join(timeout=1.0)
                if "cdp" in locals():
                    cdp.close()
