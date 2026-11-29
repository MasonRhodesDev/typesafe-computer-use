from __future__ import annotations

import io
import os
import shlex
import subprocess
import time
from pathlib import Path

from PIL import Image

from ..ax_walk import AX_PRESS, AxAttrs, walk_actionable
from ..config import ABORT_CORNER_PX
from ..hyprland.desktop import RemoteError, _refusal, read_reply, write_request
from ..models import Abort, AxNode, Field
from ..platform_adapter import OcrLine

ABORT_POLL_SECONDS = 0.25
LAUNCH_WAIT_SECONDS = 8.0
MIN_TREE_LINES = 8
MACHANDS = os.environ.get("JEV_MACHANDS")
PROFILE_BINS = '"$HOME/.nix-profile/bin:/etc/profiles/per-user/$USER/bin:/run/current-system/sw/bin:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$PATH"'
ADDRESS_LABELS = ("address and search bar", "address bar", "search or enter")


def serve_command(monitor: str | None) -> str:
    args = " serve" + (f" --monitor {shlex.quote(monitor)}" if monitor else "")
    if MACHANDS:
        return f"exec {shlex.quote(MACHANDS)}{args}"
    return f"PATH={PROFILE_BINS}; exec machands{args}"


def _frame(node: dict) -> tuple[float, float, float, float] | None:
    f = node.get("frame")
    return None if not f else (float(f[0]), float(f[1]), float(f[2]), float(f[3]))


class MacTree:

    def __init__(self, reply: dict) -> None:
        self.app = reply.get("app") or ""
        self.pid = int(reply.get("pid") or 0)
        self.capped = bool(reply.get("capped"))
        self.nodes: dict[int, dict] = {n["id"]: n for n in reply.get("nodes") or []}
        self.kids: dict[int, list[int]] = {}
        for n in self.nodes.values():
            self.kids.setdefault(int(n.get("parent") or 0), []).append(n["id"])

    def root(self) -> int | None:
        roots = self.kids.get(0)
        return roots[0] if roots else None

    def children(self, node_id: int) -> list[int]:
        return self.kids.get(node_id, [])

    def attrs(self, node_id: int) -> AxAttrs:
        n = self.nodes[node_id]
        return AxAttrs(n.get("role") or "", n.get("label") or "", _frame(n))

    def actions(self, node_id: int) -> list[str]:
        return [AX_PRESS] if self.nodes[node_id].get("press") else []


class MacHandsDesktop:

    def __init__(self, host: str, monitor: str | None, recognize_text, *, ssh: list[str] | None = None) -> None:
        self.host = host
        self._recognize = recognize_text
        self._proc = subprocess.Popen(
            [*(ssh or ["ssh", "-o", "BatchMode=yes"]), host, serve_command(monitor)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        try:
            hello = self._call("hello", client="jev")
        except BaseException:
            self.close()
            raise
        self.monitor = hello["monitor"]
        self.atspi = bool(hello.get("a11y"))
        self.screen_recording = bool(hello.get("screen_recording"))
        self._obs: dict | None = None

    def __repr__(self) -> str:
        return f"<MacHandsDesktop {self.host}:{self.monitor['name']}>"

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def _call_blob(self, op: str, **args) -> tuple[dict, bytes | None]:
        if self._proc.poll() is not None:
            raise RemoteError(f"the ssh session to {self.host} has ended")
        try:
            write_request(self._proc.stdin, {"op": op, **args})
            reply, blob = read_reply(self._proc.stdout)
        except (EOFError, BrokenPipeError) as e:
            raise RemoteError(f"the ssh session to {self.host} closed during {op} (is machands installed there?)") from e
        if not reply.pop("ok"):
            raise RemoteError(f"{op}: {reply.get('error')}")
        return reply, blob

    def _call(self, op: str, **args) -> dict:
        return self._call_blob(op, **args)[0]

    def _input(self, op: str, **args) -> dict:
        self._obs = None
        try:
            return self._call(op, **args)
        except RemoteError as e:
            if (why := _refusal(str(e))) is not None:
                raise Abort(why) from e
            raise

    def _now(self) -> dict:
        if self._obs is None:
            state = self._call("state")
            self._obs = {"window": state.get("window"), "tree": MacTree(self._call("tree"))}
        return self._obs

    def check_abort(self) -> None:
        state = self._call("state")
        if state.get("takeover"):
            raise Abort(state["takeover"])
        if state.get("stop_file"):
            raise Abort("the stop file exists on the Mac")
        cursor = state.get("cursor")
        if cursor is None:
            return
        x, y = cursor
        if 0 <= x <= ABORT_CORNER_PX and 0 <= y <= ABORT_CORNER_PX:
            raise Abort(f"mouse in the top-left corner of {self.monitor['name']}")

    def abort_hint(self) -> str:
        return f"touch the mouse or keyboard on {self.host}, run `machands stop` there, or Ctrl-C here"

    def sleep_watching(self, seconds: float) -> None:
        self._obs = None
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.check_abort()
            time.sleep(min(ABORT_POLL_SECONDS, max(0.0, end - time.monotonic())))

    def accessibility_trusted(self) -> bool:
        return self.atspi

    def click_at(self, point: tuple[float, float]) -> None:
        self.check_abort()
        self._input("click", x=point[0], y=point[1])

    def press(self, key: str, command: bool = False) -> None:
        self.check_abort()
        self._input("key", combo=f"cmd+{key}" if command else key)

    def type_text(self, text: str) -> None:
        self.check_abort()
        self._input("type", text=text)

    def clear_field(self) -> None:
        self.press("a", command=True)
        self.press("delete")

    def scroll(self, lines: int) -> None:
        self.check_abort()
        bounds = self.frontmost_window_bounds()
        if bounds is None:
            self._input("scroll", lines=lines)
        else:
            x, y, w, h = bounds
            self._input("scroll", lines=lines, x=x + w / 2, y=y + h / 2)

    def frontmost_app_and_pid(self) -> tuple[str, int]:
        window = self._now()["window"]
        if not window:
            return "", 0
        return window["class"], int(window["pid"])

    def activate(self, app: str, timeout: float = 3.0) -> bool:
        self.check_abort()
        found = self._call("find_window", **{"class": app}).get("address")
        if found is None:
            self._input("launch", app=app)
            end = time.monotonic() + LAUNCH_WAIT_SECONDS
            while found is None and time.monotonic() < end:
                time.sleep(0.25)
                found = self._call("find_window", **{"class": app}).get("address")
            if found is None:
                return False
        self._input("bring", address=found)
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self._obs = None
            if self.frontmost_app_and_pid()[0] == app:
                return True
            time.sleep(0.1)
        return False

    def open_url(self, browser: str, url: str) -> bool:
        self.check_abort()
        self._input("launch", app=browser, url=url)
        time.sleep(0.5)
        return self.activate(browser)

    def browser_url(self, browser: str) -> str | None:
        tree = self._now()["tree"]
        if browser and tree.app != browser:
            return None
        for n in tree.nodes.values():
            if n.get("role") == "AXTextField" and any(k in (n.get("label") or "").lower() for k in ADDRESS_LABELS):
                return n.get("value") or None
        return None

    def open_path(self, path: Path, as_text: bool = False) -> None:
        print(f"  (on this machine) {path}")

    def frontmost_window_bounds(self, pid: int | None = None) -> tuple[float, float, float, float] | None:
        window = self._now()["window"]
        return tuple(window["frame"]) if window and window.get("frame") else None

    def screenshot(self) -> Image.Image:
        self._obs = None
        _, blob = self._call_blob("screenshot", format="jpeg")
        return Image.open(io.BytesIO(blob)).convert("RGB")

    def display_scale(self, image: Image.Image) -> float:
        return image.width / self.monitor["width"]

    def recognize_text(self, image: Image.Image) -> list[OcrLine]:
        return self._recognize(image)

    def text_lines(self, screen) -> list[OcrLine] | None:
        tree = self._now()["tree"]
        if tree.capped:
            return None
        scale = screen.image.width / self.monitor["width"]
        w, h = self.monitor["width"], self.monitor["height"]
        lines: list[OcrLine] = []
        for n in tree.nodes.values():
            f = _frame(n)
            label = n.get("label") or n.get("value") or ""
            if n.get("role") not in ("AXStaticText", "AXHeading") or not label or f is None:
                continue
            x, y, fw, fh = f
            if fw <= 0 or fh <= 0 or x >= w or y >= h or x + fw <= 0 or y + fh <= 0:
                continue
            lines.append((label, 1.0, (x * scale, y * scale, (x + fw) * scale, (y + fh) * scale)))
        return lines if len(lines) >= MIN_TREE_LINES else None

    def focused_field(self) -> Field | None:
        field = self._call("focused").get("field")
        if not field:
            return None
        x, y, w, h = field.get("frame") or (0.0, 0.0, 0.0, 0.0)
        return Field(
            role=field.get("role") or "",
            label=field.get("label") or "",
            placeholder=field.get("placeholder") or "",
            value=field.get("value") or "",
            x=x,
            y=y,
            w=w,
            h=h,
            ref=field["id"],
        )

    def actionable_elements(self, pid: int, display_w_pt: float, display_h_pt: float) -> tuple[list[AxNode], list[AxNode], bool]:
        tree = self._now()["tree"]
        root = tree.root()
        if root is None:
            return [], [], tree.capped
        found, hidden, capped = walk_actionable(root, tree.children, tree.attrs, tree.actions, display_w_pt, display_h_pt)
        return found, hidden, capped or tree.capped

    def ax_press(self, ref) -> bool:
        self.check_abort()
        return bool(self._input("ax_press", id=ref).get("done"))

    def ax_focus(self, ref) -> bool:
        self.check_abort()
        return bool(self._input("ax_focus", id=ref).get("done"))

    def ax_set_value(self, ref, text: str) -> bool:
        self.check_abort()
        return bool(self._input("ax_set_value", id=ref, text=text).get("done"))

    def ax_value(self, ref) -> str | None:
        return self._call("ax_value", id=ref).get("value")
