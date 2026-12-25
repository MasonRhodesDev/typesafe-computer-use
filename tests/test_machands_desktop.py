import io
import json
import struct

import pytest
from PIL import Image

from typesafe_computer_use.machands import desktop as mac
from typesafe_computer_use.models import Abort


def frame(header: dict, blob: bytes | None = None) -> bytes:
    if blob is not None:
        header = {**header, "blob": len(blob)}
    body = json.dumps(header).encode()
    return struct.pack(">I", len(body)) + body + (blob or b"")


class FakeMachands:
    def __init__(self, replies):
        self.replies, self.seen, self.pending = list(replies), [], b""
        self.stdin, self.stdout = self, self

    def poll(self):
        return None

    def write(self, wire):
        (n,) = struct.unpack(">I", wire[:4])
        self.seen.append(json.loads(wire[4 : 4 + n]))
        self.pending += self.replies.pop(0)

    def flush(self):
        pass

    def read(self, n):
        out, self.pending = self.pending[:n], self.pending[n:]
        return out


def desk(replies):
    d = mac.MacHandsDesktop.__new__(mac.MacHandsDesktop)
    d.host, d._obs, d.atspi, d.screen_recording = "air", None, True, True
    d.monitor = {"name": "Built-in Retina Display", "width": 1440.0, "height": 900.0, "scale": 2.0}
    d._proc = FakeMachands(replies)
    return d, d._proc


WINDOW = {"address": "42", "class": "System Settings", "bundle": "com.apple.systempreferences", "pid": 7, "title": "t", "frame": [306.0, 155.0, 740.0, 625.0]}
CALM = {"ok": True, "takeover": None, "cursor": [700, 400], "stop_file": False}

SETTINGS_TREE = {
    "ok": True,
    "app": "System Settings",
    "pid": 7,
    "capped": False,
    "nodes": [
        {"id": 1, "parent": 0, "role": "AXApplication", "label": "System Settings", "press": False},
        {"id": 2, "parent": 1, "role": "AXWindow", "label": "Privacy", "frame": [306, 155, 740, 625], "press": False},
        {"id": 3, "parent": 2, "role": "AXRow", "label": "", "frame": [558, 288, 468, 40], "press": False},
        {"id": 4, "parent": 3, "role": "AXCell", "label": "", "frame": [558, 288, 468, 40], "press": False},
        {"id": 5, "parent": 4, "role": "AXStaticText", "label": "voice-dictation", "frame": [566, 296, 123, 24], "press": False},
        {"id": 6, "parent": 4, "role": "AXCheckBox", "label": "voice-dictation", "frame": [980, 302, 36, 16], "press": True, "checked": True},
    ],
}


def state(window=WINDOW):
    return frame({"ok": True, "window": window, "cursor": [700, 400], "takeover": None})


def test_a_toggle_machands_labelled_from_its_cell_is_offered_and_pressed_by_id():
    d, fake = desk([state(), frame(SETTINGS_TREE), frame(CALM), frame({"ok": True, "done": True})])
    found, hidden, capped = d.actionable_elements(7, 1440, 900)
    toggle = next(n for n in found if n.role == "AXCheckBox")
    assert (toggle.label, toggle.pressable, toggle.x, toggle.y) == ("voice-dictation", True, 980, 302)
    assert d.ax_press(toggle.ref) is True
    assert fake.seen[-1] == {"op": "ax_press", "id": 6}


def test_one_observation_reads_the_window_and_tree_once_and_an_input_drops_it():
    d, fake = desk([state(), frame(SETTINGS_TREE), frame(CALM), frame({"ok": True}), state(), frame(SETTINGS_TREE)])
    assert d.frontmost_app_and_pid() == ("System Settings", 7)
    assert d.frontmost_window_bounds() == (306.0, 155.0, 740.0, 625.0)
    d.click_at((998, 310))
    assert d.frontmost_app_and_pid() == ("System Settings", 7)
    assert [r["op"] for r in fake.seen] == ["state", "tree", "state", "click", "state", "tree"]


def test_command_keys_are_cmd_combos_on_the_mac():
    d, fake = desk([frame(CALM), frame({"ok": True}), frame(CALM), frame({"ok": True})])
    d.press("a", command=True)
    d.press("return")
    assert [r.get("combo") for r in fake.seen if r["op"] == "key"] == ["cmd+a", "return"]


def test_scroll_sends_mac_lines_over_the_window_centre():
    d, fake = desk([frame(CALM), state(), frame(SETTINGS_TREE), frame({"ok": True})])
    d.scroll(5)
    assert fake.seen[-1] == {"op": "scroll", "lines": 5, "x": 306 + 370, "y": 155 + 312.5}


def test_the_owner_touching_the_mac_or_the_stop_file_ends_the_run():
    d, _ = desk([frame({**CALM, "takeover": "the owner moved the mouse"})])
    with pytest.raises(Abort, match="moved the mouse"):
        d.check_abort()
    d, _ = desk([frame({**CALM, "stop_file": True})])
    with pytest.raises(Abort, match="stop file"):
        d.check_abort()
    d, _ = desk([frame(CALM), frame({"ok": False, "error": "refused: the owner pressed a key"})])
    with pytest.raises(Abort, match="pressed a key"):
        d.type_text("hello")
    d, _ = desk([frame(CALM), frame({"ok": False, "error": "key: refused: ctrl+alt+shift+h is an AeroSpace bind (focus left)"})])
    with pytest.raises(Abort, match="AeroSpace bind"):
        d.press("h")


def test_a_capture_arrives_as_jpeg_in_native_pixels():
    buf = io.BytesIO()
    Image.new("RGB", (2880, 1800), (10, 20, 30)).save(buf, "JPEG")
    d, fake = desk([frame({"ok": True, "width": 2880, "height": 1800, "format": "jpeg"}, buf.getvalue())])
    img = d.screenshot()
    assert img.size == (2880, 1800) and d.display_scale(img) == 2.0
    assert fake.seen[0] == {"op": "screenshot", "format": "jpeg"}


def test_static_text_stands_in_for_ocr_only_when_there_is_enough():
    many = dict(SETTINGS_TREE, nodes=SETTINGS_TREE["nodes"] + [
        {"id": 10 + i, "parent": 2, "role": "AXStaticText", "label": f"line {i}", "frame": [400, 200 + 30 * i, 100, 20], "press": False}
        for i in range(8)
    ])
    shot = type("S", (), {"image": Image.new("RGB", (2880, 1800))})()
    d, _ = desk([state(), frame(many)])
    lines = d.text_lines(shot)
    assert len(lines) == 9 and ("line 0", 1.0, (800.0, 400.0, 1000.0, 440.0)) in lines
    d, _ = desk([state(), frame(SETTINGS_TREE)])
    assert d.text_lines(shot) is None


def test_the_serve_command_finds_machands_outside_a_login_path(monkeypatch):
    monkeypatch.setattr(mac, "MACHANDS", None)
    cmd = mac.serve_command(None)
    assert ".nix-profile/bin" in cmd and cmd.endswith("exec machands serve")
    monkeypatch.setattr(mac, "MACHANDS", "/opt/machands")
    assert mac.serve_command("Studio Display") == "exec /opt/machands serve --monitor 'Studio Display'"
