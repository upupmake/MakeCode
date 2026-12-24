import ctypes
import sys
from unittest.mock import Mock

from utils.terminal import set_terminal_title, write_terminal_notification


class _TerminalStream:
    def __init__(self, *, tty=True, fail=False):
        self.tty = tty
        self.fail = fail
        self.writes = []
        self.flushes = 0

    def isatty(self):
        return self.tty

    def write(self, data):
        if self.fail:
            raise OSError("stream unavailable")
        self.writes.append(data)

    def flush(self):
        self.flushes += 1


def _patch_terminal_streams(monkeypatch, *streams):
    for name, stream in zip(
        ("__stderr__", "stderr", "__stdout__", "stdout"), streams, strict=False
    ):
        monkeypatch.setattr(sys, name, stream)


def test_set_terminal_title_uses_ansi_escape_sequence(monkeypatch):
    stderr = Mock()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "__stderr__", stderr)

    set_terminal_title("标题\n测试")

    stderr.write.assert_called_once_with("\x1b]0;标题测试\x07\x1b]2;标题测试\x07")
    stderr.flush.assert_called_once_with()


def test_set_terminal_title_can_clear_to_default_title(monkeypatch):
    stderr = Mock()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "__stderr__", stderr)

    set_terminal_title("")

    stderr.write.assert_called_once_with("\x1b]0;\x07\x1b]2;\x07")
    stderr.flush.assert_called_once_with()


def test_set_terminal_title_uses_windows_console_api(monkeypatch):
    kernel32 = Mock()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(ctypes, "windll", Mock(kernel32=kernel32), raising=False)

    set_terminal_title("MakeCode")

    kernel32.SetConsoleTitleW.assert_called_once_with("MakeCode")


def test_set_terminal_title_ignores_terminal_errors(monkeypatch):
    stderr = Mock()
    stderr.write.side_effect = OSError("terminal unavailable")
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "__stderr__", stderr)

    set_terminal_title("MakeCode")


def test_set_terminal_title_falls_back_to_stderr(monkeypatch):
    primary = Mock()
    primary.write.side_effect = OSError("primary unavailable")
    fallback = Mock()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sys, "__stderr__", primary)
    monkeypatch.setattr(sys, "stderr", fallback)

    set_terminal_title("MakeCode")

    fallback.write.assert_called_once_with("\x1b]0;MakeCode\x07\x1b]2;MakeCode\x07")
    fallback.flush.assert_called_once_with()


def test_write_terminal_notification_emits_osc9_osc777_and_bell(monkeypatch):
    stream = _TerminalStream()
    _patch_terminal_streams(monkeypatch, stream, stream, stream, stream)

    assert write_terminal_notification("MakeCode", "回合已完成") is True

    assert stream.writes == [
        "\x1b]9;回合已完成\x07\x1b]777;notify;MakeCode;回合已完成\x07\x07"
    ]
    assert stream.flushes == 1


def test_write_terminal_notification_skips_non_tty_streams(monkeypatch):
    stream = _TerminalStream(tty=False)
    _patch_terminal_streams(monkeypatch, stream, stream, stream, stream)

    assert write_terminal_notification("MakeCode", "done") is False
    assert stream.writes == []


def test_write_terminal_notification_sanitizes_control_characters(monkeypatch):
    stream = _TerminalStream()
    _patch_terminal_streams(monkeypatch, stream, stream, stream, stream)

    write_terminal_notification("Make\nCode", "line1\nline2\x1b")

    assert stream.writes == [
        "\x1b]9;line1 line2\x07\x1b]777;notify;Make Code;line1 line2\x07\x07"
    ]


def test_write_terminal_notification_falls_back_to_next_stream(monkeypatch):
    primary = _TerminalStream(fail=True)
    fallback = _TerminalStream()
    _patch_terminal_streams(monkeypatch, primary, fallback, fallback, fallback)

    assert write_terminal_notification("MakeCode", "done") is True

    assert primary.writes == []
    assert fallback.writes == [
        "\x1b]9;done\x07\x1b]777;notify;MakeCode;done\x07\x07"
    ]
