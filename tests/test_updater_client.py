import hashlib
import io
import json
from unittest.mock import Mock, patch

import pytest

from system import updater
from version import DOWNLOAD_URL, UPDATE_BASE_URL, VERSION_CHECK_URL


class _Response:
    def __init__(self, content: bytes):
        self._stream = io.BytesIO(content)
        self.headers = {"Content-Length": str(len(content))}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


def test_update_urls_use_starvpn_mirror():
    assert UPDATE_BASE_URL == "https://starvpn.forwardforever.top"
    assert VERSION_CHECK_URL == "https://starvpn.forwardforever.top/version.json"
    assert DOWNLOAD_URL == "https://starvpn.forwardforever.top/MakeCode-Windows-X64.zip"


def test_ssl_context_loads_system_and_bundled_ca():
    ssl_context = Mock()
    with (
        patch.object(updater.ssl, "create_default_context", return_value=ssl_context) as create_context,
        patch.object(updater.certifi, "where", return_value="/bundle/certifi/cacert.pem"),
    ):
        assert updater._create_ssl_context() is ssl_context

    create_context.assert_called_once_with()
    ssl_context.load_verify_locations.assert_called_once_with(cafile="/bundle/certifi/cacert.pem")


def test_check_update_uses_trusted_ca_context():
    ssl_context = object()
    response = _Response(b'{"version":"999.0.0"}')

    with (
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(updater.urllib.request, "urlopen", return_value=response) as urlopen,
    ):
        assert updater.check_update(raise_errors=True) == {"version": "999.0.0"}

    assert urlopen.call_args.kwargs["context"] is ssl_context


def test_fetch_latest_version_info_returns_manifest_even_when_current():
    ssl_context = object()
    response = _Response(b'{"version":"1.0.0","release_log":"## Notes"}')

    with (
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(updater.urllib.request, "urlopen", return_value=response) as urlopen,
        patch.object(updater, "CURRENT_VERSION", "1.0.0"),
    ):
        assert updater.fetch_latest_version_info(raise_errors=True) == {
            "version": "1.0.0",
            "release_log": "## Notes",
        }

    with (
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(
            updater.urllib.request,
            "urlopen",
            return_value=_Response(b'{"version":"1.0.0","release_log":"## Notes"}'),
        ),
        patch.object(updater, "CURRENT_VERSION", "1.0.0"),
    ):
        assert updater.check_update(raise_errors=True) is None

    assert urlopen.call_args.kwargs["context"] is ssl_context


@pytest.mark.parametrize("payload", [
    [], None, {}, {"version": 123}, {"version": "invalid"}, {"version": ""},
    {"version": "1.0.0", "release_log": ["not Markdown text"]},
])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_fetch_latest_version_info_rejects_malformed_manifest(payload, raise_errors):
    with (
        patch.object(updater, "_create_ssl_context", return_value=object()),
        patch.object(
            updater.urllib.request,
            "urlopen",
            return_value=_Response(json.dumps(payload).encode("utf-8")),
        ),
    ):
        if raise_errors:
            with pytest.raises(ValueError):
                updater.fetch_latest_version_info(raise_errors=True)
        else:
            assert updater.fetch_latest_version_info() is None


@pytest.mark.parametrize("body", [b"{invalid", b"\xff"])
@pytest.mark.parametrize("raise_errors", [False, True])
def test_fetch_latest_version_info_handles_invalid_response_body(body, raise_errors):
    with (
        patch.object(updater, "_create_ssl_context", return_value=object()),
        patch.object(updater.urllib.request, "urlopen", return_value=_Response(body)),
    ):
        if raise_errors:
            with pytest.raises(RuntimeError, match="检查更新失败"):
                updater.fetch_latest_version_info(raise_errors=True)
        else:
            assert updater.fetch_latest_version_info() is None


@pytest.mark.parametrize("raise_errors", [False, True])
def test_fetch_latest_version_info_handles_network_failure(raise_errors):
    with (
        patch.object(updater, "_create_ssl_context", return_value=object()),
        patch.object(updater.urllib.request, "urlopen", side_effect=TimeoutError("timed out")),
    ):
        if raise_errors:
            with pytest.raises(RuntimeError, match="timed out"):
                updater.fetch_latest_version_info(raise_errors=True)
        else:
            assert updater.fetch_latest_version_info() is None


def test_linux_asset_requires_platform_manifest():
    with patch.object(updater, "UPDATE_PLATFORM_KEY", "linux-x86_64"):
        with pytest.raises(ValueError, match="缺少 platforms"):
            updater._get_platform_asset(
                {
                    "download_url": "https://example.com/MakeCode-Windows-X64.zip",
                    "sha256": "a" * 64,
                    "size": 1,
                }
            )


def test_windows_asset_supports_legacy_top_level_manifest():
    manifest = {
        "download_url": "https://example.com/MakeCode-Windows-X64.zip",
        "sha256": "a" * 64,
        "size": 1,
    }

    with patch.object(updater, "UPDATE_PLATFORM_KEY", "windows-x86_64"):
        assert updater._get_platform_asset(manifest) is manifest


def test_download_update_uses_linux_platform_asset(tmp_path):
    content = b"linux-update"
    asset = {
        "download_url": "https://github.com/upupmake/MakeCode/releases/latest/download/MakeCode-Linux-X64.zip",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    manifest = {
        "platforms": {
            "windows-x86_64": {
                "download_url": "https://example.com/MakeCode-Windows-X64.zip",
                "sha256": "0" * 64,
                "size": 99,
            },
            "linux-x86_64": asset,
        }
    }

    ssl_context = object()
    with (
        patch.object(updater, "UPDATE_PLATFORM_KEY", "linux-x86_64"),
        patch.object(updater.tempfile, "mkdtemp", return_value=str(tmp_path)),
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(updater.urllib.request, "urlopen", return_value=_Response(content)) as urlopen,
    ):
        archive = updater.download_update(manifest)

    assert archive == tmp_path / "MakeCode-Linux-X64.zip"
    assert archive.read_bytes() == content
    assert urlopen.call_args.args[0].full_url == (
        f"{UPDATE_BASE_URL}/MakeCode-Linux-X64.zip"
    )
    assert urlopen.call_args.kwargs["context"] is ssl_context


def test_linux_arm64_platform_key():
    with (
        patch.object(updater.sys, "platform", "linux"),
        patch.object(updater.platform, "machine", return_value="aarch64"),
    ):
        assert updater._current_platform_key() == "linux-aarch64"


def test_download_update_uses_linux_arm64_platform_asset(tmp_path):
    content = b"linux-arm64-update"
    asset = {
        "download_url": "https://github.com/upupmake/MakeCode/releases/latest/download/MakeCode-Linux-ARM64.zip",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    manifest = {"platforms": {"linux-aarch64": asset}}

    ssl_context = object()
    with (
        patch.object(updater, "UPDATE_PLATFORM_KEY", "linux-aarch64"),
        patch.object(updater.tempfile, "mkdtemp", return_value=str(tmp_path)),
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(updater.urllib.request, "urlopen", return_value=_Response(content)) as urlopen,
    ):
        archive = updater.download_update(manifest)

    assert archive == tmp_path / "MakeCode-Linux-ARM64.zip"
    assert archive.read_bytes() == content
    assert urlopen.call_args.args[0].full_url == (
        f"{UPDATE_BASE_URL}/MakeCode-Linux-ARM64.zip"
    )
    assert urlopen.call_args.kwargs["context"] is ssl_context


def test_launch_updater_runs_outside_install_directory(tmp_path):
    updater_dir = tmp_path / "updater"
    updater_dir.mkdir()
    updater_path = updater_dir / "updater.exe"
    archive = tmp_path / "update.zip"

    with (
        patch.object(updater, "AUTO_UPDATE_SUPPORTED", True),
        patch.object(updater, "_extract_updater_resource", return_value=updater_path),
        patch.object(updater.sys, "platform", "win32"),
        patch.object(updater.subprocess, "Popen") as popen,
        patch.object(updater.os, "_exit") as exit_process,
    ):
        updater.launch_updater(archive)

    assert popen.call_args.kwargs["cwd"] == str(updater_dir)
    assert popen.call_args.kwargs["close_fds"] is True
    exit_process.assert_called_once_with(0)


def test_launch_updater_replaces_linux_process(tmp_path):
    updater_dir = tmp_path / "updater"
    updater_dir.mkdir()
    updater_path = updater_dir / "updater"
    archive = tmp_path / "update.zip"

    with (
        patch.object(updater, "AUTO_UPDATE_SUPPORTED", True),
        patch.object(updater, "_extract_updater_resource", return_value=updater_path),
        patch.object(updater.sys, "platform", "linux"),
        patch.object(updater.os, "chdir") as chdir,
        patch.object(updater.os, "execv") as execv,
        patch.object(updater.subprocess, "Popen") as popen,
        patch.object(updater.os, "_exit") as exit_process,
    ):
        updater.launch_updater(archive)

    chdir.assert_called_once_with(updater_dir)
    assert execv.call_args.args[0] == str(updater_path)
    assert execv.call_args.args[1][-2:] == ["--pid", "0"]
    popen.assert_not_called()
    exit_process.assert_not_called()


def test_macos_asset_requires_platform_manifest():
    with patch.object(updater, "UPDATE_PLATFORM_KEY", "macos-arm64"):
        with pytest.raises(ValueError, match="缺少 platforms"):
            updater._get_platform_asset(
                {
                    "download_url": "https://example.com/MakeCode-Windows-X64.zip",
                    "sha256": "a" * 64,
                    "size": 1,
                }
            )


def test_download_update_uses_macos_platform_asset(tmp_path):
    content = b"macos-update"
    asset = {
        "download_url": "https://github.com/upupmake/MakeCode/releases/latest/download/MakeCode-macOS-ARM64.zip",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size": len(content),
    }
    manifest = {
        "platforms": {
            "windows-x86_64": {
                "download_url": "https://example.com/MakeCode-Windows-X64.zip",
                "sha256": "0" * 64,
                "size": 99,
            },
            "macos-arm64": asset,
        }
    }

    ssl_context = object()
    with (
        patch.object(updater, "UPDATE_PLATFORM_KEY", "macos-arm64"),
        patch.object(updater.tempfile, "mkdtemp", return_value=str(tmp_path)),
        patch.object(updater, "_create_ssl_context", return_value=ssl_context),
        patch.object(updater.urllib.request, "urlopen", return_value=_Response(content)) as urlopen,
    ):
        archive = updater.download_update(manifest)

    assert archive == tmp_path / "MakeCode-macOS-ARM64.zip"
    assert archive.read_bytes() == content
    assert urlopen.call_args.args[0].full_url == (
        f"{UPDATE_BASE_URL}/MakeCode-macOS-ARM64.zip"
    )
    assert urlopen.call_args.kwargs["context"] is ssl_context


def test_launch_updater_starts_macos_process_outside_install_directory(tmp_path):
    updater_dir = tmp_path / "updater"
    updater_dir.mkdir()
    updater_path = updater_dir / "updater"
    archive = tmp_path / "update.zip"

    with (
        patch.object(updater, "AUTO_UPDATE_SUPPORTED", True),
        patch.object(updater, "_extract_updater_resource", return_value=updater_path),
        patch.object(updater.sys, "platform", "darwin"),
        patch.object(updater.subprocess, "Popen") as popen,
        patch.object(updater.os, "execv") as execv,
        patch.object(updater.os, "_exit") as exit_process,
    ):
        updater.launch_updater(archive)

    assert popen.call_args.kwargs["cwd"] == str(updater_dir)
    assert popen.call_args.kwargs["close_fds"] is True
    assert popen.call_args.args[0][-2:] == ["--pid", str(updater.os.getpid())]
    execv.assert_not_called()
    exit_process.assert_called_once_with(0)
