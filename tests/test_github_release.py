import hashlib
from pathlib import Path
from unittest.mock import patch

import pytest

import github_release


def _assets(*names: str) -> list[dict[str, str]]:
    return [{"name": name} for name in names]


def test_release_tag_matches_minor_version_line():
    assert github_release.release_tag_matches_minor("v6.1.8", "6", "1")
    assert github_release.release_tag_matches_minor("6.1.7", "6", "1")
    assert not github_release.release_tag_matches_minor("v6.0.9", "6", "1")
    assert not github_release.release_tag_matches_minor("v5.1.9", "6", "1")
    assert not github_release.release_tag_matches_minor("v6.1", "6", "1")
    assert not github_release.release_tag_matches_minor("v6.1.beta", "6", "1")


def test_finalize_only_deletes_older_patches_after_current_assets_are_complete():
    releases = [
        {
            "id": 618,
            "tag_name": "v6.1.8",
            "assets": _assets(*github_release.REQUIRED_RELEASE_ASSETS),
        },
        {"id": 617, "tag_name": "v6.1.7", "assets": []},
        {"id": 619, "tag_name": "v6.1.9", "assets": []},
        {"id": 604, "tag_name": "v6.0.4", "assets": []},
        {"id": 518, "tag_name": "v5.1.8", "assets": []},
    ]

    with (
        patch("github_release.get_all_releases", return_value=releases),
        patch("github_release.delete_release") as delete_release,
        patch("github_release.delete_tag") as delete_tag,
        patch("github_release.mark_release_as_latest") as mark_latest,
    ):
        github_release.finalize_release("token", "v6.1.8")

    mark_latest.assert_called_once_with("token", 618)
    delete_release.assert_called_once_with("token", 617)
    delete_tag.assert_called_once_with("token", "v6.1.7")


def test_finalize_stops_before_latest_or_deletion_when_current_assets_are_incomplete():
    releases = [
        {
            "id": 618,
            "tag_name": "v6.1.8",
            "assets": _assets("MakeCode-Windows-X64.zip"),
        },
        {"id": 617, "tag_name": "v6.1.7", "assets": []},
    ]

    with (
        patch("github_release.get_all_releases", return_value=releases),
        patch("github_release.delete_release") as delete_release,
        patch("github_release.delete_tag") as delete_tag,
        patch("github_release.mark_release_as_latest") as mark_latest,
        pytest.raises(RuntimeError, match="发布资产尚未齐全"),
    ):
        github_release.finalize_release("token", "v6.1.8")

    mark_latest.assert_not_called()
    delete_release.assert_not_called()
    delete_tag.assert_not_called()


def test_new_release_is_not_latest_until_workflow_finalizes_it():
    with patch("github_release.github_request") as request:
        github_release.create_release("token", "v6.1.8", "v6.1.8", "body")

    request.assert_called_once_with(
        "token",
        "POST",
        "/releases",
        {
            "tag_name": "v6.1.8",
            "name": "v6.1.8",
            "body": "body",
            "draft": False,
            "prerelease": False,
            "make_latest": "false",
        },
    )


def test_release_workflow_finalizes_only_after_uploading_assets():
    workflow = Path(".github/workflows/build.yml").read_text(encoding="utf-8")

    upload_index = workflow.index("- name: Create or update GitHub Release")
    cleanup_index = workflow.index("- name: Finalize release after assets are available")

    assert upload_index < cleanup_index
    assert "make_latest: false" in workflow
    assert 'python github_release.py --finalize-release "${{ github.ref_name }}"' in workflow


def test_tree_sitter_dependencies_are_pinned_to_compatible_versions():
    requirements = Path("requirements.txt").read_text(encoding="utf-8").splitlines()
    optional_requirements = Path("requirements-tree-sitter.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    workflow = Path(".github/workflows/build.yml").read_text(encoding="utf-8")

    assert "tree-sitter==0.27.0" in optional_requirements
    assert "tree-sitter-language-pack==1.28.0" in optional_requirements
    assert "pyzstd" in optional_requirements
    runtime_requirements = [
        line for line in requirements
        if line.strip() and not line.strip().startswith("#")
    ]
    assert not any(
        "tree-sitter" in line or "pyzstd" in line
        for line in runtime_requirements
    )
    assert not any(
        "tree-sitter" in line and ";" in line
        for line in optional_requirements
    )
    assert "-r requirements-tree-sitter.txt" in workflow
    assert (
        "git+https://github.com/xberg-io/tree-sitter-language-pack.git"
        "@a9a2afd844d21fb287f560ebe971a95ade02f881"
        "#subdirectory=packages/python"
        in workflow
    )


def test_bundled_tree_sitter_parsers_match_pinned_release():
    expected_hashes = {
        "parsers-linux-aarch64.tar.zst": "712b078142776c51afa4ffec699f594f5cb80259e4a55d2b8b5c3568129a58fb",
        "parsers-linux-x86_64.tar.zst": "d3a8d86f8fdda5febf434ee2f0496d64c3052fea58b055f64b8cd2d901ff5757",
        "parsers-macos-arm64.tar.zst": "4609cff6804657b0dad79ccfa03d7882930f5d58a2cd610bd46b77b120760f0d",
        "parsers-windows-x86_64.tar.zst": "650902f43ca423ebb017a8acbdcbc00e7c7af580e06399cdc2cfb42607538932",
    }

    for file_name, expected_hash in expected_hashes.items():
        archive = Path("ts_cache") / file_name
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected_hash


def test_release_workflow_builds_and_publishes_linux_arm64():
    workflow = Path(".github/workflows/build.yml").read_text(encoding="utf-8")

    assert "ubuntu-22.04-arm" in workflow
    assert '"linux-aarch64": "MakeCode-Linux-ARM64.zip"' in workflow
    assert "MakeCode-Linux-ARM64.zip" in github_release.REQUIRED_RELEASE_ASSETS
