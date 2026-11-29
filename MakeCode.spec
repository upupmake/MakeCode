# -*- mode: python ; coding: utf-8 -*-

import os
import sys
import platform
import importlib.util

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

project_root = os.path.abspath(SPECPATH)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Keep every runtime module owned by this project, including modules imported lazily.
project_hiddenimports = [
    'init',
    'prompts',
    'settings',
    'version',
]
# Standalone maintenance scripts that must stay outside the desktop bundle.
non_runtime_modules = {
    'tools.import_memory_jsonl',
    'tools.verify_tree_sitter_offline',
}
for package in ('system', 'tools', 'utils'):
    project_hiddenimports.extend(
        module for module in collect_submodules(package)
        if module not in non_runtime_modules
    )
optional_runtime_hiddenimports = []
optional_runtime_datas = []
if importlib.util.find_spec('tree_sitter_language_pack') is not None:
    optional_runtime_hiddenimports.extend(collect_submodules('tree_sitter_language_pack'))
    optional_runtime_hiddenimports.append('tree_sitter')
    optional_runtime_datas.extend(copy_metadata('tree-sitter-language-pack'))
else:
    print('WARNING: tree-sitter-language-pack not installed; syntax validation will be disabled')
if importlib.util.find_spec('pyzstd') is not None:
    optional_runtime_hiddenimports.append('pyzstd')
prompt_toolkit_hiddenimports = collect_submodules('prompt_toolkit')
certificate_datas = collect_data_files('certifi')
jieba_datas = collect_data_files('jieba')

# --- Custom logic to collect the current platform's ts_cache file ---
ts_cache_datas = []
ts_cache_dir = os.path.join(project_root, 'ts_cache')
machine = platform.machine().lower()
arch = 'x86_64' if machine in {'amd64', 'x86_64'} else 'aarch64' if machine in {'arm64', 'aarch64'} else None
system_name = 'windows' if sys.platform == 'win32' else 'linux' if sys.platform.startswith('linux') else 'macos' if sys.platform == 'darwin' else None
if system_name and arch:
    platform_key = 'macos-arm64' if system_name == 'macos' and arch == 'aarch64' else f'{system_name}-{arch}'
    parser_archive = os.path.join(ts_cache_dir, f'parsers-{platform_key}.tar.zst')
    if os.path.isfile(parser_archive):
        ts_cache_datas.append((parser_archive, 'ts_cache'))
    else:
        print(f'WARNING: tree-sitter parser archive not found for {platform_key}; syntax validation will fail open')

manifest_path = os.path.join(ts_cache_dir, 'manifest.json')
if os.path.isfile(manifest_path):
    ts_cache_datas.append((manifest_path, 'ts_cache'))
# -------------------------------------------------------------------

updater_datas = []
if sys.platform == 'win32' or sys.platform.startswith('linux') or sys.platform == 'darwin':
    updater_name = 'updater.exe' if sys.platform == 'win32' else 'updater'
    updater_path = os.path.join(project_root, 'dist', updater_name)
    if not os.path.isfile(updater_path):
        raise FileNotFoundError(
            f'dist/{updater_name} does not exist; run pyinstaller updater.spec first'
        )
    updater_datas.append((updater_path, '.'))

icon_path = os.path.join(project_root, 'assets', 'logo.ico')
if not os.path.isfile(icon_path):
    raise FileNotFoundError('assets/logo.ico does not exist')

a = Analysis(
    [os.path.join(project_root, 'main.py')],
    pathex=[project_root],
    binaries=[],
    datas=[
        (os.path.join(project_root, 'tiktoken_cache'), 'tiktoken_cache'),
    ] + updater_datas + ts_cache_datas + certificate_datas + jieba_datas + optional_runtime_datas + copy_metadata('fastmcp'),
    hiddenimports=project_hiddenimports + optional_runtime_hiddenimports + prompt_toolkit_hiddenimports + [
        'tiktoken_ext.openai_public',
        'tiktoken_ext',
        'rich',
        'textual',
        'prompt_toolkit',
        'jieba',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'numpy', 'matplotlib', 'PIL', 'pandas', 'openpyxl', 'xlrd',
        'pytest', '_pytest', 'pytest_cov', 'pytest_xdist', 'xdist', 'execnet', 'coverage',
        'mypy', 'ruff',
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MakeCode',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=[icon_path] if sys.platform == 'win32' else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name='MakeCode',
)
