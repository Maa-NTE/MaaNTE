#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build the MaaNTE Android APK.

The Android host is MaaFwApp (https://github.com/Aliothmoon/MaaFwApp,
AGPL-3.0) pinned to a fixed commit and fetched into ``android/host`` at build
time, then patched with the small MaaNTE delta in ``android/host-patches/``.
This script wires the MaaNTE project into it:

  1. fetch the pinned MaaFwApp host and apply ``host-patches/*.patch``
  2. stage ``assets/`` + ``agent/`` into the PI root the host consumes
  3. deploy the MaaFramework Android native libraries
  4. build a CPython + MaaFramework agent runtime and install the Android
     wheels for OpenCV / onnxruntime / Pillow
  5. run the Gradle build and copy the APK to ``~/product``

Typical use (Windows, from the repository root)::

    python android/build_android.py

Everything expensive is cached under ``android/.cache``; rerunning after a
source-only change reuses the host checkout, native libraries, Python runtime
and models.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # <repo>
ANDROID = ROOT / "android"
HOST = ANDROID / "host"
CACHE = ANDROID / ".cache"
PI = ANDROID / "pi"
AGENT_DIST = ANDROID / "agent-dist"

MAAFW_VERSION = "v5.16.1"
AGENT_CORE_TAG = "3.13.15-maafw5.16.1"
MAAFWAPP_COMMIT = "1736e50deef562dc7bc0addf7c232a64897b55ac"
MAAFWAPP_ARCHIVE_URL = (
    "https://github.com/Aliothmoon/MaaFwApp/archive/"
    f"{MAAFWAPP_COMMIT}.tar.gz"
)
HOST_PATCH = ANDROID / "host-patches" / "maafwapp-1736e50dee.patch"
HOST_PATCHES = [
    HOST_PATCH,
    ANDROID / "host-patches" / "maafwapp-1736e50dee-native-capture.patch",
]
DEFAULT_VERSION_CODE = "1"
DEFAULT_VERSION_NAME = "0.1.0-android"
DEFAULT_PROXY = os.environ.get("GH_PROXY", "https://ghfast.top/")
SKIP_DOWNLOAD = False

REQUIRED_MAA_LIBS = (
    "libfastdeploy_ppocr.so",
    "libMaaAdbControlUnit.so",
    "libMaaAgentClient.so",
    "libMaaAgentServer.so",
    "libMaaAndroidNativeControlUnit.so",
    "libMaaCustomControlUnit.so",
    "libMaaFramework.so",
    "libMaaIOSControlUnit.so",
    "libMaaRecordControlUnit.so",
    "libMaaReplayControlUnit.so",
    "libMaaToolkit.so",
    "libMaaUtils.so",
    "libncnn.so",
    "libonnxruntime.so",
    "libopencv_world4.so",
    "libxdb_client.so",
)

MAAFW_URL = (
    "https://github.com/MaaXYZ/MaaFramework/releases/download/"
    f"{MAAFW_VERSION}/MAA-android-aarch64-{MAAFW_VERSION}.zip"
)
AGENT_CORE_URL = (
    "https://github.com/Aliothmoon/MaaAgentCoreAndroid/releases/download/"
    f"{AGENT_CORE_TAG}/agent-core-3.13.15-arm64-v8a.tar.gz"
)

MODEL_FILES = [
    (
        "MaaXYZ/MaaCommonAssets/9adc92ed264318c4d13dcf6df4565c746169a20e/"
        "OCR/ppocr_v5/zh_cn/det.onnx",
        "assets/resource/base/model/ocr/det.onnx",
    ),
    (
        "MaaXYZ/MaaCommonAssets/9adc92ed264318c4d13dcf6df4565c746169a20e/"
        "OCR/ppocr_v5/zh_cn/rec.onnx",
        "assets/resource/base/model/ocr/rec.onnx",
    ),
    (
        "MaaXYZ/MaaCommonAssets/9adc92ed264318c4d13dcf6df4565c746169a20e/"
        "OCR/ppocr_v5/zh_cn/keys.txt",
        "assets/resource/base/model/ocr/keys.txt",
    ),
    (
        "1bananachicken/MaaNTEModels/4eb387e377b270babe04b438b8051ffb487eef47/"
        "classify/best2.onnx",
        "assets/resource/base/model/classify/best2.onnx",
    ),
    (
        "1bananachicken/MaaNTEModels/4eb387e377b270babe04b438b8051ffb487eef47/"
        "navi/pointer_model.onnx",
        "assets/resource/base/model/navi/pointer_model.onnx",
    ),
]

WHEEL_INDEXES = [
    "https://mobilestudio-androidide.github.io/MobileStudio-AndroidPython/simple/",
    "https://chaquo.com/pypi-13.1/",
    "https://ririv.github.io/android-wheels/",
]


def log(message: str) -> None:
    print(f"[android] {message}", flush=True)


def _redact_url(url: str) -> str:
    """Strip credentials, query and fragment before logging a URL."""
    try:
        parts = urllib.parse.urlsplit(url)
        if not parts.scheme or not parts.netloc:
            return "<url>"
        host = parts.hostname or ""
        if parts.port:
            host = f"{host}:{parts.port}"
        query = "<redacted>" if parts.query else ""
        return urllib.parse.urlunsplit((parts.scheme, host, parts.path, query, ""))
    except Exception:
        return "<url>"


def _safe_extract_tar(archive: Path, dest: Path) -> None:
    """Extract a tar archive after rejecting path traversal and links."""
    dest = dest.resolve()
    with tarfile.open(archive, "r:gz") as tf:
        members = []
        for member in tf.getmembers():
            if member.issym() or member.islnk():
                raise SystemExit(
                    f"unsafe link in archive: {member.name} -> {member.linkname}"
                )
            name = member.name.replace("\\", "/")
            if name.startswith("/") or ":" in name.split("/")[0]:
                raise SystemExit(f"unsafe absolute path in archive: {member.name}")
            target = (dest / member.name).resolve()
            try:
                target.relative_to(dest)
            except ValueError:
                raise SystemExit(f"unsafe path traversal in archive: {member.name}")
            members.append(member)
        try:
            tf.extractall(dest, members=members, filter="data")
        except TypeError:  # Python < 3.12 has no filter argument
            tf.extractall(dest, members=members)


@contextlib.contextmanager
def build_lock():
    """Prevent concurrent builds sharing android/host, android/pi and outputs."""
    lock_path = ANDROID / ".build.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    locked = False
    try:
        handle.seek(0)
        handle.write(b"\0")
        handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise SystemExit(
                    f"another android build is already running (lock: {lock_path})"
                )
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                raise SystemExit(
                    f"another android build is already running (lock: {lock_path})"
                )
        locked = True
        yield
    finally:
        if locked:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
        handle.close()


def run(cmd: list[str], cwd: Path | None = None) -> None:
    log("RUN: " + " ".join(str(part) for part in cmd))
    result = subprocess.run(cmd, cwd=cwd)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1024:
        log(f"cached {dest.name}")
        return
    if SKIP_DOWNLOAD:
        raise SystemExit(f"--skip-download: cached file is missing: {dest}")
    candidates = [url]
    if ("github.com/" in url or "githubusercontent.com/" in url) and DEFAULT_PROXY:
        candidates.insert(0, DEFAULT_PROXY.rstrip("/") + "/" + url)
    last: Exception | None = None
    for candidate in candidates:
        shown = _redact_url(candidate)
        log(f"download {shown}")
        part = dest.with_suffix(dest.suffix + ".part")
        try:
            request = urllib.request.Request(candidate, headers={"User-Agent": "MaaNTE-Android"})
            with urllib.request.urlopen(request, timeout=120) as response, part.open("wb") as sink:
                shutil.copyfileobj(response, sink)
            part.replace(dest)
            return
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            last = exc
            part.unlink(missing_ok=True)
            detail = str(exc).replace(candidate, shown)
            log(f"  failed: {detail}")
    raise SystemExit(f"could not download {_redact_url(url)}: {last}")


def sdk_dir() -> Path:
    value = os.environ.get("ANDROID_HOME") or os.environ.get("ANDROID_SDK_ROOT")
    if value:
        return Path(value)
    local = HOST / "local.properties"
    if local.is_file():
        for line in local.read_text(encoding="utf-8").splitlines():
            if line.startswith("sdk.dir="):
                return Path(line.split("=", 1)[1].replace("\\:", ":").replace("\\\\", "\\"))
    return Path.home() / "AppData" / "Local" / "Android" / "Sdk"


def fetch_host() -> None:
    marker = HOST / f".maafwapp-{MAAFWAPP_COMMIT[:10]}.patched"
    if marker.is_file() and (HOST / "gradlew").is_file():
        log("MaaFwApp host already prepared")
        return
    if HOST.exists():
        # A developer may already have a prepared host checkout (with the
        # TouchKeyMap patch applied) and expect it to be reused.
        touch_key_map = (
            HOST / "app" / "src" / "main" / "java" / "com" / "aliothmoon"
            / "maafw" / "bridge" / "TouchKeyMap.java"
        )
        if touch_key_map.is_file():
            marker.write_text(MAAFWAPP_COMMIT + "\n", encoding="utf-8")
            log("reusing existing patched MaaFwApp host")
            return
        log("removing incomplete android/host before refetching MaaFwApp")
        shutil.rmtree(HOST)

    archive = CACHE / f"MaaFwApp-{MAAFWAPP_COMMIT[:10]}.tar.gz"
    download(MAAFWAPP_ARCHIVE_URL, archive)
    log("extracting MaaFwApp host")
    _safe_extract_tar(archive, CACHE)
    extracted = CACHE / f"MaaFwApp-{MAAFWAPP_COMMIT}"
    if not extracted.is_dir():
        raise SystemExit(f"MaaFwApp archive did not unpack to {extracted}")
    shutil.move(str(extracted), HOST)
    for patch in HOST_PATCHES:
        if not patch.is_file():
            raise SystemExit(f"host patch not found: {patch}")
    for patch in HOST_PATCHES:
        log(f"applying MaaFwApp host patch {patch.name}")
        # git apply resolves paths relative to the repository root; --directory
        # targets the host subdirectory even when the build runs inside a checkout
        # of the MaaNTE repository.
        run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "-c",
                "core.safecrlf=false",
                "apply",
                "--whitespace=nowarn",
                "--directory=android/host",
                "-p1",
                str(patch),
            ],
            cwd=ROOT,
        )
    marker.write_text(MAAFWAPP_COMMIT + "\n", encoding="utf-8")


def prepare_project() -> None:
    log("downloading models")
    for remote, relative in MODEL_FILES:
        download("https://raw.githubusercontent.com/" + remote, ROOT / relative)

    log("staging PI assets")
    staging = ANDROID / ".pi.staging"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        shutil.copy2(ROOT / "assets" / "interface.json", staging / "interface.json")
        shutil.copy2(ROOT / "assets" / "logo.png", staging / "logo.png")
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".git", ".venv")
        shutil.copytree(ROOT / "assets" / "resource", staging / "resource", ignore=ignore)
        shutil.copytree(ROOT / "agent", staging / "agent", ignore=ignore)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if PI.exists():
        shutil.rmtree(PI)
    staging.rename(PI)


def validate_staged_pi() -> None:
    required = [
        PI / "interface.json",
        PI / "logo.png",
        PI / "resource" / "base",
        PI / "agent" / "main.py",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise SystemExit(
            "--skip-prepare requires a complete android/pi staging; missing: "
            + ", ".join(missing)
        )


def deploy_maa_framework() -> None:
    archive = CACHE / f"MAA-android-aarch64-{MAAFW_VERSION}.zip"
    dest = HOST / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
    version_file = HOST / ".maafwversion"
    deployed_version = (
        version_file.read_text(encoding="utf-8").strip()
        if version_file.is_file()
        else ""
    )
    deployed_complete = (
        dest.is_dir()
        and deployed_version == MAAFW_VERSION
        and all(
            (dest / name).is_file() and (dest / name).stat().st_size > 0
            for name in REQUIRED_MAA_LIBS
        )
    )
    if deployed_complete:
        log("MaaFramework native libraries already deployed")
        return
    download(MAAFW_URL, archive)
    log("deploying MaaFramework native libraries")
    dest.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            parts = Path(info.filename).parts
            if info.is_dir() or not info.filename.endswith(".so"):
                continue
            if "plugins" in parts[:-1] or parts[-1] == "libc++_shared.so":
                continue
            if parts[-1] not in REQUIRED_MAA_LIBS:
                continue
            (dest / parts[-1]).write_bytes(zf.read(info))
            found.add(parts[-1])
    missing = [name for name in REQUIRED_MAA_LIBS if name not in found]
    if missing:
        raise SystemExit(f"MaaFramework archive missing libraries: {missing}")
    version_file.write_text(MAAFW_VERSION + "\n", encoding="utf-8")


WHEEL_FILES = [
    "opencv_python_headless-4.11.0-1-cp313-cp313-android_28_arm64_v8a.whl",
    "onnxruntime-1.31.0-cp313-cp313-android_28_arm64_v8a.whl",
    "pillow-11.0.0-0-cp313-cp313-android_28_arm64_v8a.whl",
]
WHEEL_BASE = (
    "https://github.com/MobileStudio-AndroidIDE/MobileStudio-AndroidPython/"
    "releases/download/android-arm64-py313-v1"
)


def build_agent() -> None:
    core = CACHE / "agent-core-3.13.15-arm64-v8a.tar.gz"
    download(AGENT_CORE_URL, core)
    wheel_dir = CACHE / "wheels"
    wheel_dir.mkdir(parents=True, exist_ok=True)
    for wheel in WHEEL_FILES:
        download(f"{WHEEL_BASE}/{wheel}", wheel_dir / wheel)
    log("building Android CPython agent runtime")
    cmd = [
        sys.executable,
        str(HOST / "scripts" / "build_agent_bundle.py"),
        "--out",
        str(AGENT_DIST),
        "--abi",
        "arm64-v8a",
        "--core",
        str(core),
        "--requirements",
        str(ANDROID / "agent" / "requirements-android.txt"),
        "--extra-index-url",
        "https://chaquo.com/pypi-13.1/",
    ]
    env = os.environ.copy()
    # Pure-Python dependencies resolve from the Tsinghua mirror; Android
    # native wheels come from the local wheelhouse.  Do not expose the
    # MobileStudio index here: several of its pure wheels are hosted on
    # github.com release assets, which are unreachable on some networks.
    env["PIP_INDEX_URL"] = "https://pypi.tuna.tsinghua.edu.cn/simple"
    env["PIP_FIND_LINKS"] = str(wheel_dir)
    env["PIP_DEFAULT_TIMEOUT"] = "60"
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)  # nosemgrep: python.lang.security.audit.dangerous-subprocess-use-audit


def prepare_agent_libs() -> None:
    bundle = AGENT_DIST / "arm64-v8a" / "bundle"
    shim = bundle / "python-libs"
    shim.mkdir(parents=True, exist_ok=True)
    for name in (
        "libpython3.13.so",
        "libssl_python.so",
        "libcrypto_python.so",
        "libsqlite3_python.so",
    ):
        source = bundle / "prefix" / "lib" / name
        if not source.is_file():
            raise SystemExit(f"agent runtime is missing {source}")
        shutil.copy2(source, shim / name)


def configure_host(version_code: str, version_name: str) -> None:
    sdk = sdk_dir()
    if not (sdk / "platforms" / "android-36").is_dir():
        raise SystemExit(
            f"Android SDK platform 36 not found under {sdk}; "
            "install it with sdkmanager \"platforms;android-36\""
        )
    ndk = sdk / "ndk" / "28.2.13676358"
    if not ndk.is_dir():
        raise SystemExit(
            f"NDK 28.2.13676358 not found under {sdk}; "
            "install it with sdkmanager \"ndk;28.2.13676358\" \"cmake;3.22.1\""
        )
    local = HOST / "local.properties"
    local.write_text(
        "\n".join(
            [
                f"sdk.dir={sdk.as_posix()}",
                "pi.profile=../profile.yaml",
                "build.releaseAbi=arm64-v8a",
                "build.debugAbi=arm64-v8a",
                "build.ndkVersion=28.2.13676358",
                f"build.versionCode={version_code}",
                f"build.versionName={version_name}",
                "",
            ]
        ),
        encoding="utf-8",
        newline="\n",
    )


def build_apk() -> Path:
    log("running Gradle")
    gradlew = HOST / ("gradlew.bat" if os.name == "nt" else "gradlew")
    run([str(gradlew), ":app:assembleDebug", "--stacktrace", "--no-daemon"], cwd=HOST)
    apk_dir = HOST / "app" / "build" / "outputs" / "apk" / "debug"
    apks = sorted(apk_dir.glob("*.apk"), key=lambda p: p.stat().st_mtime)
    if not apks:
        raise SystemExit(f"Gradle finished but no APK was found in {apk_dir}")
    return apks[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MaaNTE for Android")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT.parent / "product"),
        help="where to copy the APK (default: ../product next to the repo)",
    )
    parser.add_argument("--skip-agent", action="store_true", help="reuse android/agent-dist")
    parser.add_argument("--skip-download", action="store_true", help="reuse android/.cache")
    parser.add_argument("--skip-prepare", action="store_true", help="reuse android/pi")
    parser.add_argument(
        "--version-code",
        default=os.environ.get("MAAFW_BUILD_VERSION_CODE", DEFAULT_VERSION_CODE),
        help="Android versionCode (default: env MAAFW_BUILD_VERSION_CODE or %(default)s)",
    )
    parser.add_argument(
        "--version-name",
        default=os.environ.get("MAAFW_BUILD_VERSION_NAME", DEFAULT_VERSION_NAME),
        help="Android versionName (default: env MAAFW_BUILD_VERSION_NAME or %(default)s)",
    )
    args = parser.parse_args()

    global SKIP_DOWNLOAD
    SKIP_DOWNLOAD = bool(args.skip_download)
    CACHE.mkdir(parents=True, exist_ok=True)
    with build_lock():
        fetch_host()
        if not args.skip_prepare:
            prepare_project()
        else:
            validate_staged_pi()
        deploy_maa_framework()
        jni_dir = HOST / "app" / "src" / "main" / "jniLibs" / "arm64-v8a"
        if not all((jni_dir / name).is_file() for name in REQUIRED_MAA_LIBS):
            raise SystemExit("MaaFramework deployment failed")
        if not args.skip_agent:
            build_agent()
        prepare_agent_libs()
        if not (AGENT_DIST / "arm64-v8a" / "bundle" / "bin" / "python3").is_file():
            raise SystemExit(f"agent runtime missing: {AGENT_DIST / 'arm64-v8a' / 'bundle' / 'bin' / 'python3'}")
        configure_host(args.version_code, args.version_name)
        apk = build_apk()

        out_dir = Path(args.output_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / "MaaNTE-Android-debug.apk"
        shutil.copy2(apk, out)
        log(f"APK: {out} ({out.stat().st_size / (1024 * 1024):.1f} MiB)")
        print(json.dumps({"apk": str(out), "size": out.stat().st_size}, ensure_ascii=False))


if __name__ == "__main__":
    main()