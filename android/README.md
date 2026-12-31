# MaaNTE Android 移植

本目录提供 MaaNTE 的 Android 构建/打包工具，产物为可直接安装的 APK，接入 MaaFramework 的 Android 原生运行时。

## 架构

- 宿主来自 [MaaFwApp](https://github.com/Aliothmoon/MaaFwApp)（AGPL-3.0）：`build_android.py` 按固定 commit `1736e50dee` 拉取到 `android/host/`（构建产物，不入库），再应用 `android/host-patches/maafwapp-1736e50dee.patch` 中的少量 MaaNTE 改动（`TouchKeyMap`、包名、前台提示等）。
- Python 运行时来自 [MaaAgentCoreAndroid](https://github.com/Aliothmoon/MaaAgentCoreAndroid)（CPython 3.13.15 + `maafw` 5.16.1）。
- MaaFramework 固定为 **v5.16.1**，与 MaaNTE 的 `requirements.txt` 和 Python binding 对齐。
- Android 控件由 MaaFwApp 的 `MaaAndroidNativeControlUnit` 实现：截图、触控、按键都通过 Shizuku（或 Root）注入，不依赖外部 `adb` 进程。
- 后台模式创建一个 **1280×720 / 240dpi** 的虚拟副屏，等价于桌面教程里用 ADB 创建的副屏；游戏在副屏中运行，不影响主屏。
- 任务配置、`StartGame` 任务和 agent 平台钩子由配套的 Android 平台适配提交提供（Android controller 注册、Android 上跳过 venv/pip、桌面依赖守卫等）。

## 构建

环境要求：

- Windows 10/11、JDK 17
- Android SDK（platform/build-tools）、NDK **28.2.13676358**、CMake **3.22.1**
- Python 3.10+（仅用于运行构建脚本）

从仓库根目录执行：

```powershell
python android/build_android.py
```

首次构建会自动下载并缓存：

- MaaFwApp 宿主源码（固定 commit `1736e50dee`）并应用 `android/host-patches/` 补丁
- MaaFramework Android aarch64 v5.16.1
- CPython agent core（arm64-v8a）
- OCR / 分类 / 导航模型
- OpenCV、onnxruntime、Pillow 的 Android arm64 wheel

产物默认复制到仓库同级 `product/MaaNTE-Android-debug.apk`。

常用参数：

```powershell
python android/build_android.py --skip-download   # 复用 android/.cache
python android/build_android.py --skip-agent      # 复用 android/agent-dist
python android/build_android.py --skip-prepare    # 复用 android/pi
python android/build_android.py --output-dir D:\out
python android/build_android.py --version-code 2 --version-name 0.1.1-android
```

只重新打包 APK（首次 `build_android.py` 已生成 `android/host/`，模型、Python runtime、native libs 都就绪时）：

```powershell
cd android/host
.\gradlew.bat :app:assembleDebug
```

## 源码改动说明

- `android/build_android.py`：拉取并缓存固定 commit 的 MaaFwApp、应用 host patch、部署 MaaFramework native 库、构建 agent runtime、调用 Gradle 打包。
- `android/host-patches/maafwapp-1736e50dee.patch`：MaaFwApp 固定 commit 上的 MaaNTE 改动（`org.maante` 包名、`floatingx-compose` 依赖、Gradle 配置、`TouchKeyMap`/`InputControlUtils`/`DriverClass` 触控适配、`build_agent_bundle.py` 的 agent-core tag/镜像调整等）。
- `android/profile.yaml`：MaaNTE 的 PI 打包配方（资源、agent runtime 布局、虚拟屏预设）。
- `android/agent/requirements-android.txt`：Android 侧 Python 依赖清单（不含 Windows 专属包）。
- 任务与 agent 的平台适配直接随对应源码提交改动，不依赖额外的源码补丁脚本。

## 许可

- MaaNTE：AGPL-3.0-only
- MaaFwApp / MaaAgentCoreAndroid：AGPL-3.0
- MaaFramework：LGPL-3.0

构建时拉取的 MaaFwApp 保留其 `LICENSE` 与上游说明；分发 APK 时请同时遵守上述许可证。
