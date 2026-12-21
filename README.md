# 找茬标注 SpotDiff（iOS）

把 `spot_diff.py` 的检测算法完整移植为 **C++ / OpenCV**，界面用 **SwiftUI**，通过 GitHub 的 OpenCV Swift Package（`yeatse/opencv-spm`）链接 `opencv2.xcframework`。

功能与桌面版一致：

- 自动切出上下两幅画面
- 平移 / SIFT 单应性 / ECC 仿射自动对齐
- 自适应 CIE Lab ΔE 阈值 + 强/弱/细线/中等对比度四通道检测
- 弱阈值连通域判定 + 碎片合并（与 Python 版同一套规则）
- 读取顶部 ✓ / ? 槽位并与检出数量核对
- 默认行为：屏蔽原有绿圈，只给未圈出的新差异画白圈（不再标记已有绿圈的差异；候选中心落在已有绿圈内部同样判为已圈出）
- 支持相册、文件选择；双指缩放、双击放大；一键保存到相册

## 目录结构

```
ios/
├─ .github/workflows/build-ipa.yml   # GitHub Actions：macOS runner 编未签名 IPA
├─ project.yml                       # XcodeGen 工程描述（不需要手写 .xcodeproj）
├─ SpotDiff/
│  ├─ SpotDiffApp.swift              # App 入口
│  ├─ ContentView.swift              # SwiftUI 界面
│  ├─ ZoomableImageView.swift        # UIScrollView 缩放图片
│  ├─ SpotDiff-Bridging-Header.h     # Swift ↔ ObjC++ 桥
│  └─ Core/
│     ├─ SpotDiffCore.hpp / .cpp     # 纯 C++/OpenCV 检测与绘制引擎（从 spot_diff.py 移植）
│     ├─ SpotDiffBridge.h / .mm      # NSData ↔ C++，返回标注图 + 统计
├─ tools/test_engine.cpp             # Windows/Linux 桌面测试程序（可选）
└─ README.md
```

## 在 Windows 上出 IPA 的步骤

不需要本地 Mac，也不用手动下载 Xcode.xip：

### 1. 把 `ios/` 推到一个 GitHub 仓库

把本目录作为仓库根目录推送（`.github/workflows/build-ipa.yml` 必须在仓库根目录的 `.github` 下）：

```powershell
cd C:\d\code\source\workspace\nas\spot-the-difference\ios
git init
git add .
git commit -m "SpotDiff iOS app"
git branch -M main
git remote add origin https://github.com/<你的用户名>/<仓库名>.git
git push -u origin main
```

### 2. GitHub Actions 自动编译

推送后会自动触发，也可以在网页 **Actions → Build Unsigned IPA → Run workflow** 手动运行。

流程做的事：

1. `macos-latest` 上安装 `xcodegen` 并生成 `SpotDiff.xcodeproj`
2. Xcode 通过 Swift Package Manager 下载 `opencv-spm`（约 300MB）并解析依赖
3. `xcodebuild archive` 编 Release（`CODE_SIGNING_ALLOWED=NO`，不签名）
4. 把 `SpotDiff.app` 装进 `Payload/` 打成 `SpotDiff-unsigned.ipa`
5. 作为 artifact `SpotDiff-unsigned-ipa` 上传，在 Actions 运行详情页底部下载

### 3. Windows 上签名并安装到 iPhone

用 [Sideloadly](https://sideloadly.io/)（Windows 版）：

1. iPhone 用数据线连电脑，信任此电脑
2. 打开 Sideloadly，把 `SpotDiff-unsigned.ipa` 拖进去
3. Apple ID 填自己的免费账号（或付费开发者账号）
4. 点 Start，输入 Apple ID 密码和双重认证验证码
5. 首次安装后，在 iPhone **设置 → 通用 → VPN 与设备管理** 里信任该开发者证书

注意：免费 Apple ID 签名 **7 天过期**，过期后重新用 Sideloadly 签一次即可；付费开发者账号（$99/年）有效期一年，也可上 TestFlight。

## 本地调试检测引擎（可选）

`Core/SpotDiffCore.cpp` 不依赖任何 Apple 框架，可以直接用桌面 OpenCV 编译测试。Windows + MinGW + OpenCV 4.5.2 示例：

```powershell
$env:PATH = "C:\d\soft\opencv\opencv-mingw-4.5.2\x64\mingw\bin;" + $env:PATH
cd C:\d\code\source\workspace\nas\spot-the-difference\ios
g++ -std=c++17 -O2 -I SpotDiff/Core tools/test_engine.cpp SpotDiff/Core/SpotDiffCore.cpp `
  -I "C:/d/soft/opencv/opencv-mingw-4.5.2/include" `
  -L "C:/d/soft/opencv/opencv-mingw-4.5.2/x64/mingw/lib" `
  -lopencv_core452 -lopencv_imgproc452 -lopencv_imgcodecs452 `
  -lopencv_features2d452 -lopencv_calib3d452 -lopencv_video452 -lopencv_flann452 `
  -o tools/test_engine.exe
.\tools\test_engine.exe "C:\Users\joe\Desktop\lj\zhaocha\4.jpg" --out tmp_4.jpg
```

已验证：1.jpg / 2.jpg / 3.jpg / 4.jpg 以及 13 张回归测试图的检出数量、已圈/新检出判定、顶部槽位、对齐方式与 Python 版 `spot_diff.py` 完全一致（OpenCV 4.5.2 桌面编译下，4.jpg 检测约 0.8s）。

## 常见问题

- **Actions 找不到包 / 下载慢**：OpenCV xcframework 约 289MB，首次解析依赖要几分钟；失败重跑一次即可。
- **签名后打不开或闪退**：确认 iOS 版本 ≥ 16.0；免费签名过期需重签。
- **照片选 HEIC 不识别**：检测引擎用 OpenCV `imdecode`，支持 JPG/PNG/BMP/WebP；找茬截图建议直接用 PNG/JPG。