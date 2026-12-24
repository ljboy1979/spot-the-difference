// Desktop test harness for the shared C++/OpenCV engine.
// Build (MinGW example):
//   g++ -std=c++17 -O2 -I SpotDiff/Core tools/test_engine.cpp SpotDiff/Core/SpotDiffCore.cpp \
//       -I C:/d/soft/opencv/opencv-mingw-4.5.2/include \
//       -L C:/d/soft/opencv/opencv-mingw-4.5.2/x64/mingw/lib \
//       -lopencv_core452 -lopencv_imgproc452 -lopencv_imgcodecs452 \
//       -lopencv_features2d452 -lopencv_calib3d452 -lopencv_video452 -lopencv_flann452 \
//       -o test_engine.exe

#include "SpotDiffCore.hpp"

#include <opencv2/opencv.hpp>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static std::string lowerExt(const std::string& path) {
    auto p = path.find_last_of('.');
    if (p == std::string::npos) return "";
    std::string e = path.substr(p);
    for (auto& c : e) c = (char)std::tolower((unsigned char)c);
    return e;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: test_engine <image> [--out out.jpg] [--all] [--rect] [--no-overlay]\n";
        return 2;
    }
    std::string inp = argv[1];
    std::string out;
    bool drawAll = false, rectMode = false, useOverlay = true;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) out = argv[++i];
        else if (a == "--all") drawAll = true;
        else if (a == "--rect") rectMode = true;
        else if (a == "--no-overlay") useOverlay = false;
    }
    if (out.empty()) {
        auto p = inp.find_last_of('.');
        auto slash = inp.find_last_of("/\\");
        std::string stem = p == std::string::npos ? inp : inp.substr(0, p);
        std::string base = slash == std::string::npos ? stem : stem.substr(slash + 1);
        std::string dir = slash == std::string::npos ? "" : inp.substr(0, slash + 1);
        out = dir + base + "_标注_cpp" + (lowerExt(inp).empty() ? ".jpg" : lowerExt(inp));
    }

    std::ifstream ifs(inp, std::ios::binary);
    if (!ifs) {
        std::cerr << "无法打开: " << inp << "\n";
        return 1;
    }
    std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(ifs)),
                                     std::istreambuf_iterator<char>());
    auto t0 = cv::getTickCount();
    spotdiff::AnnotateOutput outRes = spotdiff::annotateBuffer(bytes, useOverlay, drawAll, rectMode);
    double wallMs = (cv::getTickCount() - t0) * 1000.0 / cv::getTickFrequency();
    if (!outRes.error.empty()) {
        std::cerr << "失败: " << outRes.error << "\n";
        return 1;
    }
    const auto& r = outRes.result;
    std::ofstream ofs(out, std::ios::binary);
    std::vector<unsigned char> enc;
    if (!spotdiff::encodeJpeg(outRes.image, enc, 92)) {
        std::cerr << "JPEG 编码失败\n";
        return 1;
    }
    ofs.write(reinterpret_cast<const char*>(enc.data()), (std::streamsize)enc.size());

    std::cout << "面板A 行 " << r.panelA.y0 << "-" << r.panelA.y1
              << " | 面板B 行 " << r.panelB.y0 << "-" << r.panelB.y1
              << " | x " << r.panelA.x0 << "-" << r.panelA.x1 << "\n";
    std::cout << "对齐方式: " << r.method << " " << r.info << "\n";
    std::printf("自适应阈值: T_hi=%.1f T_lo=%.1f (噪声 med=%.2f sigma=%.2f)  覆盖层屏蔽: %s\n",
                r.t_hi, r.t_lo, r.noise_med, r.noise_sigma, r.overlay ? "是" : "否");
    if (r.slots.valid) {
        std::cout << "顶部状态条: 槽位 " << r.slots.total << " 个（✓ 已找到 "
                  << r.slots.check << "，? 待找 " << r.slots.question << "）\n";
    } else {
        std::cout << "顶部状态条: 未识别到槽位\n";
    }
    int existing = 0, fresh = 0;
    for (const auto& s : r.spots) {
        if (s.existing) ++existing; else ++fresh;
    }
    std::cout << "最终差异 " << r.spots.size() << " 处：原画已圈出 " << existing
              << " 处，新检出 " << fresh << " 处\n";
    if (r.ringsRecovered || r.rescued || r.trimmed) {
        std::cout << "槽位闭环: 边界补环 " << r.ringsRecovered
                  << ", 救援补新 " << r.rescued << ", 超额裁剪 " << r.trimmed << "\n";
    }
    // 按绘制顺序编号打印（与 draw 一致）
    std::vector<spotdiff::Spot> drawList;
    for (const auto& s : r.spots) if (drawAll || !s.existing) drawList.push_back(s);
    std::vector<int> order;
    // 简单复用：通过坐标排序得到和 reading_order 相同的顺序不可直接访问私有函数，
    // 这里直接按检测顺序打印即可，坐标/r 精度足够做回归比对。
    int idx = 0;
    for (const auto& s : r.spots) {
        if (drawAll || !s.existing) {
            std::printf("  #%2d 中心=(%4.0f,%4.0f) r=%3.0f peakΔE=%5.1f rawpx=%5d%s%s%s%s%s%s\n",
                        idx + 1, s.cx, s.cy, s.r, s.peak, s.rawpx,
                        s.parts > 1 ? ("  (合并" + std::to_string(s.parts) + "块)").c_str() : "",
                        s.subtle ? "  [弱阈值检出]" : "",
                        s.small ? "  [小特征]" : "",
                        s.thin ? "  [细线]" : "",
                        s.existing ? "  [已圈出]" : "  [新]",
                        s.noDraw ? "  [提示圈内仅编号]" : "");
        } else {
            std::printf("   -  中心=(%4.0f,%4.0f) r=%3.0f peakΔE=%5.1f rawpx=%5d  [已圈出]\n",
                        s.cx, s.cy, s.r, s.peak, s.rawpx);
        }
        if (drawAll || !s.existing) ++idx;
    }
    std::printf("耗时 %.0f ms（检测 %.0f ms）-> %s\n", wallMs, r.ms, out.c_str());
    return 0;
}