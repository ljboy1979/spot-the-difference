//
//  SpotDiffCore.cpp
//  Pure C++/OpenCV port of spot_diff.py (v4).
//

#include "SpotDiffCore.hpp"

#include <opencv2/opencv.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <tuple>
#include <utility>

namespace spotdiff {
namespace {

using P = Params;

const cv::Scalar kRingColor(105, 228, 160);    // BGR light green
const cv::Scalar kRingInner(200, 246, 215);
const cv::Scalar kRedRing(45, 45, 235);        // BGR red: 新找出（未圈出）的差异
const cv::Scalar kRedGlow(30, 30, 120);
const cv::Scalar kRedInner(205, 205, 255);

struct Blob {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int rawpx = 0;
    double peak = 0.0;
    std::string source; // hi / small / lo / thin / mid
    std::vector<cv::Point> pts;
};

struct Group {
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    int rawpx = 0;
    double peak = 0.0;
    int parts = 0;
    std::vector<cv::Point> pts;
    bool subtle = false;
    bool small = false;
    bool thin = false;
    bool edgeSat = false;      // 细长边缘残差端点外侧的独立小核心（真实局部差异）
};

static double medianOf(std::vector<double> v) {
    if (v.empty()) return 0.0;
    const size_t n = v.size();
    std::sort(v.begin(), v.end());
    if (n % 2 == 1) return v[n / 2];
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static cv::Mat ellipseKernel(int k) {
    return cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
}

static cv::Mat rectKernel(int k) {
    return cv::Mat::ones(k, k, CV_8UC1);
}

static void blur3(const cv::Mat& src, cv::Mat& dst) {
    cv::GaussianBlur(src, dst, cv::Size(P::BLUR, P::BLUR), 0.0);
}

static cv::Mat grayOf(const cv::Mat& bgr) {
    cv::Mat g;
    cv::cvtColor(bgr, g, cv::COLOR_BGR2GRAY);
    return g;
}

static int roundInt(double v) {
    return static_cast<int>(std::llround(v));
}

static double geomOf(int width) {
    return std::max(P::GEOM_MIN, std::min(P::GEOM_MAX, double(width) / P::GEOM_REF_W));
}

static int gk(int k, double g) {
    int v = std::max(3, roundInt(double(k) * g));
    if (v % 2 == 0) ++v;
    return v;
}

static int ga(int n, double g) {
    return std::max(4, roundInt(double(n) * g * g));
}

// 返回最长一段连续 True（允许中间短暂中断 <= maxGap），与 spot_diff.py 同源。
static void longestTrueRun(const std::vector<uchar>& mask, int maxGap,
                           int& bestLen, int& bestS, int& bestE) {
    bestLen = 0; bestS = 0; bestE = -1;
    int n = static_cast<int>(mask.size()), i = 0;
    while (i < n) {
        if (mask[i] == 0) { ++i; continue; }
        int s = i, last = i;
        while (i < n) {
            if (mask[i] != 0) { last = i; ++i; }
            else if (i - last <= maxGap) { ++i; }
            else { break; }
        }
        if (last - s + 1 > bestLen) { bestLen = last - s + 1; bestS = s; bestE = last; }
        i = std::max(i, last + 1);
    }
}

// 若输入本身是 App 结果截图（游戏画面嵌在手机界面/卡片里），裁出内嵌游戏画面。
// 左右留白对称且四边都有留白才裁；普通游戏原图内容铺满整宽，不会被剪。最多 3 层。
static cv::Mat cropEmbeddedApp(const cv::Mat& src) {
    cv::Mat cur = src;
    for (int iter = 0; iter < 3; ++iter) {
        int H = cur.rows, W = cur.cols;
        if (H < 200 || W < 200) break;
        cv::Mat hsv;
        cv::cvtColor(cur, hsv, cv::COLOR_BGR2HSV);
        std::vector<int> colCnt(W, 0), rowCnt(H, 0);
        for (int y = 0; y < H; ++y) {
            const uchar* s = hsv.ptr<uchar>(y) + 1;
            for (int x = 0; x < W; ++x) {
                if (s[x * 3] > 28) ++colCnt[x];
            }
        }
        std::vector<uchar> colMask(W);
        for (int x = 0; x < W; ++x) colMask[x] = (colCnt[x] > 0.25 * H) ? 1 : 0;
        int cw = 0, cx0 = 0, cx1 = -1;
        longestTrueRun(colMask, std::max(2, roundInt(W * 0.005)), cw, cx0, cx1);
        if (cw <= 0) break;
        const int spanW = cx1 - cx0 + 1;
        for (int y = 0; y < H; ++y) {
            const uchar* s = hsv.ptr<uchar>(y) + 1;
            int cnt = 0;
            for (int x = cx0; x <= cx1; ++x) {
                if (s[x * 3] > 28) ++cnt;
            }
            rowCnt[y] = cnt;
        }
        std::vector<uchar> rowMask(H);
        for (int y = 0; y < H; ++y) rowMask[y] = (rowCnt[y] > 0.45 * spanW) ? 1 : 0;
        int rh = 0, ry0 = 0, ry1 = -1;
        longestTrueRun(rowMask, std::max(2, roundInt(H * 0.005)), rh, ry0, ry1);
        if (rh <= 0) break;
        const double l = double(cx0) / W, r = double(W - 1 - cx1) / W;
        const double t = double(ry0) / H, b = double(H - 1 - ry1) / H;
        if (!(cw >= 0.30 * W && rh >= 0.30 * H &&
              l >= 0.015 && r >= 0.015 && std::fabs(l - r) <= 0.025 &&
              t >= 0.015 && b >= 0.015 && std::fabs(t - b) <= 0.15)) {
            break;
        }
        cur = cur(cv::Rect(cx0, ry0, cx1 - cx0 + 1, ry1 - ry0 + 1)).clone();
    }
    return cur;
}

// 最小二乘拟合圆：x²+y² = 2·cx·x + 2·cy·y + c → (cx, cy, r)
static bool fitCircleLS(const std::vector<cv::Point>& pts, double& cx, double& cy, double& rad) {
    if (pts.size() < 6) return false;
    cv::Mat A(static_cast<int>(pts.size()), 3, CV_64F);
    cv::Mat b(static_cast<int>(pts.size()), 1, CV_64F);
    for (size_t i = 0; i < pts.size(); ++i) {
        double x = pts[i].x, y = pts[i].y;
        A.at<double>(static_cast<int>(i), 0) = 2.0 * x;
        A.at<double>(static_cast<int>(i), 1) = 2.0 * y;
        A.at<double>(static_cast<int>(i), 2) = 1.0;
        b.at<double>(static_cast<int>(i), 0) = x * x + y * y;
    }
    cv::Mat sol;
    if (!cv::solve(A, b, sol, cv::DECOMP_SVD)) return false;
    cx = sol.at<double>(0, 0);
    cy = sol.at<double>(1, 0);
    const double c = sol.at<double>(2, 0);
    const double r2 = c + cx * cx + cy * cy;
    if (r2 <= 0.0) return false;
    rad = std::sqrt(r2);
    return true;
}

static double qualityScoreB(int rawpx, double peak, double coh, double aspect,
                            double meanVal, double tHi) {
    return std::log1p(std::max(0, rawpx)) * 1.5 + 2.0 * coh +
           std::log(std::max(0.01, peak / std::max(1e-6, tHi))) * 1.5 -
           0.25 * std::max(0.0, aspect - 2.0) +
           0.5 * std::min(1.0, meanVal / std::max(1e-6, tHi));
}

// ---------------- 1. panel split ----------------

struct PanelSplit {
    PanelRect a, b;
};

struct SlotBadgeCand {
    char kind;             // 'G' = 已找到（灰度字形为 ✓），'Q' = 待找（灰度字形为 ?）
    double cx, cy;
    int x0, y0, w, h, area;
    double fill;
    double conf = 0.0;     // 字形模板匹配置信度：用于行评分，避免成排门钉等伪圆凭数量压过真槽位行
};

// 统一的灰度槽位字形模板（64x64 归一化圆内）：✓ 与 ?。
// 仅用于区分已找到/待找，不读取任何彩色通道（与 Python _slot_glyph_templates 同源）。
struct SlotGlyphTemplates {
    std::vector<float> chk;
    std::vector<float> q;
    std::vector<int> diskIdx;
    cv::Mat chk2d;
    cv::Mat q2d;
};

static const SlotGlyphTemplates& slotGlyphTemplates() {
    static const SlotGlyphTemplates tpl = []() {
        const int N = 64;
        SlotGlyphTemplates t;
        for (int y = 0; y < N; ++y) {
            for (int x = 0; x < N; ++x) {
                double dx = double(x) - 31.5, dy = double(y) - 31.5;
                if (dx * dx + dy * dy <= 18.5 * 18.5) t.diskIdx.push_back(y * N + x);
            }
        }
        auto buildUnit = [&](const cv::Mat& tplImg) {
            cv::Mat blurred;
            cv::GaussianBlur(tplImg, blurred, cv::Size(0, 0), 1.8);
            std::vector<float> vals;
            vals.reserve(t.diskIdx.size());
            double mean = 0.0;
            for (int idx : t.diskIdx) {
                float v = blurred.at<float>(idx / N, idx % N);
                vals.push_back(v);
                mean += v;
            }
            mean /= double(std::max<size_t>(1, vals.size()));
            double norm = 0.0;
            for (float& v : vals) { v = float(v - mean); norm += double(v) * double(v); }
            norm = std::sqrt(std::max(1e-18, norm));
            for (float& v : vals) v = float(double(v) / norm);
            return vals;
        };
        auto build2d = [&](const cv::Mat& tplImg) {
            cv::Mat blurred;
            cv::GaussianBlur(tplImg, blurred, cv::Size(0, 0), 1.8);
            double mean = 0.0;
            for (int idx : t.diskIdx) mean += blurred.at<float>(idx / N, idx % N);
            mean /= double(std::max<size_t>(1, t.diskIdx.size()));
            cv::Mat out = cv::Mat::zeros(N, N, CV_32FC1);
            for (int idx : t.diskIdx) {
                out.at<float>(idx / N, idx % N) = float(double(blurred.at<float>(idx / N, idx % N)) - mean);
            }
            return out;
        };

        cv::Mat big = cv::Mat::zeros(256, 256, CV_8UC1);
        cv::line(big, cv::Point(60, 128), cv::Point(108, 180), cv::Scalar(255), 26, cv::LINE_AA);
        cv::line(big, cv::Point(108, 180), cv::Point(196, 80), cv::Scalar(255), 26, cv::LINE_AA);
        cv::Rect cr = cv::boundingRect(big > 40);
        cv::Mat crop = big(cr).clone();
        cv::Mat resized;
        cv::resize(crop, resized, cv::Size(34, 27), 0, 0, cv::INTER_AREA);
        cv::Mat chk = cv::Mat::zeros(N, N, CV_32FC1);
        resized.convertTo(resized, CV_32FC1, 1.0 / 255.0);
        resized.copyTo(chk(cv::Rect(15, 20, 34, 27)));
        t.chk = buildUnit(chk);
        t.chk2d = build2d(chk);

        big = cv::Mat::zeros(256, 256, CV_8UC1);
        cv::putText(big, "?", cv::Point(30, 210), cv::FONT_HERSHEY_SIMPLEX, 5.2, cv::Scalar(255), 18, cv::LINE_AA);
        cr = cv::boundingRect(big > 40);
        crop = big(cr).clone();
        cv::resize(crop, resized, cv::Size(24, 40), 0, 0, cv::INTER_AREA);
        cv::Mat q = cv::Mat::zeros(N, N, CV_32FC1);
        resized.convertTo(resized, CV_32FC1, 1.0 / 255.0);
        resized.copyTo(q(cv::Rect(20, 13, 24, 40)));
        t.q = buildUnit(q);
        t.q2d = build2d(q);
        return t;
    }();
    return tpl;
}

// 仅用灰度字形形状区分 ✓ 与 ?：把圆徽章归一化到 64x64，取高通正亮度字形，
// 与 ✓ / ? 两个灰度模板做归一化相关，分高者即字形类别。
static bool slotBadgeGlyphInfo(const cv::Mat& gray, double cx, double cy, double r, double& confOut) {
    confOut = 0.0;
    if (r <= 1.0) return false;
    const int N = 64;
    const double half = 1.05 * r;
    const int x0 = int(std::lround(cx - half));
    const int y0 = int(std::lround(cy - half));
    const int s = std::max(4, int(std::lround(2.0 * half)));
    cv::Mat patch = cv::Mat::zeros(s, s, CV_8UC1);
    const int xs0 = std::max(0, x0), ys0 = std::max(0, y0);
    const int xs1 = std::min(gray.cols, x0 + s), ys1 = std::min(gray.rows, y0 + s);
    if (xs1 > xs0 && ys1 > ys0) {
        cv::Rect roi(xs0, ys0, xs1 - xs0, ys1 - ys0);
        gray(roi).copyTo(patch(cv::Rect(xs0 - x0, ys0 - y0, xs1 - xs0, ys1 - ys0)));
    }
    cv::Mat small;
    int interp = (s > N) ? cv::INTER_AREA : cv::INTER_CUBIC;
    cv::resize(patch, small, cv::Size(N, N), 0, 0, interp);
    cv::Mat patchF, blurred, d;
    small.convertTo(patchF, CV_32FC1);
    cv::GaussianBlur(patchF, blurred, cv::Size(0, 0), 7.0);
    cv::subtract(patchF, blurred, d);
    cv::max(d, 0.0, d);
    const SlotGlyphTemplates& tpl = slotGlyphTemplates();
    const size_t n = tpl.diskIdx.size();
    std::vector<double> v(n);
    double mean = 0.0;
    for (size_t i = 0; i < n; ++i) {
        int idx = tpl.diskIdx[i];
        v[i] = d.at<float>(idx / N, idx % N);
        mean += v[i];
    }
    mean /= double(std::max<size_t>(1, n));
    double norm = 0.0;
    for (double& x : v) { x -= mean; norm += x * x; }
    norm = std::sqrt(norm);
    if (norm < 1e-6) return false;
    double sc = 0.0, sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double vn = v[i] / norm;
        sc += vn * double(tpl.chk[i]);
        sq += vn * double(tpl.q[i]);
    }
    confOut = std::max(sc, sq);
    return sc > sq;
}

// 在截图上半区搜索圆形槽位徽章候选：一整排等距同尺寸圆，圆内是 ✓ 或 ?。
// 独立于面板起点搜索，不能按 a0 截断：面板切分一旦误判到标题栏内部，截断会把真正的徽章行裁掉。
// 统一灰度识别：固定宽度后转灰度，Canny 提取圆形外轮廓，按尺寸/长宽比/圆度聚类；
// 不再按绿/灰/浅底颜色分三套掩膜。✓/待找只用灰度内部均值区分（不读彩色通道）。
static std::vector<SlotBadgeCand> slotBadgeCandidates(const cv::Mat& img, double& sc, int /*a0*/ = -1) {
    std::vector<SlotBadgeCand> out;
    const int H = img.rows, W = img.cols;
    sc = std::max(0.35, std::min(8.0, double(W) / 1279.0));
    if (H < 60 || W < 60) return out;
    const int top = std::min(H, std::max(60, int(std::lround(H * 0.50))));
    const int normW = 1279;
    const int normH = std::max(1, int(std::lround(double(top) * normW / double(W))));
    cv::Mat roi = img.rowRange(0, top);
    cv::Mat roiNorm;
    if (W != normW || top != normH) {
        int interp = (W > normW) ? cv::INTER_AREA : cv::INTER_CUBIC;
        cv::resize(roi, roiNorm, cv::Size(normW, normH), 0, 0, interp);
    } else {
        roiNorm = roi;
    }
    cv::Mat gray;
    if (roiNorm.channels() == 3) cv::cvtColor(roiNorm, gray, cv::COLOR_BGR2GRAY);
    else if (roiNorm.channels() == 4) cv::cvtColor(roiNorm, gray, cv::COLOR_BGRA2GRAY);
    else gray = roiNorm;
    cv::Mat blur, edges;
    cv::GaussianBlur(gray, blur, cv::Size(3, 3), 0);
    cv::Canny(blur, edges, 50, 150);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(edges, contours, cv::RETR_LIST, cv::CHAIN_APPROX_SIMPLE);

    struct RawC { int x, y, w, h, area; };
    std::vector<RawC> raw;
    const double kPi = 3.14159265358979323846;
    for (const auto& cnt : contours) {
        cv::Rect r = cv::boundingRect(cnt);
        if (!(r.width >= 34 && r.width <= 88 && r.height >= 34 && r.height <= 88)) continue;
        double ratio = double(r.width) / double(std::max(1, r.height));
        if (ratio < 0.78 || ratio > 1.28) continue;
        double area = cv::contourArea(cnt);
        double per = cv::arcLength(cnt, true);
        double circ = 4.0 * kPi * area / std::max(1.0, per * per);
        if (circ < 0.6) continue;
        raw.push_back({r.x, r.y, r.width, r.height, int(std::lround(area))});
    }
    std::sort(raw.begin(), raw.end(), [](const RawC& a, const RawC& b) {
        if (a.w * a.h != b.w * b.h) return a.w * a.h > b.w * b.h;
        if (a.area != b.area) return a.area > b.area;
        if (a.y != b.y) return a.y < b.y;
        return a.x < b.x;
    });
    struct ClusterC { int x, y, w, h, area; double cx, cy; char kind; double conf; };
    std::vector<ClusterC> clusters;
    for (const auto& c : raw) {
        double cx = c.x + c.w / 2.0, cy = c.y + c.h / 2.0;
        bool dup = false;
        for (const auto& o : clusters) {
            double rad = 0.55 * std::max(c.w, o.w);
            double dx = cx - o.cx, dy = cy - o.cy;
            if (dx * dx + dy * dy < rad * rad) { dup = true; break; }
        }
        if (dup) continue;
        double rr = 0.5 * std::min(c.w, c.h);
        double conf = 0.0;
        char kind = slotBadgeGlyphInfo(gray, cx, cy, rr, conf) ? 'G' : 'Q';
        clusters.push_back({c.x, c.y, c.w, c.h, c.area, cx, cy, kind, conf});
    }
    const double sx = double(W) / double(normW), sy = double(top) / double(normH);
    for (const auto& c : clusters) {
        const double coy = c.cy * sy;
        int x0 = int(std::lround(c.x * sx));
        int y0 = int(std::lround(c.y * sy));
        int w = std::max(1, int(std::lround(c.w * sx)));
        int h = std::max(1, int(std::lround(c.h * sy)));
        int area = std::max(1, int(std::lround(c.area * sx * sy)));
        double fill = double(c.area) / double(std::max(1, c.w * c.h));
        out.push_back({c.kind, c.cx * sx, coy, x0, y0, w, h, area, fill, c.conf});
    }
    return out;
}

// Canny 圆轮廓在强压缩/模糊截图上容易断裂时的兜底：灰度 Hough 圆检测找槽位圆行。
// 同样只看灰度形状，不按颜色区分；坐标换算回原图。与 Python _hough_slot_badge_candidates 同源。
static std::vector<SlotBadgeCand> houghSlotBadgeCandidates(const cv::Mat& img, int /*a0*/ = 0) {
    std::vector<SlotBadgeCand> out;
    const int H = img.rows, W = img.cols;
    const double sc = std::max(0.35, std::min(8.0, double(W) / 1279.0));
    if (H < 60 || W < 60) return out;
    const int top = std::min(H, std::max(60, int(std::lround(H * 0.50))));
    const int normW = 1279;
    const int normH = std::max(1, int(std::lround(double(top) * normW / double(W))));
    cv::Mat roi = img.rowRange(0, top);
    cv::Mat roiNorm;
    if (W != normW || top != normH) {
        int interp = (W > normW) ? cv::INTER_AREA : cv::INTER_CUBIC;
        cv::resize(roi, roiNorm, cv::Size(normW, normH), 0, 0, interp);
    } else {
        roiNorm = roi;
    }
    cv::Mat gray;
    if (roiNorm.channels() == 3) cv::cvtColor(roiNorm, gray, cv::COLOR_BGR2GRAY);
    else if (roiNorm.channels() == 4) cv::cvtColor(roiNorm, gray, cv::COLOR_BGRA2GRAY);
    else gray = roiNorm;
    cv::Mat blur;
    cv::GaussianBlur(gray, blur, cv::Size(5, 5), 1.2);
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(blur, circles, cv::HOUGH_GRADIENT, 1.2, 36, 80, 30, 28, 46);
    const double sx = double(W) / double(normW), sy = double(top) / double(normH);
    const double kPi = 3.14159265358979323846;
    for (const auto& cc : circles) {
        const double cx = cc[0], cy = cc[1], r = cc[2];
        double conf = 0.0;
        char kind = slotBadgeGlyphInfo(gray, cx, cy, r, conf) ? 'G' : 'Q';
        int x0 = int(std::lround((cx - r) * sx));
        int y0 = int(std::lround((cy - r) * sy));
        int w = std::max(1, int(std::lround(2.0 * r * sx)));
        int h = std::max(1, int(std::lround(2.0 * r * sy)));
        double area = kPi * r * r * sx * sy;
        out.push_back({kind, cx * sx, cy * sy, x0, y0, w, h,
                       std::max(1, int(std::lround(area))), float(kPi / 4.0), conf});
    }
    return out;
}

// 直接在高通灰度图上匹配 ✓ / ? 字形，按等距同高成行挑槽位行。
// 作为圆轮廓方式（Canny/Hough）的独立兜底：即使两套圆检测在某个平台退化，
// 只要槽位行里能看到一排 ?/✓ 字形也能读对数量。坐标换算回原图。与 Python _glyph_template_slot_row 同源。
static std::vector<SlotBadgeCand> glyphTemplateSlotRow(const cv::Mat& img) {
    std::vector<SlotBadgeCand> out;
    const int H = img.rows, W = img.cols;
    if (H < 60 || W < 60) return out;
    const int top = std::min(H, std::max(60, int(std::lround(H * 0.50))));
    const int normW = 960;
    const int normH = std::max(1, int(std::lround(double(top) * normW / double(W))));
    cv::Mat roi = img.rowRange(0, top);
    cv::Mat roiNorm;
    if (W != normW || top != normH) {
        int interp = (W > normW) ? cv::INTER_AREA : cv::INTER_CUBIC;
        cv::resize(roi, roiNorm, cv::Size(normW, normH), 0, 0, interp);
    } else {
        roiNorm = roi;
    }
    cv::Mat gray;
    if (roiNorm.channels() == 3) cv::cvtColor(roiNorm, gray, cv::COLOR_BGR2GRAY);
    else if (roiNorm.channels() == 4) cv::cvtColor(roiNorm, gray, cv::COLOR_BGRA2GRAY);
    else gray = roiNorm;
    cv::Mat gf, blur, d;
    gray.convertTo(gf, CV_32FC1);
    cv::GaussianBlur(gf, blur, cv::Size(0, 0), 7.0);
    cv::subtract(gf, blur, d);
    cv::max(d, 0.0, d);
    const SlotGlyphTemplates& tpl = slotGlyphTemplates();
    cv::Mat rc, rq;
    cv::matchTemplate(d, tpl.chk2d, rc, cv::TM_CCOEFF_NORMED);
    cv::matchTemplate(d, tpl.q2d, rq, cv::TM_CCOEFF_NORMED);
    if (rc.empty() || rq.empty()) return out;
    cv::Mat rm, margin, dil;
    cv::max(rc, rq, rm);
    cv::absdiff(rc, rq, margin);
    cv::dilate(rm, dil, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(31, 31)));
    struct GlyphPt { double x, y, conf; char kind; };
    std::vector<GlyphPt> pts;
    for (int y = 0; y < rm.rows; ++y) {
        for (int x = 0; x < rm.cols; ++x) {
            float v = rm.at<float>(y, x);
            if (v <= 0.28f) continue;
            if (v != dil.at<float>(y, x)) continue;
            if (margin.at<float>(y, x) <= 0.03f) continue;
            pts.push_back({double(x) + 32.0, double(y) + 32.0, double(v),
                           rc.at<float>(y, x) > rq.at<float>(y, x) ? 'G' : 'Q'});
        }
    }
    if (pts.empty()) return out;
    std::sort(pts.begin(), pts.end(), [](const GlyphPt& a, const GlyphPt& b) {
        return a.conf > b.conf;
    });
    std::vector<GlyphPt> keep;
    for (const auto& p : pts) {
        bool near = false;
        for (const auto& k : keep) {
            double dx = p.x - k.x, dy = p.y - k.y;
            if (dx * dx + dy * dy <= 30.0 * 30.0) { near = true; break; }
        }
        if (!near) keep.push_back(p);
    }
    std::vector<GlyphPt> best;
    bool hasBest = false;
    double bestScore = 0.0, bestGcv = 0.0, bestMeanY = 0.0;
    for (const auto& seed : keep) {
        std::vector<GlyphPt> band;
        for (const auto& p : keep) {
            if (std::fabs(p.y - seed.y) <= 12.0) band.push_back(p);
        }
        if (band.size() < 3) continue;
        std::sort(band.begin(), band.end(), [](const GlyphPt& a, const GlyphPt& b) {
            return a.x < b.x;
        });
        std::vector<double> gaps;
        for (size_t i = 0; i + 1 < band.size(); ++i) gaps.push_back(band[i + 1].x - band[i].x);
        const double med = medianOf(gaps);
        if (med <= 0.0) continue;
        std::vector<std::vector<GlyphPt>> chains;
        std::vector<GlyphPt> cur{band[0]};
        for (size_t i = 0; i < gaps.size(); ++i) {
            if (gaps[i] > 2.2 * med) {
                chains.push_back(cur);
                cur.clear();
            }
            cur.push_back(band[i + 1]);
        }
        chains.push_back(cur);
        for (const auto& ch : chains) {
            if (ch.size() < 3) continue;
            std::vector<double> cg;
            double meanGap = 0.0;
            for (size_t i = 0; i + 1 < ch.size(); ++i) {
                double g = ch[i + 1].x - ch[i].x;
                cg.push_back(g);
                meanGap += g;
            }
            meanGap /= double(cg.size());
            if (meanGap <= 0.0) continue;
            double var = 0.0;
            for (double g : cg) { double dd = g - meanGap; var += dd * dd; }
            const double gcv = std::sqrt(var / double(cg.size())) / std::max(1e-6, meanGap);
            if (gcv > 0.18) continue;
            double confSum = 0.0, meanY = 0.0;
            for (const auto& p : ch) {
                confSum += std::max(0.0, p.conf - 0.22);
                meanY += p.y;
            }
            meanY /= double(ch.size());
            const double score = double(ch.size()) + 3.0 * confSum;
            bool better = !hasBest || score > bestScore ||
                          (score == bestScore &&
                           (ch.size() > best.size() ||
                            (ch.size() == best.size() &&
                             (gcv < bestGcv || (gcv == bestGcv && meanY < bestMeanY)))));
            if (better) {
                best = ch;
                bestScore = score;
                bestGcv = gcv;
                bestMeanY = meanY;
                hasBest = true;
            }
        }
    }
    if (best.empty()) return out;
    std::sort(best.begin(), best.end(), [](const GlyphPt& a, const GlyphPt& b) {
        return a.x < b.x;
    });
    const double sx = double(W) / double(normW), sy = double(top) / double(normH);
    const double kPi = 3.14159265358979323846;
    const double r = 30.0;
    for (const auto& p : best) {
        int x0 = int(std::lround((p.x - r) * sx));
        int y0 = int(std::lround((p.y - r) * sy));
        int w = std::max(1, int(std::lround(2.0 * r * sx)));
        int h = std::max(1, int(std::lround(2.0 * r * sy)));
        int area = std::max(1, int(std::lround(kPi * r * r * sx * sy)));
        out.push_back({p.kind, p.x * sx, p.y * sy, x0, y0, w, h, area,
                       float(kPi / 4.0), p.conf});
    }
    return out;
}

// 从候选圆中挑出“同一横排”的一行（间距变异系数<=0.18）：
// 主排序用 数量 + 字形模板置信度加权，避免画面里成排门钉等伪圆凭数量压过真正的槽位行；
// 其次看数量、间距规整度、位置更靠上。
static std::vector<SlotBadgeCand> pickBadgeRow(const std::vector<SlotBadgeCand>& cands, double sc) {
    std::vector<SlotBadgeCand> best;
    if (cands.empty()) return best;
    const double rowTol = 24.0 * sc;
    bool hasBest = false;
    double bestMeanY = 0.0, bestGcv = 0.0, bestScore = 0.0;
    for (const auto& seed : cands) {
        std::vector<SlotBadgeCand> band;
        for (const auto& c : cands) {
            if (std::fabs(c.cy - seed.cy) <= rowTol) band.push_back(c);
        }
        if (band.size() < 3) continue;
        std::vector<double> ws, hs;
        for (const auto& c : band) { ws.push_back(c.w); hs.push_back(c.h); }
        const double mw = medianOf(ws), mh = medianOf(hs);
        std::vector<SlotBadgeCand> sameSize;
        for (const auto& c : band) {
            if (std::fabs(c.w - mw) <= 0.22 * mw && std::fabs(c.h - mh) <= 0.22 * mh) {
                sameSize.push_back(c);
            }
        }
        band.swap(sameSize);
        if (band.size() < 3) continue;
        std::sort(band.begin(), band.end(), [](const SlotBadgeCand& a, const SlotBadgeCand& b) {
            return a.cx < b.cx;
        });
        std::vector<SlotBadgeCand> ded;
        for (const auto& c : band) {
            // 同一槽位圆会被 Canny 和 Hough 各检出一次，也可能出现略偏心的重复圆；
            // 槽位圆心间距约等于一个圆宽，0.72 倍圆宽内视为同一槽位，保留字形置信度更高的候选。
            if (!ded.empty() && std::fabs(c.cx - ded.back().cx) < 0.72 * std::min(c.w, ded.back().w)) {
                if (c.conf > ded.back().conf ||
                    (c.conf == ded.back().conf && c.area > ded.back().area)) {
                    ded.back() = c;
                }
            } else {
                ded.push_back(c);
            }
        }
        band.swap(ded);
        if (band.size() < 3) continue;
        std::vector<double> gaps;
        for (size_t i = 0; i + 1 < band.size(); ++i) gaps.push_back(band[i + 1].cx - band[i].cx);
        const double medGap = medianOf(gaps);
        if (medGap <= 0) continue;
        std::vector<std::vector<SlotBadgeCand>> chains;
        std::vector<SlotBadgeCand> cur{band[0]};
        for (size_t i = 0; i < gaps.size(); ++i) {
            if (gaps[i] > 2.2 * medGap) {
                chains.push_back(cur);
                cur.clear();
            }
            cur.push_back(band[i + 1]);
        }
        chains.push_back(cur);
        for (const auto& ch : chains) {
            if (ch.size() < 3) continue;
            std::vector<double> cg;
            double meanGap = 0.0;
            for (size_t i = 0; i + 1 < ch.size(); ++i) {
                double g = ch[i + 1].cx - ch[i].cx;
                cg.push_back(g);
                meanGap += g;
            }
            meanGap /= double(cg.size());
            if (meanGap <= 0) continue;
            double var = 0.0;
            for (double g : cg) { double d = g - meanGap; var += d * d; }
            double gcv = std::sqrt(var / double(cg.size())) / std::max(1e-6, meanGap);
            if (gcv > 0.18) continue;
            double meanY = 0.0, confSum = 0.0;
            for (const auto& c : ch) {
                meanY += c.cy;
                confSum += std::max(0.0, c.conf - 0.20);
            }
            meanY /= double(ch.size());
            const double rowScore = double(ch.size()) + 3.0 * confSum;
            bool better = !hasBest || rowScore > bestScore ||
                          (rowScore == bestScore &&
                           (ch.size() > best.size() ||
                            (ch.size() == best.size() &&
                             (gcv < bestGcv || (gcv == bestGcv && meanY < bestMeanY)))));
            if (better) {
                best = ch;
                bestMeanY = meanY;
                bestGcv = gcv;
                bestScore = rowScore;
                hasBest = true;
            }
        }
    }
    std::sort(best.begin(), best.end(), [](const SlotBadgeCand& a, const SlotBadgeCand& b) {
        return a.cx < b.cx;
    });
    return best;
}

// 定位顶部槽位圆徽章行的最下缘（无徽章行返回 false）。
// 防止面板切分把状态条/心数计时 UI 误并进上画面。
static bool statusBadgeBottom(const cv::Mat& img, int& outBottom) {
    outBottom = -1;
    double sc = 1.0;
    std::vector<SlotBadgeCand> cands = slotBadgeCandidates(img, sc);
    std::vector<SlotBadgeCand> hcands = houghSlotBadgeCandidates(img);
    cands.insert(cands.end(), hcands.begin(), hcands.end());
    std::vector<SlotBadgeCand> row = pickBadgeRow(cands, sc);
    if (row.size() < 3) return false;
    int mx = -1;
    for (const auto& c : row) mx = std::max(mx, c.y0 + c.h);
    outBottom = mx;
    return true;
}

// 定位截图里真正承载游戏画面的水平范围（排除截图外部的黑边/iPhone 界面）。
static void contentColumns(const cv::Mat& img, int& cx0, int& cx1) {
    const int H = img.rows, W = img.cols;
    cx0 = 0;
    cx1 = W - 1;
    if (H < 64 || W < 64) return;

    const int y0 = int(H * 0.25), y1 = int(H * 0.75);
    int nrows = 0;
    for (int y = y0; y < y1; y += 4) ++nrows;
    if (nrows == 0) return;

    // 与 Python 的 band.std(axis=0).mean(axis=1) 一致：按列统计 BGR 各通道总体标准差再取均值。
    std::vector<double> cstd(W, 0.0);
    std::vector<double> sum(W * 3, 0.0), sq(W * 3, 0.0);
    for (int y = y0; y < y1; y += 4) {
        const cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            for (int c = 0; c < 3; ++c) {
                double v = row[x][c];
                sum[x * 3 + c] += v;
                sq[x * 3 + c] += v * v;
            }
        }
    }
    for (int x = 0; x < W; ++x) {
        double avg = 0.0;
        for (int c = 0; c < 3; ++c) {
            double mean = sum[x * 3 + c] / nrows;
            double var = sq[x * 3 + c] / nrows - mean * mean;
            avg += std::sqrt(std::max(0.0, var));
        }
        cstd[x] = avg / 3.0;
    }

    int k = std::max(5, int(std::lround(W / 64.0)) | 1);
    k = std::min(k, (W % 2) ? W : (W - 1));
    if (k < 1) k = 1;
    std::vector<double> sm(W, 0.0);
    const int half = k / 2;
    double maxSm = 0.0;
    for (int x = 0; x < W; ++x) {
        double acc = 0.0;
        for (int d = -half; d <= half; ++d) {
            int xx = std::min(W - 1, std::max(0, x + d)); // 边缘复制，对齐 BORDER_REPLICATE
            acc += cstd[xx];
        }
        sm[x] = acc / k;
        maxSm = std::max(maxSm, sm[x]);
    }
    if (maxSm <= 0.0) return;
    const double thr = std::max(4.0, maxSm * 0.08);

    int bestS = -1, bestE = -1, s = -1;
    for (int x = 0; x < W; ++x) {
        bool v = sm[x] > thr;
        if (v && s < 0) s = x;
        else if (!v && s >= 0) {
            if (x - 1 - s > bestE - bestS) { bestS = s; bestE = x - 1; }
            s = -1;
        }
    }
    if (s >= 0 && W - 1 - s > bestE - bestS) { bestS = s; bestE = W - 1; }
    if (bestS < 0 || bestE - bestS + 1 < int(W * 0.25)) return;
    int span = bestE - bestS + 1;
    int inset = std::max(2, int(std::lround(span * 0.01)));
    if (span > 8 * inset) {
        cx0 = bestS + inset;
        cx1 = bestE - inset;
    } else {
        cx0 = bestS;
        cx1 = bestE;
    }
}

// 先找两幅画面中间那条横条：位于整幅图中部、横跨内容区、厚度远小于宽度（长宽比 >= 8）
// 的低方差横带；再以横条上下边缘为起点向两侧对称展开，直到遇到背景留白（rowstd<=20）。
static bool panelsFromDivider(const std::vector<double>& rowstd, int width, int H,
                              int badgeBottom,
                              std::pair<int, int>& outA, std::pair<int, int>& outB) {
    const int ylo = int(H * 0.28), yhi = int(H * 0.72);
    std::vector<std::pair<int, int>> bands;
    bool inb = false;
    int s = 0;
    for (int y = ylo; y < yhi; ++y) {
        bool v = rowstd[y] < 20.0;
        if (v && !inb) { inb = true; s = y; }
        else if (!v && inb) { inb = false; bands.emplace_back(s, y - 1); }
    }
    if (inb) bands.emplace_back(s, yhi - 1);

    const int minH = std::max(80, int(H * 0.10));
    bool hasBest = false;
    std::tuple<double, double, double, double> bestScore;
    std::pair<int, int> bestA, bestB;
    for (const auto& b : bands) {
        int g0 = b.first, g1 = b.second;
        int gapH = g1 - g0 + 1;
        double aspect = width / double(gapH);
        if (aspect < 8.0) continue;
        double cy = 0.5 * (g0 + g1);
        if (std::fabs(cy - H * 0.5) > H * 0.22) continue;
        int top = g0 - 1;
        while (top > 0 && rowstd[top - 1] > 20.0 &&
               (badgeBottom < 0 || top - 1 > badgeBottom)) {
            --top;
        }
        int bot = g1 + 1;
        while (bot + 1 < H && rowstd[bot + 1] > 20.0) ++bot;
        int hA = g0 - top, hB = bot - g1;
        if (hA < minH || hB < minH) continue;
        double ratio = std::min(hA, hB) / double(std::max(hA, hB));
        if (ratio < 0.92) continue;
        double meanStd = 0.0;
        for (int y = g0; y <= g1; ++y) meanStd += rowstd[y];
        meanStd /= gapH;
        auto score = std::make_tuple(ratio, -std::fabs(cy - H * 0.5) / H, aspect, -meanStd);
        if (!hasBest || score > bestScore) {
            hasBest = true;
            bestScore = score;
            bestA = {top, g0 - 1};
            bestB = {g1 + 1, bot};
        }
    }
    if (!hasBest) return false;
    outA = bestA;
    outB = bestB;
    return true;
}

// 上下两幅画面直接紧贴（无留白/分隔条）时，在内容段内找接缝：
// 以接缝为界切成上下两块，比较两块画面顶部/底部的灰度相似度与高度平衡；
// 接缝正确时上下两幅同一场景高度重合，接缝偏移时至少一端错位。
static double grayMadShift(const cv::Mat& a, const cv::Mat& b, int dy) {
    const int ha = a.rows, hb = b.rows;
    int ay0 = 0, by0 = 0, h = 0;
    if (dy >= 0) { h = std::min(ha - dy, hb); by0 = 0; ay0 = dy; }
    else { h = std::min(ha, hb + dy); ay0 = 0; by0 = -dy; }
    if (h <= 0) return 1e9;
    const int w = std::min(a.cols, b.cols);
    if (w <= 0) return 1e9;
    cv::Mat aa = a(cv::Rect(0, ay0, w, h));
    cv::Mat bb = b(cv::Rect(0, by0, w, h));
    cv::Mat d;
    cv::absdiff(aa, bb, d);
    double s = cv::sum(d)[0];
    return s / double(h * w);
}

static double grayMadBest(const cv::Mat& a, const cv::Mat& b) {
    double best = 1e9;
    for (int dy = -2; dy <= 2; ++dy) {
        double m = grayMadShift(a, b, dy);
        if (m < best) best = m;
    }
    return best;
}

static cv::Mat sampleGray(const cv::Mat& gray, int x0, int x1, int y0, int y1,
                          int ystep, int xstep) {
    const int h = (y1 - y0) / ystep + 1;
    const int w = (x1 - x0) / xstep + 1;
    cv::Mat out(h, w, CV_32F);
    for (int yy = 0; yy < h; ++yy) {
        const uchar* sr = gray.ptr<uchar>(y0 + yy * ystep);
        float* dr = out.ptr<float>(yy);
        for (int xx = 0; xx < w; ++xx) {
            dr[xx] = float(sr[x0 + xx * xstep]);
        }
    }
    return out;
}

static bool splitTouchingRun(const cv::Mat& img, int cx0, int cx1,
                             int top, int bot, std::pair<int, int>& outA,
                             std::pair<int, int>& outB) {
    const int W = cx1 - cx0 + 1;
    const int runH = bot - top + 1;
    if (runH < 400 || runH < W * 0.8 || W < 16) return false;
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    const int mid = (top + bot) / 2;
    const int span = std::min(int(runH * 0.15), std::max(40, int(W * 0.15)));
    const int lo = std::max(top + int(runH * 0.35), mid - span);
    const int hi = std::min(bot - int(runH * 0.35), mid + span);

    auto scoreAt = [&](int cut, int ystep, int xstep) -> double {
        const int ha = cut - top + 1, hb = bot - cut;
        if (std::min(ha, hb) < int(runH * 0.35)) return 1e9;
        cv::Mat A = sampleGray(gray, cx0, cx1, top, cut, ystep, xstep);
        cv::Mat B = sampleGray(gray, cx0, cx1, cut + 1, bot, ystep, xstep);
        const int h = std::min(A.rows, B.rows);
        if (h < 60) return 1e9;
        cv::Mat At = A(cv::Rect(0, 0, A.cols, h));
        cv::Mat Bt = B(cv::Rect(0, 0, B.cols, h));
        cv::Mat Ab = A(cv::Rect(0, A.rows - h, A.cols, h));
        cv::Mat Bb = B(cv::Rect(0, B.rows - h, B.cols, h));
        double topMad = grayMadBest(At, Bt);
        double botMad = grayMadBest(Ab, Bb);
        double bal = std::abs(ha - hb) / double(std::max(ha, hb));
        return 0.5 * (topMad + botMad) + 4.0 * bal;
    };

    double bestScore = 1e9;
    int bestCut = -1;
    for (int cut = lo; cut <= hi; cut += 4) {
        double sc = scoreAt(cut, 4, 4);
        if (sc < bestScore) { bestScore = sc; bestCut = cut; }
    }
    if (bestCut < 0) return false;
    const int c0 = bestCut;
    const int rlo = std::max(lo, c0 - 6), rhi = std::min(hi, c0 + 6);
    for (int cut = rlo; cut <= rhi; ++cut) {
        double sc = scoreAt(cut, 2, 3);
        if (sc < bestScore) { bestScore = sc; bestCut = cut; }
    }
    if (bestScore > 45.0) return false;
    outA = {top, bestCut};
    outB = {bestCut + 1, bot};
    return true;
}

static bool findPanels(const cv::Mat& img, PanelSplit& out, std::string& err) {
    const int H = img.rows, W = img.cols;
    int cx0 = 0, cx1 = W - 1;
    contentColumns(img, cx0, cx1);

    std::vector<double> rowstd(H, 0.0);
    // numpy: img[:, cx0:cx1+1:4].std(axis=1).mean(axis=1) -- population std per channel
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        double sum[3] = {0, 0, 0};
        double sq[3] = {0, 0, 0};
        int n = 0;
        for (int x = cx0; x <= cx1; x += 4) {
            const cv::Vec3b& p = row[x];
            for (int c = 0; c < 3; ++c) {
                double v = p[c];
                sum[c] += v;
                sq[c] += v * v;
            }
            ++n;
        }
        double avgstd = 0.0;
        if (n > 0) {
            for (int c = 0; c < 3; ++c) {
                double mean = sum[c] / n;
                double var = sq[c] / n - mean * mean;
                avgstd += std::sqrt(std::max(0.0, var));
            }
            avgstd /= 3.0;
        }
        rowstd[y] = avgstd;
    }

    int badgeBottom = -1;
    bool hasBadge = statusBadgeBottom(img, badgeBottom);
    std::vector<std::pair<int, int>> panels;
    std::pair<int, int> divA, divB;
    if (panelsFromDivider(rowstd, cx1 - cx0 + 1, H, badgeBottom, divA, divB)) {
        panels.push_back(divA);
        panels.push_back(divB);
    } else {
        // 回退：没有清晰横条（例如条纹分隔/画面自带复杂边框）时，按行方差分段取上下两块。
        std::vector<std::pair<int, int>> runsAll;
        bool inb = false;
        int s = 0;
        for (int y = 0; y < H; ++y) {
            bool content = rowstd[y] > 40.0;
            if (content && !inb) {
                inb = true;
                s = y;
            } else if (!content && inb) {
                inb = false;
                runsAll.emplace_back(s, y - 1);
            }
        }
        if (inb) runsAll.emplace_back(s, H - 1);

        std::vector<std::pair<int, int>> runs;
        for (const auto& r : runsAll) {
            if (r.second - r.first + 1 >= 250) runs.push_back(r);
        }
        if (runs.size() < 2) {
            if (runs.size() == 1) {
                // 上下两幅画面直接紧贴、无分隔条：在内容段内部按场景自相似性找接缝
                std::pair<int, int> spA, spB;
                if (splitTouchingRun(img, cx0, cx1, runs[0].first, runs[0].second, spA, spB)) {
                    panels.push_back(spA);
                    panels.push_back(spB);
                }
            }
            if (panels.empty()) {
                std::ostringstream os;
                os << "未找到上下两幅画面 (runs=" << runs.size() << ")";
                err = os.str();
                return false;
            }
        }
        if (panels.empty()) {
        std::sort(runs.begin(), runs.end(), [](const std::pair<int, int>& x, const std::pair<int, int>& y) {
            return (x.second - x.first) > (y.second - y.first);
        });
        if (runs.size() > 2) runs.resize(2);

        // 画面内部整条低对比色带可能把顶部切成一小段；先接主画面上方间隙 <=60px 的较长内容段
        // （>=40px，排除状态栏小图标），再沿顶部逐行吞掉仍属于画面的低对比薄带（rowstd>20）。
        std::set<std::pair<int, int>> mainSet(runs.begin(), runs.end());
        std::vector<std::pair<int, int>> attach;
        for (const auto& r : runsAll) {
            if (r.second - r.first + 1 >= 40) attach.push_back(r);
        }
        std::sort(attach.begin(), attach.end(), [](const std::pair<int, int>& x, const std::pair<int, int>& y) {
            return x.second > y.second;
        });
        std::sort(runs.begin(), runs.end());
        for (size_t pi = 0; pi < runs.size(); ++pi) {
            int s0 = runs[pi].first, e0 = runs[pi].second, top = s0;
            // 第一幅画面上方若已识别到成排状态徽章，向上回填不得越过徽章下缘（心数/计时/徽章不属于画面）
            int limit = (pi == 0 && hasBadge && badgeBottom < s0) ? badgeBottom : -1;
            for (const auto& ar : attach) {
                if (mainSet.count(ar) || ar.second >= top) continue;
                // 上一面板已向下扩展到的片段属于上一面板，不能被下一面板的顶部回填抢走。
                if (!panels.empty() && ar.second <= panels.back().second) continue;
                if (limit >= 0 && ar.second <= limit) continue;
                if (top - ar.second - 1 > 60) break;
                top = ar.first;
            }
            while (top > 0 && rowstd[top - 1] > 20.0 && (limit < 0 || top - 1 > limit)) --top;
            int bot = e0;
            while (bot + 1 < H && rowstd[bot + 1] > 20.0) ++bot;
            panels.emplace_back(top, bot);
        }
        if (panels.size() == 2 && panels[1].first <= panels[0].second) {
            // 兜底：两块面板重叠时，在两个主锚点之间找最低对比分隔带切开，避免 B 包含 A 导致零差异。
            const int aAnchorB = runs[0].second;
            const int bAnchorT = runs[1].first;
            if (bAnchorT > aAnchorB) {
                int cut = aAnchorB;
                double best = rowstd[aAnchorB];
                for (int y = aAnchorB + 1; y <= bAnchorT; ++y) {
                    if (rowstd[y] < best) {
                        best = rowstd[y];
                        cut = y;
                    }
                }
                panels[0].second = cut;
                panels[1].first = cut + 1;
            }
        }
        } // if (panels.empty())
    }

    const int a0 = panels[0].first, a1 = panels[0].second;
    const int b0 = panels[1].first, b1 = panels[1].second;

    std::vector<double> colstd(W, 0.0);
    for (int x = 0; x < W; ++x) {
        double best = 0.0;
        for (int which = 0; which < 2; ++which) {
            int r0 = which == 0 ? a0 : b0;
            int r1 = which == 0 ? a1 : b1;
            double sum[3] = {0, 0, 0};
            double sq[3] = {0, 0, 0};
            int n = 0;
            for (int y = r0; y <= r1; y += 4) {
                const cv::Vec3b& p = img.at<cv::Vec3b>(y, x);
                for (int c = 0; c < 3; ++c) {
                    double v = p[c];
                    sum[c] += v;
                    sq[c] += v * v;
                }
                ++n;
            }
            double avgstd = 0.0;
            if (n > 0) {
                for (int c = 0; c < 3; ++c) {
                    double mean = sum[c] / n;
                    double var = sq[c] / n - mean * mean;
                    avgstd += std::sqrt(std::max(0.0, var));
                }
                avgstd /= 3.0;
            }
            best = std::max(best, avgstd);
        }
        colstd[x] = best;
    }
    int x0 = -1, x1 = -1;
    for (int x = 0; x < W; ++x) {
        if (colstd[x] > 25.0) {
            if (x0 < 0) x0 = x;
            x1 = x;
        }
    }
    if (x0 < 0) {
        err = "未找到画面列范围";
        return false;
    }
    out.a = PanelRect{a0, a1, x0, x1};
    out.b = PanelRect{b0, b1, x0, x1};
    return true;
}

// ---------------- 2. alignment ----------------

struct Translation {
    int dx = 0, dy = 0;
};

static Translation estimateTranslation(const cv::Mat& A, const cv::Mat& B) {
    cv::Mat gA = grayOf(A), gB = grayOf(B);
    const int h = std::min(gA.rows, gB.rows);   // 两幅画面偶尔差 1~2px，先裁到公共尺寸
    const int w = std::min(gA.cols, gB.cols);
    if (gA.rows != h || gA.cols != w) gA = gA(cv::Rect(0, 0, w, h));
    if (gB.rows != h || gB.cols != w) gB = gB(cv::Rect(0, 0, w, h));
    int base_dx = 0, base_dy = 0;

    try {
        cv::Mat fA, fB;
        gA.convertTo(fA, CV_32F);
        gB.convertTo(fB, CV_32F);
        double resp = 0.0;
        cv::Point2d shift = cv::phaseCorrelate(fA, fB, cv::noArray(), &resp);
        if (std::isfinite(shift.x) && std::isfinite(shift.y) && resp >= 0.2) {
            base_dx = roundInt(shift.x);
            base_dy = roundInt(shift.y);
        }
    } catch (...) {
        base_dx = base_dy = 0;
    }

    const int pw = 160, ph = 120;
    std::vector<int> offx, offy;
    const double fx[3] = {0.22, 0.50, 0.76};
    const double fy[3] = {0.25, 0.52, 0.78};
    for (int k = 0; k < 3; ++k) {
        int x = static_cast<int>(fx[k] * (w - pw));
        int y = static_cast<int>(fy[k] * (h - ph));
        if (x < 0 || y < 0 || x + pw > w || y + ph > h) continue;
        cv::Mat tpl = gA(cv::Rect(x, y, pw, ph));
        int ex = x + base_dx, ey = y + base_dy;
        int sx0 = ex - 3, sy0 = ey - 3;
        int sx1 = ex + pw + 3, sy1 = ey + ph + 3;
        if (sx0 < 0 || sy0 < 0 || sx1 > w || sy1 > h) continue;
        cv::Mat res;
        cv::matchTemplate(gB(cv::Rect(sx0, sy0, sx1 - sx0, sy1 - sy0)), tpl, res,
                          cv::TM_CCOEFF_NORMED);
        double mx = 0.0;
        cv::Point loc;
        cv::minMaxLoc(res, nullptr, &mx, nullptr, &loc);
        if (mx > 0.90) {
            offx.push_back(sx0 + loc.x - x);
            offy.push_back(sy0 + loc.y - y);
        }
    }
    if (offx.empty()) return {base_dx, base_dy};
    std::vector<double> vx(offx.begin(), offx.end()), vy(offy.begin(), offy.end());
    return {roundInt(medianOf(vx)), roundInt(medianOf(vy))};
}

struct CommonRegion {
    cv::Mat A, B;
    int ax0 = 0, ay0 = 0, bx0 = 0, by0 = 0;
};

static CommonRegion commonRegion(const cv::Mat& A, const cv::Mat& B, int dx, int dy) {
    CommonRegion c;
    int ay0 = std::max(0, -dy), by0 = std::max(0, dy);
    int ax0 = std::max(0, -dx), bx0 = std::max(0, dx);
    int h = std::min(A.rows - ay0, B.rows - by0);
    int w = std::min(A.cols - ax0, B.cols - bx0);
    c.ax0 = ax0; c.ay0 = ay0; c.bx0 = bx0; c.by0 = by0;
    if (h > 0 && w > 0) {
        c.A = A(cv::Rect(ax0, ay0, w, h));
        c.B = B(cv::Rect(bx0, by0, w, h));
    }
    return c;
}

static double alignQuality(const cv::Mat& Aa, const cv::Mat& Ba,
                           const cv::Mat* valid = nullptr) {
    cv::Mat ga, gb;
    blur3(grayOf(Aa), ga);
    blur3(grayOf(Ba), gb);
    cv::Mat ia, ib;
    ga.convertTo(ia, CV_16S);
    gb.convertTo(ib, CV_16S);
    cv::Mat d;
    cv::absdiff(ia, ib, d);
    const int h = d.rows, w = d.cols;
    int y0 = 8, y1 = h - 20;
    int x0 = 4, x1 = w - 4;
    if (y1 <= y0 || x1 <= x0) return 1.0;
    if (valid != nullptr && !valid->empty() && valid->rows == h && valid->cols == w) {
        long long bad = 0, total = 0;
        for (int y = y0; y < y1; ++y) {
            const int16_t* row = d.ptr<int16_t>(y);
            const uchar* vr = valid->ptr<uchar>(y);
            for (int x = x0; x < x1; ++x) {
                if (!vr[x]) continue;
                if (row[x] > 30) ++bad;
                ++total;
            }
        }
        return total > 0 ? static_cast<double>(bad) / static_cast<double>(total) : 1.0;
    }
    long long bad = 0, total = 0;
    for (int y = y0; y < y1; ++y) {
        const int16_t* row = d.ptr<int16_t>(y);
        for (int x = x0; x < x1; ++x) {
            if (row[x] > 30) ++bad;
            ++total;
        }
    }
    return total > 0 ? static_cast<double>(bad) / static_cast<double>(total) : 1.0;
}

static cv::Mat erodeValid(const cv::Mat& valid, int k) {
    cv::Mat out;
    cv::erode(valid, out, rectKernel(k));
    return out;
}

struct AlignResult {
    bool ok = false;
    cv::Mat Bw;
    cv::Mat valid; // CV_8U 0/255, same size as Bw
    std::string info;
};

static AlignResult featureHomography(const cv::Mat& B, const cv::Mat& A) {
    AlignResult r;
    cv::Mat gA = grayOf(A), gB = grayOf(B);
    std::vector<cv::KeyPoint> kA, kB;
    cv::Mat dA, dB;
    try {
        cv::Ptr<cv::SIFT> det = cv::SIFT::create(800);
        det->detectAndCompute(gA, cv::noArray(), kA, dA);
        det->detectAndCompute(gB, cv::noArray(), kB, dB);
    } catch (...) {
        return r;
    }
    if (dA.empty() || dB.empty() || kA.size() < 20 || kB.size() < 20) return r;

    cv::BFMatcher bf(cv::NORM_L2, true);
    std::vector<cv::DMatch> ms;
    bf.match(dB, dA, ms);
    std::sort(ms.begin(), ms.end(), [](const cv::DMatch& x, const cv::DMatch& y) {
        return x.distance < y.distance;
    });
    if (ms.size() > 400) ms.resize(400);
    if (ms.size() < 15) return r;

    std::vector<cv::Point2f> src, dst;
    src.reserve(ms.size());
    dst.reserve(ms.size());
    for (const auto& m : ms) {
        src.push_back(kB[m.queryIdx].pt);
        dst.push_back(kA[m.trainIdx].pt);
    }
    cv::Mat Hm, inl;
    Hm = cv::findHomography(src, dst, cv::RANSAC, 3.0, inl);
    if (Hm.empty() || inl.empty() || cv::countNonZero(inl) < 10) return r;

    const int hb = B.rows, wb = B.cols;
    const int ha = A.rows, wa = A.cols;
    std::vector<cv::Point2f> corners = {
        cv::Point2f(0, 0), cv::Point2f((float)wb, 0),
        cv::Point2f((float)wb, (float)hb), cv::Point2f(0, (float)hb)
    };
    std::vector<cv::Point2f> tc;
    cv::perspectiveTransform(corners, tc, Hm);
    double area_ratio = std::abs(cv::contourArea(tc)) / static_cast<double>(wb * hb);
    if (!(area_ratio > 0.25 && area_ratio < 4.0)) return r;

    cv::warpPerspective(B, r.Bw, Hm, cv::Size(wa, ha), cv::INTER_LINEAR);
    cv::Mat full = cv::Mat::ones(cv::Size(wb, hb), CV_8UC1) * 255;
    cv::Mat valid;
    cv::warpPerspective(full, valid, Hm, cv::Size(wa, ha), cv::INTER_NEAREST);
    valid = erodeValid(valid, 9);
    if (cv::countNonZero(valid) < 0.4 * double(wa) * double(ha)) return r;

    std::ostringstream os;
    os << "{\"inliers\":" << cv::countNonZero(inl)
       << ",\"matches\":" << ms.size()
       << ",\"area_ratio\":" << area_ratio << "}";
    r.valid = valid;
    r.info = os.str();
    r.ok = true;
    return r;
}

static AlignResult eccAffine(const cv::Mat& B, const cv::Mat& A) {
    AlignResult r;
    cv::Mat gA8 = grayOf(A), gB8 = grayOf(B);
    cv::Mat gA, gB;
    gA8.convertTo(gA, CV_32F, 1.0 / 255.0);
    gB8.convertTo(gB, CV_32F, 1.0 / 255.0);
    double shx = 0.0, shy = 0.0;
    try {
        cv::Point2d shift = cv::phaseCorrelate(gA, gB);
        shx = shift.x;
        shy = shift.y;
    } catch (...) {
        shx = shy = 0.0;
    }
    cv::Mat warp = cv::Mat::zeros(2, 3, CV_32F);
    warp.at<float>(0, 0) = 1.f;
    warp.at<float>(0, 2) = (float)shx;
    warp.at<float>(1, 1) = 1.f;
    warp.at<float>(1, 2) = (float)shy;
    cv::TermCriteria crit(cv::TermCriteria::EPS | cv::TermCriteria::COUNT, 200, 1e-5);
    double cc = 0.0;
    try {
        cc = cv::findTransformECC(gA, gB, warp, cv::MOTION_AFFINE, crit);
    } catch (...) {
        return r;
    }
    if (cc < 0.6) return r;
    const int ha = gA.rows, wa = gA.cols;
    cv::warpAffine(B, r.Bw, warp, cv::Size(wa, ha),
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP);
    cv::Mat full = cv::Mat::ones(gB.size(), CV_8UC1) * 255;
    cv::Mat valid;
    cv::warpAffine(full, valid, warp, cv::Size(wa, ha),
                   cv::INTER_NEAREST | cv::WARP_INVERSE_MAP);
    valid = erodeValid(valid, 9);
    if (cv::countNonZero(valid) < 0.4 * double(wa) * double(ha)) return r;

    std::ostringstream os;
    os << "{\"ecc\":" << cc << "}";
    r.valid = valid;
    r.info = os.str();
    r.ok = true;
    return r;
}

struct Alignment {
    cv::Mat A, B;          // aligned panels, same size
    int posAx = 0, posAy = 0;
    int posBx = 0, posBy = 0;
    std::string method;
    std::string info;
    bool hasValid = false;
    cv::Mat valid;         // CV_8U 0/255, only when hasValid
};

static Alignment alignPanels(const cv::Mat& A, const cv::Mat& B) {
    Alignment al;
    Translation t = estimateTranslation(A, B);
    CommonRegion cr = commonRegion(A, B, t.dx, t.dy);
    double frac = 1.0;
    if (!cr.A.empty() && !cr.B.empty()) frac = alignQuality(cr.A, cr.B);

    auto useShift = [&]() {
        al.A = cr.A; al.B = cr.B;
        al.posAx = cr.ax0; al.posAy = cr.ay0;
        al.posBx = cr.bx0; al.posBy = cr.by0;
        al.method = "shift";
        std::ostringstream os;
        os << "{\"dx\":" << t.dx << ",\"dy\":" << t.dy << ",\"frac\":" << frac << "}";
        al.info = os.str();
        al.hasValid = false;
    };

    if (frac < P::SHIFT_TRY_FRAC) {
        useShift();
        return al;
    }

    AlignResult hr = featureHomography(B, A);
    if (hr.ok) {
        double fracH = alignQuality(A, hr.Bw, &hr.valid);
        // 残差本来就不大时，只有单应性确实把残差压到平移的 HOMOG_IMPROVE 倍以下才改用
        if (frac < P::SHIFT_OK_FRAC && fracH > frac * P::HOMOG_IMPROVE) {
            useShift();
            return al;
        }
        al.A = A; al.B = hr.Bw;
        al.posAx = al.posAy = al.posBx = al.posBy = 0;
        al.method = "homography";
        al.hasValid = true;
        al.valid = hr.valid;
        std::ostringstream os;
        os << "{\"shift_frac\":" << frac << ",\"homog_frac\":" << fracH
           << ",\"homography\":" << hr.info << "}";
        al.info = os.str();
        return al;
    }

    if (frac < P::SHIFT_OK_FRAC) {
        useShift();
        return al;
    }

    AlignResult er = eccAffine(B, A);
    if (er.ok) {
        al.A = A; al.B = er.Bw;
        al.posAx = al.posAy = al.posBx = al.posBy = 0;
        al.method = "affine";
        al.hasValid = true;
        al.valid = er.valid;
        std::ostringstream os;
        os << "{\"shift_frac\":" << frac << ",\"affine\":" << er.info << "}";
        al.info = os.str();
        return al;
    }

    useShift();
    return al;
}

// ---------------- 3. overlay & dE ----------------

struct Ring {
    double cx = 0.0, cy = 0.0, r = 0.0;
};

struct RingCover {
    double gf = 0.0, cf = 0.0;
    int vis = 0;
};

struct RingCand {
    double s = 0.0, cx = 0.0, cy = 0.0, rad = 0.0;
};

struct RingScored {
    double cx = 0.0, cy = 0.0, rad = 0.0, s = 0.0, gf = 0.0, cf = 0.0;
};

struct RingTables {
    double cs[72];
    double sn[72];
    RingTables() {
        for (int k = 0; k < 72; ++k) {
            double a = 2.0 * CV_PI * k / 72.0;
            cs[k] = std::cos(a);
            sn[k] = std::sin(a);
        }
    }
};

static const RingTables& ringTables() {
    static const RingTables t;
    return t;
}

static const double kRingDr[5] = {-3.0, -1.0, 0.0, 1.0, 3.0};

// 原画绿圈像素特征：白芯（亮且偏白）/ 绿晕（高饱和亮绿）
// paleMode=true 时额外认浅底场景的半透明淡黄绿描边（仅严格模式明显漏圈时兜底启用）
static void ringMasks(const cv::Mat& panel, cv::Mat& core, cv::Mat& glow, bool paleMode = false) {
    const int h = panel.rows, w = panel.cols;
    core = cv::Mat::zeros(h, w, CV_8UC1);
    glow = cv::Mat::zeros(h, w, CV_8UC1);
    for (int y = 0; y < h; ++y) {
        const cv::Vec3b* row = panel.ptr<cv::Vec3b>(y);
        uchar* cr = core.ptr<uchar>(y);
        uchar* gr = glow.ptr<uchar>(y);
        for (int x = 0; x < w; ++x) {
            const int b = row[x][0], g = row[x][1], r = row[x][2];
            const int mn_rb = std::min(r, b);
            const bool oldCore = (g >= P::RING_CORE_G && r >= P::RING_CORE_R &&
                                  b >= P::RING_CORE_B && (g - mn_rb) <= P::RING_CORE_CHROMA);
            // 浅底画面上的绿圈是半透明淡黄绿描边（白芯被背景染色）：亮且偏黄绿，不再要求近白/高蓝
            const bool pale = paleMode && (g >= 205 && r >= 150 && b >= 100 &&
                               (g - std::max(r, b)) >= 8);
            if (oldCore || pale) cr[x] = 1;
            if (((g - std::max(r, b)) >= P::RING_GLOW_E && g >= P::RING_GLOW_G) || pale) {
                gr[x] = 1;
            }
        }
    }
}

static const cv::Mat& ringTemplate(int r) {
    static std::map<int, cv::Mat> tpls;
    auto it = tpls.find(r);
    if (it != tpls.end()) return it->second;
    const int R = 2 * r + 11;
    cv::Mat tpl = cv::Mat::zeros(R, R, CV_32F);
    cv::circle(tpl, cv::Point(R / 2, R / 2), r, cv::Scalar(1.0), 2);
    cv::GaussianBlur(tpl, tpl, cv::Size(3, 3), 0.8);
    auto res = tpls.emplace(r, std::move(tpl));
    return res.first->second;
}

static RingCover ringCover(const cv::Mat& core, const cv::Mat& glow,
                           double cx, double cy, double rad) {
    const int h = core.rows, w = core.cols;
    const RingTables& tb = ringTables();
    int vis = 0, gc = 0, cc = 0;
    for (int k = 0; k < 72; ++k) {
        bool hit = false, og = false, oc = false;
        for (int di = 0; di < 5; ++di) {
            const double rr = rad + kRingDr[di];
            const int x = static_cast<int>(std::nearbyint(cx + rr * tb.cs[k]));
            const int y = static_cast<int>(std::nearbyint(cy + rr * tb.sn[k]));
            if (x >= 0 && x < w && y >= 0 && y < h) {
                hit = true;
                if (glow.at<uchar>(y, x)) og = true;
                if (core.at<uchar>(y, x)) oc = true;
            }
        }
        if (hit) {
            ++vis;
            if (og) ++gc;
            if (oc) ++cc;
        }
    }
    RingCover cv;
    cv.vis = vis;
    if (vis > 0) {
        cv.gf = double(gc) / double(vis);
        cv.cf = double(cc) / double(vis);
    }
    return cv;
}

// 圆环径向带内的绿晕覆盖率（按画面内可见角度统计）：真圈是绿色实心带，沿径向带取样可区分浅色墙/白边假圆
static double ringBandGlow(const cv::Mat& glow, double cx, double cy, double rad) {
    const int h = glow.rows, w = glow.cols;
    const RingTables& tb = ringTables();
    int vis = 0, hit = 0;
    for (int k = 0; k < 72; ++k) {
        bool anyIn = false, anyGlow = false;
        for (int di = 0; di < 7; ++di) {
            const double off = -0.25 * rad + (0.55 * rad) * (double(di) / 6.0);
            const double rr = rad + off;
            const int x = static_cast<int>(std::nearbyint(cx + rr * tb.cs[k]));
            const int y = static_cast<int>(std::nearbyint(cy + rr * tb.sn[k]));
            if (x >= 0 && x < w && y >= 0 && y < h) {
                anyIn = true;
                if (glow.at<uchar>(y, x)) anyGlow = true;
            }
        }
        if (anyIn) {
            ++vis;
            if (anyGlow) ++hit;
        }
    }
    return vis > 0 ? double(hit) / double(vis) : 0.0;
}

// 圆环径向带（外缘向内 28% 到略超出外缘）内白芯像素的可见角度覆盖率
static double ringBandCore(const cv::Mat& core, double cx, double cy, double rad) {
    const int h = core.rows, w = core.cols;
    const RingTables& tb = ringTables();
    int vis = 0, hit = 0;
    for (int k = 0; k < 72; ++k) {
        bool anyIn = false, anyCore = false;
        for (int di = 0; di < 7; ++di) {
            const double off = -0.28 * rad + (0.34 * rad) * (double(di) / 6.0);
            const double rr = rad + off;
            const int x = static_cast<int>(std::nearbyint(cx + rr * tb.cs[k]));
            const int y = static_cast<int>(std::nearbyint(cy + rr * tb.sn[k]));
            if (x >= 0 && x < w && y >= 0 && y < h) {
                anyIn = true;
                if (core.at<uchar>(y, x)) anyCore = true;
            }
        }
        if (anyIn) {
            ++vis;
            if (anyCore) ++hit;
        }
    }
    return vis > 0 ? double(hit) / double(vis) : 0.0;
}

// 把模板匹配到的白芯半径扩展到整个圆环外缘（绿色带外边界 + 抗锯齿余量）
static double ringOuterRadius(const cv::Mat& core, const cv::Mat& glow,
                              double cx, double cy, double rad0) {
    const int h = glow.rows, w = glow.cols;
    const int rmin = std::max(8, roundInt(rad0 * 0.55));
    const int rmax = std::min(std::max(w, h), roundInt(rad0 * 1.65) + 12);
    if (rmax <= rmin) return rad0;
    std::vector<double> gfs;
    std::vector<int> viss;
    gfs.reserve(rmax - rmin + 1);
    viss.reserve(rmax - rmin + 1);
    double peak = 0.0;
    for (int r = rmin; r <= rmax; ++r) {
        RingCover cv = ringCover(core, glow, cx, cy, r);
        gfs.push_back(cv.gf);
        viss.push_back(cv.vis);
        peak = std::max(peak, cv.gf);
    }
    const double thr = std::max(0.15, 0.55 * peak);
    std::vector<std::pair<int, int>> runs;
    int s = -1;
    for (int i = 0; i <= rmax - rmin; ++i) {
        const int r = rmin + i;
        const bool ok = (gfs[i] >= thr && viss[i] >= int(0.4 * 72));
        if (ok && s < 0) s = r;
        if (!ok && s >= 0) { runs.emplace_back(s, r - 1); s = -1; }
    }
    if (s >= 0) runs.emplace_back(s, rmax);
    if (runs.empty()) return rad0;
    auto dist = [&](const std::pair<int, int>& run) {
        if (run.first <= rad0 && rad0 <= run.second) return 0.0;
        return std::min(std::fabs(run.first - rad0), std::fabs(run.second - rad0));
    };
    const auto best = *std::min_element(runs.begin(), runs.end(),
        [&](const std::pair<int, int>& a, const std::pair<int, int>& b) { return dist(a) < dist(b); });
    const int margin = std::max(3, roundInt(0.04 * rad0));
    return double(best.second + margin);
}

static void drawRingBand(cv::Mat& mask, double cx, double cy, double radOuter) {
    const int thick = std::max(8, roundInt(0.26 * radOuter));
    const cv::Point c(roundInt(cx), roundInt(cy));
    const int rMid = std::max(1, roundInt(radOuter - 0.5 * thick));
    cv::circle(mask, c, rMid, cv::Scalar(255), thick);
}

// 几何识别原画绿色描边圈：白芯圆环模板匹配 + 圆周白芯/绿晕覆盖率验证，
// 与自然同色背景（亮绿天空/草叶/衣服）及纯白 App 标注圈区分。
static std::vector<Ring> overlayRings(const cv::Mat& panel, double sc = P::RING_SCALE, bool paleMode = false) {
    std::vector<Ring> out;
    const int h = panel.rows, w = panel.cols;
    if (w < 16 || h < 16) return out;
    cv::Mat core, glow;
    ringMasks(panel, core, glow, paleMode);
    const double g = geomOf(w);
    int rLo = std::max(8, roundInt(P::RING_R_MIN * g * sc));
    int rHi = std::max(rLo + 1, roundInt(P::RING_R_MAX * g * sc));
    const int pad = roundInt((P::RING_R_MAX + P::RING_PAD_EXTRA) * g * sc);
    cv::Mat coreF;
    core.convertTo(coreF, CV_32F);
    cv::Mat cs;
    cv::resize(coreF, cs, cv::Size(), sc, sc, cv::INTER_AREA);
    cv::Mat csp;
    cv::copyMakeBorder(cs, csp, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(0));

    std::vector<RingCand> cands;
    const cv::Mat ones5 = cv::Mat::ones(5, 5, CV_8UC1);
    for (int r = rLo; r <= rHi; ++r) {
        const cv::Mat& tpl = ringTemplate(r);
        if (tpl.rows > csp.rows || tpl.cols > csp.cols) continue;
        cv::Mat res;
        cv::matchTemplate(csp, tpl, res, cv::TM_CCORR_NORMED);
        // 只取局部峰值，避免阈值上方整片平台/光晕像素都进候选
        cv::Mat locMax;
        cv::dilate(res, locMax, ones5);
        const int off = tpl.rows / 2;
        for (int y = 0; y < res.rows; ++y) {
            const float* rrow = res.ptr<float>(y);
            const float* lrow = locMax.ptr<float>(y);
            for (int x = 0; x < res.cols; ++x) {
                const float s = rrow[x];
                if (s >= P::RING_CAND_MIN && s >= lrow[x] - 1e-6f) {
                    RingCand c;
                    c.s = s;
                    c.cx = (x - pad + off) / sc;
                    c.cy = (y - pad + off) / sc;
                    c.rad = r / sc;
                    cands.push_back(c);
                }
            }
        }
    }
    std::stable_sort(cands.begin(), cands.end(),
                     [](const RingCand& a, const RingCand& b) { return a.s > b.s; });
    const double nms = P::RING_NMS_DIST * g;
    std::vector<RingCand> picked;
    for (const auto& c : cands) {
        if (c.rad < P::RING_R_MIN * g || c.rad > P::RING_R_MAX * g) continue;
        bool suppressed = false;
        for (const auto& p : picked) {
            const double dx = c.cx - p.cx, dy = c.cy - p.cy;
            if (dx * dx + dy * dy < nms * nms && std::fabs(c.rad - p.rad) < 8.0 * g) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) picked.push_back(c);
    }

    std::vector<RingScored> rings;
    for (const auto& c : picked) {
        if (c.s < P::RING_SCORE_MIN) continue;
        const RingCover cv0 = ringCover(core, glow, c.cx, c.cy, c.rad);
        if (cv0.vis < 8 || cv0.cf < 0.40 || cv0.gf < 0.05) continue;
        if (cv0.cf >= P::RING_CORE_FRAC && cv0.gf >= P::RING_GLOW_FRAC) {
            rings.push_back({c.cx, c.cy, c.rad, c.s, cv0.gf, cv0.cf});
            continue;
        }
        // 候选圆心/半径在半分辨率下略有 ±1 像素量化误差：小范围精修，避免阈值边缘抖动
        bool hasBest = false;
        double bestVal = 0.0, bestGf = 0.0, bestCf = 0.0, bestCx = 0.0, bestCy = 0.0, bestRad = 0.0;
        const int offs[3] = {-2, 0, 2};
        for (int ddx : offs) {
            for (int ddy : offs) {
                for (int ddr : offs) {
                    const RingCover cv = ringCover(core, glow, c.cx + ddx, c.cy + ddy, c.rad + ddr);
                    if (cv.vis < 8) continue;
                    const double val = cv.cf + 0.35 * cv.gf;
                    if (!hasBest || val > bestVal) {
                        hasBest = true;
                        bestVal = val; bestGf = cv.gf; bestCf = cv.cf;
                        bestCx = c.cx + ddx; bestCy = c.cy + ddy; bestRad = c.rad + ddr;
                    }
                }
            }
        }
        if (!hasBest) continue;
        if (bestCf >= P::RING_CORE_FRAC && bestGf >= P::RING_GLOW_FRAC) {
            rings.push_back({bestCx, bestCy, bestRad, c.s, bestGf, bestCf});
        }
    }
    // 同心/邻近候选优先保留真实圈（白芯 + 整条径向绿晕带覆盖率更高的外圈）
    std::stable_sort(rings.begin(), rings.end(), [&](const RingScored& a, const RingScored& b) {
        const double sa = a.cf + 0.8 * ringBandGlow(glow, a.cx, a.cy, a.rad);
        const double sb = b.cf + 0.8 * ringBandGlow(glow, b.cx, b.cy, b.rad);
        return sa > sb;
    });
    const double mdist = P::RING_MERGE_DIST * g;
    std::vector<Ring> finalRings;
    for (const auto& t : rings) {
        bool merged = false;
        for (const auto& f : finalRings) {
            const double dx = t.cx - f.cx, dy = t.cy - f.cy;
            if (dx * dx + dy * dy < mdist * mdist) {
                merged = true;
                break;
            }
        }
        if (!merged) {
            const double radOuter = ringOuterRadius(core, glow, t.cx, t.cy, t.rad);
            finalRings.push_back({t.cx, t.cy, radOuter});
        }
    }
    out.swap(finalRings);
    return out;
}

// 画面已有的粗红提示圈（如游戏“提示”在上下两幅图上画的红环）。
// 不是已找出绿圈（顶部 ✓ 不计数），但新红圈不能再画进它里面，否则视觉上仍是圈套圈。
// 用亮红连通域 + 环形几何验证，不用 HoughCircles（避免明显拖慢单张检测）。
static std::vector<Ring> redHintRings(const cv::Mat& panel) {
    std::vector<Ring> out;
    const int H = panel.rows, W = panel.cols;
    if (H < 16 || W < 16) return out;
    const double g = geomOf(W);
    cv::Mat red8 = cv::Mat::zeros(H, W, CV_8UC1);
    int nRed = 0;
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* p = panel.ptr<cv::Vec3b>(y);
        uchar* r = red8.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            const int B = p[x][0], G = p[x][1], R = p[x][2];
            if (R >= 190 && (R - G) >= 110 && (R - B) >= 95 && G <= 90 && B <= 105) {
                r[x] = 255;
                ++nRed;
            }
        }
    }
    if (nRed < 60) return out;
    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(red8, labels, stats, centroids, 8, CV_32S);
    const int minArea = std::max(60, roundInt(300.0 * g * g));
    const int angBins = 72;
    struct Cand { double x, y, r, cov; };
    std::vector<Cand> cand;
    for (int i = 1; i < n; ++i) {
        const int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < minArea) continue;
        const int x = stats.at<int>(i, cv::CC_STAT_LEFT);
        const int y = stats.at<int>(i, cv::CC_STAT_TOP);
        const int w = stats.at<int>(i, cv::CC_STAT_WIDTH);
        const int h = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        if (std::min(w, h) < 2.0 * P::RING_R_MIN * g * 0.7 ||
            std::max(w, h) > 2.0 * P::RING_R_MAX * g * 1.3) continue;
        const double aspect = double(w) / double(std::max(1, h));
        if (aspect < 0.65 || aspect > 1.55) continue;
        const double fill = double(area) / double(std::max(1, w * h));
        if (fill < 0.12 || fill > 0.55) continue;
        const double cx = double(x) + 0.5 * double(w);
        const double cy = double(y) + 0.5 * double(h);
        std::vector<double> rads;
        rads.reserve(area);
        double sumR = 0.0;
        std::vector<uchar> angHit(angBins, 0);
        for (int yy = y; yy < y + h; ++yy) {
            const int* lp = labels.ptr<int>(yy);
            for (int xx = x; xx < x + w; ++xx) {
                if (lp[xx] != i) continue;
                const double dx = double(xx) + 0.5 - cx;
                const double dy = double(yy) + 0.5 - cy;
                const double rr = std::hypot(dx, dy);
                rads.push_back(rr);
                sumR += rr;
                int bin = int((std::atan2(dy, dx) + CV_PI) / (2.0 * CV_PI) * angBins) % angBins;
                if (bin < 0) bin += angBins;
                angHit[bin] = 1;
            }
        }
        if (rads.empty()) continue;
        const double rmean = sumR / double(rads.size());
        if (rmean < P::RING_R_MIN * g * 0.9 || rmean > P::RING_R_MAX * g * 1.1) continue;
        std::sort(rads.begin(), rads.end());
        auto pct = [&](double q) {
            const double idx = q * double(rads.size() - 1);
            const size_t i0 = size_t(idx), i1 = std::min(rads.size() - 1, i0 + 1);
            return rads[i0] + (rads[i1] - rads[i0]) * (idx - double(i0));
        };
        const double rspan = pct(0.95) - pct(0.05);
        if (rspan < 8.0 * g || rspan > 0.45 * rmean) continue;
        int covN = 0;
        for (uchar v : angHit) covN += v ? 1 : 0;
        const double cov = double(covN) / double(angBins);
        if (cov < 0.88) continue;
        // 圆心内部不能是实心红填充（圆环里允许有少量红领带等红色物体）
        const double ir = rmean * 0.55;
        const int x0 = std::max(0, int(std::floor(cx - ir)));
        const int x1 = std::min(W - 1, int(std::ceil(cx + ir)));
        const int y0 = std::max(0, int(std::floor(cy - ir)));
        const int y1 = std::min(H - 1, int(std::ceil(cy + ir)));
        int nIn = 0, nInRed = 0;
        for (int yy = y0; yy <= y1; ++yy) {
            const uchar* rr = red8.ptr<uchar>(yy);
            for (int xx = x0; xx <= x1; ++xx) {
                const double dx = double(xx) + 0.5 - cx;
                const double dy = double(yy) + 0.5 - cy;
                if (dx * dx + dy * dy <= ir * ir) {
                    ++nIn;
                    if (rr[xx]) ++nInRed;
                }
            }
        }
        if (nIn < 80 || double(nInRed) / double(nIn) > 0.35) continue;
        cand.push_back({cx, cy, pct(0.98) * 1.03, cov});
    }
    std::stable_sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
        return a.cov > b.cov;
    });
    for (const auto& o : cand) {
        bool dup = false;
        for (const auto& p : out) {
            const double dx = o.x - p.cx, dy = o.y - p.cy;
            const double lim = 0.4 * std::max(o.r, p.r);
            if (dx * dx + dy * dy < lim * lim) { dup = true; break; }
        }
        if (!dup) out.push_back({o.x, o.y, o.r});
    }
    return out;
}

static std::vector<Ring> mergeRingLists(const std::vector<Ring>& base,
                                        const std::vector<Ring>& extra, double g) {
    std::vector<Ring> out = base;
    const double md = P::RING_MERGE_DIST * g;
    for (const auto& r : extra) {
        bool dup = false;
        for (const auto& f : out) {
            const double dx = r.cx - f.cx, dy = r.cy - f.cy;
            if (dx * dx + dy * dy < md * md && std::fabs(r.r - f.r) < 14.0 * g) {
                dup = true;
                break;
            }
        }
        if (!dup) out.push_back(r);
    }
    return out;
}

// 按白芯圆环模板匹配质量 × 圆周半径给环检测结果排序，并选出互不重叠的真圈。
// 找茬绿圈是完整粗圆环：真圈模板响应高且半径大，背景白边/卷轴/衣纹上的碎片假圆响应低或偏小；
// 同一真圈派生的错位/内嵌/相邻假圈与它重叠，按“圆圈不允许重叠/套圈”剔除。
// 仅按径向绿晕覆盖率排序会让浅色卷轴/地面上的假圆压过粉底/紫底上的真圈，漏真圈后圈内差异会被画红圈成套中套。
static std::vector<Ring> rankRings(const cv::Mat& panel, const std::vector<Ring>& rings,
                                   bool paleMode = false) {
    if (rings.empty()) return {};
    const int H = panel.rows, W = panel.cols;
    cv::Mat core, glow;
    ringMasks(panel, core, glow, paleMode);
    const double sc = P::RING_SCALE;
    const double g = geomOf(W);
    cv::Mat coreF;
    core.convertTo(coreF, CV_32F);
    cv::Mat cs;
    cv::resize(coreF, cs, cv::Size(), sc, sc, cv::INTER_AREA);
    const int pad0 = roundInt((P::RING_R_MAX + P::RING_PAD_EXTRA) * g * sc) + 16;
    cv::Mat csp;
    cv::copyMakeBorder(cs, csp, pad0, pad0, pad0, pad0, cv::BORDER_CONSTANT, cv::Scalar(0));
    auto tplScore = [&](double cx, double cy, double rad) {
        double best = 0.0;
        const int x = roundInt(cx * sc) + pad0;
        const int y = roundInt(cy * sc) + pad0;
        const int rHi = roundInt(rad * sc) + 2;
        const int rLo = std::max(8, roundInt(rad * sc) - 8);
        for (int rs = rLo; rs <= rHi; ++rs) {
            const cv::Mat& tpl = ringTemplate(rs);
            const int R = tpl.rows;
            const int half = R / 2 + 4;
            const int x0 = x - half, y0 = y - half, x1 = x + half + 1, y1 = y + half + 1;
            if (x0 < 0 || y0 < 0 || x1 > csp.cols || y1 > csp.rows) continue;
            cv::Mat roi = csp(cv::Rect(x0, y0, x1 - x0, y1 - y0));
            cv::Mat res;
            cv::matchTemplate(roi, tpl, res, cv::TM_CCORR_NORMED);
            if (res.rows < 3 || res.cols < 3) continue;
            const int cyi = res.rows / 2, cxi = res.cols / 2;
            for (int dy = -1; dy <= 1; ++dy) {
                const float* row = res.ptr<float>(cyi + dy);
                for (int dx = -1; dx <= 1; ++dx) best = std::max(best, double(row[cxi + dx]));
            }
        }
        return best;
    };
    struct ScoredRing { double key; int vis; double s; Ring r; };
    std::vector<ScoredRing> scored;
    scored.reserve(rings.size());
    for (const auto& r : rings) {
        if (!(r.cx >= 0.0 && r.cx <= W - 1.0 && r.cy >= 0.0 && r.cy <= H - 1.0)) continue;
        RingCover cv = ringCover(core, glow, r.cx, r.cy, r.r);
        const double s = tplScore(r.cx, r.cy, r.r);
        scored.push_back({ s * r.r, cv.vis, s, r });
    }
    std::stable_sort(scored.begin(), scored.end(), [](const ScoredRing& a, const ScoredRing& b) {
        if (a.key != b.key) return a.key > b.key;
        return a.vis > b.vis;
    });
    std::vector<Ring> out;
    out.reserve(scored.size());
    for (const auto& s : scored) {
        bool suppress = false;
        for (const auto& f : out) {
            const double dx = s.r.cx - f.cx, dy = s.r.cy - f.cy;
            const double lim = 0.95 * (s.r.r + f.r);
            if (dx * dx + dy * dy < lim * lim) { suppress = true; break; }
        }
        if (!suppress) out.push_back(s.r);
    }
    return out;
}

// 边界残缺环恢复：被面板边界裁切的绿圈模板匹配不完整，从剩余白芯/绿晕弧做连通域 + 最小二乘圆拟合 + 覆盖率验证。
static std::vector<Ring> recoverBorderRings(const cv::Mat& panel, std::vector<Ring> rings,
                                            int target, double g, bool onlyBorder = true, bool paleMode = false) {
    const int H = panel.rows, W = panel.cols;
    if (H < 8 || W < 8 || int(rings.size()) >= target) return rings;
    cv::Mat core, glow;
    ringMasks(panel, core, glow, paleMode);
    const int edgeTol = roundInt(P::BORDER_FIT_TOL * g);
    const int band = roundInt(P::BORDER_BAND * g);
    const int minPx = std::max(8, roundInt(double(P::BORDER_MIN_PX) * g * g));
    const double mdist = P::RING_MERGE_DIST * g;
    for (int iter = 0; iter < std::max(0, target - int(rings.size())); ++iter) {
        cv::Mat dm = cv::Mat::zeros(H, W, CV_8UC1);
        for (const auto& r : rings) {
            drawRingBand(dm, r.cx, r.cy, r.r);
        }
        cv::Mat resid = cv::Mat::zeros(H, W, CV_8UC1);
        for (int y = 0; y < H; ++y) {
            const uchar* cr = core.ptr<uchar>(y);
            const uchar* gr = glow.ptr<uchar>(y);
            const uchar* dr = dm.ptr<uchar>(y);
            uchar* rr = resid.ptr<uchar>(y);
            const bool edgeRow = (y < band || y >= H - band);
            for (int x = 0; x < W; ++x) {
                if (!onlyBorder || edgeRow || x < band || x >= W - band) {
                    if ((cr[x] || gr[x]) && !dr[x]) rr[x] = 1;
                }
            }
        }
        cv::Mat lab, stats, cents;
        int n = cv::connectedComponentsWithStats(resid, lab, stats, cents, 8, CV_32S);
        bool hasBest = false;
        double bestScore = 0.0, bestCx = 0.0, bestCy = 0.0, bestRad = 0.0;
        for (int i = 1; i < n; ++i) {
            int x = stats.at<int>(i, cv::CC_STAT_LEFT);
            int y = stats.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            int area = stats.at<int>(i, cv::CC_STAT_AREA);
            if (area < minPx) continue;
            cv::Rect rect(x, y, bw, bh);
            cv::Mat lsl = lab(rect), csl = core(rect);
            std::vector<cv::Point> allPts, corePts;
            allPts.reserve(area);
            for (int yy = 0; yy < bh; ++yy) {
                const int* lr = lsl.ptr<int>(yy);
                const uchar* cr = csl.ptr<uchar>(yy);
                for (int xx = 0; xx < bw; ++xx) {
                    if (lr[xx] == i) {
                        allPts.emplace_back(x + xx, y + yy);
                        if (cr[xx]) corePts.emplace_back(x + xx, y + yy);
                    }
                }
            }
            const std::vector<cv::Point>& fitPts = corePts.size() >= 8 ? corePts : allPts;
            double cx = 0.0, cy = 0.0, rad = 0.0;
            if (!fitCircleLS(fitPts, cx, cy, rad)) continue;
            if (rad < 28.0 * g || rad > P::RING_R_MAX * g) continue;
            if (!(cx >= -rad * 1.2 && cx <= W + rad * 1.2 &&
                  cy >= -rad * 1.2 && cy <= H + rad * 1.2)) continue;
            int inTol = 0;
            for (const auto& pt : allPts) {
                double d = std::fabs(std::hypot(pt.x - cx, pt.y - cy) - rad);
                if (d <= edgeTol) ++inTol;
            }
            if (double(inTol) / double(allPts.size()) < 0.55) continue;
            RingCover cvr = ringCover(core, glow, cx, cy, rad);
            const double minCore = onlyBorder ? P::RING_CORE_FRAC
                                              : std::max(0.40, P::RING_CORE_FRAC - 0.20);
            if (cvr.vis < 10 || cvr.cf < minCore || cvr.gf < P::RING_GLOW_FRAC) continue;
            bool nearExisting = false;
            for (const auto& f : rings) {
                const double dx = cx - f.cx, dy = cy - f.cy;
                if (dx * dx + dy * dy < mdist * mdist) { nearExisting = true; break; }
            }
            if (nearExisting) continue;
            const double score = cvr.cf + 0.5 * cvr.gf;
            if (!hasBest || score > bestScore) {
                hasBest = true;
                bestScore = score; bestCx = cx; bestCy = cy; bestRad = rad;
            }
        }
        if (hasBest) {
            const double radOuter = ringOuterRadius(core, glow, bestCx, bestCy, bestRad);
            rings.push_back({bestCx, bestCy, radOuter});
        }
        else break;
    }
    return rings;
}

static cv::Mat ringsToRaw(cv::Size size, const std::vector<Ring>& rings, double geom = -1.0) {
    if (rings.empty()) return cv::Mat();
    (void)geom;
    cv::Mat m = cv::Mat::zeros(size, CV_8UC1);
    for (const auto& r : rings) {
        drawRingBand(m, r.cx, r.cy, r.r);
    }
    return m;
}

// 亮绿色覆盖层 → 几何识别出的绿圈描边 mask（未膨胀）；无绿圈返回空 Mat
static cv::Mat overlayRaw(const cv::Mat& panel) {
    return ringsToRaw(panel.size(), overlayRings(panel));
}

// 覆盖层晕边带：原始像素膨胀 OVERLAY_DILATE（按画面宽度归一）
static cv::Mat overlayHalo(const cv::Mat& raw, double geom = -1.0) {
    const double g = geom > 0.0 ? geom : geomOf(raw.cols);
    cv::Mat out;
    cv::dilate(raw, out, ellipseKernel(std::max(3, roundInt(P::OVERLAY_DILATE * g))));
    return out;
}

// 覆盖层原始像素 → 描边 + 被封闭绿圈围住的内部区域（与 spot_diff.py overlay_filled 一致）。
static cv::Mat overlayFilled(const cv::Mat& raw, double geom = -1.0) {
    const double g = geom > 0.0 ? geom : geomOf(raw.cols);
    cv::Mat closed;
    cv::morphologyEx(raw, closed, cv::MORPH_CLOSE,
                     ellipseKernel(std::max(3, roundInt(P::OVERLAY_CLOSE_K * g))));
    cv::Mat cc = closed.clone();
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(cc, contours, hierarchy, cv::RETR_CCOMP, cv::CHAIN_APPROX_SIMPLE);
    cv::Mat out = closed.clone();
    for (size_t i = 0; i < contours.size(); ++i) {
        if (!hierarchy.empty() && hierarchy[i][3] != -1) {
            cv::drawContours(out, contours, static_cast<int>(i), cv::Scalar(255), cv::FILLED);
        }
    }
    return out;
}

static cv::Mat computeDE(const cv::Mat& Aa, const cv::Mat& Ba, const cv::Mat& usable,
                         cv::Mat* vecOut = nullptr) {
    cv::Mat X, Y;
    blur3(Aa, X);
    blur3(Ba, Y);
    cv::Mat La8, Lb8;
    cv::cvtColor(X, La8, cv::COLOR_BGR2Lab);
    cv::cvtColor(Y, Lb8, cv::COLOR_BGR2Lab);
    cv::Mat La, Lb;
    La8.convertTo(La, CV_32FC3);
    Lb8.convertTo(Lb, CV_32FC3);

    const int h = Aa.rows, w = Aa.cols;
    const double g = geomOf(w);
    const int by0 = std::max(1, roundInt(6.0 * g));
    const int by1 = std::max(1, roundInt(18.0 * g));
    const int bx = std::max(1, roundInt(3.0 * g));
    cv::Mat dE(h, w, CV_32FC1, cv::Scalar(0));
    cv::Mat vec;
    if (vecOut) vec = cv::Mat::zeros(h, w, CV_32FC3);
    const float scale = 100.0f / 255.0f;
    for (int y = 0; y < h; ++y) {
        const cv::Vec3f* pa = La.ptr<cv::Vec3f>(y);
        const cv::Vec3f* pb = Lb.ptr<cv::Vec3f>(y);
        const uchar* urow = usable.ptr<uchar>(y);
        float* drow = dE.ptr<float>(y);
        cv::Vec3f* vrow = vecOut ? vec.ptr<cv::Vec3f>(y) : nullptr;
        for (int x = 0; x < w; ++x) {
            float v = 0.0f, dl = 0.0f, da = 0.0f, db = 0.0f;
            if (urow[x] != 0 && y >= by0 && y < h - by1 && x >= bx && x < w - bx) {
                dl = pa[x][0] * scale - pb[x][0] * scale;
                da = pa[x][1] - pb[x][1];
                db = pa[x][2] - pb[x][2];
                v = std::sqrt(dl * dl + da * da + db * db);
            }
            drow[x] = v;
            if (vrow) vrow[x] = cv::Vec3f(dl, da, db);
        }
    }
    if (vecOut) *vecOut = std::move(vec);
    return dE;
}

struct Thresholds {
    double t_hi = P::T_HI_MIN, t_lo = P::T_LO_MIN;
    double med = 0.0, sigma = 0.0;
};

static Thresholds adaptiveThresholds(const cv::Mat& dE, const cv::Mat& usable) {
    Thresholds r;
    std::vector<double> sub;
    sub.reserve((dE.rows / 2 + 1) * (dE.cols / 2 + 1));
    for (int y = 0; y < dE.rows; y += 2) {
        const float* drow = dE.ptr<float>(y);
        const uchar* urow = usable.ptr<uchar>(y);
        for (int x = 0; x < dE.cols; x += 2) {
            if (urow[x] != 0) sub.push_back(drow[x]);
        }
    }
    if (sub.empty()) return r;
    r.med = medianOf(sub);
    std::vector<double> dev;
    dev.reserve(sub.size());
    for (double v : sub) dev.push_back(std::abs(v - r.med));
    double mad = medianOf(dev);
    r.sigma = 1.4826 * mad;
    r.t_hi = std::min(std::max(r.med + P::K_HI * r.sigma, P::T_HI_MIN), P::T_HI_MAX);
    r.t_lo = std::min(std::max(r.med + P::K_LO * r.sigma, P::T_LO_MIN), P::T_LO_MAX);
    r.t_lo = std::min(r.t_lo, r.t_hi * 0.75);
    return r;
}

// ---------------- 4. candidate detection ----------------

static cv::Mat thresholdMask(const cv::Mat& dE, const cv::Mat& usable, double t) {
    cv::Mat m = cv::Mat::zeros(dE.size(), CV_8UC1);
    for (int y = 0; y < dE.rows; ++y) {
        const float* drow = dE.ptr<float>(y);
        const uchar* urow = usable.ptr<uchar>(y);
        uchar* mrow = m.ptr<uchar>(y);
        for (int x = 0; x < dE.cols; ++x) {
            if (urow[x] != 0 && drow[x] > t) mrow[x] = 255;
        }
    }
    return m;
}

static std::vector<Blob> detectCandidates(const cv::Mat& dE, const cv::Mat& usable,
                                          double t_hi, double t_lo, double geom = 1.0) {
    std::vector<Blob> blobs;
    const int H = dE.rows, W = dE.cols;
    const double g = geom;
    const int minBox = ga(P::MIN_BOX_AREA, g);
    const int minRaw = ga(P::MIN_RAW_PX, g);
    const int smallMin = ga(P::SMALL_MIN_PX, g);
    const int openK = gk(P::OPEN_K, g);

    // (a) strong threshold
    cv::Mat m_hi = thresholdMask(dE, usable, t_hi);
    cv::morphologyEx(m_hi, m_hi, cv::MORPH_OPEN, rectKernel(openK));
    cv::Mat md;
    cv::dilate(m_hi, md, ellipseKernel(gk(P::DILATE_K, g)));
    {
        cv::Mat lab, stats, cents;
        int n = cv::connectedComponentsWithStats(md, lab, stats, cents, 8, CV_32S);
        for (int i = 1; i < n; ++i) {
            int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            int barea = stats.at<int>(i, cv::CC_STAT_AREA);
            if (barea < minBox) continue;
            cv::Rect rect(bx, by, bw, bh);
            cv::Mat labSl = lab(rect), mSl = m_hi(rect), dSl = dE(rect);
            int rawpx = 0, minx = W, miny = H, maxx = -1, maxy = -1;
            double peak = 0.0;
            std::vector<cv::Point> pts;
            for (int yy = 0; yy < bh; ++yy) {
                const int* lr = labSl.ptr<int>(yy);
                const uchar* mr = mSl.ptr<uchar>(yy);
                const float* dr = dSl.ptr<float>(yy);
                for (int xx = 0; xx < bw; ++xx) {
                    if (lr[xx] == i) {
                        if (dr[xx] > peak) peak = dr[xx];
                        if (mr[xx] > 0) {
                            ++rawpx;
                            pts.emplace_back(bx + xx, by + yy);
                            if (bx + xx < minx) minx = bx + xx;
                            if (bx + xx > maxx) maxx = bx + xx;
                            if (by + yy < miny) miny = by + yy;
                            if (by + yy > maxy) maxy = by + yy;
                        }
                    }
                }
            }
            if (rawpx < smallMin) continue;
            if (rawpx < minRaw && peak < P::SMALL_PEAK_X * t_hi) continue;
            Blob b;
            b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
            b.rawpx = rawpx; b.peak = peak;
            b.source = rawpx >= minRaw ? "hi" : "small";
            b.pts = std::move(pts);
            blobs.push_back(std::move(b));
        }
    }

    // (b) weak threshold, thick region only
    {
        cv::Mat m_lo = thresholdMask(dE, usable, t_lo);
        cv::morphologyEx(m_lo, m_lo, cv::MORPH_OPEN, rectKernel(openK));
        cv::Mat thick;
        cv::erode(m_lo, thick, ellipseKernel(gk(P::SUBTLE_ERODE, g)));
        cv::Mat lab2, stats2, cents2;
        int n2 = cv::connectedComponentsWithStats(m_lo, lab2, stats2, cents2, 8, CV_32S);
        for (int i = 1; i < n2; ++i) {
            int bx = stats2.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats2.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats2.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats2.at<int>(i, cv::CC_STAT_HEIGHT);
            int barea = stats2.at<int>(i, cv::CC_STAT_AREA);
            if (barea < std::max(minRaw, ga(200, g))) continue;
            cv::Rect rect(bx, by, bw, bh);
            cv::Mat lsl = lab2(rect), mdsl = md(rect), thsl = thick(rect), dsl = dE(rect);
            bool overlaps = false;
            int thickCount = 0, minx = W, miny = H, maxx = -1, maxy = -1;
            double peak = 0.0;
            std::vector<cv::Point> pts;
            for (int yy = 0; yy < bh; ++yy) {
                const int* lr = lsl.ptr<int>(yy);
                const uchar* mdr = mdsl.ptr<uchar>(yy);
                const uchar* thr = thsl.ptr<uchar>(yy);
                const float* dr = dsl.ptr<float>(yy);
                for (int xx = 0; xx < bw; ++xx) {
                    if (lr[xx] != i) continue;
                    if (mdr[xx] > 0) overlaps = true;
                    if (thr[xx] > 0) ++thickCount;
                    if (dr[xx] > peak) peak = dr[xx];
                    pts.emplace_back(bx + xx, by + yy);
                    if (bx + xx < minx) minx = bx + xx;
                    if (bx + xx > maxx) maxx = bx + xx;
                    if (by + yy < miny) miny = by + yy;
                    if (by + yy > maxy) maxy = by + yy;
                }
            }
            if (overlaps) continue;
            if (thickCount < ga(P::SUBTLE_MIN_PX, g)) continue;
            Blob b;
            b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
            b.rawpx = barea; b.peak = peak;
            b.source = "lo";
            b.pts = std::move(pts);
            blobs.push_back(std::move(b));
        }
    }

    // (c) thin line channel
    {
        cv::Mat m_raw = thresholdMask(dE, usable, t_hi);
        cv::Mat mt_d;
        cv::dilate(m_raw, mt_d, ellipseKernel(gk(P::THIN_GAP_K, g)));
        cv::Mat lab3, stats3, cents3;
        int n3 = cv::connectedComponentsWithStats(mt_d, lab3, stats3, cents3, 8, CV_32S);
        for (int i = 1; i < n3; ++i) {
            int bx = stats3.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats3.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats3.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats3.at<int>(i, cv::CC_STAT_HEIGHT);
            cv::Rect rect(bx, by, bw, bh);
            cv::Mat lsl = lab3(rect), mdsl = md(rect), rawsl = m_raw(rect), dsl = dE(rect);
            bool overlaps = false;
            int rawpx = 0;
            double peak = -1.0;
            int bestPy = 0, bestPx = 0;
            std::vector<cv::Point> pts;
            for (int yy = 0; yy < bh; ++yy) {
                const int* lr = lsl.ptr<int>(yy);
                const uchar* mdr = mdsl.ptr<uchar>(yy);
                const uchar* rr = rawsl.ptr<uchar>(yy);
                const float* dr = dsl.ptr<float>(yy);
                for (int xx = 0; xx < bw; ++xx) {
                    if (lr[xx] != i) continue;
                    if (mdr[xx] > 0) overlaps = true;
                    if (rr[xx] > 0) {
                        ++rawpx;
                        pts.emplace_back(bx + xx, by + yy);
                        if (dr[xx] > peak) {
                            peak = dr[xx];
                            bestPy = yy;
                            bestPx = xx;
                        }
                    }
                }
            }
            if (overlaps) continue;
            if (rawpx < ga(P::THIN_MIN_PX, g)) continue;
            if (peak < P::THIN_PEAK_X * t_hi) continue;

            const int pad = roundInt(40.0 * g);
            int sy0 = std::max(0, by - pad), sy1 = std::min(H, by + bh + pad);
            int sx0 = std::max(0, bx - pad), sx1 = std::min(W, bx + bw + pad);
            cv::Mat sub = dE(cv::Rect(sx0, sy0, sx1 - sx0, sy1 - sy0));
            double supportT = std::max(t_lo, P::THIN_SUPPORT_FRAC * t_hi);
            cv::Mat sm = cv::Mat::zeros(sub.size(), CV_8UC1);
            for (int yy = 0; yy < sub.rows; ++yy) {
                const float* sr = sub.ptr<float>(yy);
                uchar* smr = sm.ptr<uchar>(yy);
                for (int xx = 0; xx < sub.cols; ++xx) {
                    if (sr[xx] > supportT) smr[xx] = 255;
                }
            }
            cv::Mat labs, statss, centss;
            cv::connectedComponentsWithStats(sm, labs, statss, centss, 8, CV_32S);
            int gy = by + bestPy - sy0;
            int gx = bx + bestPx - sx0;
            int li = (gy >= 0 && gy < labs.rows && gx >= 0 && gx < labs.cols)
                         ? labs.at<int>(gy, gx) : 0;
            if (li == 0 || statss.at<int>(li, cv::CC_STAT_AREA) < ga(P::THIN_SUPPORT_MIN, g)) continue;

            int minx = W, miny = H, maxx = -1, maxy = -1;
            for (const auto& pt : pts) {
                minx = std::min(minx, pt.x); maxx = std::max(maxx, pt.x);
                miny = std::min(miny, pt.y); maxy = std::max(maxy, pt.y);
            }
            Blob b;
            b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
            b.rawpx = rawpx; b.peak = peak;
            b.source = "thin";
            b.pts = std::move(pts);
            blobs.push_back(std::move(b));
        }
    }

    // (d) medium-contrast pattern channel
    {
        double midT = P::MID_K * t_hi;
        cv::Mat m_mid = thresholdMask(dE, usable, midT);
        cv::morphologyEx(m_mid, m_mid, cv::MORPH_OPEN, rectKernel(openK));
        cv::morphologyEx(m_mid, m_mid, cv::MORPH_CLOSE, ellipseKernel(gk(P::MID_CLOSE_K, g)));
        cv::Mat covered = cv::Mat::zeros(H, W, CV_8UC1);
        for (const auto& b : blobs) {
            int y0 = std::max(0, b.y0), y1 = std::min(H, b.y1 + 1);
            int x0 = std::max(0, b.x0), x1 = std::min(W, b.x1 + 1);
            if (x1 > x0 && y1 > y0) covered(cv::Rect(x0, y0, x1 - x0, y1 - y0)).setTo(1);
        }
        cv::Mat lab4, stats4, cents4;
        int n4 = cv::connectedComponentsWithStats(m_mid, lab4, stats4, cents4, 8, CV_32S);
        for (int i = 1; i < n4; ++i) {
            int bx = stats4.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats4.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats4.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats4.at<int>(i, cv::CC_STAT_HEIGHT);
            int barea = stats4.at<int>(i, cv::CC_STAT_AREA);
            if (barea < ga(P::MID_MIN_AREA, g)) continue;
            const int midEdge = std::max(1, roundInt(P::MID_EDGE_PAD * g));
            if (bx <= midEdge || by <= midEdge ||
                bx + bw >= W - midEdge || by + bh >= H - midEdge) continue;
            cv::Rect rect(bx, by, bw, bh);
            cv::Mat lsl = lab4(rect), covsl = covered(rect), dsl = dE(rect);
            int coverCount = 0, rawpx = 0;
            int minx = W, miny = H, maxx = -1, maxy = -1;
            double peak = 0.0;
            std::vector<cv::Point> pts;
            for (int yy = 0; yy < bh; ++yy) {
                const int* lr = lsl.ptr<int>(yy);
                const uchar* cr = covsl.ptr<uchar>(yy);
                const float* dr = dsl.ptr<float>(yy);
                for (int xx = 0; xx < bw; ++xx) {
                    if (lr[xx] != i) continue;
                    if (cr[xx] > 0) ++coverCount;
                    if (dr[xx] > peak) peak = dr[xx];
                    if (dr[xx] > midT) {
                        ++rawpx;
                        pts.emplace_back(bx + xx, by + yy);
                        if (bx + xx < minx) minx = bx + xx;
                        if (bx + xx > maxx) maxx = bx + xx;
                        if (by + yy < miny) miny = by + yy;
                        if (by + yy > maxy) maxy = by + yy;
                    }
                }
            }
            if (coverCount > P::MID_COVER_FRAC * barea) continue;
            if (rawpx < smallMin) continue;
            Blob b;
            b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
            b.rawpx = rawpx; b.peak = peak;
            b.source = "mid";
            b.pts = std::move(pts);
            blobs.push_back(std::move(b));
        }
    }

    return blobs;
}

// (e) smooth chroma difference: blur Lab a/b channels only (L stays sharp so carved
// patterns keep their high-frequency signal), then diff. JPEG 4:2:0 chroma block
// phase/bleed noise is high-frequency and decays under the blur, while real colour
// patches / faded reliefs survive as coherent low-contrast regions.
static cv::Mat smoothChromaDiff(const cv::Mat& Aa, const cv::Mat& Ba, const cv::Mat& usable,
                                double geom, cv::Mat* vecOut = nullptr) {
    cv::Mat La8, Lb8;
    cv::cvtColor(Aa, La8, cv::COLOR_BGR2Lab);
    cv::cvtColor(Ba, Lb8, cv::COLOR_BGR2Lab);
    cv::Mat La, Lb;
    La8.convertTo(La, CV_32FC3);
    Lb8.convertTo(Lb, CV_32FC3);
    std::vector<cv::Mat> pa, pb;
    cv::split(La, pa);
    cv::split(Lb, pb);
    const double sig = P::SMOOTH_CHROMA_SIGMA * geom;
    cv::GaussianBlur(pa[1], pa[1], cv::Size(0, 0), sig);
    cv::GaussianBlur(pa[2], pa[2], cv::Size(0, 0), sig);
    cv::GaussianBlur(pb[1], pb[1], cv::Size(0, 0), sig);
    cv::GaussianBlur(pb[2], pb[2], cv::Size(0, 0), sig);

    const int h = Aa.rows, w = Aa.cols;
    const double g = geomOf(w);
    const int by0 = std::max(1, roundInt(6.0 * g));
    const int by1 = std::max(1, roundInt(18.0 * g));
    const int bx = std::max(1, roundInt(3.0 * g));
    cv::Mat dE(h, w, CV_32FC1, cv::Scalar(0));
    cv::Mat vec;
    if (vecOut) vec = cv::Mat::zeros(h, w, CV_32FC3);
    const float scale = 100.0f / 255.0f;
    for (int y = 0; y < h; ++y) {
        const float* la0 = pa[0].ptr<float>(y);
        const float* la1 = pa[1].ptr<float>(y);
        const float* la2 = pa[2].ptr<float>(y);
        const float* lb0 = pb[0].ptr<float>(y);
        const float* lb1 = pb[1].ptr<float>(y);
        const float* lb2 = pb[2].ptr<float>(y);
        const uchar* urow = usable.ptr<uchar>(y);
        float* drow = dE.ptr<float>(y);
        cv::Vec3f* vrow = vecOut ? vec.ptr<cv::Vec3f>(y) : nullptr;
        for (int x = 0; x < w; ++x) {
            float v = 0.0f, dl = 0.0f, da = 0.0f, db = 0.0f;
            if (urow[x] != 0 && y >= by0 && y < h - by1 && x >= bx && x < w - bx) {
                dl = la0[x] * scale - lb0[x] * scale;
                da = la1[x] - lb1[x];
                db = la2[x] - lb2[x];
                v = std::sqrt(dl * dl + da * da + db * db);
            }
            drow[x] = v;
            if (vrow) vrow[x] = cv::Vec3f(dl, da, db);
        }
    }
    if (vecOut) *vecOut = std::move(vec);
    return dE;
}

static std::vector<Blob> smoothColorCandidates(const cv::Mat& Aa, const cv::Mat& Ba,
                                               const cv::Mat& dE, const cv::Mat& usable,
                                               const cv::Mat& validStat, double geom,
                                               const std::vector<Blob>& existing) {
    (void)dE;
    const int H = Aa.rows, W = Aa.cols;
    const double g = geom;
    cv::Mat vecS;
    cv::Mat dES = smoothChromaDiff(Aa, Ba, usable, g, &vecS);
    Thresholds ts = adaptiveThresholds(dES, validStat);
    const double tSlo = ts.t_lo;
    cv::Mat base = thresholdMask(dES, usable, tSlo);
    cv::Mat closed;
    cv::morphologyEx(base, closed, cv::MORPH_CLOSE, ellipseKernel(gk(P::SMOOTH_CLOSE_K, g)));
    cv::Mat lab, stats, cents;
    int n = cv::connectedComponentsWithStats(closed, lab, stats, cents, 8, CV_32S);
    cv::Mat covered = cv::Mat::zeros(H, W, CV_8UC1);
    for (const auto& b : existing) {
        int cx0 = std::max(0, b.x0), cy0 = std::max(0, b.y0);
        int cx1 = std::min(W - 1, b.x1), cy1 = std::min(H - 1, b.y1);
        if (cx1 >= cx0 && cy1 >= cy0) {
            cv::Rect r(cx0, cy0, cx1 - cx0 + 1, cy1 - cy0 + 1);
            covered(r).setTo(1);
        }
    }
    const int minPx = ga(P::SMOOTH_MIN_PX, g);
    const int minBox = ga(P::SMOOTH_MIN_BOX, g);
    std::vector<Blob> out;
    for (int i = 1; i < n; ++i) {
        int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
        int by = stats.at<int>(i, cv::CC_STAT_TOP);
        int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int barea = stats.at<int>(i, cv::CC_STAT_AREA);
        if (barea < minBox) continue;
        cv::Rect rect(bx, by, bw, bh);
        cv::Mat labSl = lab(rect), baseSl = base(rect), covSl = covered(rect);
        cv::Mat dSl = dES(rect), vecSl = vecS(rect);
        int rawpx = 0, coveredPx = 0;
        int minx = W, miny = H, maxx = -1, maxy = -1;
        double peak = 0.0, sx = 0.0, sy = 0.0, sz = 0.0, sn = 0.0;
        std::vector<cv::Point> pts;
        for (int yy = 0; yy < bh; ++yy) {
            const int* lr = labSl.ptr<int>(yy);
            const uchar* br = baseSl.ptr<uchar>(yy);
            const uchar* cr = covSl.ptr<uchar>(yy);
            const float* dr = dSl.ptr<float>(yy);
            const cv::Vec3f* vr = vecSl.ptr<cv::Vec3f>(yy);
            for (int xx = 0; xx < bw; ++xx) {
                if (lr[xx] != i || br[xx] == 0) continue;
                ++rawpx;
                if (cr[xx] > 0) ++coveredPx;
                if (dr[xx] > peak) peak = dr[xx];
                pts.emplace_back(bx + xx, by + yy);
                if (bx + xx < minx) minx = bx + xx;
                if (bx + xx > maxx) maxx = bx + xx;
                if (by + yy < miny) miny = by + yy;
                if (by + yy > maxy) maxy = by + yy;
                sx += vr[xx][0]; sy += vr[xx][1]; sz += vr[xx][2];
                sn += std::sqrt(vr[xx][0] * vr[xx][0] + vr[xx][1] * vr[xx][1] +
                                vr[xx][2] * vr[xx][2]);
            }
        }
        if (rawpx < minPx) continue;
        const int cw = maxx - minx + 1, ch = maxy - miny + 1;
        if (cw <= 0 || ch <= 0 || cw * ch < minBox) continue;
        const double aspect = double(std::max(cw, ch)) / double(std::min(cw, ch));
        if (aspect > P::SMOOTH_MAX_ASPECT) continue;
        if (rawpx < P::SMOOTH_MIN_FILL * cw * ch) continue;
        if (coveredPx > P::SMOOTH_COVER_FRAC * rawpx) continue;
        const double meanNorm = sn / double(rawpx);
        const double mag = std::sqrt(sx * sx + sy * sy + sz * sz) / double(rawpx);
        const double coh = std::min(1.2, std::max(0.0, mag / (meanNorm + 1e-6)));
        if (coh < P::SMOOTH_MIN_COH || meanNorm < P::SMOOTH_MEAN_K * tSlo) continue;
        Blob b;
        b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
        b.rawpx = rawpx; b.peak = peak;
        b.source = "smooth";
        b.pts = std::move(pts);
        out.push_back(std::move(b));
    }
    return out;
}

// ---------------- 5. merge blobs ----------------

// 紧贴面板左右/上下边缘、沿边缘延伸很长但很薄的块：通常是系统音量 HUD/侧边黑条等
// 只出现在单幅画面上的外部遮挡，不是找茬差异。直接剔除，避免它和旁边真实差异合并后
// 把真实差异一起拖成“已圈出/超大块”。与 Python _is_border_overlay_strip 同源。
static bool isBorderOverlayStrip(const Blob& b, int W, int H, double geom) {
    const int w = b.x1 - b.x0 + 1;
    const int h = b.y1 - b.y0 + 1;
    const double edge = 4.0 * geom;
    const double thinSide = 18.0 * geom;
    const double longFrac = 0.22;
    if ((b.x0 <= edge || b.x1 >= W - 1.0 - edge) &&
        w <= thinSide && h >= longFrac * H)
        return true;
    if ((b.y0 <= edge || b.y1 >= H - 1.0 - edge) &&
        h <= thinSide && w >= longFrac * W)
        return true;
    return false;
}

// 紧贴画面边缘的半透明浅色叠加层（如游戏/录屏角落的文字水印）：
// 与真实找茬差异不同，它只是把原图提亮并染上一层同色相亮色，
// 变化像素几乎全为亮度上升、色相偏移极小，且笔画导致 bbox 填充率很低。
// 与 Python _is_border_translucent_overlay 同源。
static bool isBorderTranslucentOverlay(const cv::Mat& A, const cv::Mat& B,
                                       int bx0, int by0, int bx1, int by1,
                                       int rawpx, double geom) {
    const int W = A.cols, H = A.rows;
    const int x0 = std::max(0, bx0), y0 = std::max(0, by0);
    const int x1 = std::min(W - 1, bx1), y1 = std::min(H - 1, by1);
    if (x1 <= x0 || y1 <= y0) return false;
    const int edge = std::min(std::min(x0, y0), std::min(W - 1 - x1, H - 1 - y1));
    if (edge > 32.0 * geom) return false;
    const int bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const double area = double(bw) * double(bh);
    if (area < 2500.0 * geom * geom) return false;
    const double fill = double(rawpx) / std::max(1.0, area);
    if (fill > 0.38) return false;
    cv::Rect roi(x0, y0, bw, bh);
    cv::Mat ha, hb;
    cv::cvtColor(A(roi), ha, cv::COLOR_BGR2HSV);
    cv::cvtColor(B(roi), hb, cv::COLOR_BGR2HSV);
    long long nPix = 0, nUp = 0;
    double sumDh = 0.0;
    for (int y = 0; y < bh; ++y) {
        const cv::Vec3b* ap = A.ptr<cv::Vec3b>(y0 + y);
        const cv::Vec3b* bp = B.ptr<cv::Vec3b>(y0 + y);
        const cv::Vec3b* hpA = ha.ptr<cv::Vec3b>(y);
        const cv::Vec3b* hpB = hb.ptr<cv::Vec3b>(y);
        for (int x = 0; x < bw; ++x) {
            const cv::Vec3b& av = ap[x0 + x];
            const cv::Vec3b& bv = bp[x0 + x];
            int dmax = 0;
            for (int ch = 0; ch < 3; ++ch) dmax = std::max(dmax, std::abs(int(bv[ch]) - int(av[ch])));
            if (dmax <= 40) continue;
            const double la = 0.114 * av[0] + 0.587 * av[1] + 0.299 * av[2];
            const double lb = 0.114 * bv[0] + 0.587 * bv[1] + 0.299 * bv[2];
            if (lb > la + 8.0) ++nUp;
            int dh = std::abs(int(hpA[x].val[0]) - int(hpB[x].val[0]));
            if (dh > 90) dh = 180 - dh;
            sumDh += double(dh);
            ++nPix;
        }
    }
    if (nPix < std::max<long long>(60, (long long)std::lround(80.0 * geom * geom))) return false;
    if (double(nUp) / double(nPix) < 0.88) return false;
    return (sumDh / double(nPix)) <= 9.0;
}

static std::vector<Group> mergeBlobs(const std::vector<Blob>& blobs,
                                     const cv::Mat& edgeMask,
                                     const cv::Mat& dE,
                                     double t_lo,
                                     const cv::Mat& barrier) {
    const int n = static_cast<int>(blobs.size());
    if (n == 0) return {};

    // 合并阈值按画面宽度归一（1279px 截图基准），避免不同分辨率改变合并行为
    double fk = 1.0;
    if (!dE.empty()) fk = dE.cols / 1279.0;
    else if (!edgeMask.empty()) fk = edgeMask.cols / 1279.0;
    fk = std::max(0.5, std::min(2.0, fk));
    const double mergeGap = P::MERGE_GAP * fk;
    const double gapDirect = P::GAP_DIRECT * fk;
    const double tinySide = P::TINY_SIDE * fk;
    const double tinySideStrict = P::TINY_SIDE_STRICT * fk;

    auto isTinySrc = [](const Blob& b) {
        return b.source == "small" || b.source == "thin" || b.source == "mid";
    };
    auto tiny = [&](int i) {
        const Blob& b = blobs[i];
        if (isTinySrc(b)) return true;
        return std::min(b.x1 - b.x0 + 1, b.y1 - b.y0 + 1) <= tinySide;
    };
    auto tinyStrict = [&](int i) {
        const Blob& b = blobs[i];
        if (isTinySrc(b)) return true;
        return std::min(b.x1 - b.x0 + 1, b.y1 - b.y0 + 1) <= tinySideStrict;
    };

    auto bandHasContent = [&](int x0, int x1, int y0, int y1, int gap) -> bool {
        if (x1 < x0 || y1 < y0 || edgeMask.empty()) return true;
        if (gap > gapDirect && !dE.empty()) {
            int cx0 = std::max(0, x0), cx1 = std::min(dE.cols - 1, x1);
            int cy0 = std::max(0, y0), cy1 = std::min(dE.rows - 1, y1);
            if (cx1 >= cx0 && cy1 >= cy0) {
                cv::Rect r(cx0, cy0, cx1 - cx0 + 1, cy1 - cy0 + 1);
                cv::Mat dsub = dE(r);
                if (dsub.total() > 0) {
                    long long cnt = 0;
                    for (int yy = 0; yy < dsub.rows; ++yy) {
                        const float* dr = dsub.ptr<float>(yy);
                        for (int xx = 0; xx < dsub.cols; ++xx) {
                            if (dr[xx] > t_lo) ++cnt;
                        }
                    }
                    // Python: if dsub.size: return (dsub > t_lo).mean() <= BAND_QUIET_FRAC
                    // (does NOT fall back to the edge check when not quiet)
                    return static_cast<double>(cnt) / dsub.total() <= P::BAND_QUIET_FRAC;
                }
            }
        }
        int cx0 = std::max(0, x0), cx1 = std::min(edgeMask.cols - 1, x1);
        int cy0 = std::max(0, y0), cy1 = std::min(edgeMask.rows - 1, y1);
        if (cx1 < cx0 || cy1 < cy0) return true;
        cv::Rect r(cx0, cy0, cx1 - cx0 + 1, cy1 - cy0 + 1);
        cv::Mat sub = edgeMask(r);
        if (sub.empty()) return true;
        double mean = cv::mean(sub)[0] / 255.0;
        return mean >= P::EDGE_OCC_FRAC;
    };

    std::map<std::pair<int, int>, bool> wcCache;
    auto weakConnected = [&](int ai, int bi) -> bool {
        std::pair<int, int> key(std::min(ai, bi), std::max(ai, bi));
        auto it = wcCache.find(key);
        if (it != wcCache.end()) return it->second;

        const Blob& a = blobs[ai];
        const Blob& b = blobs[bi];
        const int H_ = dE.rows, W_ = dE.cols;
        const int pad = 2;
        int x0 = std::max(0, std::min(a.x0, b.x0) - pad);
        int x1 = std::min(W_ - 1, std::max(a.x1, b.x1) + pad);
        int y0 = std::max(0, std::min(a.y0, b.y0) - pad);
        int y1 = std::min(H_ - 1, std::max(a.y1, b.y1) + pad);
        if (x1 < x0 || y1 < y0) {
            wcCache[key] = false;
            return false;
        }
        cv::Rect r(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        cv::Mat sub = cv::Mat::zeros(r.height, r.width, CV_8UC1);
        cv::Mat dsub = dE(r);
        for (int yy = 0; yy < dsub.rows; ++yy) {
            const float* dr = dsub.ptr<float>(yy);
            uchar* sr = sub.ptr<uchar>(yy);
            for (int xx = 0; xx < dsub.cols; ++xx) {
                if (dr[xx] > t_lo) sr[xx] = 255;
            }
        }
        cv::Mat lab;
        cv::connectedComponents(sub, lab, 8, CV_32S);

        auto labelsOf = [&](const Blob& bb) {
            std::set<int> s;
            int bx0 = std::max(0, bb.x0 - x0), bx1 = std::min(x1 - x0, bb.x1 - x0);
            int by0 = std::max(0, bb.y0 - y0), by1 = std::min(y1 - y0, bb.y1 - y0);
            for (int yy = by0; yy <= by1; ++yy) {
                const int* lr = lab.ptr<int>(yy);
                for (int xx = bx0; xx <= bx1; ++xx) {
                    if (lr[xx] != 0) s.insert(lr[xx]);
                }
            }
            return s;
        };
        std::set<int> la = labelsOf(a), lb = labelsOf(b);
        bool hit = false;
        for (int v : la) {
            if (lb.count(v)) { hit = true; break; }
        }
        wcCache[key] = hit;
        return hit;
    };

    auto tinyForeign = [&](int ti, int other) -> bool {
        if (!tiny(ti)) return false;
        for (int c = 0; c < n; ++c) {
            if (c == ti || c == other) continue;
            if (weakConnected(ti, c)) return true;
        }
        return false;
    };

    struct AxisInfo {
        double mx = 0.0, my = 0.0, ax = 0.0, ay = 0.0, elong = 0.0;
        bool valid = false;
    };
    std::map<int, AxisInfo> axisCache;
    auto axisInfo = [&](int idx) -> const AxisInfo& {
        auto it = axisCache.find(idx);
        if (it != axisCache.end()) return it->second;
        AxisInfo info;
        const Blob& b = blobs[idx];
        const int m = static_cast<int>(b.pts.size());
        if (m >= 8) {
            double sx = 0.0, sy = 0.0;
            for (const auto& pt : b.pts) { sx += pt.x; sy += pt.y; }
            double mx = sx / m, my = sy / m;
            double cxx = 0.0, cyy = 0.0, cxy = 0.0;
            for (const auto& pt : b.pts) {
                double dx = pt.x - mx, dy = pt.y - my;
                cxx += dx * dx; cyy += dy * dy; cxy += dx * dy;
            }
            cxx /= m; cyy /= m; cxy /= m;
            double tr = cxx + cyy;
            double half = 0.5 * (cxx - cyy);
            double disc = std::sqrt(std::max(0.0, half * half + cxy * cxy));
            double l1 = 0.5 * tr + disc;
            double l2 = std::max(1e-9, 0.5 * tr - disc);
            info.mx = mx; info.my = my;
            info.elong = std::sqrt(std::max(1e-9, l1) / l2);
            double vx = cxy, vy = l1 - cxx;
            if (std::abs(vx) + std::abs(vy) < 1e-12) { vx = 1.0; vy = 0.0; }
            double vn = std::sqrt(vx * vx + vy * vy);
            info.ax = vx / vn; info.ay = vy / vn;
            info.valid = true;
        }
        auto res = axisCache.emplace(idx, info);
        return res.first->second;
    };
    auto diagAligned = [&](int ai, int bi) -> bool {
        const AxisInfo& ia = axisInfo(ai);
        const AxisInfo& ib = axisInfo(bi);
        if (!ia.valid || !ib.valid) return false;
        const double kElongMin = 3.0, kAlignDeg = 10.0;
        if (ia.elong < kElongMin || ib.elong < kElongMin) return false;
        double vx = ib.mx - ia.mx, vy = ib.my - ia.my;
        double vn = std::sqrt(vx * vx + vy * vy);
        if (vn < 1e-6) return true;
        vx /= vn; vy /= vn;
        double cmin = std::cos(kAlignDeg * 3.14159265358979323846 / 180.0);
        return std::abs(ia.ax * vx + ia.ay * vy) >= cmin &&
               std::abs(ib.ax * vx + ib.ay * vy) >= cmin;
    };

    // 两块之间的间隙带内若大量覆盖层（原画绿圈）像素，说明它们被绿圈隔开，是不同目标，不能合并
    auto crossesBarrier = [&](int ai, int bi) -> bool {
        if (barrier.empty() || barrier.rows != dE.rows || barrier.cols != dE.cols) return false;
        const Blob& a = blobs[ai];
        const Blob& b = blobs[bi];
        int gap_y = std::max(a.y0, b.y0) - std::min(a.y1, b.y1);
        int gap_x = std::max(a.x0, b.x0) - std::min(a.x1, b.x1);
        int x0 = 0, x1 = -1, y0 = 0, y1 = -1;
        if (gap_y > 0 && gap_x > 0) {
            // 斜对角分离：间隙走廊取两框最近角之间的矩形
            x0 = std::min(a.x1, b.x1) + 1; x1 = std::max(a.x0, b.x0) - 1;
            y0 = std::min(a.y1, b.y1) + 1; y1 = std::max(a.y0, b.y0) - 1;
        } else if (gap_y > 0) {
            x0 = std::max(a.x0, b.x0); x1 = std::min(a.x1, b.x1);
            y0 = std::min(a.y1, b.y1) + 1; y1 = std::max(a.y0, b.y0) - 1;
        } else if (gap_x > 0) {
            x0 = std::min(a.x1, b.x1) + 1; x1 = std::max(a.x0, b.x0) - 1;
            y0 = std::max(a.y0, b.y0); y1 = std::min(a.y1, b.y1);
        } else {
            return false;
        }
        if (x1 < x0 || y1 < y0) return false;
        x0 = std::max(0, x0); x1 = std::min(barrier.cols - 1, x1);
        y0 = std::max(0, y0); y1 = std::min(barrier.rows - 1, y1);
        if (x1 < x0 || y1 < y0) return false;
        cv::Rect r(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        cv::Mat sub = barrier(r);
        if (sub.total() <= 0) return false;
        double frac = double(cv::countNonZero(sub)) / double(sub.total());
        return frac >= P::OVERLAY_BARRIER_FRAC;
    };

    auto barrierPxInGap = [&](int ai, int bi) -> int {
        if (barrier.empty() || barrier.rows != dE.rows || barrier.cols != dE.cols) return 0;
        const Blob& a = blobs[ai];
        const Blob& b = blobs[bi];
        int gap_y = std::max(a.y0, b.y0) - std::min(a.y1, b.y1);
        int gap_x = std::max(a.x0, b.x0) - std::min(a.x1, b.x1);
        int x0 = 0, x1 = -1, y0 = 0, y1 = -1;
        if (gap_y > 0 && gap_x > 0) {
            x0 = std::min(a.x1, b.x1) + 1; x1 = std::max(a.x0, b.x0) - 1;
            y0 = std::min(a.y1, b.y1) + 1; y1 = std::max(a.y0, b.y0) - 1;
        } else if (gap_y > 0) {
            x0 = std::max(a.x0, b.x0); x1 = std::min(a.x1, b.x1);
            y0 = std::min(a.y1, b.y1) + 1; y1 = std::max(a.y0, b.y0) - 1;
        } else if (gap_x > 0) {
            x0 = std::min(a.x1, b.x1) + 1; x1 = std::max(a.x0, b.x0) - 1;
            y0 = std::max(a.y0, b.y0); y1 = std::min(a.y1, b.y1);
        } else {
            return 0;
        }
        if (x1 < x0 || y1 < y0) return 0;
        x0 = std::max(0, x0); x1 = std::min(barrier.cols - 1, x1);
        y0 = std::max(0, y0); y1 = std::min(barrier.rows - 1, y1);
        if (x1 < x0 || y1 < y0) return 0;
        return cv::countNonZero(barrier(cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1)));
    };

    auto nearPair = [&](int ai, int bi) -> bool {
        if (crossesBarrier(ai, bi)) return false;
        const Blob& a = blobs[ai];
        const Blob& b = blobs[bi];
        int aw = a.x1 - a.x0 + 1, ah = a.y1 - a.y0 + 1;
        int bw = b.x1 - b.x0 + 1, bh = b.y1 - b.y0 + 1;
        int gap_x = std::max(a.x0, b.x0) - std::min(a.x1, b.x1);
        int gap_y = std::max(a.y0, b.y0) - std::min(a.y1, b.y1);
        int ox = std::min(a.x1, b.x1) - std::max(a.x0, b.x0) + 1;
        int oy = std::min(a.y1, b.y1) - std::max(a.y0, b.y0) + 1;
        // 即使弱阈值下零散像素连通，大间距且中心错位过大的两块也不能并成一个物体
        if (!(tiny(ai) || tiny(bi))) {
            if (0 <= gap_y && gap_y <= mergeGap && ox >= P::MERGE_XOVR * std::min(aw, bw) &&
                gap_y > gapDirect &&
                std::abs((a.x0 + a.x1) - (b.x0 + b.x1)) > 0.75 * std::max(aw, bw))
                return false;
            if (0 <= gap_x && gap_x <= mergeGap && oy >= P::MERGE_XOVR * std::min(ah, bh) &&
                gap_x > gapDirect &&
                std::abs((a.y0 + a.y1) - (b.y0 + b.y1)) > 0.75 * std::max(ah, bh))
                return false;
        }
        if (gap_x < 0 && gap_y < 0) {
            if (dE.empty()) return true;
            return weakConnected(ai, bi);      // bbox 搭角不等于同一处，弱阈值下连通才算
        }

        double dist = std::sqrt(double(std::pow(std::max(gap_x, 0), 2)) +
                                double(std::pow(std::max(gap_y, 0), 2)));
        // 小碎片与大差异块、间距超过直接合并半径、且间隙带里穿过原画绿圈线：只有弱阈值下仍连通才合并，
        // 避免旁边绿圈里的旧差异把附近新出现的小差异（如瓶盖）吞进旧圈判成已圈出。
        if (tiny(ai) != tiny(bi) && dist > gapDirect && barrierPxInGap(ai, bi) > 0 &&
            !weakConnected(ai, bi)) {
            return false;
        }
        if (dist <= gapDirect && weakConnected(ai, bi)) return true;

        if (0 <= gap_y && gap_y <= mergeGap && ox >= P::MERGE_XOVR * std::min(aw, bw)) {
            if (tiny(ai) || tiny(bi) || gap_y <= 1) return true;
            // 宽窄悬殊：大托盘旁边的小糕点，不因间隙有边缘就并成一块
            if (std::min(aw, bw) < P::MERGE_WIDTH_RATIO * std::max(aw, bw)) return false;
            int x0 = std::max(a.x0, b.x0), x1 = std::min(a.x1, b.x1);
            int y0 = std::min(a.y1, b.y1) + 1, y1 = std::max(a.y0, b.y0) - 1;
            return bandHasContent(x0, x1, y0, y1, gap_y);
        }
        if (0 <= gap_x && gap_x <= mergeGap && oy >= P::MERGE_XOVR * std::min(ah, bh)) {
            if (tiny(ai) || tiny(bi) || gap_x <= 1) return true;
            if (std::min(ah, bh) < P::MERGE_WIDTH_RATIO * std::max(ah, bh)) return false;
            int x0 = std::min(a.x1, b.x1) + 1, x1 = std::max(a.x0, b.x0) - 1;
            int y0 = std::max(a.y0, b.y0), y1 = std::min(a.y1, b.y1);
            return bandHasContent(x0, x1, y0, y1, gap_x);
        }
        if (gap_x > 0 && gap_y > 0) {
            // 同一根细长差异（如桌面画笔）被低对比笔杆切成两段时，弱阈值连通是强证据；
            // 允许两个 tiny 碎片跨越比普通几何合并更大的间隙，但仍排除已明确连到其他块的碎片。
            if (tiny(ai) && tiny(bi) && weakConnected(ai, bi) && dist <= mergeGap * 2.0 &&
                !tinyForeign(ai, bi) && !tinyForeign(bi, ai)) {
                return true;
            }
            if (dist <= gapDirect && diagAligned(ai, bi)) return true;
            if ((tiny(ai) || tiny(bi)) && dist <= mergeGap &&
                ((tiny(ai) && tiny(bi)) || std::min(gap_x, gap_y) <= gapDirect * 0.5) &&
                !((tiny(ai) && tinyForeign(ai, bi)) ||
                  (tiny(bi) && tinyForeign(bi, ai)))) {
                return true;
            }
        } else if ((tinyStrict(ai) || tinyStrict(bi)) && dist <= mergeGap &&
                   !((tinyStrict(ai) && tinyForeign(ai, bi)) ||
                     (tinyStrict(bi) && tinyForeign(bi, ai)))) {
            return true;
        }
        return false;
    };

    std::vector<int> parent(n);
    for (int i = 0; i < n; ++i) parent[i] = i;
    std::function<int(int)> find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (nearPair(i, j)) {
                parent[find(i)] = find(j);
            }
        }
    }

    std::map<int, std::vector<int>> groupsMap;
    for (int i = 0; i < n; ++i) groupsMap[find(i)].push_back(i);

    std::vector<Group> out;
    out.reserve(groupsMap.size());
    for (const auto& kv : groupsMap) {
        const std::vector<int>& idx = kv.second;
        Group g;
        g.x0 = blobs[idx[0]].x0; g.y0 = blobs[idx[0]].y0;
        g.x1 = blobs[idx[0]].x1; g.y1 = blobs[idx[0]].y1;
        g.rawpx = 0; g.peak = 0.0; g.parts = static_cast<int>(idx.size());
        g.subtle = true; g.small = true; g.thin = true;
        for (int i : idx) {
            const Blob& b = blobs[i];
            g.x0 = std::min(g.x0, b.x0); g.y0 = std::min(g.y0, b.y0);
            g.x1 = std::max(g.x1, b.x1); g.y1 = std::max(g.y1, b.y1);
            g.rawpx += b.rawpx;
            g.peak = std::max(g.peak, b.peak);
            g.pts.insert(g.pts.end(), b.pts.begin(), b.pts.end());
            if (b.source != "lo") g.subtle = false;
            if (b.source != "small") g.small = false;
            if (b.source != "thin") g.thin = false;
        }
        out.push_back(std::move(g));
    }
    std::stable_sort(out.begin(), out.end(), [](const Group& a, const Group& b) {
        int ra = a.y0 / 120, rb = b.y0 / 120;
        if (ra != rb) return ra < rb;
        return a.x0 < b.x0;
    });
    return out;
}

// ---------------- 6. status slots ----------------

static Slots readStatusSlots(const cv::Mat& img, int /*a0*/ = 0) {
    Slots res;
    double sc = 1.0;
    std::vector<SlotBadgeCand> cands = slotBadgeCandidates(img, sc);
    std::vector<SlotBadgeCand> hcands = houghSlotBadgeCandidates(img);
    // 两种圆候选始终合并后再选同一横排：Canny 漏检/误检时 Hough 的完整圆行可以兜底，
    // 两套结果互相补充，避免某一种轮廓检测在特定平台或压缩图上退化后直接选错行。
    cands.insert(cands.end(), hcands.begin(), hcands.end());
    std::vector<SlotBadgeCand> row = pickBadgeRow(cands, sc);
    double rowConf = -1.0;
    if (!row.empty()) {
        for (const auto& c : row) rowConf += c.conf;
        rowConf /= double(row.size());
    }
    if (row.size() < 3 || rowConf < 0.30) {
        std::vector<SlotBadgeCand> trow = glyphTemplateSlotRow(img);
        if (trow.size() >= 3) {
            double tconf = 0.0;
            for (const auto& c : trow) tconf += c.conf;
            tconf /= double(trow.size());
            if (row.size() < 3 || (tconf >= 0.32 && trow.size() >= row.size())) row = trow;
        }
    }
    if (row.size() >= 3) {
        int ck = 0;
        double meanY = 0.0;
        for (const auto& c : row) {
            if (c.kind == 'G') ++ck;
            meanY += c.cy;
        }
        meanY /= double(row.size());
        res.valid = true;
        res.total = int(row.size());
        res.check = ck;
        res.question = res.total - ck;
        res.info = "circle-row g=" + std::to_string(res.check) + " q=" + std::to_string(res.question)
                 + " y=" + std::to_string(int(std::lround(meanY)));
        return res;
    }

    // 2) 回退：白色字形（旧版纯灰/白徽章 UI 没有圆形徽章时）
    std::string dbg = "badge-row=none";
    const int H = img.rows, W = img.cols;
    const int top = std::min(H, std::max(60, int(std::lround(H * 0.50))));
    cv::Mat reg = img(cv::Rect(0, 0, W, std::min(H, top)));
    const int Hr = reg.rows, Wr = reg.cols;
    if (Hr < 20 || Wr < 20) { res.info = dbg; return res; }
    const double amin = 55.0 * sc * sc, amax = 900.0 * sc * sc;
    const double dmin = 7.0 * sc, dmax = 60.0 * sc;
    const int pad = int(std::lround(9 * sc));
    const double maxGapY = 18 * sc;
    const double rowTol = 25 * sc;

    cv::Mat grayReg;
    if (reg.channels() == 3) cv::cvtColor(reg, grayReg, cv::COLOR_BGR2GRAY);
    else if (reg.channels() == 4) cv::cvtColor(reg, grayReg, cv::COLOR_BGRA2GRAY);
    else grayReg = reg;
    cv::Mat wm = cv::Mat::zeros(Hr, Wr, CV_8UC1);
    for (int y = 0; y < Hr; ++y) {
        const uchar* rowp = grayReg.ptr<uchar>(y);
        uchar* wr = wm.ptr<uchar>(y);
        for (int x = 0; x < Wr; ++x) {
            if (rowp[x] > 215) wr[x] = 255;
        }
    }
    cv::Mat lab2, stats2, cents2;
    int n3 = cv::connectedComponentsWithStats(wm, lab2, stats2, cents2, 8, CV_32S);
    struct Comp {
        int x0, y0, x1, y1;
        double e;
    };
    std::vector<Comp> comps;
    for (int i = 1; i < n3; ++i) {
        int bx = stats2.at<int>(i, cv::CC_STAT_LEFT);
        int by = stats2.at<int>(i, cv::CC_STAT_TOP);
        int bw = stats2.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = stats2.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats2.at<int>(i, cv::CC_STAT_AREA);
        if (!(area >= amin && area <= amax && bw >= dmin && bw <= dmax && bh >= dmin && bh <= dmax)) continue;
        int x0e = std::max(0, bx - pad), x1e = std::min(Wr, bx + bw + pad);
        int y0e = std::max(0, by - pad), y1e = std::min(Hr, by + bh + pad);
        double sum = 0.0;
        long long cnt = 0;
        for (int yy = y0e; yy < y1e; ++yy) {
            const uchar* rowp = grayReg.ptr<uchar>(yy);
            for (int xx = x0e; xx < x1e; ++xx) {
                if (xx >= bx && xx < bx + bw && yy >= by && yy < by + bh) continue;
                sum += rowp[xx];
                ++cnt;
            }
        }
        if (cnt == 0) continue;
        double e = sum / double(cnt);
        comps.push_back({bx, by, bx + bw, by + bh, e});
    }
    if (comps.empty()) { res.info = dbg + " glyph=0"; return res; }

    std::stable_sort(comps.begin(), comps.end(), [](const Comp& a, const Comp& b) {
        return a.y0 < b.y0;
    });
    std::vector<Comp> slots;
    for (const auto& c : comps) {
        bool merged = false;
        for (auto& s : slots) {
            int ox = std::min(s.x1, c.x1) - std::max(s.x0, c.x0);
            int gap_y = std::max(s.y0, c.y0) - std::min(s.y1, c.y1);
            if (ox >= 0.5 * std::min(s.x1 - s.x0, c.x1 - c.x0) && gap_y <= maxGapY) {
                s.x0 = std::min(s.x0, c.x0);
                s.y0 = std::min(s.y0, c.y0);
                s.x1 = std::max(s.x1, c.x1);
                s.y1 = std::max(s.y1, c.y1);
                s.e = std::max(s.e, c.e);
                merged = true;
                break;
            }
        }
        if (!merged) slots.push_back(c);
    }

    std::vector<double> cy(slots.size());
    for (size_t i = 0; i < slots.size(); ++i) {
        cy[i] = 0.5 * (slots[i].y0 + slots[i].y1);
    }
    std::vector<size_t> best;
    for (size_t i = 0; i < slots.size(); ++i) {
        std::vector<size_t> band;
        for (size_t j = 0; j < slots.size(); ++j) {
            if (std::abs(cy[j] - cy[i]) <= rowTol) band.push_back(j);
        }
        if (band.size() > best.size()) best = band;
    }
    if (best.size() < 3) {
        res.info = dbg + " glyph c=" + std::to_string(comps.size())
                 + " s=" + std::to_string(slots.size()) + " row=" + std::to_string(best.size());
        return res;
    }
    // 无圆形徽章时同样只看灰度字形几何：✓ 宽扁，?（含点）高瘦
    int ck = 0;
    for (size_t idx : best) {
        if ((slots[idx].x1 - slots[idx].x0) > 1.05 * (slots[idx].y1 - slots[idx].y0)) ++ck;
    }
    res.valid = true;
    res.total = static_cast<int>(best.size());
    res.check = ck;
    res.question = res.total - ck;
    res.info = dbg + " glyph row=" + std::to_string(best.size());
    return res;
}

// ---------------- reading order ----------------

static std::vector<Spot> readingOrder(const std::vector<Spot>& spots) {
    if (spots.size() <= 1) return spots;
    std::vector<double> rs;
    rs.reserve(spots.size());
    for (const auto& s : spots) rs.push_back(s.r);
    std::sort(rs.begin(), rs.end());
    double tol = std::max(32.0, rs[rs.size() / 2]);

    std::vector<Spot> byY = spots;
    std::stable_sort(byY.begin(), byY.end(), [](const Spot& a, const Spot& b) {
        return a.cy < b.cy;
    });
    struct Row {
        double ymean;
        std::vector<Spot> items;
    };
    std::vector<Row> rows;
    for (const auto& s : byY) {
        if (!rows.empty() && std::abs(s.cy - rows.back().ymean) <= tol) {
            rows.back().items.push_back(s);
            double sum = 0.0;
            for (const auto& q : rows.back().items) sum += q.cy;
            rows.back().ymean = sum / rows.back().items.size();
        } else {
            rows.push_back(Row{s.cy, {s}});
        }
    }
    std::vector<Spot> out;
    out.reserve(spots.size());
    for (auto& row : rows) {
        std::stable_sort(row.items.begin(), row.items.end(),
                         [](const Spot& a, const Spot& b) { return a.cx < b.cx; });
        out.insert(out.end(), row.items.begin(), row.items.end());
    }
    return out;
}

// ---------------- drawing ----------------

static void drawNumber(cv::Mat& vis, int x, int y, int r, int n) {
    const std::string txt = std::to_string(n);
    const int font = cv::FONT_HERSHEY_SIMPLEX;
    int h0 = 0;
    cv::Size sz0 = cv::getTextSize(txt, font, 1.0, 3, &h0);
    double target_h = std::max(16.0, 0.80 * r);
    double fs = target_h / std::max(1.0, double(sz0.height));
    int baseline = 0;
    cv::Size sz = cv::getTextSize(txt, font, fs, 3, &baseline);
    int orgx = roundInt(x - sz.width / 2.0);
    int orgy = roundInt(y + sz.height / 2.0);
    cv::putText(vis, txt, cv::Point(orgx, orgy), font, fs, cv::Scalar(20, 20, 20), 5, cv::LINE_AA);
    cv::putText(vis, txt, cv::Point(orgx, orgy), font, fs, cv::Scalar(255, 255, 255), 2, cv::LINE_AA);
}

static cv::Mat drawRings(cv::Mat img, const DetectionResult& result,
                         const std::vector<Spot>& drawList, bool isNew) {
    const cv::Scalar color = isNew ? kRedRing : kRingColor;
    const cv::Scalar glow = isNew ? kRedGlow : kRingColor;
    const cv::Scalar inner = isNew ? kRedInner : kRingInner;

    cv::Mat vis = img.clone();
    cv::Mat overlay = vis.clone();
    struct C { int x, y, ax, ay; double angle; };
    std::vector<C> ellipses;
    for (const auto& s : drawList) {
        if (s.noDraw) continue;   // 已在粗红提示圈内的新点只画编号，不重复套一圈
        double ax = s.ax > 0.0 ? s.ax : s.r;
        double ay = s.ay > 0.0 ? s.ay : s.r;
        C eA{int(result.posAx + s.cx), int(result.posAy + s.cy),
             std::max(1, roundInt(ax)), std::max(1, roundInt(ay)), s.angle};
        C eB{int(result.posBx + s.cx), int(result.posBy + s.cy),
             std::max(1, roundInt(ax)), std::max(1, roundInt(ay)), s.angle};
        ellipses.push_back(eA);
        ellipses.push_back(eB);
    }
    for (const auto& c : ellipses) {
        cv::ellipse(overlay, cv::Point(c.x, c.y), cv::Size(c.ax, c.ay), c.angle,
                    0, 360, glow, P::RING_THICK + 8, cv::LINE_AA);
    }
    cv::addWeighted(overlay, 0.35, vis, 0.65, 0, vis);
    for (const auto& c : ellipses) {
        cv::ellipse(vis, cv::Point(c.x, c.y), cv::Size(c.ax, c.ay), c.angle,
                    0, 360, color, P::RING_THICK, cv::LINE_AA);
        int ix = c.ax - (P::RING_THICK / 2 + 1);
        int iy = c.ay - (P::RING_THICK / 2 + 1);
        int innerT = std::max(2, P::RING_THICK / 2 - 3);
        if (ix > 1 && iy > 1) {
            cv::ellipse(vis, cv::Point(c.x, c.y), cv::Size(ix, iy), c.angle,
                        0, 360, inner, innerT, cv::LINE_AA);
        }
    }
    std::vector<Spot> ordered = readingOrder(drawList);
    for (size_t k = 0; k < ordered.size(); ++k) {
        const Spot& s = ordered[k];
        int xA = int(result.posAx + s.cx), yA = int(result.posAy + s.cy);
        int xB = int(result.posBx + s.cx), yB = int(result.posBy + s.cy);
        int r = int(s.r);
        drawNumber(vis, xA, yA, r, int(k + 1));
        drawNumber(vis, xB, yB, r, int(k + 1));
    }
    return vis;
}

static cv::Mat drawBoxes(cv::Mat img, const DetectionResult& result,
                         const std::vector<Spot>& drawList, bool isNew) {
    const cv::Scalar color = isNew ? kRedRing : kRingColor;
    const cv::Scalar glow = isNew ? kRedGlow : kRingColor;
    const cv::Scalar inner = isNew ? kRedInner : kRingInner;

    cv::Mat vis = img.clone();
    cv::Mat overlay = vis.clone();
    struct R { int x0, y0, x1, y1; };
    std::vector<R> rects;
    for (const auto& s : drawList) {
        if (s.noDraw) continue;
        for (int which = 0; which < 2; ++which) {
            int px = which == 0 ? result.posAx : result.posBx;
            int py = which == 0 ? result.posAy : result.posBy;
            rects.push_back({int(px + s.bx0 - P::BOX_PAD), int(py + s.by0 - P::BOX_PAD),
                             int(px + s.bx1 + P::BOX_PAD), int(py + s.by1 + P::BOX_PAD)});
        }
    }
    for (const auto& r : rects) {
        cv::rectangle(overlay, cv::Point(r.x0, r.y0), cv::Point(r.x1, r.y1),
                      glow, P::BOX_THICK + 8, cv::LINE_AA);
    }
    cv::addWeighted(overlay, 0.35, vis, 0.65, 0, vis);
    for (const auto& r : rects) {
        cv::rectangle(vis, cv::Point(r.x0, r.y0), cv::Point(r.x1, r.y1),
                      color, P::BOX_THICK, cv::LINE_AA);
        int d = std::max(2, P::BOX_THICK / 2 - 2);
        cv::rectangle(vis, cv::Point(r.x0 + d, r.y0 + d), cv::Point(r.x1 - d, r.y1 - d),
                      inner, std::max(2, P::BOX_THICK / 2 - 3), cv::LINE_AA);
    }
    std::vector<Spot> ordered = readingOrder(drawList);
    for (size_t k = 0; k < ordered.size(); ++k) {
        const Spot& s = ordered[k];
        drawNumber(vis, int(result.posAx + s.cx), int(result.posAy + s.cy), int(s.r), int(k + 1));
        drawNumber(vis, int(result.posBx + s.cx), int(result.posBy + s.cy), int(s.r), int(k + 1));
    }
    return vis;
}

// ---------------- end-to-end ----------------

static bool decodeBytes(const std::vector<unsigned char>& bytes, cv::Mat& img, std::string& err) {
    if (bytes.empty()) {
        err = "空图片数据";
        return false;
    }
    std::vector<uchar> buf(bytes.begin(), bytes.end());
    img = cv::imdecode(buf, cv::IMREAD_COLOR);
    if (img.empty()) {
        err = "图片解码失败";
        return false;
    }
    return true;
}

} // anonymous namespace

// ---------------- public API ----------------

static cv::Mat localNoiseMap(const cv::Mat& dE, const cv::Mat& usable,
                             double med0, double sig0, double g, double tHiMin, double tHiMax) {
    const int H = dE.rows, W = dE.cols;
    const int tile = std::max(16, roundInt(P::LOCAL_TILE * g));
    const int gh = std::max(1, (H + tile - 1) / tile);
    const int gw = std::max(1, (W + tile - 1) / tile);
    cv::Mat tiles(gh, gw, CV_32FC1);
    const int minCnt = std::max(24, roundInt(P::LOCAL_MIN_FRAC * tile * tile));
    for (int gy = 0; gy < gh; ++gy) {
        int y0 = gy * tile, y1 = std::min(H, (gy + 1) * tile);
        for (int gx = 0; gx < gw; ++gx) {
            int x0 = gx * tile, x1 = std::min(W, (gx + 1) * tile);
            std::vector<double> vals;
            vals.reserve((y1 - y0) * (x1 - x0));
            for (int y = y0; y < y1; ++y) {
                const float* dr = dE.ptr<float>(y);
                const uchar* ur = usable.ptr<uchar>(y);
                for (int x = x0; x < x1; ++x) if (ur[x]) vals.push_back(dr[x]);
            }
            double v;
            if (int(vals.size()) < minCnt) {
                v = med0 + P::K_HI * sig0;
            } else {
                double m = medianOf(vals);
                std::vector<double> dev;
                dev.reserve(vals.size());
                for (double q : vals) dev.push_back(std::abs(q - m));
                double s = 1.4826 * medianOf(dev);
                v = m + P::K_HI * s;
            }
            tiles.at<float>(gy, gx) = static_cast<float>(std::max(tHiMin, std::min(tHiMax, v)));
        }
    }
    cv::Mat out;
    cv::resize(tiles, out, cv::Size(W, H), 0.0, 0.0, cv::INTER_LINEAR);
    return out;
}

static double meanAbsDiff(const cv::Mat& a, const cv::Mat& b) {
    if (a.size() != b.size() || a.empty()) return 0.0;
    long long sum = 0, n = 0;
    for (int y = 0; y < a.rows; ++y) {
        const uchar* pa = a.ptr<uchar>(y);
        const uchar* pb = b.ptr<uchar>(y);
        for (int x = 0; x < a.cols; ++x) {
            sum += std::abs(int(pa[x]) - int(pb[x]));
            ++n;
        }
    }
    return n > 0 ? double(sum) / double(n) : 0.0;
}

static bool isShiftGhost(const cv::Mat& gA, const cv::Mat& gB,
                         int x0, int y0, int x1, int y1,
                         double peak, double tHi, double g) {
    if (peak >= P::GHOST_SHIFT_PEAK_X * tHi) return false;
    const int pad = std::max(2, roundInt(6.0 * g));
    const int H = gA.rows, W = gA.cols;
    x0 = std::max(1, x0 - pad); y0 = std::max(1, y0 - pad);
    x1 = std::min(W - 2, x1 + pad); y1 = std::min(H - 2, y1 + pad);
    if (x1 <= x0 || y1 <= y0) return false;
    cv::Rect r0(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
    cv::Mat pa = gA(r0);
    const double base = meanAbsDiff(pa, gB(r0));
    if (base < 1e-3) return false;
    double best = base;
    const int dirs[8][2] = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}, {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
    for (const auto& d : dirs) {
        cv::Rect rs(x0 + d[1], y0 + d[0], x1 - x0 + 1, y1 - y0 + 1);
        if (rs.x < 0 || rs.y < 0 || rs.x + rs.width > W || rs.y + rs.height > H) continue;
        best = std::min(best, meanAbsDiff(pa, gB(rs)));
    }
    return best <= P::GHOST_SHIFT_RATIO * base;
}

static std::vector<Spot> rescueSpots(const cv::Mat& dE, const cv::Mat& vecDiff,
                                     const cv::Mat& usable, const cv::Mat& validStat,
                                     const std::vector<Ring>& rings, const std::vector<Spot>& spots,
                                     double tHi, double tLo, const Thresholds& stats,
                                     double g, const cv::Mat& gA, const cv::Mat& gB, int need) {
    std::vector<Spot> picked;
    if (need <= 0) return picked;
    const int H = dE.rows, W = dE.cols;
    cv::Mat loc = localNoiseMap(dE, validStat, stats.med, stats.sigma, g,
                                P::T_HI_MIN, P::T_HI_MAX);
    cv::Mat excl = cv::Mat::zeros(H, W, CV_8UC1);
    for (const auto& r : rings) {
        cv::circle(excl, cv::Point(roundInt(r.cx), roundInt(r.cy)),
                   roundInt(r.r + P::EXIST_MARGIN * g), cv::Scalar(255), cv::FILLED);
    }
    for (const auto& s : spots) {
        cv::circle(excl, cv::Point(roundInt(s.cx), roundInt(s.cy)),
                   roundInt(s.r + 8.0 * g), cv::Scalar(255), cv::FILLED);
    }
    cv::Mat mask = cv::Mat::zeros(H, W, CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const float* dr = dE.ptr<float>(y);
        const float* lr = loc.ptr<float>(y);
        const uchar* ur = usable.ptr<uchar>(y);
        const uchar* er = excl.ptr<uchar>(y);
        uchar* mr = mask.ptr<uchar>(y);
        for (int x = 0; x < W; ++x) {
            double thr = std::max(std::min(tHi, double(lr[x])) * P::RESCUE_K,
                                  tLo * P::RESCUE_MIN_MULT);
            thr = std::min(thr, tHi * 0.95);
            if (ur[x] && !er[x] && double(dr[x]) > thr) mr[x] = 255;
        }
    }
    cv::Mat md;
    cv::dilate(mask, md, ellipseKernel(gk(P::RESCUE_DILATE, g)));
    cv::Mat lab, st, cents;
    int n = cv::connectedComponentsWithStats(md, lab, st, cents, 8, CV_32S);
    const int minPx = std::max(8, ga(P::RESCUE_MIN_PX, g));
    const int minBox = std::max(30, ga(40, g));
    const int maxBox = std::max(200, ga(P::RESCUE_MAX_BOX, g));
    std::vector<Spot> cands;
    const bool hasVec = !vecDiff.empty() && vecDiff.type() == CV_32FC3;
    for (int i = 1; i < n; ++i) {
        int bx = st.at<int>(i, cv::CC_STAT_LEFT);
        int by = st.at<int>(i, cv::CC_STAT_TOP);
        int bw = st.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = st.at<int>(i, cv::CC_STAT_HEIGHT);
        int barea = st.at<int>(i, cv::CC_STAT_AREA);
        if (barea < minBox || barea > maxBox) continue;
        cv::Rect rect(bx, by, bw, bh);
        cv::Mat lsl = lab(rect), msl = mask(rect), dsl = dE(rect);
        int rawpx = 0;
        double peak = 0.0, sumVal = 0.0, sumX = 0.0, sumY = 0.0, sumZ = 0.0, sumNorm = 0.0;
        for (int yy = 0; yy < bh; ++yy) {
            const int* lr = lsl.ptr<int>(yy);
            const uchar* mr = msl.ptr<uchar>(yy);
            const float* dr = dsl.ptr<float>(yy);
            for (int xx = 0; xx < bw; ++xx) {
                if (lr[xx] != i || !mr[xx]) continue;
                ++rawpx;
                double v = dr[xx];
                peak = std::max(peak, v);
                sumVal += v;
                if (hasVec) {
                    const cv::Vec3f& vv = vecDiff.at<cv::Vec3f>(by + yy, bx + xx);
                    sumX += vv[0]; sumY += vv[1]; sumZ += vv[2];
                    sumNorm += std::sqrt(double(vv[0] * vv[0] + vv[1] * vv[1] + vv[2] * vv[2]));
                }
            }
        }
        if (rawpx < minPx || peak < 0.90 * tHi) continue;
        const double hiThr = std::max(0.78 * peak, 0.82 * tHi);
        int highCount = 0, hx0 = W, hy0 = H, hx1 = -1, hy1 = -1;
        std::vector<cv::Point2f> highPts;
        std::vector<cv::Point2f> allPts;
        for (int yy = 0; yy < bh; ++yy) {
            const int* lr = lsl.ptr<int>(yy);
            const uchar* mr = msl.ptr<uchar>(yy);
            const float* dr = dsl.ptr<float>(yy);
            for (int xx = 0; xx < bw; ++xx) {
                if (lr[xx] != i || !mr[xx]) continue;
                int gx = bx + xx, gy = by + yy;
                allPts.emplace_back(float(gx), float(gy));
                if (double(dr[xx]) >= hiThr) {
                    ++highCount;
                    highPts.emplace_back(float(gx), float(gy));
                    hx0 = std::min(hx0, gx); hx1 = std::max(hx1, gx);
                    hy0 = std::min(hy0, gy); hy1 = std::max(hy1, gy);
                }
            }
        }
        if (highCount < 6) {
            highPts = allPts;
            hx0 = W; hy0 = H; hx1 = -1; hy1 = -1;
            for (const auto& pt : highPts) {
                hx0 = std::min(hx0, int(pt.x)); hx1 = std::max(hx1, int(pt.x));
                hy0 = std::min(hy0, int(pt.y)); hy1 = std::max(hy1, int(pt.y));
            }
        }
        if (highPts.empty() || hx1 < hx0 || hy1 < hy0) continue;
        cv::Point2f center;
        float cr = 0.0f;
        cv::minEnclosingCircle(highPts, center, cr);
        const double cx = center.x, cy = center.y;
        const double rad = std::max(double(P::MIN_RADIUS) * g, double(cr) + P::CIRCLE_MARGIN * g);
        if (cx < 2 || cy < 2 || cx >= W - 2 || cy >= H - 2) continue;
        if (excl.at<uchar>(roundInt(cy), roundInt(cx))) continue;
        // 找茬游戏不会圈里套圈：新差异圆把已有绿圈整个包进去的候选必是跨圈残差，不能当新差异
        bool enclosesRing = false;
        for (const auto& r : rings) {
            if (std::hypot(cx - r.cx, cy - r.cy) + r.r <= rad + P::EXIST_MARGIN * g) {
                enclosesRing = true;
                break;
            }
        }
        if (enclosesRing) continue;
        double coh = 0.0, meanNorm = 0.0;
        if (hasVec && rawpx > 0) {
            double mag = std::sqrt(sumX * sumX + sumY * sumY + sumZ * sumZ) / rawpx;
            meanNorm = sumNorm / rawpx;
            coh = std::min(1.2, std::max(0.0, mag / (meanNorm + 1e-6)));
        }
        const int cw = std::max(1, hx1 - hx0 + 1), ch = std::max(1, hy1 - hy0 + 1);
        const double aspect = double(std::max(cw, ch)) / double(std::min(cw, ch));
        const double meanVal = sumVal / std::max(1, rawpx);
        const double score = qualityScoreB(rawpx, peak, coh, aspect, meanVal, tHi);
        if (score < P::RESCUE_MIN_SCORE) continue;
        if (isShiftGhost(gA, gB, hx0, hy0, hx1, hy1, peak, tHi, g)) continue;
        Spot s;
        s.cx = cx; s.cy = cy; s.r = rad;
        s.ax = rad; s.ay = rad; s.angle = 0.0;
        s.bx0 = hx0; s.by0 = hy0; s.bx1 = hx1; s.by1 = hy1;
        s.peak = peak; s.rawpx = rawpx; s.parts = 1;
        s.subtle = false; s.small = true; s.thin = false; s.existing = false;
        s.rescued = true; s.score = score;
        cands.push_back(s);
    }
    std::stable_sort(cands.begin(), cands.end(), [](const Spot& a, const Spot& b) {
        return a.score > b.score;
    });
    for (const auto& s : cands) {
        if (int(picked.size()) >= need) break;
        bool dup = false;
        for (const auto& p : picked) {
            const double dx = s.cx - p.cx, dy = s.cy - p.cy;
            const double lim = 0.6 * (s.r + p.r);
            if (dx * dx + dy * dy < lim * lim) { dup = true; break; }
        }
        if (!dup) picked.push_back(s);
    }
    return picked;
}

// 细长边缘残差上紧贴端点的小凸起：整组细长笔画是 1px 级对齐残留（如盆沿亮线），
// 但端点外侧独立的小核心是真实局部差异（如盆沿右端被叶子遮住的一小块）。
// 返回用该小核心重建的 group；不满足条件返回 false。与 spot_diff._split_thin_edge_satellite 同源。
static bool splitThinEdgeSatellite(const Group& g, const cv::Mat& dE, const cv::Mat& valid,
                                   double tHi, double geom, Group& out) {
    const int H = dE.rows, W = dE.cols;
    const int xa = std::max(0, g.x0 - 2), ya = std::max(0, g.y0 - 2);
    const int xb = std::min(W - 1, g.x1 + 2), yb = std::min(H - 1, g.y1 + 2);
    if (xb < xa || yb < ya) return false;
    cv::Mat raw = cv::Mat::zeros(yb - ya + 1, xb - xa + 1, CV_8UC1);
    int rawSum = 0;
    for (int y = ya; y <= yb; ++y) {
        const float* drow = dE.ptr<float>(y);
        const uchar* vrow = valid.ptr<uchar>(y);
        uchar* rrow = raw.ptr<uchar>(y - ya);
        for (int x = xa; x <= xb; ++x) {
            if (vrow[x] != 0 && drow[x] > tHi) {
                rrow[x - xa] = 1;
                ++rawSum;
            }
        }
    }
    if (rawSum < 20) return false;
    cv::Mat md;
    cv::dilate(raw, md, cv::Mat::ones(2, 2, CV_8UC1));
    cv::Mat lab, stats, cents;
    const int n = cv::connectedComponentsWithStats(md, lab, stats, cents, 8, CV_32S);
    struct Comp {
        int area = 0, x0 = 0, y0 = 0, x1 = 0, y1 = 0;
        double cx = 0.0, cy = 0.0;
    };
    std::vector<Comp> comps;
    for (int i = 1; i < n; ++i) {
        int area = 0, bx0 = W, bx1 = -1, by0 = H, by1 = -1;
        double sx = 0.0, sy = 0.0;
        for (int y = ya; y <= yb; ++y) {
            const uchar* rrow = raw.ptr<uchar>(y - ya);
            const int* lrow = lab.ptr<int>(y - ya);
            for (int x = xa; x <= xb; ++x) {
                if (lrow[x - xa] == i && rrow[x - xa] != 0) {
                    ++area;
                    bx0 = std::min(bx0, x); bx1 = std::max(bx1, x);
                    by0 = std::min(by0, y); by1 = std::max(by1, y);
                    sx += x; sy += y;
                }
            }
        }
        if (area < 4) continue;
        Comp c;
        c.area = area; c.x0 = bx0; c.x1 = bx1; c.y0 = by0; c.y1 = by1;
        c.cx = sx / double(area); c.cy = sy / double(area);
        comps.push_back(c);
    }
    if (comps.empty()) return false;
    const Comp* mainC = &comps[0];
    for (const auto& c : comps) if (c.area > mainC->area) mainC = &c;
    const int mw = mainC->x1 - mainC->x0 + 1, mh = mainC->y1 - mainC->y0 + 1;
    const int mlong = std::max(mw, mh), mshort = std::max(1, std::min(mw, mh));
    if (mlong < 55.0 * geom || double(mlong) < 3.0 * double(mshort) ||
        double(mainC->area) / double(mlong) > 5.0 * geom) {
        return false;
    }
    const int satMin = std::max(12, int(std::lround(12.0 * geom)));
    const double satSide = 12.0 * geom, satDist = 10.0 * geom;
    const Comp* best = nullptr;
    for (const auto& c : comps) {
        if (&c == mainC || c.area < satMin) continue;
        const int cw = c.x1 - c.x0 + 1, ch = c.y1 - c.y0 + 1;
        if (double(std::max(cw, ch)) > satSide) continue;
        const int dx = std::max({mainC->x0 - c.x1, c.x0 - mainC->x1, 0});
        const int dy = std::max({mainC->y0 - c.y1, c.y0 - mainC->y1, 0});
        if (dx == 0 && dy == 0) continue;
        if (std::hypot(double(dx), double(dy)) > satDist) continue;
        if (best == nullptr || c.area > best->area) best = &c;
    }
    if (best == nullptr) return false;
    out = Group();
    out.x0 = best->x0; out.y0 = best->y0; out.x1 = best->x1; out.y1 = best->y1;
    out.rawpx = best->area;
    out.parts = 1;
    out.subtle = false;
    out.small = best->area < P::SMALL_MIN_PX;
    out.thin = false;
    out.edgeSat = true;
    out.peak = 0.0;
    for (int y = best->y0; y <= best->y1; ++y) {
        const float* drow = dE.ptr<float>(y);
        const uchar* vrow = valid.ptr<uchar>(y);
        for (int x = best->x0; x <= best->x1; ++x) {
            if (vrow[x] != 0 && drow[x] > tHi) {
                out.pts.emplace_back(x, y);
                if (drow[x] > out.peak) out.peak = drow[x];
            }
        }
    }
    return !out.pts.empty();
}

static double spotQualityScoreCpp(const Spot& s, const cv::Mat& vecDiff, double tHi) {
    if (s.score > 0.0) return s.score;
    double coh = 0.0, meanNorm = s.peak;
    if (!vecDiff.empty() && vecDiff.type() == CV_32FC3) {
        int x0 = std::max(0, s.bx0), y0 = std::max(0, s.by0);
        int x1 = std::min(vecDiff.cols - 1, s.bx1), y1 = std::min(vecDiff.rows - 1, s.by1);
        long long cnt = 0;
        double sx = 0.0, sy = 0.0, sz = 0.0, sn = 0.0;
        for (int y = y0; y <= y1; ++y) {
            for (int x = x0; x <= x1; ++x) {
                const cv::Vec3f& v = vecDiff.at<cv::Vec3f>(y, x);
                double n = std::sqrt(double(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
                if (n > 0.5 * tHi) {
                    ++cnt; sx += v[0]; sy += v[1]; sz += v[2]; sn += n;
                }
            }
        }
        if (cnt > 0) {
            meanNorm = sn / double(cnt);
            coh = std::min(1.2, std::max(0.0, std::sqrt(sx * sx + sy * sy + sz * sz) / (sn + 1e-6)));
        } else {
            meanNorm = 0.0;
        }
    }
    const int cw = std::max(1, s.bx1 - s.bx0 + 1), ch = std::max(1, s.by1 - s.by0 + 1);
    const double aspect = double(std::max(cw, ch)) / double(std::min(cw, ch));
    double sc = qualityScoreB(s.rawpx, s.peak, coh, aspect, meanNorm, tHi);
    if (s.edgeSat) sc += P::EDGE_SAT_BONUS;
    return sc;
}

DetectionResult detect(const cv::Mat& bgr, bool useOverlayMask) {
    auto t0 = std::chrono::steady_clock::now();
    DetectionResult res;
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        res.error = "输入不是有效的 BGR 图片";
        return res;
    }
    cv::Mat work = cropEmbeddedApp(bgr);
    res.image = work.clone();

    PanelSplit ps;
    std::string err;
    if (!findPanels(work, ps, err)) {
        res.error = err;
        return res;
    }
    res.panelA = ps.a;
    res.panelB = ps.b;
    const PanelRect& pA = ps.a;
    const PanelRect& pB = ps.b;
    Slots slotsEarly = readStatusSlots(work, pA.y0);
    cv::Mat A = work(cv::Rect(pA.x0, pA.y0, pA.x1 - pA.x0 + 1, pA.y1 - pA.y0 + 1)).clone();
    cv::Mat B = work(cv::Rect(pB.x0, pB.y0, pB.x1 - pB.x0 + 1, pB.y1 - pB.y0 + 1)).clone();

    Alignment al = alignPanels(A, B);
    if (al.A.empty() || al.B.empty() || al.A.size() != al.B.size()) {
        res.error = "画面对齐失败";
        return res;
    }
    res.method = al.method;
    res.info = al.info;
    const double geom = geomOf(al.A.cols);

    // 已有粗红提示圈（上下两幅一般各一个同位置圈）：不参与 ✓ 计数；新点落其内只标编号不重复画圈。
    std::vector<Ring> hintRings;
    for (int which = 0; which < 2; ++which) {
        std::vector<Ring> hr = redHintRings(which == 0 ? al.A : al.B);
        for (const auto& r : hr) {
            bool dup = false;
            for (const auto& h : hintRings) {
                const double dx = r.cx - h.cx, dy = r.cy - h.cy;
                const double lim = 0.4 * std::max(r.r, h.r);
                if (dx * dx + dy * dy < lim * lim) { dup = true; break; }
            }
            if (!dup) hintRings.push_back(r);
        }
    }

    cv::Mat valid;
    if (al.hasValid) {
        valid = al.valid.clone();
    } else {
        valid = cv::Mat::ones(al.A.size(), CV_8UC1) * 255;
    }
    cv::Mat validStat = valid.clone();   // 噪声统计/阈值估计用：避开整条覆盖层晕边带
    bool ovUsed = false;
    cv::Mat ovUnion;
    cv::Mat ovRawUnion;
    std::vector<Ring> ovRingsUnion;
    int ringsRecovered = 0;
    if (useOverlayMask) {
        for (int which = 0; which < 2; ++which) {
            const cv::Mat& panel = which == 0 ? al.A : al.B;
            std::vector<Ring> rings = overlayRings(panel);
            bool paleActive = false;
            // 槽位闭环①：顶部 ✓ 数大于识别环数时，先边界残缺弧恢复，再多尺度回退
            const int target = (slotsEarly.valid && slotsEarly.check > 0) ? std::min(48, slotsEarly.check) : 0;
            if (target > 0) {
                const size_t before = rings.size();
                if (int(rings.size()) < target) {
                    rings = recoverBorderRings(panel, rings, target, geom, true);
                    if (int(rings.size()) < target) {
                        rings = recoverBorderRings(panel, rings, target, geom, false);
                    }
                    ringsRecovered += int(rings.size() - before);
                    if (int(rings.size()) < target) {
                        rings = mergeRingLists(rings, overlayRings(panel, P::RING_SCALE_FALLBACK), geom);
                    }
                }
                // 槽位 ✓ 数就是画面里已圈出差异的总数：先按严格白芯/绿晕掩膜取最可信的 target 个。
                // 有些关卡原画圈是“实心亮绿带 + 细浅边”，没有粗白芯，严格掩膜会漏真圈、留下白衣类圆误检。
                // 用淡色掩膜对严格 top-target 做统一绿带质量复核；若不像完整绿环则改用淡色候选，谁绿带质量高用谁。
                std::vector<Ring> strictRanked = rankRings(panel, rings, false);
                if (int(strictRanked.size()) > target) strictRanked.resize(target);
                cv::Mat pCore, pGlow;
                ringMasks(panel, pCore, pGlow, true);
                auto paleBandScore = [&](const Ring& t) {
                    return ringBandGlow(pGlow, t.cx, t.cy, t.r) +
                           0.4 * ringBandCore(pCore, t.cx, t.cy, t.r);
                };
                double strictQ = 0.0;
                for (const auto& t : strictRanked) strictQ += paleBandScore(t);
                if (!strictRanked.empty()) strictQ /= double(strictRanked.size());
                if (int(strictRanked.size()) < target || strictQ < 0.95) {
                    std::vector<Ring> paleRanked = rankRings(panel, overlayRings(panel, P::RING_SCALE, true), true);
                    if (int(paleRanked.size()) > target) paleRanked.resize(target);
                    double paleQ = 0.0;
                    for (const auto& t : paleRanked) paleQ += paleBandScore(t);
                    if (!paleRanked.empty()) paleQ /= double(paleRanked.size());
                    const int need = std::min(target, std::max(1, int(strictRanked.size())));
                    if (int(paleRanked.size()) >= need && paleQ > strictQ * 1.05) {
                        rings = paleRanked;
                        paleActive = true;
                    }
                }
            }
            // 顶部 ✓ 数就是画面里原画绿圈的总数：环检测结果多于该数时，多出来的一律是误检环
            // （背景窗格/衣服/白瓷器上的类圆纹理）。误检环会屏蔽圈旁真实差异，还会把差异中心
            // 圈进“已圈出”圆盘判成老差异，必须按圆周覆盖率只保留最可信的 target 个。
            if (slotsEarly.valid && slotsEarly.check > 0 && int(rings.size()) > slotsEarly.check) {
                rings = rankRings(panel, rings, paleActive);
                rings.resize(slotsEarly.check);
            }
            if (rings.empty()) continue;
            ovRingsUnion.insert(ovRingsUnion.end(), rings.begin(), rings.end());
            cv::Mat raw = ringsToRaw(panel.size(), rings, geom);
            if (ovRawUnion.empty()) ovRawUnion = raw.clone();
            else cv::bitwise_or(ovRawUnion, raw, ovRawUnion);
            cv::Mat mValid;
            cv::dilate(raw, mValid, ellipseKernel(std::max(3, roundInt(P::OVERLAY_VALID_DILATE * geom))));
            valid.setTo(0, mValid);
            cv::Mat halo = overlayHalo(raw, geom);
            validStat.setTo(0, halo);
            if (ovUnion.empty()) ovUnion = halo.clone();
            else cv::bitwise_or(ovUnion, halo, ovUnion);
            ovUsed = true;
        }
    }

    cv::Mat vecDiff;
    cv::Mat dE = computeDE(al.A, al.B, valid, &vecDiff);
    Thresholds th = adaptiveThresholds(dE, validStat);
    std::vector<Blob> blobs = detectCandidates(dE, valid, th.t_hi, th.t_lo, geom);
    {
        std::vector<Blob> smoothBlobs = smoothColorCandidates(al.A, al.B, dE, valid, validStat, geom, blobs);
        blobs.insert(blobs.end(), smoothBlobs.begin(), smoothBlobs.end());
    }
    {
        std::vector<Blob> kept;
        kept.reserve(blobs.size());
        for (const auto& b : blobs) {
            if (isBorderOverlayStrip(b, al.A.cols, al.A.rows, geom)) continue;
            // 贴边半透明浅色水印/叠加层不是找茬差异：在合并前剔除，避免它把邻近真实差异/绿圈粘成一大块
            if (isBorderTranslucentOverlay(al.A, al.B, b.x0, b.y0, b.x1, b.y1, b.rawpx, geom)) continue;
            kept.push_back(b);
        }
        blobs.swap(kept);
    }

    cv::Mat edgeMap = cv::Mat::zeros(al.A.size(), CV_8UC1);
    cv::Mat grayA, grayB;
    for (int which = 0; which < 2; ++which) {
        cv::Mat g = grayOf(which == 0 ? al.A : al.B);
        cv::Mat gb;
        cv::GaussianBlur(g, gb, cv::Size(3, 3), 0.0);
        if (which == 0) grayA = gb; else grayB = gb;
        cv::Mat edges;
        cv::Canny(gb, edges, 40, 110);
        cv::bitwise_or(edgeMap, edges, edgeMap);
    }

    std::vector<Group> groups = mergeBlobs(blobs, edgeMap, dE, th.t_lo, ovRawUnion);
    if (!ovUnion.empty()) {
        // 圈边鬼影：强像素几乎全落在覆盖层晕边带内（如对齐差 1px 时圈描边抗锯齿边产生的细碎差），不是真实差异
        std::vector<Group> kept;
        kept.reserve(groups.size());
        for (const auto& g : groups) {
            int x0 = std::max(0, g.x0), y0 = std::max(0, g.y0);
            int x1 = std::min(al.A.cols - 1, g.x1), y1 = std::min(al.A.rows - 1, g.y1);
            int npx = 0, nh = 0;
            for (int yy = y0; yy <= y1; ++yy) {
                const float* drow = dE.ptr<float>(yy);
                const uchar* vrow = valid.ptr<uchar>(yy);
                const uchar* orow = ovUnion.ptr<uchar>(yy);
                for (int xx = x0; xx <= x1; ++xx) {
                    if (vrow[xx] != 0 && drow[xx] > th.t_hi) {
                        ++npx;
                        if (orow[xx] != 0) ++nh;
                    }
                }
            }
            if (npx >= P::GHOST_MIN_HI_PX && double(nh) >= P::GHOST_HALO_FRAC * double(npx)) continue;
            kept.push_back(g);
        }
        groups.swap(kept);
    }
    // 扁平淡弱细线是 1px 对齐/压缩留下的长水平边残差，非真实目标
    {
        std::vector<Group> kept;
        kept.reserve(groups.size());
        for (const auto& g : groups) {
            const int gw = g.x1 - g.x0 + 1;
            const int gh = std::max(1, g.y1 - g.y0 + 1);
            if (g.thin && double(gw) >= P::THIN_FLAT_ASPECT * double(gh) &&
                g.peak < P::THIN_FLAT_PEAK_X * th.t_hi) {
                continue;
            }
            kept.push_back(g);
        }
        groups.swap(kept);
    }
    const int Ha = al.A.rows, Wa = al.A.cols;
    const int existNoise = std::max(8, ga(P::EXIST_NOISE_PX, geom));
    auto buildSpot = [&](const Group& g, Spot& s) {
        s = Spot();
        if (!g.pts.empty()) {
            std::vector<cv::Point2f> pf;
            pf.reserve(g.pts.size());
            for (const auto& pt : g.pts) pf.emplace_back((float)pt.x, (float)pt.y);
            cv::RotatedRect rr = cv::minAreaRect(pf);
            s.cx = rr.center.x;
            s.cy = rr.center.y;
            double hw = 0.5 * std::max(double(rr.size.width), 2.0);
            double hh = 0.5 * std::max(double(rr.size.height), 2.0);
            // minAreaRect 的外接椭圆内切于旋转矩形，角上的差异像素会落出椭圆/压线：
            // 按点集在旋转坐标系下的最大归一化半径放大半轴，确保差异像素全部包住后再加描边余量。
            const double ar = double(rr.angle) * CV_PI / 180.0;
            const double ca = std::cos(ar), sa = std::sin(ar);
            double rnorm = 1.0;
            for (const auto& pt : pf) {
                double dx_ = double(pt.x) - s.cx, dy_ = double(pt.y) - s.cy;
                double lx = dx_ * ca + dy_ * sa;
                double ly = -dx_ * sa + dy_ * ca;
                double rn = std::hypot(lx / hw, ly / hh);
                if (rn > rnorm) rnorm = rn;
            }
            rnorm = std::min(std::max(rnorm, 1.0), 2.0);
            double ax = hw * rnorm + P::CIRCLE_MARGIN * geom;
            double ay = hh * rnorm + P::CIRCLE_MARGIN * geom;
            double mn = P::MIN_ELLIPSE_AXIS * geom;
            s.ax = std::max(ax, mn);
            s.ay = std::max(ay, mn);
            s.angle = rr.angle;
            s.r = std::max(s.ax, s.ay);
        } else {
            int w_ = g.x1 - g.x0 + 1, h_ = g.y1 - g.y0 + 1;
            s.cx = (g.x0 + g.x1) / 2.0;
            s.cy = (g.y0 + g.y1) / 2.0;
            double ax = 0.5 * w_ + P::CIRCLE_MARGIN * geom;
            double ay = 0.5 * h_ + P::CIRCLE_MARGIN * geom;
            double mn = P::MIN_ELLIPSE_AXIS * geom;
            s.ax = std::max(ax, mn);
            s.ay = std::max(ay, mn);
            s.angle = 0.0;
            s.r = std::max(s.ax, s.ay);
        }
        s.bx0 = g.x0; s.by0 = g.y0; s.bx1 = g.x1; s.by1 = g.y1;
        s.peak = g.peak;
        s.rawpx = g.rawpx;
        s.parts = g.parts;
        s.subtle = g.subtle;
        s.small = g.small;
        s.thin = g.thin;
        s.existing = false;
        s.noDraw = false;
        s.rescued = false;
        s.edgeSat = g.edgeSat;
        s.score = 0.0;
        if (!ovRingsUnion.empty()) {     // 候选中心落在原画已圈出绿圈圆盘内 → 老差异
            for (const auto& ring : ovRingsUnion) {
                const double dx = s.cx - ring.cx, dy = s.cy - ring.cy;
                const double reach = ring.r + P::EXIST_MARGIN * geom;
                if (dx * dx + dy * dy <= reach * reach) {
                    s.existing = true;
                    break;
                }
                // 硬约束：画出的圆不得把一个已有绿圈整个套在里面（找茬游戏不可能圈里套圈）
                if (std::hypot(dx, dy) + ring.r <= s.r + P::EXIST_MARGIN * geom) {
                    s.existing = true;
                    break;
                }
            }
        }
        if (!s.existing && !ovUnion.empty() && g.rawpx < existNoise) {
            // 极弱碎噪声（圈边/对齐残差）贴近绿圈时仍按邻近描边重叠兜底压掉，避免多出假红圈
            int xs0 = std::max(0, int(s.cx - s.r));
            int xs1 = std::min(Wa, int(s.cx + s.r) + 1);
            int ys0 = std::max(0, int(s.cy - s.r));
            int ys1 = std::min(Ha, int(s.cy + s.r) + 1);
            if (xs1 > xs0 && ys1 > ys0) {
                cv::Mat roi = ovUnion(cv::Rect(xs0, ys0, xs1 - xs0, ys1 - ys0));
                int ovPx = cv::countNonZero(roi);
                double ovRatio = double(ovPx) / double(roi.cols * roi.rows);
                s.existing = ovPx >= ga(P::EXIST_MIN_PX, geom) && ovRatio >= P::EXIST_MIN_RATIO;
            }
        }
        if (!s.existing) {
            for (const auto& hr : hintRings) {
                // 新红圈落在已有粗红提示圈内，或把提示圈整个套住：只保留编号，不重复画圈（禁止视觉圈套圈）
                const double dx = s.cx - hr.cx, dy = s.cy - hr.cy;
                const double reach = hr.r + P::EXIST_MARGIN * geom;
                if (dx * dx + dy * dy <= reach * reach ||
                    std::hypot(dx, dy) + hr.r <= s.r + P::EXIST_MARGIN * geom) {
                    s.noDraw = true;
                    break;
                }
            }
        }
    };
    std::vector<Spot> spots;
    spots.reserve(groups.size());
    for (const auto& g : groups) {
        Spot s;
        buildSpot(g, s);
        if (!s.existing) {
            // 细长边缘残差若在端点外侧带独立小核心，只保留该小核心（真实局部差异），避免大椭圆盖住整条盆沿；
            // 已落在原画绿圈里的组保持不动，避免把已圈出差异拆成新点。
            Group sg;
            if (splitThinEdgeSatellite(g, dE, valid, th.t_hi, geom, sg)) {
                Spot s2;
                buildSpot(sg, s2);
                if (!s2.existing) s = s2;
            }
        }
        spots.push_back(s);
    }

    // 槽位闭环②：新差异数量按顶部 ? 对齐——不足用局部噪声+多特征救援，超额按质量裁剪最低分
    int rescuedCount = 0, trimmedCount = 0;
    const bool slotsReliable = slotsEarly.valid &&
        !(slotsEarly.check == 0 && ovRingsUnion.size() >= 3);
    if (slotsReliable) {
        std::vector<Spot> newSpots;
        for (const auto& s : spots) if (!s.existing) newSpots.push_back(s);
        const int qwant = slotsEarly.question;
        if (int(newSpots.size()) < qwant) {
            std::vector<Spot> extra = rescueSpots(dE, vecDiff, valid, validStat, ovRingsUnion, spots,
                                                  th.t_hi, th.t_lo, th, geom, grayA, grayB,
                                                  qwant - int(newSpots.size()));
            rescuedCount = int(extra.size());
            spots.insert(spots.end(), extra.begin(), extra.end());
        } else if (int(newSpots.size()) > qwant) {
            std::vector<std::pair<double, int>> scored;   // (score, spot index)
            scored.reserve(newSpots.size());
            for (size_t i = 0; i < spots.size(); ++i) {
                if (spots[i].existing) continue;
                spots[i].score = spotQualityScoreCpp(spots[i], vecDiff, th.t_hi);
                scored.emplace_back(spots[i].score, int(i));
            }
            std::stable_sort(scored.begin(), scored.end(),
                             [](const std::pair<double, int>& a, const std::pair<double, int>& b) {
                                 return a.first > b.first;
                             });
            std::vector<uchar> keep(spots.size(), 0);
            for (int i = 0; i < std::min<int>(qwant, int(scored.size())); ++i) keep[scored[i].second] = 1;
            std::vector<Spot> kept;
            kept.reserve(spots.size());
            for (size_t i = 0; i < spots.size(); ++i) {
                if (spots[i].existing || keep[i]) kept.push_back(spots[i]);
                else ++trimmedCount;
            }
            spots.swap(kept);
        }
    }

    res.spots = std::move(spots);
    res.posAx = pA.x0 + al.posAx;
    res.posAy = pA.y0 + al.posAy;
    res.posBx = pB.x0 + al.posBx;
    res.posBy = pB.y0 + al.posBy;
    res.t_hi = th.t_hi;
    res.t_lo = th.t_lo;
    res.noise_med = th.med;
    res.noise_sigma = th.sigma;
    res.overlay = ovUsed;
    res.slots = slotsEarly;
    res.ringsRecovered = ringsRecovered;
    res.rescued = rescuedCount;
    res.trimmed = trimmedCount;
    auto t1 = std::chrono::steady_clock::now();
    res.ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return res;
}

cv::Mat draw(cv::Mat img, const DetectionResult& result, bool drawAll, bool rectMode) {
    std::vector<Spot> drawList;
    for (const auto& s : result.spots) {
        if (drawAll || !s.existing) drawList.push_back(s);
    }
    bool isNew = !drawAll; // default = new spots -> red rings
    if (rectMode) return drawBoxes(std::move(img), result, drawList, isNew);
    return drawRings(std::move(img), result, drawList, isNew);
}

bool encodeJpeg(const cv::Mat& bgr, std::vector<unsigned char>& out, int quality) {
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, quality};
    try {
        return cv::imencode(".jpg", bgr, out, params);
    } catch (...) {
        return false;
    }
}

AnnotateOutput annotateBuffer(const std::vector<unsigned char>& bytes,
                              bool useOverlayMask,
                              bool drawAll,
                              bool rectMode) {
    AnnotateOutput out;
    cv::Mat img;
    if (!decodeBytes(bytes, img, out.error)) return out;
    DetectionResult res = detect(img, useOverlayMask);
    if (!res.error.empty()) {
        out.error = res.error;
        out.result = std::move(res);
        return out;
    }
    cv::Mat vis = draw(res.image, res, drawAll, rectMode);
    std::vector<unsigned char> enc;
    if (!encodeJpeg(vis, enc, 92)) {
        out.error = "JPEG 编码失败";
        out.result = std::move(res);
        return out;
    }
    out.image = vis;
    out.jpeg = std::move(enc);
    out.result = std::move(res);
    return out;
}

} // namespace spotdiff