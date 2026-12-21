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

// ---------------- 1. panel split ----------------

struct PanelSplit {
    PanelRect a, b;
};

static bool findPanels(const cv::Mat& img, PanelSplit& out, std::string& err) {
    const int H = img.rows, W = img.cols;
    std::vector<double> rowstd(H, 0.0);

    // numpy: img[:, ::4].std(axis=1).mean(axis=1) -- population std per channel
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
        double sum[3] = {0, 0, 0};
        double sq[3] = {0, 0, 0};
        int n = 0;
        for (int x = 0; x < W; x += 4) {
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
        std::ostringstream os;
        os << "未找到上下两幅画面 (runs=" << runs.size() << ")";
        err = os.str();
        return false;
    }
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
    std::vector<std::pair<int, int>> panels;
    for (const auto& pr : runs) {
        int s0 = pr.first, e0 = pr.second, top = s0;
        for (const auto& ar : attach) {
            if (mainSet.count(ar) || ar.second >= top) continue;
            // 上一面板已向下扩展到的片段属于上一面板，不能被下一面板的顶部回填抢走。
            if (!panels.empty() && ar.second <= panels.back().second) continue;
            if (top - ar.second - 1 > 60) break;
            top = ar.first;
        }
        while (top > 0 && rowstd[top - 1] > 20.0) --top;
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

static double alignQuality(const cv::Mat& Aa, const cv::Mat& Ba) {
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

    if (frac < P::SHIFT_OK_FRAC) {
        useShift();
        return al;
    }

    AlignResult hr = featureHomography(B, A);
    if (hr.ok) {
        al.A = A; al.B = hr.Bw;
        al.posAx = al.posAy = al.posBx = al.posBy = 0;
        al.method = "homography";
        al.hasValid = true;
        al.valid = hr.valid;
        std::ostringstream os;
        os << "{\"shift_frac\":" << frac << ",\"homography\":" << hr.info << "}";
        al.info = os.str();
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
static void ringMasks(const cv::Mat& panel, cv::Mat& core, cv::Mat& glow) {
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
            if (g >= P::RING_CORE_G && r >= P::RING_CORE_R && b >= P::RING_CORE_B &&
                (g - mn_rb) <= P::RING_CORE_CHROMA) {
                cr[x] = 1;
            }
            if ((g - std::max(r, b)) >= P::RING_GLOW_E && g >= P::RING_GLOW_G) {
                gr[x] = 1;
            }
        }
    }
}

static const std::vector<cv::Mat>& ringTemplates() {
    static const std::vector<cv::Mat> tpls = []() {
        std::vector<cv::Mat> v(P::RING_R_MAX - P::RING_R_MIN + 1);
        for (int r = P::RING_R_MIN; r <= P::RING_R_MAX; ++r) {
            const int R = 2 * r + 11;
            cv::Mat tpl = cv::Mat::zeros(R, R, CV_32F);
            cv::circle(tpl, cv::Point(R / 2, R / 2), r, cv::Scalar(1.0), 2);
            cv::GaussianBlur(tpl, tpl, cv::Size(3, 3), 0.8);
            v[r - P::RING_R_MIN] = tpl;
        }
        return v;
    }();
    return tpls;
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

// 几何识别原画绿色描边圈：白芯圆环模板匹配 + 圆周白芯/绿晕覆盖率验证，
// 与自然同色背景（亮绿天空/草叶/衣服）及纯白 App 标注圈区分。
static std::vector<Ring> overlayRings(const cv::Mat& panel) {
    std::vector<Ring> out;
    const int h = panel.rows, w = panel.cols;
    if (w < 16 || h < 16) return out;
    cv::Mat core, glow;
    ringMasks(panel, core, glow);
    const double sc = P::RING_SCALE;
    const int pad = P::RING_PAD;
    cv::Mat coreF;
    core.convertTo(coreF, CV_32F);
    cv::Mat cs;
    cv::resize(coreF, cs, cv::Size(), sc, sc, cv::INTER_AREA);
    cv::Mat csp;
    cv::copyMakeBorder(cs, csp, pad, pad, pad, pad, cv::BORDER_CONSTANT, cv::Scalar(0));
    const auto& tpls = ringTemplates();

    std::vector<RingCand> cands;
    const cv::Mat ones5 = cv::Mat::ones(5, 5, CV_8UC1);
    for (int r = P::RING_R_MIN; r <= P::RING_R_MAX; ++r) {
        const cv::Mat& tpl = tpls[r - P::RING_R_MIN];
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
    std::vector<RingCand> picked;
    for (const auto& c : cands) {
        if (c.rad < 32.0 || c.rad > 112.0) continue;
        bool suppressed = false;
        for (const auto& p : picked) {
            const double dx = c.cx - p.cx, dy = c.cy - p.cy;
            if (dx * dx + dy * dy < P::RING_NMS_DIST * P::RING_NMS_DIST &&
                std::fabs(c.rad - p.rad) < 8.0) {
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
    // 同心候选优先保留圆周覆盖率更高的真实外圈（避免脸部白眼睛凑出的内圈压过真圈）
    std::stable_sort(rings.begin(), rings.end(), [](const RingScored& a, const RingScored& b) {
        return (a.cf + 0.5 * a.gf) > (b.cf + 0.5 * b.gf);
    });
    std::vector<Ring> finalRings;
    for (const auto& t : rings) {
        bool merged = false;
        for (const auto& f : finalRings) {
            const double dx = t.cx - f.cx, dy = t.cy - f.cy;
            if (dx * dx + dy * dy < P::RING_MERGE_DIST * P::RING_MERGE_DIST) {
                merged = true;
                break;
            }
        }
        if (!merged) finalRings.push_back({t.cx, t.cy, t.rad});
    }
    out.swap(finalRings);
    return out;
}

static cv::Mat ringsToRaw(cv::Size size, const std::vector<Ring>& rings) {
    if (rings.empty()) return cv::Mat();
    cv::Mat m = cv::Mat::zeros(size, CV_8UC1);
    for (const auto& r : rings) {
        cv::circle(m, cv::Point(roundInt(r.cx), roundInt(r.cy)), roundInt(r.r), cv::Scalar(255), P::RING_STROKE);
    }
    return m;
}

// 亮绿色覆盖层 → 几何识别出的绿圈描边 mask（未膨胀）；无绿圈返回空 Mat
static cv::Mat overlayRaw(const cv::Mat& panel) {
    return ringsToRaw(panel.size(), overlayRings(panel));
}

// 覆盖层晕边带：原始像素膨胀 OVERLAY_DILATE（用于已圈出分类/鬼影过滤/统计避让）
static cv::Mat overlayHalo(const cv::Mat& raw) {
    cv::Mat out;
    cv::dilate(raw, out, ellipseKernel(P::OVERLAY_DILATE));
    return out;
}

// 覆盖层原始像素 → 描边 + 被封闭绿圈围住的内部区域（与 spot_diff.py overlay_filled 一致）。
// 闭运算弥合抗锯齿/压缩断口，再按轮廓层级填充内孔；用于判断候选中心是否落在已有绿圈内部。
static cv::Mat overlayFilled(const cv::Mat& raw) {
    cv::Mat closed;
    cv::morphologyEx(raw, closed, cv::MORPH_CLOSE, ellipseKernel(P::OVERLAY_CLOSE_K));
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

static cv::Mat computeDE(const cv::Mat& Aa, const cv::Mat& Ba, const cv::Mat& usable) {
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
    cv::Mat dE(h, w, CV_32FC1, cv::Scalar(0));
    const float scale = 100.0f / 255.0f;
    for (int y = 0; y < h; ++y) {
        const cv::Vec3f* pa = La.ptr<cv::Vec3f>(y);
        const cv::Vec3f* pb = Lb.ptr<cv::Vec3f>(y);
        const uchar* urow = usable.ptr<uchar>(y);
        float* drow = dE.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            float v = 0.0f;
            if (urow[x] != 0 && y >= 6 && y < h - 18 && x >= 3 && x < w - 3) {
                float dl = pa[x][0] * scale - pb[x][0] * scale;
                float da = pa[x][1] - pb[x][1];
                float db = pa[x][2] - pb[x][2];
                v = std::sqrt(dl * dl + da * da + db * db);
            }
            drow[x] = v;
        }
    }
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
                                          double t_hi, double t_lo) {
    std::vector<Blob> blobs;
    const int H = dE.rows, W = dE.cols;

    // (a) strong threshold
    cv::Mat m_hi = thresholdMask(dE, usable, t_hi);
    cv::morphologyEx(m_hi, m_hi, cv::MORPH_OPEN, rectKernel(P::OPEN_K));
    cv::Mat md;
    cv::dilate(m_hi, md, ellipseKernel(P::DILATE_K));
    {
        cv::Mat lab, stats, cents;
        int n = cv::connectedComponentsWithStats(md, lab, stats, cents, 8, CV_32S);
        for (int i = 1; i < n; ++i) {
            int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
            int barea = stats.at<int>(i, cv::CC_STAT_AREA);
            if (barea < P::MIN_BOX_AREA) continue;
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
            if (rawpx < P::SMALL_MIN_PX) continue;
            if (rawpx < P::MIN_RAW_PX && peak < P::SMALL_PEAK_X * t_hi) continue;
            Blob b;
            b.x0 = minx; b.y0 = miny; b.x1 = maxx; b.y1 = maxy;
            b.rawpx = rawpx; b.peak = peak;
            b.source = rawpx >= P::MIN_RAW_PX ? "hi" : "small";
            b.pts = std::move(pts);
            blobs.push_back(std::move(b));
        }
    }

    // (b) weak threshold, thick region only
    {
        cv::Mat m_lo = thresholdMask(dE, usable, t_lo);
        cv::morphologyEx(m_lo, m_lo, cv::MORPH_OPEN, rectKernel(P::OPEN_K));
        cv::Mat thick;
        cv::erode(m_lo, thick, ellipseKernel(P::SUBTLE_ERODE));
        cv::Mat lab2, stats2, cents2;
        int n2 = cv::connectedComponentsWithStats(m_lo, lab2, stats2, cents2, 8, CV_32S);
        for (int i = 1; i < n2; ++i) {
            int bx = stats2.at<int>(i, cv::CC_STAT_LEFT);
            int by = stats2.at<int>(i, cv::CC_STAT_TOP);
            int bw = stats2.at<int>(i, cv::CC_STAT_WIDTH);
            int bh = stats2.at<int>(i, cv::CC_STAT_HEIGHT);
            int barea = stats2.at<int>(i, cv::CC_STAT_AREA);
            if (barea < std::max(P::MIN_RAW_PX, 200)) continue;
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
            if (thickCount < P::SUBTLE_MIN_PX) continue;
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
        cv::dilate(m_raw, mt_d, ellipseKernel(P::THIN_GAP_K));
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
            if (rawpx < P::THIN_MIN_PX) continue;
            if (peak < P::THIN_PEAK_X * t_hi) continue;

            const int pad = 40;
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
            if (li == 0 || statss.at<int>(li, cv::CC_STAT_AREA) < P::THIN_SUPPORT_MIN) continue;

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
        cv::morphologyEx(m_mid, m_mid, cv::MORPH_OPEN, rectKernel(P::OPEN_K));
        cv::morphologyEx(m_mid, m_mid, cv::MORPH_CLOSE, ellipseKernel(P::MID_CLOSE_K));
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
            if (barea < P::MID_MIN_AREA) continue;
            if (bx <= P::MID_EDGE_PAD || by <= P::MID_EDGE_PAD ||
                bx + bw >= W - P::MID_EDGE_PAD || by + bh >= H - P::MID_EDGE_PAD) continue;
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
            if (rawpx < P::SMALL_MIN_PX) continue;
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

// ---------------- 5. merge blobs ----------------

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
        if (gap_y > 0) {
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
        if (gap_y > 0) {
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
            int x0 = std::max(a.x0, b.x0), x1 = std::min(a.x1, b.x1);
            int y0 = std::min(a.y1, b.y1) + 1, y1 = std::max(a.y0, b.y0) - 1;
            return bandHasContent(x0, x1, y0, y1, gap_y);
        }
        if (0 <= gap_x && gap_x <= mergeGap && oy >= P::MERGE_XOVR * std::min(ah, bh)) {
            if (tiny(ai) || tiny(bi) || gap_x <= 1) return true;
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

static Slots readStatusSlots(const cv::Mat& img, int a0) {
    Slots res;
    // 槽位尺寸阈值按画面宽度归一（基准 1279），避免高/低分辨率截图字形超出固定像素上下限而整体漏识
    const double sc = std::max(0.35, std::min(8.0, img.cols / 1279.0));
    int y0 = std::max(0, a0 - int(220 * sc));
    int y1 = std::min(img.rows, a0 + int(110 * sc)); // 槽位行可能紧贴面板 A，甚至被算进画面上沿，上下留足余量
    if (y1 <= y0) { res.info = "no-window"; return res; }
    cv::Mat reg = img(cv::Rect(0, y0, img.cols, y1 - y0));
    const int Hr = reg.rows, Wr = reg.cols;
    if (Hr < 20 || Wr < 20) { res.info = "small"; return res; }

    // 1) 徽章识别：绿色圆徽章 = 已找到 ✓，同一行的灰色圆徽章 = 待找 ?。
    //    直接按颜色/几何找徽章，不依赖白色字形亮度阈值，画面偏暗或色温偏差时仍稳定。
    cv::Mat gm = cv::Mat::zeros(Hr, Wr, CV_8UC1);
    cv::Mat grm = cv::Mat::zeros(Hr, Wr, CV_8UC1);
    for (int y = 0; y < Hr; ++y) {
        const cv::Vec3b* row = reg.ptr<cv::Vec3b>(y);
        uchar* gp = gm.ptr<uchar>(y);
        uchar* pp = grm.ptr<uchar>(y);
        for (int x = 0; x < Wr; ++x) {
            int b = row[x][0], g = row[x][1], r = row[x][2];
            int mx = std::max({b, g, r}), mn = std::min({b, g, r});
            if (g - std::max(r, b) > 30 && g > 80) gp[x] = 255;
            if (mx < 235 && mx > 90 && (mx - mn) < 25) pp[x] = 255;
        }
    }
    cv::Mat lab, stats, cents;
    int n = cv::connectedComponentsWithStats(gm, lab, stats, cents, 8, CV_32S);
    const double gdmin = 45 * sc, gdmax = 100 * sc;
    const double gamin = 1200 * sc * sc, gamax = 6500 * sc * sc;
    struct Badge { double cx, cy; };
    std::vector<Badge> greens;
    for (int i = 1; i < n; ++i) {
        int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (!(bw >= gdmin && bw <= gdmax && bh >= gdmin && bh <= gdmax)) continue;
        if (!(area >= gamin && area <= gamax)) continue;
        double ratio = double(bw) / double(bh);
        if (ratio < 0.75 || ratio > 1.33) continue;
        greens.push_back({cents.at<double>(i, 0), cents.at<double>(i, 1)});
    }
    int ng = int(greens.size());
    int gRow = 0;
    if (ng >= 3) {
        std::vector<int> bestBand;
        for (int i = 0; i < ng; ++i) {
            std::vector<int> band;
            for (int j = 0; j < ng; ++j) {
                if (std::abs(greens[j].cy - greens[i].cy) <= 25 * sc) band.push_back(j);
            }
            if (band.size() > bestBand.size()) bestBand = band;
        }
        gRow = int(bestBand.size());
        if (bestBand.size() >= 3) {
            double rowCy = 0.0;
            for (int idx : bestBand) rowCy += greens[idx].cy;
            rowCy /= double(bestBand.size());
            cv::Mat glab, gstats, gcents;
            int n2 = cv::connectedComponentsWithStats(grm, glab, gstats, gcents, 8, CV_32S);
            int q = 0;
            for (int j = 1; j < n2; ++j) {
                int bw = gstats.at<int>(j, cv::CC_STAT_WIDTH);
                int bh = gstats.at<int>(j, cv::CC_STAT_HEIGHT);
                int area = gstats.at<int>(j, cv::CC_STAT_AREA);
                double ccy = gcents.at<double>(j, 1);
                if (std::abs(ccy - rowCy) > 25 * sc) continue;
                if (!(bw >= 50 * sc && bw <= 100 * sc && bh >= 50 * sc && bh <= 100 * sc)) continue;
                if (!(area >= 1500 * sc * sc && area <= 6000 * sc * sc)) continue;
                double ratio = double(bw) / double(bh);
                if (ratio < 0.7 || ratio > 1.43) continue;
                ++q;
            }
            res.valid = true;
            res.check = int(bestBand.size());
            res.question = q;
            res.total = res.check + q;
            res.info = "badge g=" + std::to_string(res.check) + " q=" + std::to_string(q);
            return res;
        }
    }

    // 2) 回退：白色字形（旧版纯灰/白徽章 UI 没有绿色徽章）
    std::string dbg = "badge ng=" + std::to_string(ng) + " row=" + std::to_string(gRow);
    const double amin = 55.0 * sc * sc, amax = 900.0 * sc * sc;
    const double dmin = 7.0 * sc, dmax = 60.0 * sc;
    const int pad = int(std::lround(9 * sc));
    const double maxGapY = 18 * sc;
    const double rowTol = 25 * sc;

    cv::Mat wm = cv::Mat::zeros(Hr, Wr, CV_8UC1);
    for (int y = 0; y < Hr; ++y) {
        const cv::Vec3b* row = reg.ptr<cv::Vec3b>(y);
        uchar* wr = wm.ptr<uchar>(y);
        for (int x = 0; x < Wr; ++x) {
            int mn = std::min({int(row[x][0]), int(row[x][1]), int(row[x][2])});
            if (mn > 195) wr[x] = 255;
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
        double sum[3] = {0, 0, 0};
        long long cnt = 0;
        for (int yy = y0e; yy < y1e; ++yy) {
            const cv::Vec3b* row = reg.ptr<cv::Vec3b>(yy);
            for (int xx = x0e; xx < x1e; ++xx) {
                if (xx >= bx && xx < bx + bw && yy >= by && yy < by + bh) continue;
                for (int c = 0; c < 3; ++c) sum[c] += row[xx][c];
                ++cnt;
            }
        }
        if (cnt == 0) continue;
        double meanB = sum[0] / cnt, meanG = sum[1] / cnt, meanR = sum[2] / cnt;
        double e = meanG - std::max(meanB, meanR);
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
    int ck = 0;
    for (size_t idx : best) {
        if (slots[idx].e >= 20.0) ++ck;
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
    struct C { int x, y, r; };
    std::vector<C> circles;
    for (const auto& s : drawList) {
        circles.push_back({int(result.posAx + s.cx), int(result.posAy + s.cy), int(s.r)});
        circles.push_back({int(result.posBx + s.cx), int(result.posBy + s.cy), int(s.r)});
    }
    for (const auto& c : circles) {
        cv::circle(overlay, cv::Point(c.x, c.y), c.r, glow, P::RING_THICK + 8, cv::LINE_AA);
    }
    cv::addWeighted(overlay, 0.35, vis, 0.65, 0, vis);
    for (const auto& c : circles) {
        cv::circle(vis, cv::Point(c.x, c.y), c.r, color, P::RING_THICK, cv::LINE_AA);
        int innerR = c.r - P::RING_THICK / 2 - 1;
        int innerT = std::max(2, P::RING_THICK / 2 - 3);
        if (innerR > 0) {
            cv::circle(vis, cv::Point(c.x, c.y), innerR, inner, innerT, cv::LINE_AA);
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

DetectionResult detect(const cv::Mat& bgr, bool useOverlayMask) {
    auto t0 = std::chrono::steady_clock::now();
    DetectionResult res;
    if (bgr.empty() || bgr.type() != CV_8UC3) {
        res.error = "输入不是有效的 BGR 图片";
        return res;
    }
    res.image = bgr.clone();

    PanelSplit ps;
    std::string err;
    if (!findPanels(bgr, ps, err)) {
        res.error = err;
        return res;
    }
    res.panelA = ps.a;
    res.panelB = ps.b;
    const PanelRect& pA = ps.a;
    const PanelRect& pB = ps.b;
    cv::Mat A = bgr(cv::Rect(pA.x0, pA.y0, pA.x1 - pA.x0 + 1, pA.y1 - pA.y0 + 1)).clone();
    cv::Mat B = bgr(cv::Rect(pB.x0, pB.y0, pB.x1 - pB.x0 + 1, pB.y1 - pB.y0 + 1)).clone();

    Alignment al = alignPanels(A, B);
    if (al.A.empty() || al.B.empty() || al.A.size() != al.B.size()) {
        res.error = "画面对齐失败";
        return res;
    }
    res.method = al.method;
    res.info = al.info;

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
    if (useOverlayMask) {
        for (int which = 0; which < 2; ++which) {
            const cv::Mat& panel = which == 0 ? al.A : al.B;
            std::vector<Ring> rings = overlayRings(panel);
            if (rings.empty()) continue;
            ovRingsUnion.insert(ovRingsUnion.end(), rings.begin(), rings.end());
            cv::Mat raw = ringsToRaw(panel.size(), rings);
            if (ovRawUnion.empty()) ovRawUnion = raw.clone();
            else cv::bitwise_or(ovRawUnion, raw, ovRawUnion);
            cv::Mat mValid;
            cv::dilate(raw, mValid, ellipseKernel(P::OVERLAY_VALID_DILATE));
            valid.setTo(0, mValid);
            cv::Mat halo = overlayHalo(raw);
            validStat.setTo(0, halo);
            if (ovUnion.empty()) ovUnion = halo.clone();
            else cv::bitwise_or(ovUnion, halo, ovUnion);
            ovUsed = true;
        }
    }

    cv::Mat dE = computeDE(al.A, al.B, valid);
    Thresholds th = adaptiveThresholds(dE, validStat);
    std::vector<Blob> blobs = detectCandidates(dE, valid, th.t_hi, th.t_lo);

    cv::Mat edgeMap = cv::Mat::zeros(al.A.size(), CV_8UC1);
    for (int which = 0; which < 2; ++which) {
        cv::Mat g = grayOf(which == 0 ? al.A : al.B);
        cv::Mat gb;
        cv::GaussianBlur(g, gb, cv::Size(3, 3), 0.0);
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
            if (npx > 0 && double(nh) >= P::GHOST_HALO_FRAC * double(npx)) continue;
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
    std::vector<Spot> spots;
    spots.reserve(groups.size());
    for (const auto& g : groups) {
        Spot s;
        if (!g.pts.empty()) {
            std::vector<cv::Point2f> pf;
            pf.reserve(g.pts.size());
            for (const auto& pt : g.pts) pf.emplace_back((float)pt.x, (float)pt.y);
            cv::Point2f center;
            float radius = 0.0f;
            cv::minEnclosingCircle(pf, center, radius);
            s.cx = center.x;
            s.cy = center.y;
            s.r = std::max<double>(P::MIN_RADIUS, double(radius) + P::CIRCLE_MARGIN);
        } else {
            int w_ = g.x1 - g.x0 + 1, h_ = g.y1 - g.y0 + 1;
            s.cx = (g.x0 + g.x1) / 2.0;
            s.cy = (g.y0 + g.y1) / 2.0;
            s.r = std::max<double>(P::MIN_RADIUS, 0.5 * std::max(w_, h_) + P::CIRCLE_MARGIN);
        }
        s.bx0 = g.x0; s.by0 = g.y0; s.bx1 = g.x1; s.by1 = g.y1;
        s.peak = g.peak;
        s.rawpx = g.rawpx;
        s.parts = g.parts;
        s.subtle = g.subtle;
        s.small = g.small;
        s.thin = g.thin;
        s.existing = false;
        if (!ovRingsUnion.empty()) {     // 候选中心落在原画已圈出绿圈圆盘内 → 老差异
            for (const auto& ring : ovRingsUnion) {
                const double dx = s.cx - ring.cx, dy = s.cy - ring.cy;
                const double reach = ring.r + P::EXIST_MARGIN;
                if (dx * dx + dy * dy <= reach * reach) {
                    s.existing = true;
                    break;
                }
            }
        }
        if (!s.existing && !ovUnion.empty() && g.rawpx < P::EXIST_NOISE_PX) {
            // 极弱碎噪声（圈边/对齐残差）贴近绿圈时仍按邻近描边重叠兜底压掉，避免多出假红圈
            int xs0 = std::max(0, int(s.cx - s.r));
            int xs1 = std::min(Wa, int(s.cx + s.r) + 1);
            int ys0 = std::max(0, int(s.cy - s.r));
            int ys1 = std::min(Ha, int(s.cy + s.r) + 1);
            if (xs1 > xs0 && ys1 > ys0) {
                cv::Mat roi = ovUnion(cv::Rect(xs0, ys0, xs1 - xs0, ys1 - ys0));
                int ovPx = cv::countNonZero(roi);
                double ovRatio = double(ovPx) / double(roi.cols * roi.rows);
                s.existing = ovPx >= P::EXIST_MIN_PX && ovRatio >= P::EXIST_MIN_RATIO;
            }
        }
        spots.push_back(s);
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
    res.slots = readStatusSlots(bgr, pA.y0);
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
    cv::Mat vis = draw(img, res, drawAll, rectMode);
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