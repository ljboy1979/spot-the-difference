#include <algorithm>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "SpotDiffCore.hpp"

using namespace spotdiff;

static Slots diagSlots(const cv::Mat& img, int a0, int thr) {
    Slots res;
    const double sc = std::max(0.5, std::min(2.5, img.cols / 1279.0));
    int y0 = std::max(0, a0 - int(220 * sc));
    int y1 = std::min(img.rows, a0 + int(110 * sc));
    printf("diag thr=%d cols=%d rows=%d sc=%.4f a0=%d window=[%d,%d)\n",
           thr, img.cols, img.rows, sc, a0, y0, y1);
    if (y1 <= y0) return res;
    cv::Mat reg = img(cv::Rect(0, y0, img.cols, y1 - y0));
    const int Hr = reg.rows, Wr = reg.cols;
    if (Hr < 20 || Wr < 20) return res;
    const double amin = 55.0 * sc * sc, amax = 900.0 * sc * sc;
    const double dmin = 7.0 * sc, dmax = 60.0 * sc;
    const int pad = int(std::lround(9 * sc));
    const double maxGapY = 18 * sc;
    const double rowTol = 25 * sc;

    cv::Mat wm = cv::Mat::zeros(Hr, Wr, CV_8UC1);
    int whitePx = 0;
    for (int y = 0; y < Hr; ++y) {
        const cv::Vec3b* row = reg.ptr<cv::Vec3b>(y);
        uchar* wr = wm.ptr<uchar>(y);
        for (int x = 0; x < Wr; ++x) {
            int mn = std::min({int(row[x][0]), int(row[x][1]), int(row[x][2])});
            if (mn > thr) { wr[x] = 255; ++whitePx; }
        }
    }
    cv::Mat lab, stats, cents;
    int n = cv::connectedComponentsWithStats(wm, lab, stats, cents, 8, CV_32S);
    printf("  whitePx=%d compsTotal=%d\n", whitePx, n - 1);
    struct Comp {
        int x0, y0, x1, y1;
        double e;
    };
    std::vector<Comp> comps;
    int passTarget = 0;
    for (int i = 1; i < n; ++i) {
        int bx = stats.at<int>(i, cv::CC_STAT_LEFT);
        int by = stats.at<int>(i, cv::CC_STAT_TOP);
        int bw = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int bh = stats.at<int>(i, cv::CC_STAT_HEIGHT);
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        bool ok = (area >= amin && area <= amax && bw >= dmin && bw <= dmax && bh >= dmin && bh <= dmax);
        if (!ok) continue;
        ++passTarget;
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
        if (comps.size() <= 20) {
            printf("    cand i=%d box=(%d,%d %dx%d) area=%d e=%.1f\n", i, bx, by, bw, bh, area, e);
        }
    }
    printf("  compsPassSize=%zu\n", comps.size());
    if (comps.empty()) return res;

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
    for (size_t i = 0; i < slots.size(); ++i) cy[i] = 0.5 * (slots[i].y0 + slots[i].y1);
    std::vector<size_t> best;
    for (size_t i = 0; i < slots.size(); ++i) {
        std::vector<size_t> band;
        for (size_t j = 0; j < slots.size(); ++j) {
            if (std::abs(cy[j] - cy[i]) <= rowTol) band.push_back(j);
        }
        if (band.size() > best.size()) best = band;
    }
    printf("  merged=%zu bestBand=%zu\n", slots.size(), best.size());
    if (best.empty()) return res;
    for (size_t idx : best) {
        printf("    slot box=(%d,%d %dx%d) yc=%.1f e=%.1f\n", slots[idx].x0, slots[idx].y0,
               slots[idx].x1 - slots[idx].x0, slots[idx].y1 - slots[idx].y0, cy[idx], slots[idx].e);
    }
    if (best.size() < 3) return res;
    int ck = 0;
    for (size_t idx : best) if (slots[idx].e >= 20.0) ++ck;
    res.valid = true;
    res.total = static_cast<int>(best.size());
    res.check = ck;
    res.question = res.total - ck;
    return res;
}

int main(int argc, char** argv) {
    if (argc < 2) { printf("usage: engine-diag <image>\n"); return 1; }
    cv::Mat img = cv::imread(argv[1], cv::IMREAD_COLOR);
    if (img.empty()) { printf("imread failed\n"); return 1; }
    printf("cv version: %s\n", CV_VERSION);
    printf("img: %dx%d type=%d()\n", img.cols, img.rows, img.type());
    DetectionResult r = detect(img, true);
    printf("detect: err='%s' spots=%zu method=%s panelA=(%d,%d)-(%d,%d) posA=(%d,%d)\n",
           r.error.c_str(), r.spots.size(), r.method.c_str(),
           r.panelA.x0, r.panelA.y0, r.panelA.x1, r.panelA.y1, r.posAx, r.posAy);
    printf("engine slots: valid=%d total=%d check=%d question=%d\n",
           (int)r.slots.valid, r.slots.total, r.slots.check, r.slots.question);

    // Test the exact path used by the app: annotateBuffer(bytes, true, false, false)
    {
        FILE* f = fopen(argv[1], "rb");
        if (f) {
            fseek(f, 0, SEEK_END);
            long sz = ftell(f);
            fseek(f, 0, SEEK_SET);
            std::vector<unsigned char> bytes(sz);
            if (fread(bytes.data(), 1, sz, f) == (size_t)sz) {
                AnnotateOutput out = annotateBuffer(bytes, true, false, false);
                printf("annotateBuffer: err='%s' jpeg=%zu spots=%zu slots valid=%d total=%d check=%d question=%d\n",
                       out.error.c_str(), out.jpeg.size(), out.result.spots.size(),
                       (int)out.result.slots.valid, out.result.slots.total,
                       out.result.slots.check, out.result.slots.question);
            }
            fclose(f);
        }
    }

    // Test resized / re-encoded variants through annotateBuffer
    for (int w : {1080, 1179, 1206, 1284, 1290, 1320, 1440}) {
        int h = (int)std::lround(img.rows * (double)w / img.cols);
        cv::Mat rs;
        cv::resize(img, rs, cv::Size(w, h), 0, 0, w < img.cols ? cv::INTER_AREA : cv::INTER_CUBIC);
        std::vector<unsigned char> jb;
        cv::imencode(".jpg", rs, jb, {cv::IMWRITE_JPEG_QUALITY, 85});
        AnnotateOutput out = annotateBuffer(jb, true, false, false);
        printf("variant %dx%d jpg85: spots=%zu slots valid=%d total=%d check=%d question=%d\n",
               w, h, out.result.spots.size(), (int)out.result.slots.valid,
               out.result.slots.total, out.result.slots.check, out.result.slots.question);
        std::vector<unsigned char> pb;
        cv::imencode(".png", rs, pb);
        AnnotateOutput out2 = annotateBuffer(pb, true, false, false);
        printf("variant %dx%d png: spots=%zu slots valid=%d total=%d check=%d question=%d\n",
               w, h, out2.result.spots.size(), (int)out2.result.slots.valid,
               out2.result.slots.total, out2.result.slots.check, out2.result.slots.question);
    }

    for (int thr : {195, 180, 160, 140, 120}) {
        Slots s = diagSlots(img, r.panelA.y0, thr);
        printf("=> thr=%d valid=%d total=%d check=%d question=%d\n",
               thr, (int)s.valid, s.total, s.check, s.question);
    }
    return 0;
}