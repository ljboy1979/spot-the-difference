#include <cstdio>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "SpotDiffCore.hpp"
using namespace spotdiff;
int main(int argc, char** argv) {
    printf("cv version: %s\n", CV_VERSION);
    for (int ai = 1; ai < argc; ++ai) {
        cv::Mat img = cv::imread(argv[ai], cv::IMREAD_COLOR);
        if (img.empty()) { printf("imread failed: %s\n", argv[ai]); continue; }
        printf("\n=== %s %dx%d ===\n", argv[ai], img.cols, img.rows);
        DetectionResult r = detect(img, true);
        printf("err='%s' method=%s info=%s\n", r.error.c_str(), r.method.c_str(), r.info.c_str());
        printf("thr t_hi=%.4f t_lo=%.4f med=%.4f sigma=%.4f ms=%.1f\n", r.t_hi, r.t_lo, r.noise_med, r.noise_sigma, r.ms);
        printf("slots valid=%d total=%d check=%d q=%d info=%s\n", (int)r.slots.valid, r.slots.total, r.slots.check, r.slots.question, r.slots.info.c_str());
        int newc = 0;
        for (auto& s : r.spots) if (!s.existing) ++newc;
        printf("spots=%zu new=%d\n", r.spots.size(), newc);
        for (size_t i = 0; i < r.spots.size(); ++i) {
            const Spot& s = r.spots[i];
            if (!s.existing || (std::abs(s.cx - 360) < 80 && std::abs(s.cy - 710) < 80))
                printf("  #%zu cx=%.2f cy=%.2f r=%.2f bbox=(%d,%d)-(%d,%d) raw=%d peak=%.2f parts=%d small=%d existing=%d\n",
                       i + 1, s.cx, s.cy, s.r, s.bx0, s.by0, s.bx1, s.by1, s.rawpx, s.peak, s.parts,
                       (int)s.small, (int)s.existing);
        }
    }
    return 0;
}
