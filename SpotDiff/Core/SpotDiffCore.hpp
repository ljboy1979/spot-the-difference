//
//  SpotDiffCore.hpp
//  Pure C++/OpenCV port of spot_diff.py (v4).
//  No Apple / Python dependencies: can be compiled and tested on desktop OpenCV too.
//

#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace spotdiff {

struct Params {
    // ---- detection constants (keep in sync with spot_diff.py) ----
    static constexpr int    BLUR              = 3;
    static constexpr int    OPEN_K            = 3;
    static constexpr int    DILATE_K          = 13;
    static constexpr int    MIN_RAW_PX        = 80;
    static constexpr int    MIN_BOX_AREA      = 200;
    static constexpr int    SMALL_MIN_PX      = 25;
    static constexpr double SMALL_PEAK_X      = 1.5;
    static constexpr int    THIN_MIN_PX       = 12;
    static constexpr double THIN_PEAK_X       = 1.5;
    static constexpr int    THIN_GAP_K        = 13;
    static constexpr double THIN_SUPPORT_FRAC = 0.55;
    static constexpr int    THIN_SUPPORT_MIN  = 50;
    static constexpr double THIN_FLAT_ASPECT  = 3.0;
    static constexpr double THIN_FLAT_PEAK_X  = 1.65;
    static constexpr int    MERGE_GAP         = 45;
    static constexpr double MERGE_XOVR        = 0.50;
    static constexpr double MERGE_WIDTH_RATIO = 0.45; // 相邻大块窄轴不足宽轴该比例 → 两个独立物体，禁止合并
    static constexpr double EDGE_OCC_FRAC     = 0.15;
    static constexpr int    TINY_SIDE         = 20;
    static constexpr int    TINY_SIDE_STRICT  = 16;
    static constexpr double MID_K             = 0.72;
    static constexpr int    MID_MIN_AREA      = 110;
    static constexpr int    MID_CLOSE_K       = 9;
    static constexpr double MID_COVER_FRAC    = 0.15;
    static constexpr int    MID_EDGE_PAD      = 2;
    // (e) 平滑色差通道（与 spot_diff.py 同源）：只平滑 Lab 色度 a/b，保留 L 高频雕花
    static constexpr double SMOOTH_CHROMA_SIGMA = 5.0;
    static constexpr int    SMOOTH_CLOSE_K      = 7;
    static constexpr int    SMOOTH_MIN_PX       = 250;
    static constexpr int    SMOOTH_MIN_BOX      = 700;
    static constexpr double SMOOTH_MIN_COH      = 0.62;
    static constexpr double SMOOTH_MEAN_K       = 1.15;
    static constexpr double SMOOTH_MAX_ASPECT   = 4.0;
    static constexpr double SMOOTH_MIN_FILL     = 0.10;
    static constexpr double SMOOTH_COVER_FRAC   = 0.15;
    static constexpr int    GAP_DIRECT        = 24;
    static constexpr double BAND_QUIET_FRAC   = 0.12;
    static constexpr int    CIRCLE_MARGIN     = 12;
    static constexpr int    BOX_PAD           = 12;
    static constexpr int    BOX_THICK         = 10;
    static constexpr int    MIN_RADIUS        = 42;
    static constexpr int    RING_THICK        = 13;
    static constexpr int    EXIST_MIN_PX      = 200;
    static constexpr double EXIST_MIN_RATIO   = 0.10;
    static constexpr int    EXIST_NOISE_PX    = 25;
    static constexpr double EXIST_MARGIN      = 20.0;

    // 原画绿圈几何识别（白芯圆环模板 + 圆周白芯/绿晕覆盖率），与 spot_diff.py 保持同源
    static constexpr int    RING_CORE_G       = 232;
    static constexpr int    RING_CORE_R       = 195;
    static constexpr int    RING_CORE_B       = 180;
    static constexpr int    RING_CORE_CHROMA  = 70;
    static constexpr int    RING_GLOW_E       = 38;
    static constexpr int    RING_GLOW_G       = 210;
    static constexpr double RING_SCALE        = 0.5;
    static constexpr double RING_R_MIN        = 32.0;
    static constexpr double RING_R_MAX        = 180.0;
    static constexpr double RING_PAD_EXTRA    = 16.0;
    static constexpr double RING_SCORE_MIN    = 0.30;
    static constexpr double RING_CAND_MIN     = 0.30;
    static constexpr double RING_CORE_FRAC    = 0.65;
    static constexpr double RING_GLOW_FRAC    = 0.12;
    static constexpr double RING_NMS_DIST     = 14.0;
    static constexpr double RING_MERGE_DIST   = 30.0;
    static constexpr int    RING_STROKE       = 11;

    static constexpr double K_HI              = 8.0;
    static constexpr double K_LO              = 3.0;
    static constexpr double T_HI_MIN          = 12.0;
    static constexpr double T_HI_MAX          = 40.0;
    static constexpr double T_LO_MIN          = 6.0;
    static constexpr double T_LO_MAX          = 12.0;
    static constexpr int    SUBTLE_ERODE      = 9;
    static constexpr int    SUBTLE_MIN_PX     = 120;
    static constexpr double SHIFT_OK_FRAC     = 0.068;
    static constexpr double SHIFT_TRY_FRAC    = 0.020;
    static constexpr double HOMOG_IMPROVE     = 0.82;
    static constexpr double MIN_ELLIPSE_AXIS  = 22.0;
    static constexpr double EDGE_SAT_BONUS    = 5.0;  // 细长边缘残差端点外侧独立小核心的裁剪加分

    static constexpr int    OVERLAY_E         = 40;
    static constexpr int    OVERLAY_G         = 210;
    static constexpr int    OVERLAY_MIN_PX    = 1500;
    static constexpr int    OVERLAY_DILATE    = 17;
    static constexpr int    OVERLAY_VALID_DILATE = 5;
    static constexpr double GHOST_HALO_FRAC   = 0.85;
    static constexpr int    GHOST_MIN_HI_PX   = 10;
    static constexpr double OVERLAY_BARRIER_FRAC = 0.15; // 合并间隙内覆盖层像素占比 ≥ 该值则禁止跨绿圈合并
    static constexpr int    OVERLAY_CLOSE_K   = 5;   // 闭合绿圈描边小缺口的闭运算核；闭合后取内孔 = 绿圈包围区域

    // ---- 自适应/槽位闭环参数（与 spot_diff.py 同源）----
    static constexpr double GEOM_REF_W        = 1279.0;
    static constexpr double GEOM_MIN          = 0.5;
    static constexpr double GEOM_MAX          = 2.0;
    static constexpr double RING_SCALE_FALLBACK = 0.40;
    static constexpr double BORDER_BAND       = 40.0;
    static constexpr int    BORDER_MIN_PX     = 20;
    static constexpr double BORDER_FIT_TOL    = 8.0;
    static constexpr int    LOCAL_TILE        = 64;
    static constexpr double LOCAL_MIN_FRAC    = 0.60;
    static constexpr double RESCUE_K          = 0.72;
    static constexpr double RESCUE_MIN_MULT   = 1.15;
    static constexpr int    RESCUE_DILATE     = 9;
    static constexpr int    RESCUE_MIN_PX     = 12;
    static constexpr int    RESCUE_MAX_BOX    = 4200;
    static constexpr double RESCUE_MIN_SCORE  = 7.0;
    static constexpr double GHOST_SHIFT_RATIO = 0.55;
    static constexpr double GHOST_SHIFT_PEAK_X = 1.6;
};

struct Spot {
    double cx = 0.0;
    double cy = 0.0;
    double r = 42.0;           // max(ax, ay)：兼容旧逻辑/阅读顺序/数字字号
    double ax = 42.0, ay = 42.0, angle = 0.0; // 拟合椭圆半轴与角度（deg）
    int bx0 = 0, by0 = 0, bx1 = 0, by1 = 0; // inclusive diff pixel bbox
    double peak = 0.0;
    int rawpx = 0;
    int parts = 1;
    bool subtle = false;
    bool small = false;
    bool thin = false;
    bool existing = false;
    bool noDraw = false;       // 落在画面已有粗红提示圈内：照常计新差异，但只标编号不重复画圈（避免圈套圈）
    bool rescued = false;
    bool edgeSat = false;      // 由细长边缘残差端点外侧拆出的独立小核心
    double score = 0.0;
};

struct Slots {
    bool valid = false;
    int total = 0;
    int check = 0;
    int question = 0;
    std::string info;              // compact diagnostics shown when slot detection fails
};

struct PanelRect {
    int y0 = 0, y1 = -1, x0 = 0, x1 = -1;
};

struct DetectionResult {
    cv::Mat image;                 // original decoded BGR image
    std::vector<Spot> spots;       // all detected differences (existing + new)
    std::string method;            // shift / homography / affine
    std::string info;              // human readable alignment info
    double t_hi = 0.0, t_lo = 0.0;
    double noise_med = 0.0, noise_sigma = 0.0;
    bool overlay = false;
    Slots slots;
    PanelRect panelA, panelB;
    int posAx = 0, posAy = 0, posBx = 0, posBy = 0;
    int ringsRecovered = 0;
    int rescued = 0;
    int trimmed = 0;
    double ms = 0.0;
    std::string error;
};

struct AnnotateOutput {
    cv::Mat image;                 // annotated BGR image (empty on failure)
    std::vector<unsigned char> jpeg; // annotated JPEG bytes (empty on failure)
    DetectionResult result;
    std::string error;
};

// Full pipeline on an already decoded BGR 8-bit image.
DetectionResult detect(const cv::Mat& bgr, bool useOverlayMask = true);

// Draw rings (default) or rectangle boxes around spots.
// drawAll=false -> only spots not already circled on the original screenshot (red).
// drawAll=true  -> all spots in green (legacy --all behaviour).
cv::Mat draw(cv::Mat img, const DetectionResult& result, bool drawAll, bool rectMode);

// Decode (via cv::imdecode) -> detect -> draw -> JPEG encode.
AnnotateOutput annotateBuffer(const std::vector<unsigned char>& bytes,
                              bool useOverlayMask,
                              bool drawAll,
                              bool rectMode);

// Encode helper.
bool encodeJpeg(const cv::Mat& bgr, std::vector<unsigned char>& out, int quality = 92);

} // namespace spotdiff