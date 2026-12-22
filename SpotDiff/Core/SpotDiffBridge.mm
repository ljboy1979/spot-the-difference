//
//  SpotDiffBridge.mm
//  Objective-C++ bridge between Swift UI and the shared C++/OpenCV engine.
//

#import "SpotDiffBridge.h"
#import "SpotDiffCore.hpp"

@interface SDSpot ()
@property (nonatomic, readwrite) double cx;
@property (nonatomic, readwrite) double cy;
@property (nonatomic, readwrite) double radius;
@property (nonatomic, readwrite) double peak;
@property (nonatomic, readwrite) NSInteger rawPixels;
@property (nonatomic, readwrite) NSInteger parts;
@property (nonatomic, readwrite) BOOL existing;
@property (nonatomic, readwrite) BOOL subtle;
@property (nonatomic, readwrite) BOOL small;
@property (nonatomic, readwrite) BOOL thin;
@end

@implementation SDSpot
@end

@interface SDResult ()
@property (nonatomic, readwrite) NSInteger totalCount;
@property (nonatomic, readwrite) NSInteger existingCount;
@property (nonatomic, readwrite) NSInteger newCount;
@property (nonatomic, readwrite, copy) NSArray<SDSpot *> *spots;
@property (nonatomic, readwrite, copy) NSString *method;
@property (nonatomic, readwrite, copy) NSString *alignmentInfo;
@property (nonatomic, readwrite) double tHi;
@property (nonatomic, readwrite) double tLo;
@property (nonatomic, readwrite) double noiseMedian;
@property (nonatomic, readwrite) double noiseSigma;
@property (nonatomic, readwrite) double elapsedMs;
@property (nonatomic, readwrite) BOOL overlayMasked;
@property (nonatomic, readwrite) BOOL slotsValid;
@property (nonatomic, readwrite) NSInteger slotTotal;
@property (nonatomic, readwrite) NSInteger slotCheck;
@property (nonatomic, readwrite) NSInteger slotQuestion;
@property (nonatomic, readwrite) NSInteger ringsRecovered;
@property (nonatomic, readwrite) NSInteger rescuedCount;
@property (nonatomic, readwrite) NSInteger trimmedCount;
@property (nonatomic, readwrite, copy) NSString *slotInfo;
@property (nonatomic, readwrite) NSInteger panelAX0;
@property (nonatomic, readwrite) NSInteger panelAY0;
@property (nonatomic, readwrite) NSInteger panelAX1;
@property (nonatomic, readwrite) NSInteger panelAY1;
@property (nonatomic, readwrite) NSInteger panelBX0;
@property (nonatomic, readwrite) NSInteger panelBY0;
@property (nonatomic, readwrite) NSInteger panelBX1;
@property (nonatomic, readwrite) NSInteger panelBY1;
@end

@implementation SDResult
@end

@implementation SDAnnotateResult
@end

@implementation SDSpotDiff

+ (SDAnnotateResult *)annotateData:(NSData *)data
                        useOverlay:(BOOL)useOverlay
                           drawAll:(BOOL)drawAll
                          rectMode:(BOOL)rectMode {
    SDAnnotateResult *out = [[SDAnnotateResult alloc] init];
    if (data.length == 0) {
        out.errorMessage = @"图片数据为空";
        return out;
    }

    std::vector<unsigned char> bytes;
    try {
        const unsigned char *ptr = static_cast<const unsigned char *>(data.bytes);
        bytes.assign(ptr, ptr + data.length);
    } catch (...) {
        out.errorMessage = @"内存不足，无法复制图片数据";
        return out;
    }

    spotdiff::AnnotateOutput res;
    try {
        res = spotdiff::annotateBuffer(bytes, useOverlay ? true : false,
                                       drawAll ? true : false, rectMode ? true : false);
    } catch (const cv::Exception &e) {
        out.errorMessage = [NSString stringWithFormat:@"OpenCV 异常：%s", e.what()];
        return out;
    } catch (const std::exception &e) {
        out.errorMessage = [NSString stringWithFormat:@"处理异常：%s", e.what()];
        return out;
    } catch (...) {
        out.errorMessage = @"处理失败：未知异常";
        return out;
    }

    if (!res.error.empty()) {
        NSString *msg = [NSString stringWithUTF8String:res.error.c_str()];
        out.errorMessage = msg ?: @"检测失败";
        return out;
    }

    if (!res.jpeg.empty()) {
        out.annotatedData = [NSData dataWithBytes:res.jpeg.data() length:res.jpeg.size()];
    }

    const auto &r = res.result;
    SDResult *sr = [[SDResult alloc] init];
    NSMutableArray<SDSpot *> *spots = [NSMutableArray arrayWithCapacity:r.spots.size()];
    NSInteger existingCount = 0;
    for (const auto &s : r.spots) {
        SDSpot *sp = [[SDSpot alloc] init];
        sp.cx = s.cx;
        sp.cy = s.cy;
        sp.radius = s.r;
        sp.peak = s.peak;
        sp.rawPixels = s.rawpx;
        sp.parts = s.parts;
        sp.existing = s.existing;
        sp.subtle = s.subtle;
        sp.small = s.small;
        sp.thin = s.thin;
        if (s.existing) ++existingCount;
        [spots addObject:sp];
    }
    sr.spots = spots;
    sr.totalCount = static_cast<NSInteger>(r.spots.size());
    sr.existingCount = existingCount;
    sr.newCount = sr.totalCount - existingCount;
    sr.method = [NSString stringWithUTF8String:r.method.c_str()] ?: @"";
    sr.alignmentInfo = [NSString stringWithUTF8String:r.info.c_str()] ?: @"";
    sr.tHi = r.t_hi;
    sr.tLo = r.t_lo;
    sr.noiseMedian = r.noise_med;
    sr.noiseSigma = r.noise_sigma;
    sr.elapsedMs = r.ms;
    sr.overlayMasked = r.overlay;
    sr.slotsValid = r.slots.valid;
    sr.slotTotal = r.slots.total;
    sr.slotCheck = r.slots.check;
    sr.slotQuestion = r.slots.question;
    sr.ringsRecovered = r.ringsRecovered;
    sr.rescuedCount = r.rescued;
    sr.trimmedCount = r.trimmed;
    sr.slotInfo = [NSString stringWithUTF8String:r.slots.info.c_str()] ?: @"";
    sr.panelAX0 = r.panelA.x0;
    sr.panelAY0 = r.panelA.y0;
    sr.panelAX1 = r.panelA.x1;
    sr.panelAY1 = r.panelA.y1;
    sr.panelBX0 = r.panelB.x0;
    sr.panelBY0 = r.panelB.y0;
    sr.panelBX1 = r.panelB.x1;
    sr.panelBY1 = r.panelB.y1;
    out.result = sr;
    return out;
}

@end