//
//  SpotDiffBridge.h
//  Objective-C interface exposed to Swift (bridging header).
//

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface SDSpot : NSObject
@property (nonatomic, readonly) double cx;
@property (nonatomic, readonly) double cy;
@property (nonatomic, readonly) double radius;
@property (nonatomic, readonly) double peak;
@property (nonatomic, readonly) NSInteger rawPixels;
@property (nonatomic, readonly) NSInteger parts;
@property (nonatomic, readonly) BOOL existing;
@property (nonatomic, readonly) BOOL subtle;
@property (nonatomic, readonly) BOOL small;
@property (nonatomic, readonly) BOOL thin;
@end

@interface SDResult : NSObject
@property (nonatomic, readonly) NSInteger totalCount;
@property (nonatomic, readonly) NSInteger existingCount;
@property (nonatomic, readonly) NSInteger newCount;
@property (nonatomic, readonly, copy) NSArray<SDSpot *> *spots;
@property (nonatomic, readonly, copy) NSString *method;
@property (nonatomic, readonly, copy) NSString *alignmentInfo;
@property (nonatomic, readonly) double tHi;
@property (nonatomic, readonly) double tLo;
@property (nonatomic, readonly) double noiseMedian;
@property (nonatomic, readonly) double noiseSigma;
@property (nonatomic, readonly) double elapsedMs;
@property (nonatomic, readonly) BOOL overlayMasked;
@property (nonatomic, readonly) BOOL slotsValid;
@property (nonatomic, readonly) NSInteger slotTotal;
@property (nonatomic, readonly) NSInteger slotCheck;
@property (nonatomic, readonly) NSInteger slotQuestion;
@property (nonatomic, readonly) NSInteger ringsRecovered;
@property (nonatomic, readonly) NSInteger rescuedCount;
@property (nonatomic, readonly) NSInteger trimmedCount;
@property (nonatomic, readonly, copy) NSString *slotInfo;
@property (nonatomic, readonly) NSInteger panelAX0;
@property (nonatomic, readonly) NSInteger panelAY0;
@property (nonatomic, readonly) NSInteger panelAX1;
@property (nonatomic, readonly) NSInteger panelAY1;
@property (nonatomic, readonly) NSInteger panelBX0;
@property (nonatomic, readonly) NSInteger panelBY0;
@property (nonatomic, readonly) NSInteger panelBX1;
@property (nonatomic, readonly) NSInteger panelBY1;
@end

@interface SDAnnotateResult : NSObject
@property (nonatomic, strong, nullable) NSData *annotatedData;
@property (nonatomic, strong, nullable) SDResult *result;
@property (nonatomic, copy, nullable) NSString *errorMessage;
@end

@interface SDSpotDiff : NSObject
/// Decode JPEG/PNG data, run the whole detection pipeline and return annotated JPEG.
/// Safe to call from a background thread; all inputs/outputs are immutable value objects.
+ (SDAnnotateResult *)annotateData:(NSData *)data
                        useOverlay:(BOOL)useOverlay
                           drawAll:(BOOL)drawAll
                          rectMode:(BOOL)rectMode;
@end

NS_ASSUME_NONNULL_END