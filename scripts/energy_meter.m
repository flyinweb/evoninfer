// Read Apple Silicon's cumulative energy counters over the timed benchmark interval.
#import <Foundation/Foundation.h>
#include <stdio.h>
extern CFDictionaryRef IOReportCopyAllChannels(uint64_t, uint64_t);
extern CFTypeRef IOReportCreateSubscription(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamples(CFTypeRef, CFMutableDictionaryRef, CFTypeRef);
extern CFDictionaryRef IOReportCreateSamplesDelta(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
extern CFStringRef IOReportChannelGetGroup(CFDictionaryRef);
extern CFStringRef IOReportChannelGetChannelName(CFDictionaryRef);
extern CFStringRef IOReportChannelGetUnitLabel(CFDictionaryRef);
extern int64_t IOReportSimpleGetIntegerValue(CFDictionaryRef, int);

int main(void) {
    @autoreleasepool {
        NSDictionary *all = CFBridgingRelease(IOReportCopyAllChannels(0, 0));
        NSMutableArray *keep = [NSMutableArray array];
        for (NSDictionary *entry in all[@"IOReportChannels"]) {
            CFDictionaryRef ch = (__bridge CFDictionaryRef)entry;
            NSString *group = (__bridge NSString *)IOReportChannelGetGroup(ch);
            NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(ch);
            if ([group isEqual:@"Energy Model"] && ([name isEqual:@"GPU Energy"] || [name hasSuffix:@"CPU Energy"] || [name hasPrefix:@"ANE"])) {
                [keep addObject:entry];
            }
        }
        if (keep.count < 2) return 2;
        NSMutableDictionary *selected = [all mutableCopy];
        selected[@"IOReportChannels"] = keep;
        CFMutableDictionaryRef list = (__bridge CFMutableDictionaryRef)selected, subscribed = NULL;
        CFTypeRef sub = IOReportCreateSubscription(NULL, list, &subscribed, 0, NULL);
        if (!sub) return 3;
        CFDictionaryRef before = IOReportCreateSamples(sub, list, NULL);
        if (!before) return 4;
        puts("ready");
        fflush(stdout);
        if (getchar() == EOF) return 5;
        CFDictionaryRef after = IOReportCreateSamples(sub, list, NULL);
        if (!after) return 6;
        NSDictionary *delta = CFBridgingRelease(IOReportCreateSamplesDelta(before, after, NULL));
        NSMutableDictionary *joules = [NSMutableDictionary dictionary];
        NSDictionary *scales = @{@"nJ":@1e-9, @"uJ":@1e-6, @"mJ":@1e-3, @"J":@1.0};
        for (NSDictionary *entry in delta[@"IOReportChannels"]) {
            CFDictionaryRef ch = (__bridge CFDictionaryRef)entry;
            NSString *name = (__bridge NSString *)IOReportChannelGetChannelName(ch);
            NSString *unit = [(__bridge NSString *)IOReportChannelGetUnitLabel(ch) stringByTrimmingCharactersInSet:
                              [NSCharacterSet whitespaceAndNewlineCharacterSet]];
            NSString *label = [name isEqual:@"GPU Energy"] ? @"gpu_j" : [name hasPrefix:@"ANE"] ? @"ane_j" : @"cpu_j";
            const int64_t counter = IOReportSimpleGetIntegerValue(ch, 0);
            NSNumber *scale = scales[unit];
            if (!scale || counter < 0) return 7;
            joules[label] = @([joules[label] doubleValue] + counter * scale.doubleValue);
        }
        if (!joules[@"cpu_j"] || !joules[@"gpu_j"]) return 8;
        NSData *json = [NSJSONSerialization dataWithJSONObject:joules options:0 error:nil];
        fwrite(json.bytes, 1, json.length, stdout);
        putchar('\n');
        CFRelease(before);
        CFRelease(after);
        if (subscribed) CFRelease(subscribed);
        CFRelease(sub);
    }
    return 0;
}
