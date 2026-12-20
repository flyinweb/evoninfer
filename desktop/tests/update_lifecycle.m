// A disposable, older app exercises the real background installer and quit policy.
#import <AppKit/AppKit.h>
#import "../src-tauri/src/software_updates.m"

static NSString *stateDirectory;

static void record(NSString *name, NSString *value) {
  [value writeToFile:[stateDirectory stringByAppendingPathComponent:name]
           atomically:YES encoding:NSUTF8StringEncoding error:NULL];
}

@interface EvonSoftwareUpdates (Qualification)
@end
@implementation EvonSoftwareUpdates (Qualification)
- (void)updater:(SPUUpdater *)updater didAbortWithError:(NSError *)error {
  record(@"result", [NSString stringWithFormat:@"error %ld %@", (long)error.code, error.localizedDescription]);
}
@end

int main(int argc, const char **argv) {
  @autoreleasepool {
    if (argc != 2) return 2;
    stateDirectory = [NSString stringWithUTF8String:argv[1]];
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    // The installer fixture must not request real notification permissions.
    [NSUserDefaults.standardUserDefaults setVolatileDomain:@{EvonUpdateMuted:@YES} forName:NSArgumentDomain];
    evon_start_updates();
    if (!updates.controller.updater) return 3;
    [updates.controller.updater checkForUpdatesInBackground];
    [NSTimer scheduledTimerWithTimeInterval:0.20 repeats:YES block:^(NSTimer *timer) {
      if (updates.pendingVersion) record(@"result", @"staged");
      if ([NSFileManager.defaultManager fileExistsAtPath:[stateDirectory stringByAppendingPathComponent:@"quit"]]) {
        [NSApp terminate:nil];
      }
    }];
    [NSApp run];
  }
}
