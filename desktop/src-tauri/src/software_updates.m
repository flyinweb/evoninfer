// The signed client owns its update channel. Web content has no updater access.
#import <AppKit/AppKit.h>
#if __has_include(<Sparkle/Sparkle.h>)
#import <Sparkle/Sparkle.h>

@interface EvonSoftwareUpdates : NSObject <SPUUpdaterDelegate>
@property(nonatomic, strong) SPUStandardUpdaterController *controller;
@property(nonatomic, copy) NSString *pendingVersion;
@end

@implementation EvonSoftwareUpdates
- (BOOL)updater:(SPUUpdater *)updater willInstallUpdateOnQuit:(SUAppcastItem *)item
    immediateInstallationBlock:(void (^)(void))install {
  self.pendingVersion = item.displayVersionString;
  // Sparkle installs on normal termination. Never request an unattended relaunch.
  return YES;
}
@end

static EvonSoftwareUpdates *updates;

void evon_start_updates(void) {
  if (updates || ![NSBundle.mainBundle objectForInfoDictionaryKey:@"SUPublicEDKey"]) return;
  NSURL *url = [NSBundle.mainBundle.privateFrameworksURL URLByAppendingPathComponent:@"Sparkle.framework"];
  if (![[NSBundle bundleWithURL:url] loadAndReturnError:NULL]) return;
  Class controllerClass = NSClassFromString(@"SPUStandardUpdaterController");
  if (!controllerClass) return;
  updates = [EvonSoftwareUpdates new];
  updates.controller = [[controllerClass alloc] initWithStartingUpdater:NO updaterDelegate:updates userDriverDelegate:nil];
  [updates.controller startUpdater];
}

void evon_show_updates(bool preferences) {
  SPUUpdater *updater = updates.controller.updater;
  if (updater && !preferences && !updates.pendingVersion) {
    [updates.controller checkForUpdates:nil];
    return;
  }
  NSAlert *alert = [NSAlert new];
  alert.messageText = @"Software Updates";
  NSString *build = [NSBundle.mainBundle objectForInfoDictionaryKey:@"CFBundleVersion"];
  if (!updater) {
    alert.informativeText = @"This copy can be updated with the signed Mac installer from evonwork.vercel.app.";
    [alert runModal];
    return;
  }
  NSString *status = updates.pendingVersion
      ? [NSString stringWithFormat:@"Version %@ is ready. Quit EvonWork when your tasks are finished to install it.", updates.pendingVersion]
      : @"Background updates install when you quit EvonWork. You can work offline between checks.";
  alert.informativeText = [NSString stringWithFormat:@"Installed build %@. %@", build, status];
  NSButton *check = [NSButton checkboxWithTitle:@"Check for updates daily" target:nil action:nil];
  NSButton *download = [NSButton checkboxWithTitle:@"Download updates for installation on quit" target:nil action:nil];
  check.state = updater.automaticallyChecksForUpdates ? NSControlStateValueOn : NSControlStateValueOff;
  download.state = updater.automaticallyDownloadsUpdates ? NSControlStateValueOn : NSControlStateValueOff;
  [download bind:NSEnabledBinding toObject:check withKeyPath:@"state" options:nil];
  NSStackView *options = [NSStackView stackViewWithViews:@[check, download]];
  options.orientation = NSUserInterfaceLayoutOrientationVertical;
  options.alignment = NSLayoutAttributeLeading;
  options.frame = NSMakeRect(0, 0, 330, 54);
  alert.accessoryView = options;
  [alert addButtonWithTitle:@"Save"];
  [alert addButtonWithTitle:@"Cancel"];
  if ([alert runModal] == NSAlertFirstButtonReturn) {
    updater.automaticallyChecksForUpdates = check.state == NSControlStateValueOn;
    updater.automaticallyDownloadsUpdates = download.state == NSControlStateValueOn && check.state == NSControlStateValueOn;
  }
  [download unbind:NSEnabledBinding];
}
#else
void evon_start_updates(void) {}
void evon_show_updates(bool preferences) {
  NSAlert *alert = [NSAlert new];
  alert.messageText = @"Software Updates";
  alert.informativeText = @"Automatic updates are available in the signed distribution of EvonWork.";
  [alert runModal];
}
#endif
