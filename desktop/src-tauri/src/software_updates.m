// The signed client owns its update channel. Web content has no updater access.
#import <AppKit/AppKit.h>
#if __has_include(<Sparkle/Sparkle.h>)
#import <Sparkle/Sparkle.h>
#import <UserNotifications/UserNotifications.h>
#import "update_highlights.h"

@interface EvonSoftwareUpdates : NSObject <SPUUpdaterDelegate, UNUserNotificationCenterDelegate>
@property(nonatomic, strong) NSPanel *panel;
@property(nonatomic, strong) NSPanel *banner;
@property(nonatomic, copy) NSString *announcing;
@property(nonatomic, copy) NSDictionary *fallback;
@property(nonatomic, strong) SPUStandardUpdaterController *controller;
@property(nonatomic, copy) NSString *pendingVersion;
@end

@implementation EvonSoftwareUpdates
- (NSString *)installedBuild {
  return [NSBundle.mainBundle objectForInfoDictionaryKey:@"CFBundleVersion"];
}

- (BOOL)canAnnounce:(NSDictionary *)card {
  NSUserDefaults *prefs = NSUserDefaults.standardUserDefaults;
  return [card isEqual:[prefs dictionaryForKey:EvonUpdateCard]] &&
      EvonCanAnnounce(card, self.installedBuild, [prefs stringForKey:EvonUpdateShown],
                      self.controller.updater.automaticallyChecksForUpdates, [prefs boolForKey:EvonUpdateMuted]);
}

- (void)closeCard:(id)sender {
  [self.panel close];
  self.panel = nil;
}

- (void)reviewUpdate:(id)sender {
  [self closeCard:nil];
  [self.controller checkForUpdates:nil];
}

- (void)dismissBanner:(id)sender {
  [self.banner.parentWindow removeChildWindow:self.banner];
  [self.banner close];
  self.banner = nil;
}

- (NSDictionary *)currentCard {
  NSDictionary *saved = [NSUserDefaults.standardUserDefaults dictionaryForKey:EvonUpdateCard];
  if (EvonValidCard(saved) && [saved[@"build"] longLongValue] >= self.installedBuild.longLongValue) return saved;
  NSBundle *bundle = NSBundle.mainBundle;
  NSString *notes = [bundle objectForInfoDictionaryKey:@"EvonUpdateHighlights"];
  if (!notes.length) return nil;
  return @{@"version":[bundle objectForInfoDictionaryKey:@"CFBundleShortVersionString"],
           @"build":self.installedBuild, @"lines":EvonHighlights(notes, @"plain-text")};
}

- (BOOL)matchesNotice:(NSString *)identifier {
  NSUserDefaults *prefs = NSUserDefaults.standardUserDefaults;
  return EvonMatchesNotice([prefs dictionaryForKey:EvonUpdateCard], identifier, self.installedBuild,
      self.controller.updater.automaticallyChecksForUpdates, [prefs boolForKey:EvonUpdateMuted]);
}

- (void)openCard:(id)sender {
  [self dismissBanner:nil];
  NSDictionary *card = self.currentCard;
  if (!card || [card[@"build"] longLongValue] < self.installedBuild.longLongValue) return;
  [self closeCard:nil];
  self.panel = EvonUpdatePanel(card, [self.installedBuild isEqual:card[@"build"]],
                              [self.pendingVersion isEqual:card[@"version"]], self);
  [self.panel center];
  [NSApp activate];
  [self.panel makeKeyAndOrderFront:nil];
}

- (void)showBanner:(NSNotification *)notification {
  NSDictionary *card = self.fallback;
  NSWindow *window = NSApp.mainWindow;
  if (!card || !NSApp.active || !window.isVisible || ![self canAnnounce:card]) return;
  self.fallback = nil;
  [self dismissBanner:nil];
  NSRect frame = window.frame;
  NSPanel *banner = [[NSPanel alloc] initWithContentRect:NSMakeRect(NSMaxX(frame)-354, NSMaxY(frame)-112, 336, 56)
      styleMask:NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel
      backing:NSBackingStoreBuffered defer:NO];
  banner.releasedWhenClosed = NO;
  banner.opaque = NO;
  banner.backgroundColor = NSColor.clearColor;
  banner.hasShadow = YES;
  NSVisualEffectView *glass = [NSVisualEffectView new];
  glass.material = NSVisualEffectMaterialPopover;
  glass.wantsLayer = YES;
  glass.layer.cornerRadius = 14;
  glass.layer.masksToBounds = YES;
  banner.contentView = glass;
  NSString *title = [NSString stringWithFormat:@"EvonWork %@   ·   See what’s new  →", card[@"version"]];
  NSButton *action = [NSButton buttonWithTitle:title target:self action:@selector(openCard:)];
  action.bordered = NO;
  action.frame = NSMakeRect(6, 4, 288, 48);
  action.font = [NSFont systemFontOfSize:14 weight:NSFontWeightSemibold];
  [glass addSubview:action];
  NSButton *close = [NSButton buttonWithImage:[NSImage imageWithSystemSymbolName:@"xmark.circle.fill"
      accessibilityDescription:@"Dismiss update"] target:self action:@selector(dismissBanner:)];
  close.bordered = NO;
  close.frame = NSMakeRect(296, 10, 34, 36);
  [glass addSubview:close];
  self.banner = banner;
  [window addChildWindow:banner ordered:NSWindowAbove];
  [NSUserDefaults.standardUserDefaults setObject:card[@"build"] forKey:EvonUpdateShown];
}

- (void)deliver:(NSDictionary *)card authorized:(BOOL)authorized {
  if (![self canAnnounce:card]) return;
  if (!authorized) {
    self.fallback = card;
    [self showBanner:nil];
    return;
  }
  UNMutableNotificationContent *content = [UNMutableNotificationContent new];
  content.title = [NSString stringWithFormat:@"EvonWork %@ is available", card[@"version"]];
  content.body = [card[@"lines"] firstObject] ?: @"See what’s new in this release.";
  NSString *identifier = [EvonNoticePrefix stringByAppendingString:card[@"build"]];
  UNNotificationRequest *notice = [UNNotificationRequest requestWithIdentifier:identifier content:content trigger:nil];
  [UNUserNotificationCenter.currentNotificationCenter addNotificationRequest:notice withCompletionHandler:^(NSError *error) {
    dispatch_async(dispatch_get_main_queue(), ^{
      if (![self canAnnounce:card]) {
        [UNUserNotificationCenter.currentNotificationCenter removeDeliveredNotificationsWithIdentifiers:@[identifier]];
      } else if (error) {
        [self deliver:card authorized:NO];
      } else {
        [NSUserDefaults.standardUserDefaults setObject:card[@"build"] forKey:EvonUpdateShown];
      }
    });
  }];
}

- (void)clearNotice {
  [self dismissBanner:nil];
  self.fallback = nil;
  NSString *build = [NSUserDefaults.standardUserDefaults dictionaryForKey:EvonUpdateCard][@"build"];
  if ([build isKindOfClass:NSString.class]) {
    NSArray *ids = @[[EvonNoticePrefix stringByAppendingString:build]];
    [UNUserNotificationCenter.currentNotificationCenter removePendingNotificationRequestsWithIdentifiers:ids];
    [UNUserNotificationCenter.currentNotificationCenter removeDeliveredNotificationsWithIdentifiers:ids];
  }
}

- (BOOL)updater:(SPUUpdater *)updater shouldProceedWithUpdate:(SUAppcastItem *)item
    updateCheck:(SPUUpdateCheck)check error:(NSError **)error {
  if (check != SPUUpdateCheckUpdatesInBackground || !updater.automaticallyChecksForUpdates) return YES;
  NSUserDefaults *prefs = NSUserDefaults.standardUserDefaults;
  if ([prefs boolForKey:EvonUpdateMuted]) return YES;
  NSDictionary *card = @{@"version":item.displayVersionString, @"build":item.versionString,
                         @"lines":EvonHighlights(item.itemDescription, item.itemDescriptionFormat)};
  if (!EvonCanAnnounce(card, self.installedBuild, [prefs stringForKey:EvonUpdateShown], YES, NO) ||
      self.announcing.longLongValue >= item.versionString.longLongValue) return YES;
  [self clearNotice];
  self.announcing = item.versionString;
  [prefs setObject:card forKey:EvonUpdateCard];
  [UNUserNotificationCenter.currentNotificationCenter requestAuthorizationWithOptions:UNAuthorizationOptionAlert
      completionHandler:^(BOOL allowed, NSError *failure) {
    dispatch_async(dispatch_get_main_queue(), ^{ [self deliver:card authorized:allowed && !failure]; });
  }];
  return YES;
}

- (void)userNotificationCenter:(UNUserNotificationCenter *)center
       willPresentNotification:(UNNotification *)notification
         withCompletionHandler:(void (^)(UNNotificationPresentationOptions))complete {
  dispatch_async(dispatch_get_main_queue(), ^{
    complete(([notification.request.identifier hasPrefix:@"evon-files-"] || [self matchesNotice:notification.request.identifier])
             ? UNNotificationPresentationOptionBanner | UNNotificationPresentationOptionList : 0);
  });
}

- (void)userNotificationCenter:(UNUserNotificationCenter *)center
    didReceiveNotificationResponse:(UNNotificationResponse *)response
             withCompletionHandler:(void (^)(void))complete {
  dispatch_async(dispatch_get_main_queue(), ^{
    if ([response.actionIdentifier isEqual:UNNotificationDefaultActionIdentifier] &&
        [response.notification.request.identifier hasPrefix:@"evon-files-"]) {
      [NSNotificationCenter.defaultCenter postNotificationName:@"evon-open-profiles" object:nil];
    } else if ([response.actionIdentifier isEqual:UNNotificationDefaultActionIdentifier] &&
               [self matchesNotice:response.notification.request.identifier]) {
      [self openCard:nil];
    }
    complete();
  });
}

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
  UNUserNotificationCenter.currentNotificationCenter.delegate = updates;
  for (NSString *event in @[NSApplicationDidBecomeActiveNotification, NSWindowDidBecomeMainNotification]) {
    [NSNotificationCenter.defaultCenter addObserver:updates selector:@selector(showBanner:) name:event object:nil];
  }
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
  NSButton *notify = [NSButton checkboxWithTitle:@"Notify me when a new version is available" target:nil action:nil];
  notify.state = [NSUserDefaults.standardUserDefaults boolForKey:EvonUpdateMuted] ? NSControlStateValueOff : NSControlStateValueOn;
  [notify bind:NSEnabledBinding toObject:check withKeyPath:@"state" options:nil];
  [download bind:NSEnabledBinding toObject:check withKeyPath:@"state" options:nil];
  NSStackView *options = [NSStackView stackViewWithViews:@[check, notify, download]];
  options.orientation = NSUserInterfaceLayoutOrientationVertical;
  options.alignment = NSLayoutAttributeLeading;
  options.frame = NSMakeRect(0, 0, 358, 82);
  alert.accessoryView = options;
  [alert addButtonWithTitle:@"Save"];
  [alert addButtonWithTitle:@"Cancel"];
  if (updates.currentCard) [alert addButtonWithTitle:@"What’s New…"];
  NSModalResponse answer = [alert runModal];
  if (answer == NSAlertThirdButtonReturn) [updates openCard:nil];
  if (answer == NSAlertFirstButtonReturn) {
    [NSUserDefaults.standardUserDefaults setBool:notify.state != NSControlStateValueOn forKey:EvonUpdateMuted];
    if (!check.state || !notify.state) {
      [updates clearNotice];
      updates.announcing = nil;
    }
    updater.automaticallyChecksForUpdates = check.state == NSControlStateValueOn;
    updater.automaticallyDownloadsUpdates = download.state == NSControlStateValueOn && check.state == NSControlStateValueOn;
  }
  [notify unbind:NSEnabledBinding];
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
