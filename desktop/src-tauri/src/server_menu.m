// Copyright 2026 evoninfer contributors
// SPDX-License-Identifier: Apache-2.0
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <UserNotifications/UserNotifications.h>

@interface EvonServerMenu : NSObject <NSMenuDelegate, NSURLSessionTaskDelegate, WKScriptMessageHandler>
@property(nonatomic, strong) NSStatusItem *item;
@property(nonatomic, strong) NSURL *endpoint;
@property(nonatomic, copy) NSString *key;
@property(nonatomic, strong) NSURLSession *session;
@property(nonatomic, weak) NSWindow *window;
@property(nonatomic, weak) WKWebView *web;
@property(nonatomic, strong) NSDictionary *snapshot;
@property(nonatomic, strong) NSTimer *timer;
@property(nonatomic, copy) NSString *message;
@property(nonatomic) NSUInteger generation;
@property(nonatomic) BOOL fetching;
@property(nonatomic) BOOL changing;
@end

static EvonServerMenu *sharedMenu;

@implementation EvonServerMenu
- (void)URLSession:(NSURLSession *)session task:(NSURLSessionTask *)task
        willPerformHTTPRedirection:(NSHTTPURLResponse *)response newRequest:(NSURLRequest *)request
        completionHandler:(void (^)(NSURLRequest *))done {
  done(nil);
}
- (NSMenuItem *)line:(NSString *)text action:(SEL)action {
  NSMenuItem *item = [[NSMenuItem alloc] initWithTitle:text action:action keyEquivalent:@""];
  item.target = self;
  item.enabled = action != NULL;
  [self.item.menu addItem:item];
  return item;
}
- (void)paint {
  NSMenu *menu = self.item.menu;
  [menu removeAllItems];
  NSDictionary *s = self.snapshot;
  BOOL online = [s[@"online"] boolValue], loaded = [s[@"policy"][@"loaded"] boolValue];
  NSDictionary *startup = [s[@"startup"] isKindOfClass:NSDictionary.class] ? s[@"startup"] : nil;
  NSDictionary *diagnostic = startup[@"diagnostic"];
  BOOL starting = [startup[@"state"] isEqual:@"starting"];
  NSString *state = online ? @"Online" : diagnostic ? @"Needs attention" : starting ? @"Starting" : loaded ? @"Starting or recovering" :
       [s[@"occupied"] boolValue] ? @"Managed externally" : @"Offline";
  [self line:s ? [@"EvonInfer · " stringByAppendingString:state] : @"EvonInfer · Status unavailable" action:NULL];
  self.item.button.toolTip = s ? [@"EvonInfer · " stringByAppendingString:state] : @"EvonInfer";
  if (online) {
    [self line:[NSString stringWithFormat:@"%@ connected · %@ generating · %@ queued",
      s[@"open_connections"], s[@"generating"], s[@"queued"]] action:NULL];
    NSDictionary *t = s[@"totals"];
    [self line:[NSString stringWithFormat:@"%@ requests today (UTC)", t[@"requests"]] action:NULL];
    [self line:[NSString stringWithFormat:@"%@ input · %@ output tokens", t[@"input_tokens"], t[@"output_tokens"]] action:NULL];
    if ([s[@"memory_bytes"] isKindOfClass:NSNumber.class])
      [self line:[NSString stringWithFormat:@"Engine memory · %.1f GiB", [s[@"memory_bytes"] doubleValue] / 1073741824.] action:NULL];
    for (NSDictionary *key in s[@"keys"])
      [self line:[NSString stringWithFormat:@"  %@ · %@ requests", key[@"name"], key[@"requests"]] action:NULL];
  }
  if (!online && diagnostic) {
    [self line:[NSString stringWithFormat:@"%@ · %@…", diagnostic[@"code"], diagnostic[@"title"]] action:@selector(openSetup:)];
  }
  [menu addItem:NSMenuItem.separatorItem];
  BOOL canStop = online ? [s[@"stop_supported"] boolValue] : loaded;
  NSMenuItem *control = [self line:canStop ? @"Stop Server" : @"Start Server" action:@selector(control:)];
  control.representedObject = canStop ? @"stop" : @"start";
  control.enabled = s && !self.changing && (canStop || (!online && !starting && ![s[@"occupied"] boolValue]));
  if (self.message.length) [self line:self.message action:NULL];
  [self line:@"Open Server…" action:@selector(openServer:)];
}
- (void)openServer:(id)sender {
  [NSApp activateIgnoringOtherApps:YES];
  [self.window makeKeyAndOrderFront:nil];
  [self.web evaluateJavaScript:@"window.dispatchEvent(new CustomEvent('evon-workspace-mode',{detail:'server'}))" completionHandler:nil];
}
- (void)openSetup:(id)sender {
  [self openServer:nil];
  [self.web evaluateJavaScript:@"window.dispatchEvent(new Event('evon-model-setup'))" completionHandler:nil];
}
- (void)openProfiles:(NSNotification *)note {
  [self openServer:nil];
  [self.web evaluateJavaScript:@"window.dispatchEvent(new Event('evon-open-profiles'))" completionHandler:nil];
}
- (void)userContentController:(WKUserContentController *)controller didReceiveScriptMessage:(WKScriptMessage *)message {
  WKSecurityOrigin *origin = message.frameInfo.securityOrigin;
  if (!self.endpoint || message.webView != self.web || !message.frameInfo.isMainFrame ||
      ![origin.protocol isEqual:@"http"] || ![origin.host isEqual:self.endpoint.host] ||
      origin.port != self.endpoint.port.integerValue || ![message.body isKindOfClass:NSString.class]) return;
  NSString *job = message.body;
  if (job.length != 32 || [job rangeOfCharacterFromSet:
      [NSCharacterSet characterSetWithCharactersInString:@"0123456789abcdef"].invertedSet].location != NSNotFound) return;
  UNUserNotificationCenter *center = UNUserNotificationCenter.currentNotificationCenter;
  [center requestAuthorizationWithOptions:UNAuthorizationOptionAlert completionHandler:^(BOOL granted, NSError *error) {
    if (!granted || error) return;
    UNMutableNotificationContent *content = [UNMutableNotificationContent new];
    content.title = @"Model files verified";
    content.body = @"Open Profiles to review and start your new configuration. Your server hasn’t changed.";
    UNNotificationRequest *notice = [UNNotificationRequest requestWithIdentifier:[@"evon-files-" stringByAppendingString:job]
                                                                        content:content trigger:nil];
    [center addNotificationRequest:notice withCompletionHandler:nil];
  }];
}
- (void)request:(NSString *)action {
  if (!self.endpoint || (action ? self.changing : (self.fetching || self.changing))) return;
  NSUInteger generation = self.generation;
  if (action) { self.changing = YES; self.message = nil; } else self.fetching = YES;
  NSMutableURLRequest *req = [NSMutableURLRequest requestWithURL:self.endpoint];
  [req setValue:[@"Bearer " stringByAppendingString:self.key] forHTTPHeaderField:@"Authorization"];
  if (action) {
    req.HTTPMethod = @"POST";
    [req setValue:@"application/json" forHTTPHeaderField:@"Content-Type"];
    NSMutableDictionary *body = [@{@"action":action} mutableCopy];
    if ([action isEqual:@"stop"] && self.snapshot[@"runtime_id"]) body[@"runtime_id"] = self.snapshot[@"runtime_id"];
    req.HTTPBody = [NSJSONSerialization dataWithJSONObject:body options:0 error:nil];
  }
  [[self.session dataTaskWithRequest:req completionHandler:^(NSData *data, NSURLResponse *response, NSError *error) {
    NSDictionary *json = data.length ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nil] : nil;
    BOOL ok = !error && [(NSHTTPURLResponse *)response statusCode] == 200 && [json isKindOfClass:NSDictionary.class];
    dispatch_async(dispatch_get_main_queue(), ^{
      if (generation != self.generation) return;
      if (action) {
        self.changing = NO;
        self.message = ok ? nil : (json[@"error"][@"message"] ?: @"Could not change the local server.");
        if ([json[@"review_required"] boolValue] || json[@"error"][@"diagnostic"]) {
          self.message = nil;
          [self openSetup:nil];
        }
        [self request:nil];
      } else {
        self.fetching = NO;
        self.snapshot = ok ? json : nil;
      }
      [self paint];
    });
  }] resume];
}
- (void)control:(NSMenuItem *)sender { [self request:sender.representedObject]; }
- (void)menuWillOpen:(NSMenu *)menu {
  [self request:nil];
  self.timer = [NSTimer timerWithTimeInterval:4 repeats:YES block:^(NSTimer *__unused timer){ [self request:nil]; }];
  [[NSRunLoop mainRunLoop] addTimer:self.timer forMode:NSRunLoopCommonModes];
}
- (void)menuDidClose:(NSMenu *)menu { [self.timer invalidate]; self.timer = nil; }
@end

void evon_menu_install(void *window, void *web) {
  sharedMenu = [EvonServerMenu new];
  sharedMenu.window = (__bridge NSWindow *)window;
  sharedMenu.web = (__bridge WKWebView *)web;
  [sharedMenu.web.configuration.userContentController addScriptMessageHandler:sharedMenu name:@"evonFilesReady"];
  [NSNotificationCenter.defaultCenter addObserver:sharedMenu selector:@selector(openProfiles:) name:@"evon-open-profiles" object:nil];
  NSURLSessionConfiguration *cfg = NSURLSessionConfiguration.ephemeralSessionConfiguration;
  cfg.timeoutIntervalForRequest = 10;
  cfg.connectionProxyDictionary = @{};
  cfg.HTTPCookieStorage = nil;
  cfg.URLCache = nil;
  sharedMenu.session = [NSURLSession sessionWithConfiguration:cfg delegate:sharedMenu delegateQueue:nil];
  sharedMenu.item = [NSStatusBar.systemStatusBar statusItemWithLength:NSSquareStatusItemLength];
  NSImage *icon = [NSImage imageWithSystemSymbolName:@"server.rack" accessibilityDescription:@"EvonInfer Server"];
  icon.template = YES;
  sharedMenu.item.button.image = icon;
  [sharedMenu.item.button setAccessibilityLabel:@"EvonInfer Server"];
  sharedMenu.item.menu = [[NSMenu alloc] initWithTitle:@"EvonInfer"];
  sharedMenu.item.menu.autoenablesItems = NO;
  sharedMenu.item.menu.delegate = sharedMenu;
  [sharedMenu paint];
}
void evon_menu_connect(unsigned short port, const char *key) {
  sharedMenu.generation++;
  sharedMenu.fetching = sharedMenu.changing = NO;
  sharedMenu.snapshot = nil;
  sharedMenu.message = nil;
  sharedMenu.key = key ? [NSString stringWithUTF8String:key] : nil;
  sharedMenu.endpoint = port ? [NSURL URLWithString:[NSString stringWithFormat:@"http://127.0.0.1:%hu/api/local-server", port]] : nil;
  [sharedMenu paint];
  [sharedMenu request:nil];
}
