// Verify the AppKit controls route to the WKWebView attached to this window.
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>

extern void evoninfer_install_toolbar(void *window, void *webView);

static BOOL WaitFor(BOOL (^predicate)(void)) {
  NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:12];
  while (!predicate() && [deadline timeIntervalSinceNow] > 0) {
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.02]];
  }
  return predicate();
}

static BOOL AtLeadingEdge(NSWindow *window, NSButton *work, NSButton *server) {
  [window.contentView.superview layoutSubtreeIfNeeded];
  NSButton *zoom = [window standardWindowButton:NSWindowZoomButton];
  NSRect traffic = [zoom convertRect:zoom.bounds toView:nil];
  NSRect first = [work convertRect:work.bounds toView:nil];
  NSRect second = [server convertRect:server.bounds toView:nil];
  CGFloat leading = NSMinX(first) - NSMaxX(traffic);
  CGFloat gap = NSMinX(second) - NSMaxX(first);
  return leading >= 14 && leading < 60 && gap >= 8 && gap <= 14 &&
      work.imageHugsTitle && server.imageHugsTitle &&
      NSWidth(first) >= work.fittingSize.width + 12 && NSWidth(second) >= server.fittingSize.width + 12 &&
      NSHeight(first) >= 30 && NSHeight(first) <= 34;
}

int main(void) {
  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 800, 500)
                                                   styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                              NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
                                                     backing:NSBackingStoreBuffered
                                                       defer:NO];
    WKWebView *view = [[WKWebView alloc] initWithFrame:window.contentView.bounds];
    window.contentView = view;
    evoninfer_install_toolbar((__bridge void *)window, (__bridge void *)view);
    if (window.titlebarAccessoryViewControllers.count != 1 || window.toolbar.items.count != 1) return 1;
    NSView *picker = window.titlebarAccessoryViewControllers.firstObject.view;
    NSButton *work = (NSButton *)picker.subviews[0];
    NSButton *server = (NSButton *)picker.subviews[1];
    if (![work.title isEqual:@"Work"] || ![server.title isEqual:@"Server"] ||
        !work.image || !server.image || work.state != NSControlStateValueOn ||
        !AtLeadingEdge(window, work, server)) return 5;
    [window setContentSize:NSMakeSize(1250, 650)];
    if (!AtLeadingEdge(window, work, server)) return 8;
    [view loadHTMLString:
              @"<script>const events=[];"
               "addEventListener('evoninfer-sidebar',()=>events.push('sidebar'));"
               "addEventListener('evoninfer-inspector',()=>events.push('inspector'));"
               "const state=(mode,inspector)=>webkit.messageHandlers.evonWorkspaceMode.postMessage({mode,inspector});"
               "addEventListener('evon-workspace-mode',e=>{events.push(e.detail);state(e.detail,false)});"
               "state('server',true);</script>"
                 baseURL:nil];
    if (!WaitFor(^BOOL {
          return !view.loading && view.estimatedProgress == 1.0;
        }))
      return 2;
    if (!WaitFor(^BOOL { return server.state == NSControlStateValueOn && window.toolbar.items.count == 3; })) return 6;
    for (NSToolbarItem *item in window.toolbar.items) {
      if (item.action && ![NSApp sendAction:item.action to:item.target from:item]) return 3;
    }
    [work performClick:nil];
    if (!WaitFor(^BOOL { return work.state == NSControlStateValueOn && window.toolbar.items.count == 1; })) return 7;
    [server performClick:nil];
    if (!WaitFor(^BOOL { return server.state == NSControlStateValueOn && window.toolbar.items.count == 2; })) return 9;
    __block NSString *received;
    [view evaluateJavaScript:@"events.join(',')"
           completionHandler:^(id value, NSError *error) {
             received = error ? @"error" : value;
           }];
    if (!WaitFor(^BOOL {
          return received != nil;
        }) ||
        ![received isEqualToString:@"sidebar,inspector,bot,server"])
      return 4;
    puts("The leading Work and Server controls stayed beside the traffic lights at both window sizes. WebKit and context actions synchronized.");
    return 0;
  }
}
