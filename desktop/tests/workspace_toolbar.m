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

int main(void) {
  @autoreleasepool {
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 800, 500)
                                                   styleMask:NSWindowStyleMaskTitled
                                                     backing:NSBackingStoreBuffered
                                                       defer:NO];
    WKWebView *view = [[WKWebView alloc] initWithFrame:window.contentView.bounds];
    window.contentView = view;
    evoninfer_install_toolbar((__bridge void *)window, (__bridge void *)view);
    if (window.toolbar.items.count != 4) return 1;
    NSSegmentedControl *modes = (NSSegmentedControl *)window.toolbar.items.firstObject.view;
    if (![modes isKindOfClass:NSSegmentedControl.class] || modes.segmentCount != 2 ||
        ![[modes labelForSegment:0] isEqual:@"Work"] || ![[modes labelForSegment:1] isEqual:@"Server"] ||
        modes.fittingSize.width > 120) return 5;
    [view loadHTMLString:
              @"<script>const events=[];"
               "addEventListener('evoninfer-sidebar',()=>events.push('sidebar'));"
               "addEventListener('evoninfer-inspector',()=>events.push('inspector'));"
               "addEventListener('evon-workspace-mode',e=>events.push(e.detail));"
               "webkit.messageHandlers.evonWorkspaceMode.postMessage('server');</script>"
                 baseURL:nil];
    if (!WaitFor(^BOOL {
          return !view.loading && view.estimatedProgress == 1.0;
        }))
      return 2;
    if (!WaitFor(^BOOL { return modes.selectedSegment == 1; })) return 6;
    modes.selectedSegment = 0;
    if (![NSApp sendAction:modes.action to:modes.target from:modes]) return 7;
    for (NSToolbarItem *item in window.toolbar.items) {
      if (item.view == modes) continue;
      if (item.action && ![NSApp sendAction:item.action to:item.target from:item]) return 3;
    }
    __block NSString *received;
    [view evaluateJavaScript:@"events.join(',')"
           completionHandler:^(id value, NSError *error) {
             received = error ? @"error" : value;
           }];
    if (!WaitFor(^BOOL {
          return received != nil;
        }) ||
        ![received isEqualToString:@"bot,sidebar,inspector"])
      return 4;
    puts("Compact Work and Server selection synchronized with WebKit. Both inspectors responded.");
    return 0;
  }
}
