// Exercise the real Harness editor and the frame-specific native navigation policy.
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>

extern void evoninfer_install_toolbar(void *window, void *webView);

@interface StudioTestDriver : NSObject <WKNavigationDelegate, WKScriptMessageHandler>
@property(nonatomic, strong) NSURL *studio;
@property(nonatomic, strong) NSURL *bot;
@property(nonatomic) BOOL rejected;
@end

@implementation StudioTestDriver
- (void)webView:(WKWebView *)view
    decidePolicyForNavigationAction:(WKNavigationAction *)action
                    decisionHandler:(void (^)(WKNavigationActionPolicy))decision {
  NSURL *url = action.request.URL;
  BOOL allowed = [url.scheme isEqual:self.studio.scheme] && [url.host isEqual:self.studio.host] &&
                 [url.port isEqual:self.studio.port];
  if (!allowed) {
    if (action.targetFrame.mainFrame) self.rejected = YES;
    fprintf(stderr, "Deferred navigation rejected in %s frame at %s.\n",
            action.targetFrame.mainFrame ? "main" : "child", url.path.UTF8String ?: "/");
  }
  decision(allowed ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}

- (void)webView:(WKWebView *)view didFailProvisionalNavigation:(WKNavigation *)navigation
      withError:(NSError *)error {
  fprintf(stderr, "Native navigation error %s %ld.\n", error.domain.UTF8String, (long)error.code);
}

- (void)webViewWebContentProcessDidTerminate:(WKWebView *)view {
  fputs("WebKit content process terminated.\n", stderr);
}

- (void)userContentController:(WKUserContentController *)controller
      didReceiveScriptMessage:(WKScriptMessage *)message {
  if (![message.body isKindOfClass:NSString.class]) return;
  if (!message.frameInfo.mainFrame && [message.body isEqual:@"workspace-ready"]) {
    self.bot = message.frameInfo.request.URL;
  } else {
    fprintf(stderr, "%s frame %s: %s\n", message.frameInfo.mainFrame ? "Main" : "Child",
            message.frameInfo.request.URL.path.UTF8String ?: "/", [message.body UTF8String]);
  }
}
@end

static BOOL WaitUntil(BOOL (^test)(void), NSTimeInterval duration) {
  NSDate *deadline = [NSDate dateWithTimeIntervalSinceNow:duration];
  while (!test() && deadline.timeIntervalSinceNow > 0) {
    [NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.03]];
  }
  return test();
}

int main(void) {
  @autoreleasepool {
    char line[1024];
    if (!fgets(line, sizeof(line), stdin)) return 1;
    NSString *address = [[NSString stringWithUTF8String:line]
        stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    StudioTestDriver *driver = [StudioTestDriver new];
    driver.studio = [NSURL URLWithString:address];
    WKWebViewConfiguration *config = [WKWebViewConfiguration new];
    config.websiteDataStore = WKWebsiteDataStore.nonPersistentDataStore;
    if (@available(macOS 14.0, *)) {
      config.preferences.inactiveSchedulingPolicy = WKInactiveSchedulingPolicyNone;
    }
    [config.userContentController addScriptMessageHandler:driver name:@"testResult"];
    // Report load phases and exception types only. Launch tickets live in URLs.
    NSString *observer =
        @"const report=s=>webkit.messageHandlers.testResult.postMessage(s);"
         "addEventListener('error',e=>report('script error '+(e.error?.name||e.target?.tagName||'unknown')),true);"
         "addEventListener('unhandledrejection',e=>report('rejection '+(e.reason?.name||'unknown')));"
         "addEventListener('DOMContentLoaded',()=>{report('DOM ready');"
         "const check=()=>{if(top!==window && document.documentElement.lang==='en' && "
         "document.querySelector('[contenteditable=true]')){report('workspace-ready');return true}return false};"
         "if(!check()){const changes=new MutationObserver(()=>{if(check())changes.disconnect()});"
         "changes.observe(document.documentElement,{subtree:true,childList:true,attributes:true})}},{once:true});";
    [config.userContentController addUserScript:[[WKUserScript alloc]
        initWithSource:observer injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:NO]];
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1000, 700)
        styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    WKWebView *view = [[WKWebView alloc] initWithFrame:window.contentView.bounds configuration:config];
    window.contentView = view;
    // Keep the document attached to a live window without taking keyboard focus.
    window.alphaValue = 0.01;
    window.ignoresMouseEvents = YES;
    [window orderBack:nil];
    view.navigationDelegate = driver;
    evoninfer_install_toolbar((__bridge void *)window, (__bridge void *)view);
    [view loadRequest:[NSURLRequest requestWithURL:driver.studio]];
    if (!WaitUntil(^BOOL { return driver.bot != nil; }, 55)) {
      fputs("Agent editor did not become ready in WebKit.\n", stderr);
      return 2;
    }
    if ([driver.bot.port isEqual:driver.studio.port]) return 3;
    [view loadRequest:[NSURLRequest requestWithURL:driver.bot]];
    if (!WaitUntil(^BOOL { return driver.rejected; }, 5)) return 4;
    puts("WebKit opened the agent editor on the isolated port and kept top-level navigation pinned.");
  }
  return 0;
}
