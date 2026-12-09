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
         "let step=0;"
         "if(top!==window)setTimeout(()=>{if(document.querySelector('[contenteditable=true]'))"
         "report('picker step '+step+' brand '+!!document.querySelector('.evonbot-wordmark')+' dialog '+!!document.querySelector('[role=dialog],dialog[open]')"
         "+' trigger '+!!document.querySelector('button[aria-label^=\"Select model\"]')+' selected '+!!document.querySelector('[role=menuitemradio][aria-checked=true]'))},3500);"
         "const check=()=>{if(top===window || !document.querySelector('[contenteditable=true]'))return false;"
         "const brand=document.querySelector('[data-slot=\"sidebar.brand.name\"]');"
         "if(brand?.textContent?.trim()!=='EvonBot')return false;"
         "const notice=[...document.querySelectorAll('[role=dialog] button,dialog[open] button')].find(b=>b.textContent.trim()==='Continue');"
         "if(notice){notice.click();return false}"
         "const trigger=document.querySelector('button[aria-label^=\"Select model\"]');"
         "if(step===0 && trigger && !trigger.disabled){step=1;trigger.click();return false}"
         "const level=[...document.querySelectorAll('[role=menuitem]')].find(b=>b.textContent.trim().startsWith('Model'));"
         "if(step===1 && level){step=2;level.click();return false}"
         "const row=document.querySelector('[role=menuitemradio][aria-checked=true]');"
         "if(!row || !row.getBoundingClientRect().width)return false;"
         "const paint=getComputedStyle(row.closest('[data-menu-material]'));"
         "const lum=c=>{const a=c.match(/[0-9.]+/g).map(Number).slice(0,3).map(v=>{v/=255;return v<=.04045?v/12.92:((v+.055)/1.055)**2.4});"
         "return a[0]*.2126+a[1]*.7152+a[2]*.0722};"
         "const fg=lum(getComputedStyle(row).color),bg=lum(paint.backgroundColor);"
         "if((Math.max(fg,bg)+.05)/(Math.min(fg,bg)+.05)<4.5 || paint.backgroundColor.startsWith('rgba'))return false;"
         "report('workspace-ready');return true};"
         "if(!check()){const changes=new MutationObserver(()=>{if(check())changes.disconnect()});"
         "changes.observe(document.documentElement,{subtree:true,childList:true,attributes:true})}},{once:true});";
    [config.userContentController addUserScript:[[WKUserScript alloc]
        initWithSource:observer injectionTime:WKUserScriptInjectionTimeAtDocumentStart forMainFrameOnly:NO]];
    NSWindow *window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, 1440, 900)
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
      fputs("EvonBot and its readable model picker did not become ready in WebKit.\n", stderr);
      return 2;
    }
    if ([driver.bot.port isEqual:driver.studio.port]) return 3;
    [view loadRequest:[NSURLRequest requestWithURL:driver.bot]];
    if (!WaitUntil(^BOOL { return driver.rejected; }, 5)) return 4;
    puts("WebKit verified the EvonBot wordmark, editor, model picker contrast and isolated frame.");
  }
  return 0;
}
