// Drive the frame-aware navigation policy with the real bundled workspace.
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>

extern void evoninfer_install_toolbar(void *window, void *webView);

@interface StudioTestDriver : NSObject <WKNavigationDelegate, WKScriptMessageHandler>
@property(nonatomic, strong) NSURL *studio;
@property(nonatomic, strong) NSURL *bot;
@property(nonatomic) BOOL rejected;
@end
@implementation StudioTestDriver
- (void)webView:(WKWebView *)view decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decision {
  NSURL *u=action.request.URL;
  BOOL allowed=[u.scheme isEqual:self.studio.scheme] && [u.host isEqual:self.studio.host] && [u.port isEqual:self.studio.port];
  if(!allowed && action.targetFrame.mainFrame) self.rejected=YES;
  decision(allowed ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}
- (void)userContentController:(WKUserContentController *)controller didReceiveScriptMessage:(WKScriptMessage *)message {
  if(!message.frameInfo.mainFrame && [message.body isEqual:@"workspace-ready"]) self.bot=message.frameInfo.request.URL;
}
@end

static BOOL WaitUntil(BOOL (^test)(void), NSTimeInterval duration) {
  NSDate *deadline=[NSDate dateWithTimeIntervalSinceNow:duration];
  while(!test() && deadline.timeIntervalSinceNow>0)
    [NSRunLoop.currentRunLoop runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.03]];
  return test();
}
int main(void) {
  @autoreleasepool {
    char line[1024];
    if(!fgets(line,sizeof(line),stdin)) return 1;
    NSString *address=[[NSString stringWithUTF8String:line] stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceAndNewlineCharacterSet];
    [NSApplication sharedApplication];
    [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
    StudioTestDriver *driver=[StudioTestDriver new];
    driver.studio=[NSURL URLWithString:address];
    WKWebViewConfiguration *config=[WKWebViewConfiguration new];
    config.websiteDataStore=WKWebsiteDataStore.nonPersistentDataStore;
    [config.userContentController addScriptMessageHandler:driver name:@"testResult"];
    [config.userContentController addUserScript:[[WKUserScript alloc] initWithSource:
      @"if(top!==window){const id=setInterval(()=>{if(document.documentElement.lang==='en' && document.querySelector('[contenteditable=true]')){clearInterval(id);webkit.messageHandlers.testResult.postMessage('workspace-ready');}},150);}"
      injectionTime:WKUserScriptInjectionTimeAtDocumentEnd forMainFrameOnly:NO]];
    NSWindow *window=[[NSWindow alloc] initWithContentRect:NSMakeRect(0,0,1000,700) styleMask:NSWindowStyleMaskTitled backing:NSBackingStoreBuffered defer:NO];
    WKWebView *view=[[WKWebView alloc] initWithFrame:window.contentView.bounds configuration:config];
    window.contentView=view;
    view.navigationDelegate=driver;
    evoninfer_install_toolbar((__bridge void *)window,(__bridge void *)view);
    [view loadRequest:[NSURLRequest requestWithURL:driver.studio]];
    if(!WaitUntil(^BOOL{return driver.bot!=nil;},45)) {fputs("Agent editor did not become ready in WebKit.\n",stderr);return 2;}
    if([driver.bot.port isEqual:driver.studio.port])return 3;
    [view loadRequest:[NSURLRequest requestWithURL:driver.bot]];
    if(!WaitUntil(^BOOL{return driver.rejected;},5))return 4;
    puts("WebKit opened the agent editor on the isolated port and kept top-level navigation pinned.");
  }
  return 0;
}
