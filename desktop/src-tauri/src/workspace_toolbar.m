// Copyright 2026 evoninfer contributors
// SPDX-License-Identifier: Apache-2.0
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <objc/runtime.h>

static NSToolbarItemIdentifier const SidebarItem = @"app.evoninfer.sidebar";
static NSToolbarItemIdentifier const InspectorItem = @"app.evoninfer.inspector";

// Wry exposes only a URL in its policy callback. WebKit supplies the frame
// identity here, so only the authenticated wrapper may open an agent origin.
// All main-frame decisions still go through the original Tauri policy.
@interface EvoninferFramePolicy : NSObject <WKNavigationDelegate>
@property(nonatomic, strong) id<WKNavigationDelegate> original;
@property(nonatomic, copy) NSURL *gateway;
@end

static BOOL SameOrigin(NSURL *a, NSURL *b) {
  return a && b && [a.scheme isEqual:b.scheme] && [a.host isEqual:b.host] && [a.port isEqual:b.port];
}

@implementation EvoninferFramePolicy
- (BOOL)respondsToSelector:(SEL)selector {
  return [super respondsToSelector:selector] || [self.original respondsToSelector:selector];
}
- (id)forwardingTargetForSelector:(SEL)selector {
  return [self.original respondsToSelector:selector] ? self.original : [super forwardingTargetForSelector:selector];
}
- (void)webView:(WKWebView *)view decidePolicyForNavigationAction:(WKNavigationAction *)action
    decisionHandler:(void (^)(WKNavigationActionPolicy))decision {
  NSURL *dest = action.request.URL;
  NSURL *source = action.sourceFrame.request.URL;
  if (action.targetFrame && !action.targetFrame.mainFrame) {
    BOOL loopback = [dest.scheme isEqual:@"http"] && [dest.host isEqual:@"127.0.0.1"] && dest.port;
    if (loopback && [dest.path isEqual:@"/_entry"] && SameOrigin(source, view.URL) &&
        [source.path isEqual:@"/bot/frame"]) {
      self.gateway = dest;
      decision(WKNavigationActionPolicyAllow);
      return;
    }
    if (SameOrigin(dest, self.gateway)) {
      decision(WKNavigationActionPolicyAllow);
      return;
    }
  }
  if ([self.original respondsToSelector:_cmd])
    [self.original webView:view decidePolicyForNavigationAction:action decisionHandler:decision];
  else
    decision(SameOrigin(dest, view.URL) ? WKNavigationActionPolicyAllow : WKNavigationActionPolicyCancel);
}
@end

@interface EvoninferWorkspaceToolbar : NSObject <NSToolbarDelegate>
@property(nonatomic, weak) WKWebView *webView;
@end

@implementation EvoninferWorkspaceToolbar

- (NSArray<NSToolbarItemIdentifier> *)toolbarAllowedItemIdentifiers:(NSToolbar *)toolbar {
  return @[ SidebarItem, NSToolbarFlexibleSpaceItemIdentifier, InspectorItem ];
}

- (NSArray<NSToolbarItemIdentifier> *)toolbarDefaultItemIdentifiers:(NSToolbar *)toolbar {
  return [self toolbarAllowedItemIdentifiers:toolbar];
}

- (NSToolbarItem *)toolbar:(NSToolbar *)toolbar
        itemForItemIdentifier:(NSToolbarItemIdentifier)identifier
    willBeInsertedIntoToolbar:(BOOL)inserted {
  BOOL sidebar = [identifier isEqualToString:SidebarItem];
  if (!sidebar && ![identifier isEqualToString:InspectorItem]) return nil;
  NSToolbarItem *item = [[NSToolbarItem alloc] initWithItemIdentifier:identifier];
  item.label = sidebar ? @"Toggle navigation" : @"Toggle API inspector";
  item.toolTip = item.label;
  item.image = [NSImage imageWithSystemSymbolName:sidebar ? @"sidebar.left" : @"sidebar.right"
                         accessibilityDescription:item.label];
  item.bordered = YES;
  item.target = self;
  item.action = sidebar ? @selector(toggleSidebar:) : @selector(toggleInspector:);
  return item;
}

- (void)toggleSidebar:(id)sender {
  [self.webView evaluateJavaScript:@"window.dispatchEvent(new Event('evoninfer-sidebar'))"
                 completionHandler:nil];
}

- (void)toggleInspector:(id)sender {
  [self.webView evaluateJavaScript:@"window.dispatchEvent(new Event('evoninfer-inspector'))"
                 completionHandler:nil];
}

@end

void evoninfer_install_toolbar(void *windowPointer, void *webViewPointer) {
  NSWindow *window = (__bridge NSWindow *)windowPointer;
  WKWebView *webView = (__bridge WKWebView *)webViewPointer;
  if (!window || !webView) return;
  if (webView.navigationDelegate) {
    EvoninferFramePolicy *policy = [EvoninferFramePolicy new];
    policy.original = webView.navigationDelegate;
    static char policyKey;
    objc_setAssociatedObject(webView, &policyKey, policy, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    webView.navigationDelegate = policy;
  }
  EvoninferWorkspaceToolbar *delegate = [EvoninferWorkspaceToolbar new];
  delegate.webView = webView;
  NSToolbar *toolbar = [[NSToolbar alloc] initWithIdentifier:@"app.evoninfer.workspace"];
  toolbar.delegate = delegate;
  toolbar.displayMode = NSToolbarDisplayModeIconOnly;
  // NSToolbar.delegate is weak. Keep the target for exactly this toolbar's lifetime.
  static char delegateKey;
  objc_setAssociatedObject(toolbar, &delegateKey, delegate, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
  window.toolbarStyle = NSWindowToolbarStyleUnifiedCompact;
  window.toolbar = toolbar;
}
