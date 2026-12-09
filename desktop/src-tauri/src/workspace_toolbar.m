// Copyright 2026 evoninfer contributors
// SPDX-License-Identifier: Apache-2.0
#import <AppKit/AppKit.h>
#import <WebKit/WebKit.h>
#import <objc/runtime.h>

static NSToolbarItemIdentifier const SidebarItem = @"app.evoninfer.sidebar";
static NSToolbarItemIdentifier const InspectorItem = @"app.evoninfer.inspector";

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
