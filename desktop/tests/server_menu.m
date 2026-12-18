// Exercise the installed AppKit status item without sending commands to a user's server.
#import "../src-tauri/src/server_menu.m"
#include <assert.h>

int main(void) {
  @autoreleasepool {
    [NSApplication sharedApplication];
    evon_menu_install(NULL, NULL);
    NSMenu *menu = sharedMenu.item.menu;
    assert(menu && [menu itemWithTitle:@"Open Server…"]);
    assert(![menu itemWithTitle:@"Start Server"].enabled);
    sharedMenu.snapshot = @{@"online": @NO, @"policy": @{@"loaded": @NO}};
    [sharedMenu paint];
    assert([menu itemWithTitle:@"Start Server"].enabled);
    sharedMenu.snapshot = @{@"online": @NO, @"startup": @{@"state": @"starting"}};
    [sharedMenu paint];
    assert(![menu itemWithTitle:@"Start Server"].enabled);
    sharedMenu.snapshot = @{@"online": @NO, @"startup": @{@"state": @"failed",
      @"diagnostic": @{@"code": @"EVON-SRV-010", @"title": @"Engine exited"}}};
    [sharedMenu paint];
    assert([menu itemWithTitle:@"EVON-SRV-010 · Engine exited…"].enabled);
    sharedMenu.snapshot = @{
      @"online":@YES, @"stop_supported":@YES, @"open_connections":@2,
      @"generating":@1, @"queued":@0, @"memory_bytes":@(1073741824),
      @"totals":@{@"requests":@7, @"input_tokens":@130, @"output_tokens":@42},
      @"keys":@[@{@"name":@"Build runner", @"requests":@4}]
    };
    [sharedMenu paint];
    assert([menu itemWithTitle:@"Stop Server"].enabled);
    assert([[menu itemWithTitle:@"Stop Server"].representedObject isEqual:@"stop"]);
    assert([menu itemWithTitle:@"7 requests today (UTC)"]);
    assert([menu itemWithTitle:@"  Build runner · 4 requests"]);
    assert([menu itemWithTitle:@"Engine memory · 1.0 GiB"]);
    evon_menu_connect(0, NULL);
    assert(![menu itemWithTitle:@"Start Server"].enabled);
    puts("The macOS status item exposes live usage and state-dependent Start and Stop controls.");
  }
}
