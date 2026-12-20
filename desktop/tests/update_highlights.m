// Exercise the same native card offscreen. No updater, user preferences or network.
#import "../src-tauri/src/update_highlights.h"

@interface CardActions : NSObject
@property NSInteger reviews;
@property NSInteger dismissals;
@end
@implementation CardActions
- (void)reviewUpdate:(id)sender { self.reviews++; }
- (void)closeCard:(id)sender { self.dismissals++; }
@end

static void inspect(NSView *view, NSMutableArray *buttons) {
  if ([view isKindOfClass:NSButton.class]) [buttons addObject:view];
  if ([view isKindOfClass:NSTextField.class]) {
    NSTextField *label = (NSTextField *)view;
    NSSize required = [label.cell cellSizeForBounds:NSMakeRect(0, 0, NSWidth(label.bounds), 1000)];
    NSCAssert(required.height <= NSHeight(label.bounds) + 1, @"Clipped label: %@", label.stringValue);
  }
  for (NSView *subview in view.subviews) inspect(subview, buttons);
}

int main(int argc, const char **argv) {
  @autoreleasepool {
    [NSApplication sharedApplication];
    NSString *notes = [NSString stringWithContentsOfFile:@"desktop/updates/0.9.0.txt" encoding:NSUTF8StringEncoding error:nil];
    NSArray *lines = EvonHighlights(notes, @"plain-text");
    NSCAssert(lines.count == 4, @"Native notes parser did not accept the signed feed content");
    NSDictionary *card = @{@"build":@"21", @"version":@"0.9.0", @"lines":lines};
    NSCAssert(EvonCanAnnounce(card, @"20", nil, YES, NO), @"Missing new version");
    NSCAssert(!EvonCanAnnounce(card, @"20", @"21", YES, NO), @"Duplicate");
    NSCAssert(!EvonCanAnnounce(card, @"22", nil, YES, NO), @"Downgrade");
    NSCAssert(!EvonCanAnnounce(card, @"20", nil, NO, NO), @"Checks off");
    NSCAssert(!EvonCanAnnounce(card, @"20", nil, YES, YES), @"Muted");
    NSCAssert(!EvonHighlights(@"Web\n<script>", @"plain-text").count, @"Markup");
    NSCAssert(!EvonHighlights(@"Title\nBody", @"html").count, @"HTML");
    NSCAssert(EvonHighlights(@"Title\n\nBody", @"plain-text").count == 2, @"Parse");
    NSCAssert(EvonMatchesNotice(card, @"evon.release.21", @"20", YES, NO), @"Click lost");
    NSCAssert(!EvonMatchesNotice(card, @"evon.release.22", @"20", YES, NO), @"Wrong card");
    NSCAssert(!EvonMatchesNotice(card, @"evon.release.21", @"22", YES, NO), @"Stale card");
    NSCAssert(!EvonMatchesNotice(card, @"evon.release.21", @"20", YES, YES), @"Muted");
    NSCAssert(!EvonValidCard(@{@"version":@"1",@"build":@20,@"lines":@[]}), @"Invalid build");
    CardActions *target = [CardActions new];
    if (argc > 1) NSApp.applicationIconImage = [[NSImage alloc] initWithContentsOfFile:@"desktop/src-tauri/icons/icon.png"];
    for (int mode = 0; mode < 3; ++mode) {
      NSPanel *panel = EvonUpdatePanel(card, mode == 1, mode == 2, target);
      panel.appearance = [NSAppearance appearanceNamed:mode == 1 ? NSAppearanceNameAqua : NSAppearanceNameDarkAqua];
      NSView *view = panel.contentView;
      [view layoutSubtreeIfNeeded];
      NSCAssert(NSWidth(view.bounds) >= 470 && NSWidth(view.bounds) <= 490 && NSHeight(view.bounds) > 220, @"Invalid card geometry: %@", NSStringFromRect(view.bounds));
      NSMutableArray<NSButton *> *buttons = [NSMutableArray array];
      inspect(view, buttons);
      NSCAssert(buttons.count == (mode ? 1 : 2), @"Wrong actions");
      if (argc > 1) {
        NSBitmapImageRep *image = [view bitmapImageRepForCachingDisplayInRect:view.bounds];
        [view cacheDisplayInRect:view.bounds toBitmapImageRep:image];
        NSString *file = [NSString stringWithFormat:@"%s-%d.png", argv[1], mode];
        [[image representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:file atomically:YES];
      }
      for (NSButton *button in buttons) [button performClick:nil];
      [panel close];
    }
    NSCAssert(target.reviews == 1 && target.dismissals == 3, @"Incorrect click action");
  }
}
