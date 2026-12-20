// Signed, plain-text release notes stay local. Never render HTML in this window.
#import <AppKit/AppKit.h>

static NSString *const EvonUpdateCard = @"EvonUpdateCard";
static NSString *const EvonUpdateShown = @"EvonUpdateShown";
static NSString *const EvonUpdateMuted = @"EvonUpdateMuted";
static NSString *const EvonNoticePrefix = @"evon.release.";

static NSArray<NSString *> *EvonHighlights(NSString *text, NSString *format) {
  if (![format isEqualToString:@"plain-text"] || text.length > 900) return @[];
  NSMutableArray *lines = [NSMutableArray array];
  for (NSString *raw in [text componentsSeparatedByCharactersInSet:NSCharacterSet.newlineCharacterSet]) {
    NSString *line = [raw stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet];
    if (!line.length) continue;
    if (line.length > 150 || lines.count >= 4 || [line containsString:@"<"]) return @[];
    [lines addObject:line];
  }
  return lines.count >= 2 ? lines : @[];
}

static BOOL EvonValidCard(NSDictionary *card) {
  if (![card isKindOfClass:NSDictionary.class]) return NO;
  NSString *build = card[@"build"], *version = card[@"version"];
  NSArray *lines = card[@"lines"];
  if (![build isKindOfClass:NSString.class] || !build.length || build.length > 16 ||
      [build rangeOfCharacterFromSet:NSCharacterSet.decimalDigitCharacterSet.invertedSet].location != NSNotFound ||
      ![version isKindOfClass:NSString.class] || !version.length || version.length > 32 ||
      ![lines isKindOfClass:NSArray.class] || lines.count > 4) return NO;
  for (id line in lines) {
    if (![line isKindOfClass:NSString.class] || [line length] > 150) return NO;
  }
  return YES;
}

static BOOL EvonMatchesNotice(NSDictionary *card, NSString *identifier, NSString *installed,
                              BOOL checks, BOOL muted) {
  return checks && !muted && EvonValidCard(card) &&
      [card[@"build"] longLongValue] >= installed.longLongValue &&
      [identifier isEqual:[EvonNoticePrefix stringByAppendingString:card[@"build"]]];
}

static BOOL EvonCanAnnounce(NSDictionary *card, NSString *installed, NSString *shown,
                            BOOL checks, BOOL muted) {
  NSString *build = card[@"build"];
  return checks && !muted && EvonValidCard(card) && build.longLongValue > installed.longLongValue &&
         build.longLongValue > shown.longLongValue;
}

static NSTextField *EvonUpdateText(NSString *string, CGFloat size, NSFontWeight weight,
                                   NSColor *color, CGFloat width) {
  NSTextField *text = [NSTextField wrappingLabelWithString:string];
  text.font = [NSFont systemFontOfSize:size weight:weight];
  text.textColor = color;
  text.preferredMaxLayoutWidth = width;
  text.maximumNumberOfLines = 0;
  [text.widthAnchor constraintEqualToConstant:width].active = YES;
  [text setContentCompressionResistancePriority:NSLayoutPriorityRequired forOrientation:NSLayoutConstraintOrientationVertical];
  return text;
}

static NSStackView *EvonUpdateStack(NSArray<NSView *> *views, BOOL vertical, CGFloat gap) {
  NSStackView *stack = [NSStackView stackViewWithViews:views];
  stack.orientation = vertical ? NSUserInterfaceLayoutOrientationVertical : NSUserInterfaceLayoutOrientationHorizontal;
  stack.alignment = vertical ? NSLayoutAttributeLeading : NSLayoutAttributeCenterY;
  stack.spacing = gap;
  return stack;
}

static NSPanel *EvonUpdatePanel(NSDictionary *card, BOOL installed, BOOL staged, id target) {
  NSArray *lines = card[@"lines"];
  NSString *version = card[@"version"];
  NSString *heading = lines.firstObject ?: @"A new version of EvonWork";
  NSImageView *icon = [NSImageView imageViewWithImage:NSApp.applicationIconImage];
  [icon.widthAnchor constraintEqualToConstant:68].active = YES;
  [icon.heightAnchor constraintEqualToConstant:68].active = YES;
  icon.imageScaling = NSImageScaleProportionallyUpOrDown;
  NSString *tag = [NSString stringWithFormat:@"EVONWORK   /   %@", version];
  NSStackView *title = EvonUpdateStack(@[
    EvonUpdateText(tag, 11, NSFontWeightBold, NSColor.controlAccentColor, 334),
    EvonUpdateText(heading, 24, NSFontWeightBold, NSColor.labelColor, 334)
  ], YES, 4);
  NSStackView *stack = EvonUpdateStack(@[EvonUpdateStack(@[icon, title], NO, 16)], YES, 20);
  NSArray *symbols = @[@"sparkles", @"bolt.fill", @"checkmark.shield.fill"];
  NSArray *colors = @[NSColor.systemBlueColor, NSColor.systemTealColor, NSColor.systemIndigoColor];
  for (NSUInteger i = 1; i < lines.count; ++i) {
    NSImage *glyph = [NSImage imageWithSystemSymbolName:symbols[i-1] accessibilityDescription:nil];
    NSImageView *image = [NSImageView imageViewWithImage:glyph];
    image.contentTintColor = colors[i-1];
    image.symbolConfiguration = [NSImageSymbolConfiguration configurationWithPointSize:19 weight:NSFontWeightMedium];
    [image.widthAnchor constraintEqualToConstant:32].active = YES;
    [stack addArrangedSubview:EvonUpdateStack(@[image,
      EvonUpdateText(lines[i], 14, NSFontWeightRegular, NSColor.labelColor, 370)], NO, 16)];
  }
  NSString *status = installed ? @"You’re using this version." : staged ?
      @"Ready to install. Quit EvonWork after your tasks finish." :
      @"Review the update before installing. Your work can stay open.";
  [stack addArrangedSubview:EvonUpdateText(status, 12, NSFontWeightRegular, NSColor.secondaryLabelColor, 418)];
  NSButton *primary = [NSButton buttonWithTitle:installed || staged ? @"Done" : @"Review Update…"
                                        target:target action:installed || staged ? @selector(closeCard:) : @selector(reviewUpdate:)];
  primary.keyEquivalent = @"\r";
  primary.controlSize = NSControlSizeLarge;
  NSStackView *buttons = EvonUpdateStack(@[], NO, 10);
  if (!installed && !staged) {
    NSButton *later = [NSButton buttonWithTitle:@"Later" target:target action:@selector(closeCard:)];
    later.keyEquivalent = @"\033";
    later.controlSize = NSControlSizeLarge;
    [buttons addArrangedSubview:later];
  }
  [buttons addArrangedSubview:primary];
  NSView *footer = [NSView new];
  buttons.translatesAutoresizingMaskIntoConstraints = NO;
  [footer addSubview:buttons];
  [NSLayoutConstraint activateConstraints:@[
    [footer.widthAnchor constraintEqualToConstant:418],
    [buttons.topAnchor constraintEqualToAnchor:footer.topAnchor],
    [buttons.bottomAnchor constraintEqualToAnchor:footer.bottomAnchor],
    [buttons.trailingAnchor constraintEqualToAnchor:footer.trailingAnchor]
  ]];
  [stack addArrangedSubview:footer];
  stack.edgeInsets = NSEdgeInsetsMake(12, 30, 26, 30);
  NSPanel *panel = [[NSPanel alloc] initWithContentRect:NSMakeRect(0, 0, 478, 380)
      styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable backing:NSBackingStoreBuffered defer:NO];
  panel.title = [NSString stringWithFormat:@"What’s New in EvonWork %@", version];
  panel.titlebarAppearsTransparent = YES;
  panel.titleVisibility = NSWindowTitleHidden;
  panel.releasedWhenClosed = NO;
  panel.hidesOnDeactivate = NO;
  panel.level = NSNormalWindowLevel;
  NSVisualEffectView *glass = [NSVisualEffectView new];
  glass.material = NSVisualEffectMaterialWindowBackground;
  glass.state = NSVisualEffectStateActive;
  panel.contentView = glass;
  stack.translatesAutoresizingMaskIntoConstraints = NO;
  [glass addSubview:stack];
  [NSLayoutConstraint activateConstraints:@[
    [stack.topAnchor constraintEqualToAnchor:glass.topAnchor],
    [stack.leadingAnchor constraintEqualToAnchor:glass.leadingAnchor],
    [stack.trailingAnchor constraintEqualToAnchor:glass.trailingAnchor],
    [stack.bottomAnchor constraintEqualToAnchor:glass.bottomAnchor]
  ]];
  [panel setContentSize:stack.fittingSize];
  panel.defaultButtonCell = primary.cell;
  return panel;
}
