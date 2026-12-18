// Probe real Metal hardware using the same validation as the full Splash runtime.
// Compile with the pinned checkout as documented in mac16-engines.md.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <iostream>

#include "metal/DeviceCapabilities.hpp"

int main() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
      std::cerr << "No Metal device available.\n";
      return 2;
    }
    splash::DeviceCapabilities caps;
    NSProcessInfo* info = [NSProcessInfo processInfo];
    auto version = info.operatingSystemVersion;
    caps.macosMajor = version.majorVersion;
    caps.macosMinor = version.minorVersion;
    caps.macosPatch = version.patchVersion;
    caps.deviceName = device.name.UTF8String;
    caps.physicalMemoryBytes = info.physicalMemory;
    caps.recommendedMaxWorkingSetBytes = device.recommendedMaxWorkingSetSize;
    caps.maxBufferLengthBytes = device.maxBufferLength;
    caps.maxThreadgroupMemoryBytes = device.maxThreadgroupMemoryLength;
    caps.maxThreadgroupWidth = device.maxThreadsPerThreadgroup.width;
    caps.hasUnifiedMemory = device.hasUnifiedMemory;
    for (int family = 1; family <= 11; ++family) {
      if ([device supportsFamily:static_cast<MTLGPUFamily>(1000 + family)]) {
        caps.appleGpuFamily = family;
      }
    }
    if (auto error = caps.validationMessage()) {
      std::cerr << *error << '\n';
      return 1;
    }
    std::cout << caps.deviceName << " passed the Splash device check.\n";
    return 0;
  }
}
