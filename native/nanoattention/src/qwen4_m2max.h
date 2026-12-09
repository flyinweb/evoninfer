// Private implementation of the pinned Qwen4-35B-A3B / DFlash2 Metal profile.
#if TARGET_OS_OSX
#import <CommonCrypto/CommonDigest.h>
#import <IOKit/IOKitLib.h>
#include <sys/sysctl.h>

static NSString *q4_digest(NSData *data) {
    if (!data || data.length > UINT32_MAX) return nil;
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes, (CC_LONG)data.length, hash);
    char hex[2 * CC_SHA256_DIGEST_LENGTH + 1];
    for (size_t i = 0; i < sizeof(hash); ++i) snprintf(hex + 2 * i, 3, "%02x", hash[i]);
    return [NSString stringWithUTF8String:hex];
}

static NSData *q4_file(NSString *dir, NSString *name) {
    return [NSData dataWithContentsOfFile:[dir stringByAppendingPathComponent:name]
                                 options:NSDataReadingMappedIfSafe error:NULL];
}

static BOOL q4_device(id<MTLDevice> device) {
    if (![device.name isEqualToString:@"Apple M2 Max"] ||
        NSProcessInfo.processInfo.physicalMemory != (96ull << 30)) return NO;
    io_service_t gpu = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(device.registryID));
    if (!gpu) return NO;
    CFTypeRef value = IORegistryEntryCreateCFProperty(gpu, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
    IOObjectRelease(gpu);
    int cores = 0;
    if (value && CFGetTypeID(value) == CFNumberGetTypeID())
        CFNumberGetValue((CFNumberRef)value, kCFNumberIntType, &cores);
    if (value) CFRelease(value);
    return cores == 38;
}

// Bind every target tensor's shape, dtype and physical extent without walking
// 30 GiB of buffered target values at every start. This target is little endian.
static BOOL q4_target_layout(NSString *target) {
    NSMutableData *layout = [NSMutableData data];
    for (unsigned i = 1; i <= 7; ++i) {
        NSString *name = [NSString stringWithFormat:@"model-%05u-of-00007.safetensors", i];
        NSString *path = [target stringByAppendingPathComponent:name];
        int fd = open(path.fileSystemRepresentation, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return NO;
        struct stat st;
        uint64_t length = 0;
        BOOL ok = !fstat(fd, &st) && S_ISREG(st.st_mode) &&
            pread(fd, &length, sizeof(length), 0) == sizeof(length) &&
            length > 0 && length <= (1u << 20) && st.st_size >= (off_t)(8 + length);
        if (ok) {
            uint64_t size = (uint64_t)st.st_size;
            [layout appendBytes:&size length:sizeof(size)];
            [layout appendBytes:&length length:sizeof(length)];
            NSUInteger start = layout.length;
            [layout increaseLengthBy:length];
            ok = pread(fd, (unsigned char *)layout.mutableBytes + start, length, 8) == (ssize_t)length;
        }
        close(fd);
        if (!ok) return NO;
    }
    return [q4_digest(layout) isEqual:@"d14dc6ee3ddb963bb8d3e3d9a9ea765bd618ee6167ae0543d0a617bc0eebba2b"];
}

// Only the draft has literals, so its full value hash is also mandatory.
static BOOL q4_pins(NSString *target, NSString *draft) {
    @autoreleasepool {
        return [q4_digest(q4_file(target, @"config.json")) isEqual:@"437067504388d4462cf21df0ca2f9efea7109512146956791e0e3feeab4f50db"] &&
               [q4_digest(q4_file(target, @"model.safetensors.index.json")) isEqual:@"4bad7e8963ea62c61c6ac3d0d09c8368fbdb61a73e12d995fb76a29ae6b5712d"] &&
               q4_target_layout(target) &&
               [q4_digest(q4_file(draft, @"config.json")) isEqual:@"62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"] &&
               [q4_digest(q4_file(draft, @"model.safetensors")) isEqual:@"50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"];
    }
}

static NSString *q4_source(FMContext *c, NSString *base, NSString *target, NSString *draft) {
    if (!q4_device(c->device) || !q4_pins(target, draft)) {
        fail(@"This profile requires the pinned Qwen4 target and BF16 DFlash2 draft on the 38-core M2 Max with 96 GiB");
        return nil;
    }
    const char *capture = getenv("EVONINFER_QWEN4_M2MAX_CAPTURE");
    if (capture) {
        int fd = open(capture, O_WRONLY | O_APPEND | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
            (st.st_mode & 077) || st.st_nlink != 1 || !(c->q4_trace = fdopen(fd, "a"))) {
            if (fd >= 0) close(fd);
            fail(@"Cannot open the private Qwen4 pipeline capture file");
            return nil;
        }
    }
    const char *folder = getenv("EVONINFER_QWEN4_M2MAX_BUNDLE");
    if (!folder) return base;
    NSString *dir = [NSString stringWithUTF8String:folder];
    NSData *json = q4_file(dir, @"manifest.json");
    id info = json ? [NSJSONSerialization JSONObjectWithData:json options:0 error:NULL] : nil;
    char os[128] = {0};
    size_t n = sizeof(os);
    if (![info isKindOfClass:NSDictionary.class] || ![info[@"format"] isEqual:@1] ||
        ![info[@"profile"] isEqual:@"qwen4-35b-a3b-dflash2-m2max-38"] ||
        sysctlbyname("kern.osversion", os, &n, NULL, 0) || ![info[@"os_build"] isEqual:[NSString stringWithUTF8String:os]] ||
        ![q4_digest([base dataUsingEncoding:NSUTF8StringEncoding]) isEqual:info[@"base_sha256"]]) {
        fail(@"Qwen4 archive does not match the embedded shaders, profile or macOS build");
        return nil;
    }
    NSData *suffix = q4_file(dir, @"coefficients.metal");
    BOOL literals = [info[@"weights"] isEqual:@"embedded"];
    if ((!literals && ![info[@"weights"] isEqual:@"buffered"]) ||
        ![q4_digest(suffix) isEqual:info[@"coefficients_sha256"]] || (!literals && suffix.length)) {
        fail(@"Invalid Qwen4 coefficient table");
        return nil;
    }
    NSString *tail = [[[NSString alloc] initWithData:suffix encoding:NSUTF8StringEncoding] autorelease];
    NSString *source = tail ? [NSString stringWithFormat:@"#define EVONINFER_QWEN4_M2MAX 1\n%@%@\n%@",
        literals ? @"#define EVONINFER_QWEN4_M2MAX_LITERALS 1\n" : @"", base, tail] : nil;
    NSURL *url = [NSURL fileURLWithPath:[dir stringByAppendingPathComponent:@"pipelines.metallib"]];
    if (![q4_digest([source dataUsingEncoding:NSUTF8StringEncoding]) isEqual:info[@"source_sha256"]] ||
        ![q4_digest(q4_file(dir, @"pipelines.metallib")) isEqual:info[@"archive_sha256"]]) {
        fail(@"Qwen4 archive or shader source failed verification");
        return nil;
    }
    MTLBinaryArchiveDescriptor *desc = [[[MTLBinaryArchiveDescriptor alloc] init] autorelease];
    desc.url = url;
    NSError *error = nil;
    c->q4_archive = [c->device newBinaryArchiveWithDescriptor:desc error:&error];
    if (!c->q4_archive) { fail(error.localizedDescription ?: @"Cannot open Qwen4 archive"); return nil; }
    c->q4_literals = literals;
    const char *strict = getenv("EVONINFER_QWEN4_M2MAX_STRICT");
    c->q4_strict = strict && strcmp(strict, "1") == 0;
    return source;
}
#endif
