// Private, process-lifetime files for lossless hybrid attention checkpoints.
// The submitting thread owns descriptors and destinations through fm_prefix_finish.
#include <dispatch/dispatch.h>
#include <errno.h>
#include <limits.h>
#include <sys/mount.h>
#include <sys/sysctl.h>

int fm_prefix_pressure(void) {
    int level = 1;
    size_t size = sizeof(level);
    return sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, NULL, 0) == 0 ? level : 1;
}

int fm_prefix_transfer(int fd, void *data, size_t size, int writing, uint8_t digest[32],
                       size_t prefix_size, uint8_t *prefix_digest);

int fm_prefix_spill(const void *data, size_t size, size_t prefix_size, uint8_t digest[32], uint8_t prefix_digest[32]) {
    const char *directory = getenv("TMPDIR");
    if (!directory || !*directory) directory = "/tmp";
    char path[PATH_MAX];
    int length = snprintf(path, sizeof(path), "%s/nano-kv.XXXXXX", directory);
    if (length < 0 || (size_t)length >= sizeof(path)) return -1;
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    // No discoverable cache or stale tenant data remains after a worker exit.
    if (unlink(path) != 0) { close(fd); return -1; }
    struct statfs volume;
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) != 0 || fcntl(fd, F_NOCACHE, 1) != 0 ||
        fstatfs(fd, &volume) != 0 || (uint64_t)volume.f_bavail * volume.f_bsize < size + (1ULL << 30) ||
        fm_prefix_transfer(fd, (void *)data, size, 1, digest, prefix_size, prefix_digest) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

typedef struct {
    dispatch_group_t group;
    int fd, result;
    void *destination;
    size_t size;
    uint8_t expected[32];
} FMPrefixRead;

static void fm_prefix_read_task(void *context) {
    FMPrefixRead *job = context;
    uint8_t actual[32];
    if (fm_prefix_transfer(job->fd, job->destination, job->size, 0, actual, 0, NULL) == 0 &&
        memcmp(job->expected, actual, sizeof(actual)) == 0) job->result = 0;
}

void *fm_prefix_submit(int fd, void *destination, size_t size, const uint8_t expected[32]) {
    FMPrefixRead *job = calloc(1, sizeof(*job));
    if (!job) return NULL;
    job->group = dispatch_group_create();
    if (!job->group) { free(job); return NULL; }
    job->fd = fd;
    job->result = -1;
    job->destination = destination;
    job->size = size;
    memcpy(job->expected, expected, sizeof(job->expected));
    dispatch_group_async_f(job->group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), job, fm_prefix_read_task);
    return job;
}

int fm_prefix_finish(void *opaque) {
    FMPrefixRead *job = opaque;
    dispatch_group_wait(job->group, DISPATCH_TIME_FOREVER);
    int result = job->result;
    dispatch_release(job->group);
    free(job);
    return result;
}

void fm_prefix_close(int fd) { close(fd); }
