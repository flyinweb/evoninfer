// APFS transport for the accelerator-independent MFlashKV page descriptors.
#include "../include/mflashkv/batch.hpp"
#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <stddef.h>
#include <unistd.h>

namespace {
using namespace mflashkv;
constexpr uint32_t wave_pages = 256;

struct FileLink : IoLinkDevice {
    int fd;
    size_t size;
    Operation operation;
};

bool transfer_range(const FileLink &link, uint8_t *buffer, size_t start, size_t bytes) {
    for (size_t done = 0; done < bytes;) {
        ssize_t n = link.operation == Operation::Write
            ? pwrite(link.fd, buffer + done, bytes - done, start + done)
            : pread(link.fd, buffer + done, bytes - done, start + done);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        done += static_cast<size_t>(n);
    }
    return true;
}

// A contiguous run of file pages and destinations needs only one APFS request.
// A short last page is bounded by the caller's actual destination length.
void execute(const IoBatch &batch) {
    const auto &link = *static_cast<const FileLink *>(batch.link);
    const auto *requests = batch.requests.items;
    const uint32_t count = *batch.requests.count;
    if (count > batch.requests.capacity) return;
    for (uint32_t first = 0; first < count;) {
        uint32_t end = first + 1;
        while (end < count && requests[end].block_id == requests[end-1].block_id + 1 &&
               requests[end].address == requests[end-1].address + kBlockBytes) ++end;
        const size_t offset = requests[first].block_id * kBlockBytes;
        const size_t span = size_t(end - first) * kBlockBytes;
        const size_t length = offset < link.size ? (span < link.size-offset ? span : link.size-offset) : 0;
        const bool ok = length && transfer_range(link, requests[first].address, offset, length);
        for (uint32_t i = first; i < end; ++i)
            batch.results[i].code = ok ? IoCode::Success : IoCode::TransportError;
        if (!ok) return;
        first = end;
    }
}
} // namespace

extern "C" int fm_prefix_transfer(int fd, void *data, size_t size, int writing, uint8_t digest[32],
                                  size_t prefix_size, uint8_t *prefix_digest) {
    FileLink link{{}, fd, size, writing ? Operation::Write : Operation::Read};
    const size_t pages = size / kBlockBytes + (size % kBlockBytes != 0);
    auto *base = static_cast<uint8_t *>(data);
    IoRequest requests[wave_pages];
    IoStatus results[wave_pages];
    uint32_t count = 0;
    const IoBatch batch{&link, {requests, &count, wave_pages}, results};
    CC_SHA256_CTX hash, prefix_hash;
    CC_SHA256_Init(&hash);
    if (prefix_digest) CC_SHA256_Init(&prefix_hash);
    for (size_t page = 0; page < pages; page += count) {
        count = pages - page < wave_pages ? static_cast<uint32_t>(pages - page) : wave_pages;
        for (uint32_t i = 0; i < count; ++i) {
            requests[i] = {page + i, base + (page + i) * kBlockBytes, 0};
            results[i].code = IoCode::Pending;
        }
        execute(batch);
        for (uint32_t i = 0; i < count; ++i) if (results[i].code != IoCode::Success) return -1;
        const size_t off = page * kBlockBytes;
        const size_t wave_size = size_t(count) * kBlockBytes;
        const size_t n = size - off < wave_size ? size - off : wave_size;
        CC_SHA256_Update(&hash, base + off, static_cast<CC_LONG>(n));
        if (prefix_digest && off < prefix_size) {
            const size_t prefix_n = prefix_size-off < n ? prefix_size-off : n;
            CC_SHA256_Update(&prefix_hash, base + off, static_cast<CC_LONG>(prefix_n));
        }
    }
    CC_SHA256_Final(digest, &hash);
    if (prefix_digest) CC_SHA256_Final(prefix_digest, &prefix_hash);
    return 0;
}
