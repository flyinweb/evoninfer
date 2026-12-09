// Exercise the shipping Metal allocator with tiny buffers and no checkpoint.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
extern void *fm_open(const char *);
extern void *fm_alloc(void *, size_t);
extern void *fm_contents(void *);
extern void fm_release(void *);
extern void fm_close(void *);
extern const char *fm_error(void);
extern uint64_t fm_model_allocated(void *);
int main(int argc, char **argv) {
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice()) return 77;
        void *ctx = fm_open("#include <metal_stdlib>\nusing namespace metal; kernel void probe(uint i [[thread_position_in_grid]]) {}");
        if (!ctx) { fprintf(stderr, "%s\n", fm_error()); return 1; }
        uint64_t before = fm_model_allocated(ctx);
        void *small = fm_alloc(ctx, 2u << 20);
        if (!small) return 2;
        memset(fm_contents(small), 1, 2u << 20);
        uint64_t high = fm_model_allocated(ctx);
        if (argc == 2 && strcmp(argv[1], "watch") == 0) {
            puts("ready"); fflush(stdout);
            for (;;) pause();
        }
        if (fm_alloc(ctx, 96u << 20) != NULL) return 3;
        if (strstr(fm_error(), "budget") == NULL) return 4;
        fm_release(small);
        uint64_t after = fm_model_allocated(ctx);
        fm_close(ctx);
        printf("%llu %llu %llu\n", before, high, after);
        return high > before && after < high ? 0 : 5;
    }
}
