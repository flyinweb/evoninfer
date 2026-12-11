
// Bind a Metal shared event to already encoded work on a private experiment queue.
void *fm_expert_event_create(FMContext *ctx) {
    return [ctx->device newSharedEvent];
}
void fm_expert_event_release(void *event) {
    [(id<MTLSharedEvent>)event release];
}
int fm_expert_event_encode(FMContext *c, void *event, uint64_t value, bool signal) {
    if (!c || !event || !value || c->profile || c->replay) return 0;
    end_encoder(c);
    if (!c->batch_pool) c->batch_pool = [[NSAutoreleasePool alloc] init];
    if (!c->command) c->command = [[c->queue commandBuffer] retain];
    if (!c->command) return 0;
    if (signal) [c->command encodeSignalEvent:(id<MTLSharedEvent>)event value:value];
    else [c->command encodeWaitForEvent:(id<MTLSharedEvent>)event value:value];
    return 1;
}
