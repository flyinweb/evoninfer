// Coordinate already submitted requests while one lane restores their common prefix.
static pthread_mutex_t ready_prefix_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ready_prefix_condition = PTHREAD_COND_INITIALIZER;

void fm_ready_prefix_lock(void) { pthread_mutex_lock(&ready_prefix_mutex); }
void fm_ready_prefix_unlock(void) { pthread_mutex_unlock(&ready_prefix_mutex); }
void fm_ready_prefix_wait(void) {
    pthread_cond_wait(&ready_prefix_condition, &ready_prefix_mutex);
}
void fm_ready_prefix_notify(void) { pthread_cond_broadcast(&ready_prefix_condition); }

void fm_ready_prefix_barrier(FMContext *ctx) {
    if (ctx->has_dispatch && ctx->encoder) {
        [ctx->encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
        ++ctx->barriers;
    }
}
