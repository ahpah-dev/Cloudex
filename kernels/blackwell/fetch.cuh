// Cloudex SM120. Bound the number of empty blocks when the routing cache
// hits. Stripe the actual transfers across the grid in 16 KiB tiles instead
// of launching the maximum possible number of expert copies on every layer.
static __global__ void cloudex_fill(
        const int32_t * info, int ids, int used, moe_cache_fetch_args banks,
        int count, int tiles_per_bank) {
    const int fills = info[ids];
    if (!fills) return;
    const int * source_ids = info + ids + used;
    const int * dest_ids = source_ids + ids;

    for (int tile = blockIdx.x; tile < fills * count * tiles_per_bank; tile += gridDim.x) {
        const int pair = tile / tiles_per_bank;
        const int expert = pair / count;
        const int bank = pair - expert * count;
        const int offset = (tile - pair * tiles_per_bank) * 16384;
        const int64_t bytes = banks.nb[bank];
        if (offset >= bytes) continue;
        const int size = bytes - offset >= 16384 ? 16384 : int(bytes - offset);
        const char * src = banks.src[bank] + source_ids[expert] * bytes + offset;
        char * dst = banks.dst[bank] + dest_ids[expert] * bytes + offset;
        if ((uintptr_t(src) | uintptr_t(dst) | uintptr_t(size)) & 15) {
            for (int i = threadIdx.x; i < size; i += 256) dst[i] = src[i];
        } else {
            const int4 * a = reinterpret_cast<const int4 *>(src);
            int4 * b = reinterpret_cast<int4 *>(dst);
            int4 data[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 256 * k;
                if (i < size / 16) data[k] = a[i];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int i = threadIdx.x + 256 * k;
                if (i < size / 16) b[i] = data[k];
            }
        }
    }
}
