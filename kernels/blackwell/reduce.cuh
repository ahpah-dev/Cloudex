// Cloudex SM120. One warp per 32 consecutive output columns.
// Keep the eight products and their additions in ggml's original FP32 order.
template<bool scaled>
static __global__ void cloudex_mix8(
        const float * x, const float * scales, const float * weights, float * out, int width) {
    ggml_cuda_pdl_lc();
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * 8;
    ggml_cuda_pdl_sync();
    if (col >= width) return;
    float v[8], w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = x[(row + i) * width + col];
        w[i] = weights[row + i];
    }
    if (scaled) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __fmul_rn(v[i], scales[row + i]);
    }
    float result = __fmul_rn(v[0], w[0]);
#pragma unroll
    for (int i = 1; i < 8; ++i) result = __fmaf_rn(v[i], w[i], result);
    out[blockIdx.y * width + col] = result;
}
