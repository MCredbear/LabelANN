// int8 (SQ8) space for LabelANN / hnswlib-static.
// Vectors are stored as int8 (1 byte per dim) instead of float32 (4 bytes),
// so every distance evaluation pulls 128 B instead of 512 B from DRAM.
#ifndef LABELANN_SPACE_I8_H
#define LABELANN_SPACE_I8_H

#include <cstdint>
#include <cmath>
#include <vector>
#include <cstddef>
#include <immintrin.h>
#include "hnswlib/hnswlib.h"

namespace hnswlib {

static inline int32_t L2I8(const int8_t *a, const int8_t *b, size_t n) {
#ifdef __AVX2__
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256i va = _mm256_loadu_si256((const __m256i *) (a + i));
        __m256i vb = _mm256_loadu_si256((const __m256i *) (b + i));
        __m256i a0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(va));
        __m256i b0 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(vb));
        __m256i a1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(va, 1));
        __m256i b1 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(vb, 1));
        __m256i d0 = _mm256_sub_epi16(a0, b0);
        __m256i d1 = _mm256_sub_epi16(a1, b1);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d0, d0));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(d1, d1));
    }
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    int32_t out = _mm_cvtsi128_si32(s);
    for (; i < n; i++) { int32_t d = (int32_t) a[i] - (int32_t) b[i]; out += d * d; }
    return out;
#else
    int32_t s = 0;
    for (size_t i = 0; i < n; i++) { int32_t d = (int32_t) a[i] - (int32_t) b[i]; s += d * d; }
    return s;
#endif
}

// quantization step^2, so int8 distances can be reported on the original scale
static float g_i8_scale2 = 1.0f;

static float L2SqrI8(const void *p1, const void *p2, const void *qty_ptr) {
    size_t n = *((const size_t *) qty_ptr);
    return (float) L2I8((const int8_t *) p1, (const int8_t *) p2, n) * g_i8_scale2;
}

// data_size = dim bytes (not dim*4): this is what makes getDataByInternalId
// return the right pointer into the int8 base table.
class L2SpaceI8 : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t dim_;
    size_t data_size_;

 public:
    explicit L2SpaceI8(size_t dim) : dim_(dim), data_size_(dim) {
        fstdistfunc_ = L2SqrI8;
    }
    size_t get_data_size() override { return data_size_; }
    DISTFUNC<float> get_dist_func() override { return fstdistfunc_; }
    void *get_dist_func_param() override { return &dim_; }
};


// ---- 逐维量化的 int8 距离核：d2 = sum_d step[d]^2 * (qa[d]-qb[d])^2 ----
// 归一化嵌入（如 arxiv 4096 维）各维分布差异大，必须逐维 scale。
static float *g_i8_step2 = nullptr;     // 每维 step^2
static float *g_i8_mn_vec = nullptr;    // 每维 min
static float *g_i8_step_vec = nullptr;  // 每维 step

static float L2SqrI8Dim(const void *p1, const void *p2, const void *qty_ptr) {
    size_t n = *((const size_t *) qty_ptr);
    const int8_t *a = (const int8_t *) p1;
    const int8_t *b = (const int8_t *) p2;
#ifdef __AVX512F__
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m512i ia = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (a + i)));
        __m512i ib = _mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *) (b + i)));
        __m512 d = _mm512_sub_ps(_mm512_cvtepi32_ps(ia), _mm512_cvtepi32_ps(ib));
        acc = _mm512_fmadd_ps(_mm512_mul_ps(d, d), _mm512_loadu_ps(g_i8_step2 + i), acc);
    }
    float out = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) { float d = (float) a[i] - (float) b[i]; out += d * d * g_i8_step2[i]; }
    return out;
#else
    float out = 0.f;
    for (size_t i = 0; i < n; i++) { float d = (float) a[i] - (float) b[i]; out += d * d * g_i8_step2[i]; }
    return out;
#endif
}

class L2SpaceI8Dim : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t dim_, data_size_;
 public:
    explicit L2SpaceI8Dim(size_t dim) : dim_(dim), data_size_(dim) { fstdistfunc_ = L2SqrI8Dim; }
    size_t get_data_size() override { return data_size_; }
    DISTFUNC<float> get_dist_func() override { return fstdistfunc_; }
    void *get_dist_func_param() override { return &dim_; }
};

}  // namespace hnswlib

// SIFT descriptors are integers in [0,255]; int8 holds 256 distinct values,
// so x -> x-128 is exact (d2 unchanged). For general float embeddings use
// per-dimension min/max scaling instead.
static float g_i8_mn = 0.0f, g_i8_step = 1.0f;

static inline float quantize_sq8(const float *src, int8_t *dst, size_t n) {
    float mn = 1e30f, mx = -1e30f;
    for (size_t i = 0; i < n; i++) { float v = src[i]; if (v < mn) mn = v; if (v > mx) mx = v; }
    float span = mx - mn;
    // 只有当数据确实是整数（SIFT/uint8 描述子）且跨度 <= 255 时才用 step=1（无损）；
    // 浮点嵌入必须用 span/255，否则会把整个值域压成个位数级。
    bool integral = true;
    size_t probe = n < 200000 ? n : 200000;
    for (size_t i = 0; i < probe; i++) { float v = src[i]; if (v - std::floor(v) > 1e-4f || std::floor(v) - v > 1e-4f) { integral = false; break; } }
    float step = (integral && span <= 255.0f) ? 1.0f : span / 255.0f;
    g_i8_mn = mn; g_i8_step = step;
    for (size_t i = 0; i < n; i++) {
        float v = (src[i] - mn) / step;
        int q = (int) (v < 0 ? v - 0.5f : v + 0.5f) - 128;
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        dst[i] = (int8_t) q;
    }
    return step;
}

// quantize one query vector with the parameters of the base table
static inline void quantize_vec_i8(const float *src, int8_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        float v = (src[i] - g_i8_mn) / g_i8_step;
        int q = (int) (v < 0 ? v - 0.5f : v + 0.5f) - 128;
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        dst[i] = (int8_t) q;
    }
}


// 逐维 min/max 量化（构建一次，query 复用同一套参数）
static inline void quantize_sq8_perdim(const float *src, int8_t *dst, size_t nvec, size_t dim) {
    static std::vector<float> mn_s, step_s, step2_s;
    mn_s.assign(dim, 1e30f); step_s.assign(dim, -1e30f);
    for (size_t i = 0; i < nvec; i++) {
        const float *v = src + i * dim;
        for (size_t d = 0; d < dim; d++) { if (v[d] < mn_s[d]) mn_s[d] = v[d]; if (v[d] > step_s[d]) step_s[d] = v[d]; }
    }
    for (size_t d = 0; d < dim; d++) {
        float span = step_s[d] - mn_s[d];
        step_s[d] = span > 0 ? span / 255.0f : 1.0f;
    }
    step2_s.resize(dim);
    for (size_t d = 0; d < dim; d++) step2_s[d] = step_s[d] * step_s[d];
    for (size_t i = 0; i < nvec; i++) {
        const float *v = src + i * dim;
        int8_t *q = dst + i * dim;
        for (size_t d = 0; d < dim; d++) {
            float t = (v[d] - mn_s[d]) / step_s[d];
            int x = (int) (t < 0 ? t - 0.5f : t + 0.5f) - 128;
            if (x > 127) x = 127; if (x < -128) x = -128;
            q[d] = (int8_t) x;
        }
    }
    hnswlib::g_i8_mn_vec = mn_s.data(); hnswlib::g_i8_step_vec = step_s.data(); hnswlib::g_i8_step2 = step2_s.data();
}

static inline void quantize_vec_i8_perdim(const float *src, int8_t *dst, size_t n) {
    for (size_t d = 0; d < n; d++) {
        float t = (src[d] - hnswlib::g_i8_mn_vec[d]) / hnswlib::g_i8_step_vec[d];
        int x = (int) (t < 0 ? t - 0.5f : t + 0.5f) - 128;
        if (x > 127) x = 127; if (x < -128) x = -128;
        dst[d] = (int8_t) x;
    }
}

#endif  // LABELANN_SPACE_I8_H
