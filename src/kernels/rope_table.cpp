// Host float64 RoPE tables, shared by CUDA and CPU-only numerical tests.
#include "lamina/kernels/rope.hpp"

#include <cmath>
#include <vector>

namespace lamina::kernels {

namespace {
// The process's rope config (rope_scaling.hpp).  One writer - the engine's startup thread, before
// session_init builds any table or captures any graph - and readers after it.
RopeScaling g_rope_scaling;
}  // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab, int p0) {
    const int half = n_rot / 2;
    // float64 throughout, in the reference's order: inv, then ang, then cos/sin (inv once a pair: the elastic tables
    // build a chunk as it is mapped, on a request's way)
    std::vector<double> inv((size_t) half);
    for (int i = 0; i < half; ++i) inv[(size_t) i] = std::pow(theta, -2.0 * (double) i / (double) n_rot);
    for (int p = p0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double ang = (double) p * inv[(size_t) i];
            cos_tab[(size_t) (p - p0) * half + i] = (float) std::cos(ang);
            sin_tab[(size_t) (p - p0) * half + i] = (float) std::sin(ang);
        }
    }
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab, int p0) {
    if (sc.type == RopeScalingType::None) {
        build_rope_table(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab, p0);   // the original table
        return;
    }
    const int half = n_rot / 2;
    const double fs = sc.freq_scale();
    const double ms = sc.mscale();
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;   // ggml: the correction rides on ext_factor, not the type
    std::vector<double> inv((size_t) half), ramp((size_t) half);
    for (int i = 0; i < half; ++i) {
        inv[(size_t) i] = std::pow(sc.freq_base, -2.0 * (double) i / (double) n_rot);
        ramp[(size_t) i] = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
    }
    for (int p = p0; p < max_pos; ++p) {
        for (int i = 0; i < half; ++i) {
            const double extrap = (double) p * inv[(size_t) i];   // the trained angle, ggml's theta_extrap
            const double interp = fs * extrap;                    // ggml's theta_interp
            double ang = interp;
            if (correct) ang = interp * (1.0 - ramp[(size_t) i]) + extrap * ramp[(size_t) i];
            cos_tab[(size_t) (p - p0) * half + i] = (float) (std::cos(ang) * ms);
            sin_tab[(size_t) (p - p0) * half + i] = (float) (std::sin(ang) * ms);
        }
    }
}


}  // namespace lamina::kernels
