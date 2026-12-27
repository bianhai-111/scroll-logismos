#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include "vc_reader/src/cpp/transforms/cpu/gibbs_ringing.hpp"
#include "vc_reader/src/cpp/transforms/cpu/fourier_domain_adaptation.hpp"
#include "fft_api.hpp"

FFTRes RUN_FN_NAME(const FFTReq& req, int reps) {
    using namespace vcr::transforms;
    auto make_arr = [&](const std::vector<double>& src) {
        Array a(req.shape, 'f', req.is_double ? 8 : 4);
        if (req.is_double) std::memcpy(a.data(), src.data(), src.size() * 8);
        else {
            auto* p = static_cast<float*>(a.data());
            for (std::size_t i = 0; i < src.size(); ++i) p[i] = float(src[i]);
        }
        return a;
    };

    std::vector<double> times;
    times.reserve(std::size_t(reps));
    Sample last;
    FFTRes res;
    try {
        for (int r = 0; r < reps; ++r) {
            Sample s;
            s["image"] = Field{make_arr(req.img), Target{Role::Image}, "", {}};
            if (req.is_fda) {
                FDA op;
                op.options.p = 1;
                op.options.on = {"image"};
                op.blend = req.param1;
                op.fraction = req.param2;
                if (req.use_ref_key) {
                    s["style"] = Field{make_arr(req.ref), Target{Role::Image}, "", {}};
                    op.reference_key = "style";
                } else {
                    op.reference.shape = req.shape;
                    op.reference.values = make_arr(req.ref);
                    op.reference.wide = req.is_double;
                }
                Random rng(42);
                auto params = sample(op, s, rng);
                auto t0 = std::chrono::steady_clock::now();
                apply(op, s, params);
                times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            } else {
                GibbsRinging op;
                op.options.p = 1;
                op.cutoff = req.param1;
                Random rng(42);
                auto params = sample(op, s, rng);
                auto t0 = std::chrono::steady_clock::now();
                apply(op, s, params);
                times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            }
            if (r + 1 == reps) last = std::move(s);
        }
    } catch (const std::exception& e) {
        res.threw = true;
        res.error = e.what();
        return res;
    }
    std::sort(times.begin(), times.end());
    res.ms = times[times.size() / 2];
    const auto& arr = last.at("image").array;
    res.out.resize(arr.size());
    if (req.is_double) std::memcpy(res.out.data(), arr.data(), arr.size() * 8);
    else {
        const auto* p = static_cast<const float*>(arr.data());
        for (std::size_t i = 0; i < arr.size(); ++i) res.out[i] = double(p[i]);
    }
    return res;
}

double C2C_FN_NAME(const std::vector<std::size_t>& shape, bool is_double, bool inverse,
                   const std::vector<double>& re, const std::vector<double>& im,
                   std::vector<double>& out_re, std::vector<double>& out_im) {
    using namespace vcr::transforms;
    using namespace vcr::transforms::volume_detail;
    double elapsed = 0.0;
    with_grid(shape, [&](const auto& g) {
        if (is_double) {
            std::vector<ComplexT<double>> d(g.size);
            for (std::size_t i = 0; i < g.size; ++i) d[i] = {re[i], im[i]};
            auto t0 = std::chrono::steady_clock::now();
            fft_volume(d, g, inverse);
            elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out_re.resize(g.size); out_im.resize(g.size);
            for (std::size_t i = 0; i < g.size; ++i) { out_re[i] = d[i].re; out_im[i] = d[i].im; }
        } else {
            std::vector<ComplexT<float>> d(g.size);
            for (std::size_t i = 0; i < g.size; ++i) d[i] = {float(re[i]), float(im[i])};
            auto t0 = std::chrono::steady_clock::now();
            fft_volume(d, g, inverse);
            elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            out_re.resize(g.size); out_im.resize(g.size);
            for (std::size_t i = 0; i < g.size; ++i) { out_re[i] = double(d[i].re); out_im[i] = double(d[i].im); }
        }
    });
    return elapsed;
}
