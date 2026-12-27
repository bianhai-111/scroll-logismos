#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include "fft_api.hpp"

static std::vector<double> load_real_ct(const std::string& path, std::size_t nz, std::size_t ny, std::size_t nx, std::size_t yoff = 0, std::size_t xoff = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(3); }
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
    std::size_t off = 10; while (off < buf.size() && buf[off] != '\n') ++off; ++off;
    const auto* raw = reinterpret_cast<const std::uint8_t*>(buf.data() + off);
    std::vector<double> out(nz * ny * nx);
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x)
                out[(z * ny + y) * nx + x] = double(raw[(z * 512 + y + yoff) * 512 + x + xoff]) / 255.0;
    return out;
}

int main(int argc, char** argv) {
    bool do_bench = false;
    std::string data_dir;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--bench") do_bench = true;
        else if (a == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
    }

    std::mt19937 rng(20261227);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    int total = 0, fails = 0;
    double worst_f32 = 0.0, worst_f64 = 0.0;

    // 1. Adversarial 2D & 3D shapes: powers of 2, smooth (3/5/6/12/15/24), odd/primes (7/11/13/17/19), degenerate (1), multi-channel
    const std::vector<std::vector<std::size_t>> shapes = {
        {1, 1, 1}, {1, 1, 8}, {1, 8, 1}, {1, 1, 17}, {1, 17, 1},
        {1, 2, 2}, {1, 3, 5}, {1, 4, 4}, {1, 6, 10}, {1, 7, 11},
        {1, 8, 12}, {1, 9, 15}, {1, 12, 16}, {1, 13, 17}, {1, 16, 16},
        {1, 18, 24}, {1, 19, 25}, {1, 32, 32},
        {1, 1, 1, 1}, {1, 1, 1, 17}, {1, 1, 17, 1}, {1, 17, 1, 1},
        {1, 1, 4, 6}, {1, 2, 3, 5}, {1, 4, 4, 4}, {1, 6, 8, 10},
        {1, 7, 9, 11}, {1, 8, 12, 16}, {1, 10, 15, 12}, {1, 13, 5, 17},
        {1, 13, 17, 19}, {1, 16, 16, 16}, {3, 8, 12, 9},
    };

    for (const auto& sh : shapes) {
        std::size_t n = 1; for (auto s : sh) n *= s;
        std::vector<double> img(n), ref(n);
        for (std::size_t i = 0; i < n; ++i) { img[i] = dist(rng); ref[i] = dist(rng); }
        for (bool is_dbl : {false, true}) {
            const double tol = is_dbl ? 1e-10 : 5e-5;
            for (double cutoff : {0.05, 0.25, 0.5, 0.7, 1.0}) {
                FFTReq req{sh, is_dbl, false, false, cutoff, 0.0, img, {}};
                auto a = run_fft_ref(req, 1), b = run_fft_opt(req, 1);
                double md = 0;
                for (std::size_t i = 0; i < n; ++i) md = std::max(md, std::abs(a.out[i] - b.out[i]));
                if (is_dbl) worst_f64 = std::max(worst_f64, md); else worst_f32 = std::max(worst_f32, md);
                if (a.threw || b.threw || md > tol || !std::isfinite(md)) {
                    std::fprintf(stderr, "FAIL Gibbs dbl=%d cutoff=%.2f md=%.3e\n", int(is_dbl), cutoff, md);
                    ++fails;
                }
                ++total;
            }
            for (double frac : {0.0, 0.1, 0.35, 0.7, 1.0}) {
                FFTReq req{sh, is_dbl, true, false, 0.75, frac, img, ref};
                auto a = run_fft_ref(req, 1), b = run_fft_opt(req, 1);
                double md = 0;
                for (std::size_t i = 0; i < n; ++i) md = std::max(md, std::abs(a.out[i] - b.out[i]));
                if (is_dbl) worst_f64 = std::max(worst_f64, md); else worst_f32 = std::max(worst_f32, md);
                if (a.threw || b.threw || md > tol || !std::isfinite(md)) {
                    std::fprintf(stderr, "FAIL FDA dbl=%d frac=%.2f md=%.3e\n", int(is_dbl), frac, md);
                    ++fails;
                }
                ++total;
            }
        }
    }

    // 2. Named reference_key + blend=0 + zero-input amplitude==0 edge cases
    {
        std::vector<std::size_t> sh = {2, 8, 9, 10};
        std::size_t n = 2 * 8 * 9 * 10;
        std::vector<double> img(n), ref(n), zero(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) { img[i] = dist(rng); ref[i] = dist(rng); }
        for (bool is_dbl : {false, true}) {
            const double tol = is_dbl ? 1e-10 : 5e-5;
            for (auto req : std::vector<FFTReq>{
                {sh, is_dbl, true, true, 0.65, 0.2, img, ref},
                {sh, is_dbl, true, false, 0.0, 0.2, img, ref},
                {sh, is_dbl, true, false, 0.8, 0.25, zero, ref},
                {sh, is_dbl, true, false, 0.8, 1.0, zero, ref},
            }) {
                auto a = run_fft_ref(req, 1), b = run_fft_opt(req, 1);
                double md = 0;
                for (std::size_t i = 0; i < n; ++i) md = std::max(md, std::abs(a.out[i] - b.out[i]));
                if (a.threw || b.threw || md > tol || !std::isfinite(md)) {
                    std::fprintf(stderr, "FAIL FDA edge case md=%.3e\n", md);
                    ++fails;
                }
                ++total;
            }
        }
    }

    // 3. NaN / +Inf / -Inf exception parity
    {
        std::vector<std::size_t> sh = {1, 4, 4, 4};
        std::vector<double> base(64, 0.5), ref(64, 0.25);
        for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity(),
                           -std::numeric_limits<double>::infinity()}) {
            auto bad_img = base; bad_img[17] = bad;
            auto bad_ref = ref; bad_ref[31] = bad;
            for (auto req : std::vector<FFTReq>{
                {sh, false, false, false, 0.5, 0.0, bad_img, {}},
                {sh, false, true, false, 0.5, 0.2, bad_img, ref},
                {sh, false, true, false, 0.5, 0.2, base, bad_ref},
            }) {
                auto a = run_fft_ref(req, 1), b = run_fft_opt(req, 1);
                if (a.threw != b.threw || !a.threw) {
                    std::fprintf(stderr, "FAIL non-finite exception parity a=%d b=%d\n", int(a.threw), int(b.threw));
                    ++fails;
                }
                ++total;
            }
        }
    }

    // 4. Direct C2C fft_volume parity (2D, 3D; smooth & prime; forward & inverse)
    for (const auto& sp : std::vector<std::vector<std::size_t>>{{1, 16}, {17, 1}, {12, 15}, {11, 13}, {6, 8, 10}, {5, 7, 11}}) {
        std::size_t n = 1; for (auto s : sp) n *= s;
        std::vector<double> re(n), im(n);
        for (std::size_t i = 0; i < n; ++i) { re[i] = dist(rng) - 0.5; im[i] = dist(rng) - 0.5; }
        for (bool is_dbl : {false, true}) {
            for (bool inv : {false, true}) {
                std::vector<double> ar, ai, br, bi;
                check_c2c_fft_ref(sp, is_dbl, inv, re, im, ar, ai);
                check_c2c_fft_opt(sp, is_dbl, inv, re, im, br, bi);
                double md = 0;
                for (std::size_t i = 0; i < n; ++i)
                    md = std::max({md, std::abs(ar[i] - br[i]), std::abs(ai[i] - bi[i])});
                const double tol = is_dbl ? 1e-10 : 5e-4;
                if (md > tol || !std::isfinite(md)) {
                    std::fprintf(stderr, "FAIL C2C fft_volume dbl=%d inv=%d md=%.3e\n", int(is_dbl), int(inv), md);
                    ++fails;
                }
                ++total;
            }
        }
    }

    std::printf("ADVERSARIAL FFT ORACLE: %d / %d PASS (fails=%d) | worst_f32=%.2e worst_f64=%.2e\n",
                total - fails, total, fails, worst_f32, worst_f64);
    if (fails) return 1;

    if (do_bench && !data_dir.empty()) {
        struct Vol { const char* name; std::string file; std::size_t nz, ny, nx; };
        const std::vector<Vol> vols = {
            {"PHerc0172 128x128x128", data_dir + "/PHerc0172_w062_INK_vctomo_202612.npy", 128, 128, 128},
            {"PHerc0172 128x192x192", data_dir + "/PHerc0172_w062_large.npy", 128, 192, 192},
            {"PHerc0139 128x192x192", data_dir + "/PHerc0139_w025_large.npy", 128, 192, 192},
            {"PHerc1447 64x256x256",  data_dir + "/PHerc1447_w058_large.npy", 64, 256, 256},
        };
        for (const auto& v : vols) {
            auto img = load_real_ct(v.file, v.nz, v.ny, v.nx, 0, 0);
            auto ref = load_real_ct(v.file, v.nz, v.ny, v.nx, 64, 64);
            std::printf("\n=== %s (float32, Pure 1T, median) ===\n", v.name);
            for (auto c : std::vector<std::tuple<const char*, bool, double, double>>{
                {"GibbsRinging(cutoff=0.5)",    false, 0.5, 0.0},
                {"GibbsRinging(cutoff=0.7)",    false, 0.7, 0.0},
                {"FDA(blend=1.0, frac=0.1)",    true,  1.0, 0.1},
                {"FDA(blend=0.7, frac=0.5)",    true,  0.7, 0.5},
                {"FDA(blend=0.7, frac=1.0)",    true,  0.7, 1.0},
            }) {
                FFTReq req{{1, v.nz, v.ny, v.nx}, false, std::get<1>(c), false, std::get<2>(c), std::get<3>(c), img, std::get<1>(c) ? ref : std::vector<double>{}};
                auto r_ref = run_fft_ref(req, 3);
                auto r_opt = run_fft_opt(req, 5);
                double md = 0;
                for (std::size_t i = 0; i < img.size(); ++i) md = std::max(md, std::abs(r_ref.out[i] - r_opt.out[i]));
                std::printf("  %-28s: %8.2f -> %6.2f ms (%6.2fx) | max_diff=%.2e\n",
                            std::get<0>(c), r_ref.ms, r_opt.ms, r_ref.ms / r_opt.ms, md);
                if (md > 5e-5) { std::fprintf(stderr, "BENCH DIFF TOO LARGE!\n"); return 2; }
            }
        }
        // 2D 512x512 benchmark
        auto img2 = load_real_ct(data_dir + "/PHerc0172_w062_INK_vctomo_202612.npy", 1, 512, 512, 0, 0);
        auto ref2 = load_real_ct(data_dir + "/PHerc0139_w025_large.npy", 1, 512, 512, 0, 0);
        std::printf("\n=== PHerc0172 2D 512x512 (float32, Pure 1T, median) ===\n");
        for (auto c : std::vector<std::tuple<const char*, bool, double, double>>{
            {"2D GibbsRinging(cutoff=0.7)", false, 0.7, 0.0},
            {"2D FDA(blend=1.0, frac=0.1)", true,  1.0, 0.1},
        }) {
            FFTReq req{{1, 512, 512}, false, std::get<1>(c), false, std::get<2>(c), std::get<3>(c), img2, std::get<1>(c) ? ref2 : std::vector<double>{}};
            auto r_ref = run_fft_ref(req, 3);
            auto r_opt = run_fft_opt(req, 7);
            double md = 0;
            for (std::size_t i = 0; i < img2.size(); ++i) md = std::max(md, std::abs(r_ref.out[i] - r_opt.out[i]));
            std::printf("  %-28s: %8.2f -> %6.2f ms (%6.2fx) | max_diff=%.2e\n",
                        std::get<0>(c), r_ref.ms, r_opt.ms, r_ref.ms / r_opt.ms, md);
            if (md > 5e-5) return 2;
        }
        // Prime-sized 67x67x67 stress benchmark (Bluestein zero-alloc verification)
        {
            std::vector<double> pimg(67 * 67 * 67), pref(67 * 67 * 67);
            for (std::size_t i = 0; i < pimg.size(); ++i) { pimg[i] = dist(rng); pref[i] = dist(rng); }
            std::printf("\n=== Prime 67x67x67 Bluestein fallback (float32, Pure 1T, median) ===\n");
            for (auto c : std::vector<std::tuple<const char*, bool, double, double>>{
                {"Prime Gibbs(cutoff=0.6)",   false, 0.6, 0.0},
                {"Prime FDA(blend=1, f=0.1)", true,  1.0, 0.1},
            }) {
                FFTReq req{{1, 67, 67, 67}, false, std::get<1>(c), false, std::get<2>(c), std::get<3>(c), pimg, std::get<1>(c) ? pref : std::vector<double>{}};
                auto r_ref = run_fft_ref(req, 3);
                auto r_opt = run_fft_opt(req, 5);
                double md = 0;
                for (std::size_t i = 0; i < pimg.size(); ++i) md = std::max(md, std::abs(r_ref.out[i] - r_opt.out[i]));
                std::printf("  %-28s: %8.2f -> %6.2f ms (%6.2fx) | max_diff=%.2e\n",
                            std::get<0>(c), r_ref.ms, r_opt.ms, r_ref.ms / r_opt.ms, md);
                if (md > 5e-5) return 2;
            }
        }
    }
    return 0;
}
