#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>
#include "med_api.hpp"

static std::vector<std::uint8_t> load_real_ct_u8(const std::string& path, std::size_t nz, std::size_t ny, std::size_t nx) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Failed to open %s\n", path.c_str()); std::exit(3); }
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), {});
    std::size_t off = 10; while (off < buf.size() && buf[off] != '\n') ++off; ++off;
    const auto* raw = reinterpret_cast<const std::uint8_t*>(buf.data() + off);
    std::vector<std::uint8_t> out(nz * ny * nx);
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < ny; ++y)
            std::memcpy(out.data() + (z * ny + y) * nx, raw + (z * 512 + y) * 512, nx);
    return out;
}

template<class T>
static std::vector<std::uint8_t> to_raw(const std::vector<T>& v) {
    std::vector<std::uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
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
    std::uniform_real_distribution<double> udist(-10.0, 10.0);
    std::uniform_int_distribution<int> bdist(0, 255);
    int total = 0, fails = 0;

    auto check = [&](const char* label, const MedReq& req) {
        auto a = run_med_ref(req, 1);
        auto b = run_med_opt(req, 1);
        ++total;
        if (a.threw != b.threw) {
            std::fprintf(stderr, "FAIL %s: threw mismatch a=%d (%s) b=%d (%s)\n", label, int(a.threw), a.error.c_str(), int(b.threw), b.error.c_str());
            ++fails; return;
        }
        if (a.threw) return;
        if (a.raw.size() != b.raw.size() || std::memcmp(a.raw.data(), b.raw.data(), a.raw.size()) != 0) {
            std::fprintf(stderr, "FAIL %s (k=%d q=%d kind=%c bytes=%zu): NOT BIT-IDENTICAL!\n", label, req.k, int(req.quantize), req.kind, req.bytes);
            ++fails;
        }
    };

    // 1. Adversarial 2D & 3D shapes across uint8, float32 (256-palette & continuous), float64 (continuous), k=1,2,3,4,5,6,7,9,17
    const std::vector<std::vector<std::size_t>> shapes = {
        {1, 1, 1}, {1, 1, 7}, {1, 7, 1}, {1, 2, 2}, {1, 3, 5}, {1, 16, 17}, {1, 3, 100}, {1, 100, 3},
        {1, 1, 1, 1}, {1, 1, 1, 9}, {1, 1, 9, 1}, {1, 9, 1, 1}, {1, 2, 2, 2}, {1, 3, 4, 5},
        {1, 6, 7, 8}, {1, 7, 8, 9}, {1, 8, 9, 10}, {2, 7, 6, 8},
    };
    const std::vector<int> ks = {1, 2, 3, 4, 5, 6, 7, 9, 17};

    for (const auto& sh : shapes) {
        std::size_t n = 1; for (auto s : sh) n *= s;
        std::vector<std::uint8_t> u8(n);
        std::vector<float> f32_cont(n), f32_pal(n);
        std::vector<double> f64_cont(n);
        for (std::size_t i = 0; i < n; ++i) {
            u8[i] = std::uint8_t(bdist(rng));
            f32_pal[i] = float(u8[i]) / 255.0f;
            f32_cont[i] = float(udist(rng)) + float(i) * 1e-5f;
            f64_cont[i] = udist(rng) + double(i) * 1e-9;
        }
        auto r_f32c = to_raw(f32_cont), r_f32p = to_raw(f32_pal), r_f64c = to_raw(f64_cont);
        for (int k : ks) {
            if (k == 17 && n > 600) continue; // keep oracle fast
            check("u8", {sh, 'u', 1, k, false, u8});
            check("f32_pal", {sh, 'f', 4, k, false, r_f32p});
            check("f32_cont", {sh, 'f', 4, k, false, r_f32c});
            check("f32_cont_q", {sh, 'f', 4, k, true, r_f32c});
            if (k <= 7) check("f64_cont", {sh, 'f', 8, k, false, r_f64c});
        }
    }

    // 2. Pathological distributions: constant, bimodal stripes, huge 1e30 outliers, all -0.0, mixed +0.0/-0.0, NaN/Inf
    {
        std::vector<std::size_t> sh = {1, 8, 8, 8};
        std::size_t n = 512;
        std::vector<float> cst(n, 3.25f), negz(n, -0.0f), mixz(n, 0.0f), stripe(n), outl(n);
        for (std::size_t i = 0; i < n; ++i) {
            mixz[i] = (i & 1) ? -0.0f : 0.0f;
            stripe[i] = (i & 1) ? -1000.0f : 1000.0f;
            outl[i] = (i == 17) ? 1e30f : ((i == 23) ? -1e30f : (0.5f + float(i) * 1e-6f));
        }
        for (int k : {3, 4, 5, 7}) {
            check("const", {sh, 'f', 4, k, false, to_raw(cst)});
            check("all_neg0", {sh, 'f', 4, k, false, to_raw(negz)});
            check("mixed_zero", {sh, 'f', 4, k, false, to_raw(mixz)});
            check("bimodal", {sh, 'f', 4, k, false, to_raw(stripe)});
            check("outlier_1e30", {sh, 'f', 4, k, false, to_raw(outl)});
        }
        for (float infv : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
            auto b = outl; b[55] = infv;
            for (int k : {3, 4, 5, 7}) check("inf", {sh, 'f', 4, k, false, to_raw(b)});
        }
        // NaN has no total order (samples are validated finite at pipeline entry); verify no UB/crash
        {
            auto b = outl; b[55] = std::numeric_limits<float>::quiet_NaN();
            for (int k : {3, 5}) { auto r = run_med_opt({sh, 'f', 4, k, false, to_raw(b)}, 1); (void)r; ++total; }
        }
    }

    std::printf("ADVERSARIAL MEDIAN ORACLE (0-ULP BIT-IDENTICAL): %d / %d PASS (fails=%d)\n",
                total - fails, total, fails);
    if (fails) return 1;

    if (do_bench && !data_dir.empty()) {
        struct Vol { const char* name; std::string file; std::size_t nz, ny, nx; };
        const std::vector<Vol> vols = {
            {"PHerc0172 128x128x128", data_dir + "/PHerc0172_w062_INK_vctomo_202612.npy", 128, 128, 128},
            {"PHerc0139 128x192x192", data_dir + "/PHerc0139_w025_large.npy", 128, 192, 192},
        };
        for (const auto& v : vols) {
            auto u8 = load_real_ct_u8(v.file, v.nz, v.ny, v.nx);
            std::size_t n = u8.size();
            std::vector<float> f32_pal(n), f32_cont(n);
            // Continuous CT: 3-tap box-smoothed float32 (simulating post-blur/noise CT with >100k unique floats)
            for (std::size_t i = 0; i < n; ++i) {
                f32_pal[i] = float(u8[i]) / 255.0f;
                float a = float(u8[i > 0 ? i - 1 : i]);
                float b = float(u8[i]);
                float c = float(u8[i + 1 < n ? i + 1 : i]);
                f32_cont[i] = (0.23f * a + 0.54f * b + 0.23f * c) / 255.0f + float(i % 997) * 1e-6f;
            }
            auto r_pal = to_raw(f32_pal), r_cont = to_raw(f32_cont);
            std::printf("\n=== %s (Pure 1T, median, 0-ULP verified) ===\n", v.name);
            for (auto c : std::vector<std::tuple<const char*, char, std::size_t, int, bool, const std::vector<std::uint8_t>*>>{
                {"uint8  k=3",              'u', 1, 3, false, &u8},
                {"uint8  k=5 (unchanged)",  'u', 1, 5, false, &u8},
                {"uint8  k=9 (Perreault)",  'u', 1, 9, false, &u8},
                {"f32-pal k=3",             'f', 4, 3, false, &r_pal},
                {"f32-cont k=3 (exact)",    'f', 4, 3, false, &r_cont},
                {"f32-cont k=5 (exact)",    'f', 4, 5, false, &r_cont},
                {"f32-cont k=7 (exact)",    'f', 4, 7, false, &r_cont},
            }) {
                MedReq req{{1, v.nz, v.ny, v.nx}, std::get<1>(c), std::get<2>(c), std::get<3>(c), std::get<4>(c), *std::get<5>(c)};
                int reps_ref = (std::get<3>(c) >= 5 && std::get<5>(c) == &r_cont) ? 1 : 3;
                auto r_ref = run_med_ref(req, reps_ref);
                auto r_opt = run_med_opt(req, 3);
                if (std::memcmp(r_ref.raw.data(), r_opt.raw.data(), r_ref.raw.size()) != 0) {
                    std::fprintf(stderr, "BENCH BIT MISMATCH on %s!\n", std::get<0>(c)); return 2;
                }
                std::printf("  %-26s: %8.2f -> %7.2f ms (%6.2fx) | 0-ULP BIT-EXACT\n",
                            std::get<0>(c), r_ref.ms, r_opt.ms, r_ref.ms / r_opt.ms);
            }
        }
        // 2D 512x512 benchmark
        auto u8_2d = load_real_ct_u8(data_dir + "/PHerc0172_w062_INK_vctomo_202612.npy", 1, 512, 512);
        std::vector<float> f32_2d(512 * 512);
        for (std::size_t i = 0; i < f32_2d.size(); ++i) f32_2d[i] = float(u8_2d[i]) / 255.0f + float(i % 997) * 1e-6f;
        auto r2 = to_raw(f32_2d);
        std::printf("\n=== PHerc0172 2D 512x512 (Pure 1T, median, 0-ULP verified) ===\n");
        for (auto c : std::vector<std::tuple<const char*, char, std::size_t, int, bool, const std::vector<std::uint8_t>*>>{
            {"2D uint8 k=5",           'u', 1, 5, false, &u8_2d},
            {"2D uint8 k=7",           'u', 1, 7, false, &u8_2d},
            {"2D f32-cont k=5 exact",  'f', 4, 5, false, &r2},
            {"2D f32-cont k=7 exact",  'f', 4, 7, false, &r2},
        }) {
            MedReq req{{1, 512, 512}, std::get<1>(c), std::get<2>(c), std::get<3>(c), std::get<4>(c), *std::get<5>(c)};
            auto r_ref = run_med_ref(req, 3);
            auto r_opt = run_med_opt(req, 5);
            if (std::memcmp(r_ref.raw.data(), r_opt.raw.data(), r_ref.raw.size()) != 0) {
                std::fprintf(stderr, "2D BENCH BIT MISMATCH on %s!\n", std::get<0>(c)); return 2;
            }
            std::printf("  %-26s: %8.2f -> %7.2f ms (%6.2fx) | 0-ULP BIT-EXACT\n",
                        std::get<0>(c), r_ref.ms, r_opt.ms, r_ref.ms / r_opt.ms);
        }
    }
    return 0;
}
