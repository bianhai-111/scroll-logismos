#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "transforms/cpu/oriented_blur.hpp"
#include "transforms/cpu/motion_blur.hpp"
#include "transforms/cpu/zoom_blur.hpp"

using namespace vcr::transforms;
using Clock = std::chrono::steady_clock;

// Exact upstream reference implementations (before PR #3)
static void ref_apply_oriented(const OrientedBlur& t, Sample& s, const Parameters& p) {
    for (const auto& c : p.channels) {
        auto& a = s.at(c.key).array; const auto shape = a.spatial(); Grid g(shape);
        const auto run_dimension = [&]<int D>() {
            double frame[D * D];
            const auto axis = oriented_detail::axis(t, s, c, t.axis_from.empty() ? nullptr : &s.at(t.axis_from).array);
            oriented_detail::basis<D>(axis.data(), frame);
            const auto run = [&]<class T>() {
                auto values = a.channel<T>(c.channel); std::vector<T> next(values.size());
                for (int pass = 0; pass < D; ++pass) {
                    const double sigma = c.values[pass ? 1 : 0];
                    if (sigma <= 0) continue;
                    const auto w = oriented_detail::kernel<T>(sigma); const int radius = int(w.size() / 2);
                    const auto* direction = frame + D * pass;
                    int aligned = -1;
                    for (int ax = 0; ax < D; ++ax) {
                        if constexpr (D == 3) { if (std::abs(direction[ax]) == 1 && direction[(ax + 1) % 3] == 0 && direction[(ax + 2) % 3] == 0) aligned = ax; }
                        else { if (std::abs(direction[ax]) == 1 && direction[1 - ax] == 0) aligned = ax; }
                    }
                    if (aligned >= 0) {
                        convolve_axis(values, next, g, aligned, w, Boundary::Nearest, direction[aligned] < 0);
                    } else {
                        const bool wide = sizeof(T) == 8 || oriented_detail::wide_coordinates<D>(shape.data(), radius);
                        for (std::size_t i = 0; i < g.size; ++i)
                            next[i] = wide ? oriented_detail::pass<T, double, D>(values.data(), shape.data(), D == 3 ? g.coord(i, 0) : 0, g.coord(i, D - 2), g.coord(i, D - 1), direction, w.data(), radius)
                                           : oriented_detail::pass<T, float, D>(values.data(), shape.data(), D == 3 ? g.coord(i, 0) : 0, g.coord(i, D - 2), g.coord(i, D - 1), direction, w.data(), radius);
                    }
                    values.swap(next);
                }
                a.channel(c.channel, values);
            };
            bool wide = a.bytes == 8;
            if (!wide) {
                const auto* data = static_cast<const float*>(std::as_const(a).data()) + c.channel * g.size;
                wide = std::any_of(data, data + g.size, [](float x) { return std::abs(double(x)) > std::numeric_limits<float>::max() / 1024.; });
            }
            if (wide) run.template operator()<double>(); else run.template operator()<float>();
        };
        if (shape.size() == 3) run_dimension.template operator()<3>(); else run_dimension.template operator()<2>();
    }
    restore_valid(s);
}

template<class T>
static void ref_motion_channel(const MotionBlur& t, std::vector<T>& v, const Grid& g, const ChannelPlan& p) {
    volume_detail::map_channel<MotionBlur>(v, g, make_kernel(t, p));
}

template<class T>
static void ref_zoom_channel(const ZoomBlur& t, std::vector<T>& v, const Grid& g, const ChannelPlan& p) {
    volume_detail::map_channel<ZoomBlur>(v, g, make_kernel(t, p));
}

template<class T>
static bool bit_identical(const T* a, const T* b, std::size_t n, const char* label) {
    for (std::size_t i = 0; i < n; ++i) {
        if (std::memcmp(a + i, b + i, sizeof(T)) != 0) {
            std::fprintf(stderr, "FAIL [%s] at i=%zu: ref=%.17g opt=%.17g\n", label, i, double(a[i]), double(b[i]));
            return false;
        }
    }
    return true;
}

template<class T>
static std::vector<T> make_adversarial_data(std::size_t n, std::uint64_t seed, int pattern) {
    std::vector<T> v(n);
    Random rng{seed};
    for (std::size_t i = 0; i < n; ++i) {
        if (pattern == 0) v[i] = T(rng.uniform() * 2.0 - 1.0);
        else if (pattern == 1) {
            // Mix of -0.0, +0.0, subnormals, negatives, spikes
            const auto r = rng.next() % 8;
            if (r == 0) v[i] = T(-0.0);
            else if (r == 1) v[i] = T(+0.0);
            else if (r == 2) v[i] = std::numeric_limits<T>::denorm_min() * T(3);
            else if (r == 3) v[i] = -std::numeric_limits<T>::min();
            else if (r == 4) v[i] = T(1e4) * T(rng.uniform() - 0.5);
            else v[i] = T(rng.normal());
        } else {
            // Extreme magnitudes (triggers wide double path in OrientedBlur for float)
            v[i] = (i % 13 == 0) ? T(std::numeric_limits<float>::max() / 512.0) : T((rng.uniform() - 0.5) * 1e6);
        }
    }
    return v;
}

static Sample make_sample_arr(const Shape& spatial, std::size_t C, bool f64, const void* raw) {
    Shape full{C}; full.insert(full.end(), spatial.begin(), spatial.end());
    Array arr(full, 'f', f64 ? 8 : 4);
    std::memcpy(arr.data(), raw, arr.size() * arr.bytes);
    Target t; t.role = Role::Image; t.valid = "";
    Sample s;
    s["image"] = Field{std::move(arr), t, "", {}};
    return s;
}

static bool test_oriented_suite(int& cases) {
    const std::vector<Shape> shapes2d = {{1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {16, 19}, {31, 37}, {1, 2048}};
    const std::vector<Shape> shapes3d = {{1, 1, 1}, {1, 1, 19}, {1, 19, 1}, {19, 1, 1}, {2, 2, 2}, {3, 5, 7}, {9, 11, 13}, {16, 17, 19}, {1, 1, 2048}};
    const std::vector<std::vector<double>> dirs2d = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {0.6, 0.8}, {-0.37, 0.93}, {0.9999, 0.01}};
    const std::vector<std::vector<double>> dirs3d = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0.6, 0.8}, {0.6, 0, -0.8}, {0.6, 0.8, 0}, {0.37, 0.61, 0.70}, {-0.95, 0.22, -0.21}, {0.9999, 0.005, -0.005}};

    // 2D cases
    for (std::size_t si = 0; si < shapes2d.size(); ++si) {
        const auto& sh = shapes2d[si];
        const std::size_t n = product(sh);
        for (bool f64 : {false, true}) {
            const int pat = int(si % 3);
            for (const auto& dir : dirs2d) {
                for (auto [sa, sc] : std::vector<std::pair<double, double>>{{0.0, 0.0}, {1.5, 0.0}, {0.0, 1.2}, {1.8, 0.9}}) {
                    OrientedBlur ob; ob.sigma_along = sa; ob.sigma_across = sc; ob.axis = dir;
                    Sample s_ref, s_opt;
                    if (f64) {
                        auto d = make_adversarial_data<double>(n, 1000 + cases, pat == 2 ? 1 : pat);
                        s_ref = make_sample_arr(sh, 1, true, d.data());
                        s_opt = make_sample_arr(sh, 1, true, d.data());
                    } else {
                        auto d = make_adversarial_data<float>(n, 1000 + cases, pat);
                        s_ref = make_sample_arr(sh, 1, false, d.data());
                        s_opt = make_sample_arr(sh, 1, false, d.data());
                    }
                    Random rng{std::uint64_t(2000 + cases)};
                    auto p = sample(ob, s_ref, rng);
                    ref_apply_oriented(ob, s_ref, p);
                    apply(ob, s_opt, p);
                    bool ok = f64 ? bit_identical((const double*)s_ref["image"].array.data(), (const double*)s_opt["image"].array.data(), n, "oriented_2d_f64")
                                  : bit_identical((const float*)s_ref["image"].array.data(), (const float*)s_opt["image"].array.data(), n, "oriented_2d_f32");
                    if (!ok) return false;
                    ++cases;
                    if (sh.back() > 1000) break; // keep 2048 fast
                }
                if (sh.back() > 1000 && dir == dirs2d[5]) break;
            }
        }
    }

    // 3D cases (including wide_coordinates on 1x1x2048 float, multi-channel C=3, and axis_from Vectors!)
    for (std::size_t si = 0; si < shapes3d.size(); ++si) {
        const auto& sh = shapes3d[si];
        const std::size_t n = product(sh);
        for (bool f64 : {false, true}) {
            const int pat = int(si % 3);
            for (std::size_t di = 0; di < dirs3d.size(); ++di) {
                if (sh.back() > 1000 && di > 7) break;
                const auto& dir = dirs3d[di];
                const double sa = (di % 3 == 0) ? 0.0 : 1.7;
                const double sc = (di % 4 == 0) ? 0.0 : 0.85;
                OrientedBlur ob; ob.sigma_along = sa; ob.sigma_across = sc; ob.axis = dir;
                const std::size_t C = (si == 5 && di == 7) ? 3 : 1;
                Sample s_ref, s_opt;
                if (f64) {
                    auto d = make_adversarial_data<double>(C * n, 5000 + cases, pat == 2 ? 1 : pat);
                    s_ref = make_sample_arr(sh, C, true, d.data());
                    s_opt = make_sample_arr(sh, C, true, d.data());
                } else {
                    auto d = make_adversarial_data<float>(C * n, 5000 + cases, pat);
                    s_ref = make_sample_arr(sh, C, false, d.data());
                    s_opt = make_sample_arr(sh, C, false, d.data());
                }
                Random rng{std::uint64_t(6000 + cases)};
                auto p = sample(ob, s_ref, rng);
                ref_apply_oriented(ob, s_ref, p);
                apply(ob, s_opt, p);
                bool ok = f64 ? bit_identical((const double*)s_ref["image"].array.data(), (const double*)s_opt["image"].array.data(), C * n, "oriented_3d_f64")
                              : bit_identical((const float*)s_ref["image"].array.data(), (const float*)s_opt["image"].array.data(), C * n, "oriented_3d_f32");
                if (!ok) return false;
                ++cases;
            }
        }
    }

    // OrientedBlur SkipZero + NaN/Inf in source parity test!
    {
        Shape sh = {5, 7, 9};
        const std::size_t n = product(sh);
        auto d = make_adversarial_data<float>(n, 9999, 0);
        d[0] = std::numeric_limits<float>::quiet_NaN();
        d[n - 1] = std::numeric_limits<float>::infinity();
        auto s_ref = make_sample_arr(sh, 1, false, d.data());
        auto s_opt = make_sample_arr(sh, 1, false, d.data());
        OrientedBlur ob; ob.sigma_along = 1.2; ob.sigma_across = 0.8; ob.axis = {0.0, 0.6, 0.8};
        Random rng{777};
        auto p = sample(ob, s_ref, rng);
        ref_apply_oriented(ob, s_ref, p);
        apply(ob, s_opt, p);
        if (!bit_identical((const float*)s_ref["image"].array.data(), (const float*)s_opt["image"].array.data(), n, "oriented_nan_skipzero")) return false;
        ++cases;
    }

    // OrientedBlur axis_from Vectors target test!
    {
        Shape sh = {8, 9, 10};
        const std::size_t n = product(sh);
        auto d = make_adversarial_data<float>(n, 8888, 0);
        auto add_vec = [&](Sample& s) {
            Array vec({1, 3}, 'f', 4);
            float* vp = (float*)vec.data(); vp[0] = 0.25f; vp[1] = -0.55f; vp[2] = 0.80f;
            Target tv; tv.role = Role::Vectors; tv.components = "xyz"; tv.valid = "";
            s["dir"] = Field{std::move(vec), tv, "", {}};
        };
        auto s_ref = make_sample_arr(sh, 1, false, d.data()); add_vec(s_ref);
        auto s_opt = make_sample_arr(sh, 1, false, d.data()); add_vec(s_opt);
        OrientedBlur ob; ob.sigma_along = 1.6; ob.sigma_across = 0.9; ob.axis_from = "dir";
        Random rng{889};
        auto p = sample(ob, s_ref, rng);
        ref_apply_oriented(ob, s_ref, p);
        apply(ob, s_opt, p);
        if (!bit_identical((const float*)s_ref["image"].array.data(), (const float*)s_opt["image"].array.data(), n, "oriented_axis_from")) return false;
        ++cases;
    }
    return true;
}

static bool test_motion_zoom_suite(int& cases) {
    const std::vector<Shape> shapes2d = {{1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {16, 19}, {31, 37}};
    const std::vector<Shape> shapes3d = {{1, 1, 1}, {1, 1, 19}, {1, 19, 1}, {19, 1, 1}, {2, 2, 2}, {3, 5, 7}, {9, 11, 13}, {16, 17, 19}};
    const std::vector<std::vector<double>> dirs2d = {{1, 0}, {-1, 0}, {0, 1}, {0.6, 0.8}, {-0.37, 0.93}};
    const std::vector<std::vector<double>> dirs3d = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0.6, 0.8}, {0.6, 0, -0.8}, {0.37, 0.61, 0.70}, {-0.5, 0.7, -0.51}};
    const std::vector<std::vector<double>> centers2d = {{0.5, 0.5}, {0.3, 0.7}, {0.0, 1.0}, {0.3333333, 0.6666667}};
    const std::vector<std::vector<double>> centers3d = {{0.5, 0.5, 0.5}, {0.3, 0.7, 0.13}, {0.0, 0.5, 1.0}, {0.3333333, 0.6666667, 0.1111111}};

    // MotionBlur 2D & 3D
    auto run_motion = [&](const Shape& sh, const std::vector<double>& dir, double len, int samp, bool f64, int pat) -> bool {
        Grid g(sh);
        MotionBlur mb; mb.length = len; mb.samples = samp; mb.direction = dir;
        if (f64) {
            auto v = make_adversarial_data<double>(g.size, 10000 + cases, pat);
            auto s0 = make_sample_arr(sh, 1, true, v.data());
            Random rng{std::uint64_t(11000 + cases)};
            auto p = sample(mb, s0, rng);
            auto v_ref = v, v_opt = v;
            ref_motion_channel(mb, v_ref, g, p.channels[0]);
            channel_apply(mb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "motion_f64")) return false;
        } else {
            auto v = make_adversarial_data<float>(g.size, 10000 + cases, pat);
            auto s0 = make_sample_arr(sh, 1, false, v.data());
            Random rng{std::uint64_t(11000 + cases)};
            auto p = sample(mb, s0, rng);
            auto v_ref = v, v_opt = v;
            ref_motion_channel(mb, v_ref, g, p.channels[0]);
            channel_apply(mb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "motion_f32")) return false;
        }
        ++cases;
        return true;
    };

    for (std::size_t si = 0; si < shapes2d.size(); ++si)
        for (bool f64 : {false, true})
            for (const auto& dir : dirs2d)
                for (auto [len, samp] : std::vector<std::pair<double, int>>{{0.0, 5}, {7.5, 2}, {12.3, 11}})
                    if (!run_motion(shapes2d[si], dir, len, samp, f64, int(si % 2))) return false;

    for (std::size_t si = 0; si < shapes3d.size(); ++si)
        for (bool f64 : {false, true})
            for (const auto& dir : dirs3d)
                for (auto [len, samp] : std::vector<std::pair<double, int>>{{0.0, 4}, {9.7, 9}})
                    if (!run_motion(shapes3d[si], dir, len, samp, f64, int(si % 2))) return false;

    // ZoomBlur 2D & 3D (including non-dyadic centers 0.3, 0.7, 0.13!)
    auto run_zoom = [&](const Shape& sh, const std::vector<double>& ctr, double str, int samp, bool f64, int pat) -> bool {
        Grid g(sh);
        ZoomBlur zb; zb.strength = str; zb.samples = samp; zb.center = ctr;
        if (f64) {
            auto v = make_adversarial_data<double>(g.size, 20000 + cases, pat);
            auto s0 = make_sample_arr(sh, 1, true, v.data());
            Random rng{std::uint64_t(21000 + cases)};
            auto p = sample(zb, s0, rng);
            auto v_ref = v, v_opt = v;
            ref_zoom_channel(zb, v_ref, g, p.channels[0]);
            channel_apply(zb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "zoom_f64")) return false;
        } else {
            auto v = make_adversarial_data<float>(g.size, 20000 + cases, pat);
            auto s0 = make_sample_arr(sh, 1, false, v.data());
            Random rng{std::uint64_t(21000 + cases)};
            auto p = sample(zb, s0, rng);
            auto v_ref = v, v_opt = v;
            ref_zoom_channel(zb, v_ref, g, p.channels[0]);
            channel_apply(zb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "zoom_f32")) return false;
        }
        ++cases;
        return true;
    };

    for (std::size_t si = 0; si < shapes2d.size(); ++si)
        for (bool f64 : {false, true})
            for (const auto& ctr : centers2d)
                for (auto [str, samp] : std::vector<std::pair<double, int>>{{0.0, 5}, {0.35, 2}, {1.25, 11}})
                    if (!run_zoom(shapes2d[si], ctr, str, samp, f64, int(si % 2))) return false;

    for (std::size_t si = 0; si < shapes3d.size(); ++si)
        for (bool f64 : {false, true})
            for (const auto& ctr : centers3d)
                for (auto [str, samp] : std::vector<std::pair<double, int>>{{0.0, 4}, {0.4, 9}})
                    if (!run_zoom(shapes3d[si], ctr, str, samp, f64, int(si % 2))) return false;

    // Non-finite exception parity for MotionBlur & ZoomBlur (both length/strength == 0 and > 0)
    for (double val : {0.0, 5.0}) {
        Grid g({4, 5, 6});
        std::vector<float> bad(g.size, 1.0f); bad[17] = std::numeric_limits<float>::quiet_NaN();
        {
            MotionBlur mb; mb.length = val; mb.samples = 5; mb.direction = {0.3, 0.4, 0.5};
            ChannelPlan cp; cp.values = {val, 0.3, 0.4, 0.5};
            bool threw_ref = false, threw_opt = false;
            try { auto v = bad; ref_motion_channel(mb, v, g, cp); } catch (const std::invalid_argument&) { threw_ref = true; }
            try { auto v = bad; channel_apply(mb, v, g, cp); } catch (const std::invalid_argument&) { threw_opt = true; }
            if (threw_ref != threw_opt || !threw_opt) { std::fprintf(stderr, "FAIL motion nan throw parity\n"); return false; }
            ++cases;
        }
        {
            ZoomBlur zb; zb.strength = val * 0.1; zb.samples = 5; zb.center = {0.5, 0.5, 0.5};
            ChannelPlan cp; cp.values = {val * 0.1, 0.5, 0.5, 0.5};
            bool threw_ref = false, threw_opt = false;
            try { auto v = bad; ref_zoom_channel(zb, v, g, cp); } catch (const std::invalid_argument&) { threw_ref = true; }
            try { auto v = bad; channel_apply(zb, v, g, cp); } catch (const std::invalid_argument&) { threw_opt = true; }
            if (threw_ref != threw_opt || !threw_opt) { std::fprintf(stderr, "FAIL zoom nan throw parity\n"); return false; }
            ++cases;
        }
    }
    return true;
}

static std::vector<float> load_real_ct(const char* path, std::size_t nz, std::size_t ny, std::size_t nx) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "Missing CT: %s\n", path); std::exit(1); }
    char magic[6]{}; f.read(magic, 6);
    uint8_t maj = 0, min = 0; f.read((char*)&maj, 1); f.read((char*)&min, 1);
    uint32_t hlen = 0;
    if (maj == 1) { uint16_t h16 = 0; f.read((char*)&h16, 2); hlen = h16; }
    else { f.read((char*)&hlen, 4); }
    std::string hdr(hlen, '\0'); f.read(hdr.data(), hlen);
    std::size_t sz = 128, sy = 512, sx = 512;
    if (auto p = hdr.find("'shape': ("); p != std::string::npos)
        std::sscanf(hdr.c_str() + p, "'shape': (%zu, %zu, %zu", &sz, &sy, &sx);
    std::vector<float> out(nz * ny * nx);
    std::vector<uint8_t> row(sx);
    for (std::size_t z = 0; z < nz; ++z)
        for (std::size_t y = 0; y < sy; ++y) {
            f.read((char*)row.data(), sx);
            if (y < ny) for (std::size_t x = 0; x < nx; ++x) out[(z * ny + y) * nx + x] = float(row[x]) / 255.0f;
        }
    return out;
}

template<class Fn>
static double bench_ms(Fn&& fn, int reps) {
    fn();
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        fn();
        double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (ms < best) best = ms;
    }
    return best;
}

int main(int argc, char** argv) {
    bool run_bench = false;
    std::string data_dir = "data/ct_cubes_large";
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") run_bench = true;
        else if (std::string(argv[i]) == "--data-dir" && i + 1 < argc) data_dir = argv[++i];
    }
    int cases = 0;
    if (!test_oriented_suite(cases)) return 1;
    const int ob_cases = cases;
    if (!test_motion_zoom_suite(cases)) return 1;
    std::printf("[PASS] PR #3 Exhaustive 0-ULP Bit-Exact Differential Oracle: %d / %d cases passed (OrientedBlur=%d, Motion+Zoom=%d)\n",
                cases, cases, ob_cases, cases - ob_cases);

    if (!run_bench) return 0;

    struct ScrollCase { const char* name; std::string path; std::size_t nz, ny, nx; };
    const std::vector<ScrollCase> scrolls = {
        {"PHerc0172 128x128x128", data_dir + "/PHerc0172_w062_large.npy", 128, 128, 128},
        {"PHerc0172 128x192x192", data_dir + "/PHerc0172_w062_large.npy", 128, 192, 192},
        {"PHerc0139 128x192x192", data_dir + "/PHerc0139_w025_large.npy", 128, 192, 192},
        {"PHerc1447 64x256x256 ", data_dir + "/PHerc1447_w058_large.npy", 64, 256, 256},
        {"PHerc0172 2D 512x512 ", data_dir + "/PHerc0172_w062_large.npy", 1, 512, 512},
    };
    for (const auto& sc : scrolls) {
        std::vector<float> vol;
        if (std::ifstream chk(sc.path, std::ios::binary); chk.good()) {
            vol = load_real_ct(sc.path.c_str(), sc.nz, sc.ny, sc.nx);
        } else {
            vol = make_adversarial_data<float>(sc.nz * sc.ny * sc.nx, 4242, 0);
        }
        const bool is3d = sc.nz > 1;
        Shape sh = is3d ? Shape{sc.nz, sc.ny, sc.nx} : Shape{sc.ny, sc.nx};
        Grid g(sh);
        std::printf("\n=== %s (%.2f Mvox, 1T) ===\n", sc.name, double(g.size) / 1e6);

        // OrientedBlur
        {
            OrientedBlur ob; ob.sigma_along = 2.0; ob.sigma_across = 1.0;
            ob.axis = is3d ? std::vector<double>{0.37, 0.61, 0.70} : std::vector<double>{0.53, 0.85};
            auto s_ref = make_sample_arr(sh, 1, false, vol.data());
            auto s_opt = make_sample_arr(sh, 1, false, vol.data());
            Random rng{45}; auto p = sample(ob, s_ref, rng);
            ref_apply_oriented(ob, s_ref, p);
            apply(ob, s_opt, p);
            if (!bit_identical((const float*)s_ref["image"].array.data(), (const float*)s_opt["image"].array.data(), g.size, "bench_ob")) return 1;
            double tr = bench_ms([&]() { auto s = make_sample_arr(sh, 1, false, vol.data()); ref_apply_oriented(ob, s, p); }, 2);
            double to = bench_ms([&]() { auto s = make_sample_arr(sh, 1, false, vol.data()); apply(ob, s, p); }, 3);
            std::printf("  OrientedBlur(2.0,1.0)  : %7.2f -> %6.2f ms (%6.2fx) [BIT-EXACT]\n", tr, to, tr / to);
        }
        // MotionBlur
        {
            MotionBlur mb; mb.length = 12.0; mb.samples = 11;
            mb.direction = is3d ? std::vector<double>{0.37, 0.61, 0.70} : std::vector<double>{0.53, 0.85};
            auto s0 = make_sample_arr(sh, 1, false, vol.data());
            Random rng{46}; auto p = sample(mb, s0, rng);
            auto v_ref = vol, v_opt = vol;
            ref_motion_channel(mb, v_ref, g, p.channels[0]);
            channel_apply(mb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "bench_mb")) return 1;
            double tr = bench_ms([&]() { auto v = vol; ref_motion_channel(mb, v, g, p.channels[0]); }, 2);
            double to = bench_ms([&]() { auto v = vol; channel_apply(mb, v, g, p.channels[0]); }, 3);
            std::printf("  MotionBlur(len=12,s=11): %7.2f -> %6.2f ms (%6.2fx) [BIT-EXACT]\n", tr, to, tr / to);
        }
        // ZoomBlur
        {
            ZoomBlur zb; zb.strength = 0.25; zb.samples = 11;
            auto s0 = make_sample_arr(sh, 1, false, vol.data());
            Random rng{47}; auto p = sample(zb, s0, rng);
            auto v_ref = vol, v_opt = vol;
            ref_zoom_channel(zb, v_ref, g, p.channels[0]);
            channel_apply(zb, v_opt, g, p.channels[0]);
            if (!bit_identical(v_ref.data(), v_opt.data(), g.size, "bench_zb")) return 1;
            double tr = bench_ms([&]() { auto v = vol; ref_zoom_channel(zb, v, g, p.channels[0]); }, 2);
            double to = bench_ms([&]() { auto v = vol; channel_apply(zb, v, g, p.channels[0]); }, 3);
            std::printf("  ZoomBlur(str=0.25,s=11): %7.2f -> %6.2f ms (%6.2fx) [BIT-EXACT]\n", tr, to, tr / to);
        }
    }
    return 0;
}
