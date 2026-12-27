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

#include "transforms/cpu/spatial.hpp"

using namespace vcr::transforms;
using Clock = std::chrono::steady_clock;

// Exact upstream reference resample_impl (before PR #4)
template<std::size_t D, class Real>
static Array ref_resample_impl(const Array& src, const Parameters& p, bool nearest, double fill, bool validity = false, std::size_t field_axis = D) {
    Grid input(src.spatial()), output(p.shape); constexpr auto d = D;
    Shape shape{src.shape[0]}; shape.insert(shape.end(), p.shape.begin(), p.shape.end());
    auto out = Array::uninitialized(shape, src.kind, src.bytes);
    if (resample_exact(src, out, p, fill, validity)) return out;
    if (field_axis < d && !validity && input.shape == p.shape) {
        resample_axis_displacement<Real>(src, out, p, field_axis, nearest, fill);
        return out;
    }
    src.typed([&](const auto* source) {
        using T = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
        auto* destination = static_cast<T*>(out.data());
        const auto nz = d == 3 ? p.shape[0] : 1, ny = p.shape[d - 2], nx = p.shape.back();
        const bool displaced_identity = !p.field.empty() && p.matrix == identity(d);
        for (std::size_t z = 0; z < nz; ++z) for (std::size_t y = 0; y < ny; ++y)
            for (std::size_t x = 0; x < nx; ++x) {
                const auto i = (z * ny + y) * nx + x;
                std::array<Real, 3> pos{};
                if constexpr (d == 3) pos[0] = Real(z);
                pos[d - 2] = Real(y); pos[d - 1] = Real(x);
                auto q = pos;
                if (!displaced_identity) {
                    q = {};
                    for (std::size_t a = 0; a < d; ++a)
                        for (std::size_t b = 0; b < d; ++b)
                            q[a] += Real(p.matrix[a * d + b]) * pos[b];
                }
                for (std::size_t a = 0; a < d; ++a) {
                    q[a] += Real(p.offset[a]);
                    if (!p.field.empty()) q[a] += p.field[i * d + a];
                }
                if (nearest) {
                    bool valid = true; std::size_t at = 0;
                    for (std::size_t a = 0; a < d; ++a) {
                        require(std::isfinite(q[a]), "nonfinite sampling coordinate");
                        if (p.border) q[a] = std::clamp(q[a], Real(0), Real(input.shape[a] - 1));
                        if (q[a] < -1 || q[a] > Real(input.shape[a])) { valid = false; continue; }
                        auto xi = nearest_index(q[a], p.nearest_mode);
                        if (xi < 0 || xi >= std::int64_t(input.shape[a])) valid = false;
                        else at += std::size_t(xi) * input.stride[a];
                    }
                    for (std::size_t c = 0; c < src.shape[0]; ++c) {
                        if (valid) destination[c * output.size + i] = source[c * input.size + at];
                        else out.set(c * output.size + i, fill);
                    }
                } else {
                    for (std::size_t c = 0; c < src.shape[0]; ++c) {
                        auto get = [&](auto at) { return Real(source[c * input.size + at]); };
                        Real value = validity ? linear_value<D, true>(input, q, false, fill, get)
                                              : linear_value<D>(input, q, p.border, fill, get);
                        if constexpr (std::is_floating_point_v<T>) destination[c * output.size + i] = static_cast<T>(value);
                        else out.set(c * output.size + i, value);
                    }
                }
            }
    });
    return out;
}

static Array ref_resample(const Array& src, const Parameters& p, bool nearest, double fill, bool validity = false) {
    if (!(src.kind == 'f' && src.bytes == 8) && geometry_float32(p, src.spatial()))
        return p.shape.size() == 2 ? ref_resample_impl<2, float>(src, p, nearest, fill, validity, 2)
                                   : ref_resample_impl<3, float>(src, p, nearest, fill, validity, 3);
    return p.shape.size() == 2 ? ref_resample_impl<2, double>(src, p, nearest, fill, validity, 2)
                               : ref_resample_impl<3, double>(src, p, nearest, fill, validity, 3);
}

static bool arrays_bit_identical(const Array& a, const Array& b, const char* label) {
    if (a.shape != b.shape || a.kind != b.kind || a.bytes != b.bytes) {
        std::fprintf(stderr, "FAIL [%s] metadata mismatch\n", label); return false;
    }
    const std::size_t nb = a.size() * a.bytes;
    if (std::memcmp(a.data(), b.data(), nb) != 0) {
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(static_cast<const char*>(a.data()) + i * a.bytes,
                            static_cast<const char*>(b.data()) + i * b.bytes, a.bytes) != 0) {
                std::fprintf(stderr, "FAIL [%s] first diff at i=%zu: ref=%.17g opt=%.17g\n", label, i, a.get(i), b.get(i));
                break;
            }
        }
        return false;
    }
    return true;
}

static Array make_typed_array(const Shape& spatial, std::size_t C, char kind, std::size_t bytes, std::uint64_t seed, int pat) {
    Shape full{C}; full.insert(full.end(), spatial.begin(), spatial.end());
    Array a(full, kind, bytes);
    Random rng{seed};
    const std::size_t n = a.size();
    if (kind == 'f' && bytes == 4) {
        auto* p = static_cast<float*>(a.data());
        for (std::size_t i = 0; i < n; ++i) {
            if (pat == 0) p[i] = float(rng.uniform() * 2.0 - 1.0);
            else if (pat == 1) {
                const auto r = rng.next() % 7;
                if (r == 0) p[i] = -0.0f;
                else if (r == 1) p[i] = +0.0f;
                else if (r == 2) p[i] = std::numeric_limits<float>::denorm_min() * 5.0f;
                else if (r == 3) p[i] = std::numeric_limits<float>::max() * 0.75f; // triggers float->double overflow fallback!
                else if (r == 4) p[i] = -std::numeric_limits<float>::max() * 0.75f;
                else p[i] = float(rng.normal());
            } else {
                p[i] = float((i % 2) == 0 ? 1.0f : 0.0f); // validity mask values
            }
        }
    } else if (kind == 'f' && bytes == 8) {
        auto* p = static_cast<double*>(a.data());
        for (std::size_t i = 0; i < n; ++i) p[i] = (pat == 2) ? double(i % 2) : (rng.uniform() * 20.0 - 10.0);
    } else if (kind == 'u' && bytes == 1) {
        auto* p = static_cast<std::uint8_t*>(a.data());
        for (std::size_t i = 0; i < n; ++i) p[i] = (pat == 2) ? std::uint8_t(i % 2) : std::uint8_t(rng.next() % 256);
    } else if (kind == 'i' && bytes == 2) {
        auto* p = static_cast<std::int16_t*>(a.data());
        for (std::size_t i = 0; i < n; ++i) p[i] = std::int16_t(int(rng.next() % 1000) - 500);
    } else if (kind == 'i' && bytes == 8) {
        auto* p = static_cast<std::int64_t*>(a.data());
        for (std::size_t i = 0; i < n; ++i) p[i] = std::int64_t(rng.next() % 1000000) - 500000;
    }
    return a;
}

static Sample wrap_image(const Array& a) {
    Sample s; Target t; t.role = Role::Image; t.valid = "";
    s["image"] = Field{a, t, "", {}};
    return s;
}

static bool run_exhaustive_oracle(int& cases) {
    const std::vector<Shape> shapes2d = {{1, 1}, {1, 17}, {17, 1}, {2, 2}, {5, 7}, {16, 19}, {23, 29}};
    const std::vector<Shape> shapes3d = {{1, 1, 1}, {1, 1, 15}, {1, 15, 1}, {15, 1, 1}, {2, 2, 2}, {4, 5, 7}, {9, 11, 13}, {14, 15, 17}};

    auto check_case = [&](const Array& src, const Parameters& p, bool nearest, double fill, bool validity, const char* tag) -> bool {
        auto ref = ref_resample(src, p, nearest, fill, validity);
        auto opt = resample(src, p, nearest, fill, validity);
        if (!arrays_bit_identical(ref, opt, tag)) return false;
        ++cases;
        return true;
    };

    // 1. Pure Affine (2D & 3D, border=0/1, nearest=0/1, nmode=0/2, validity=0/1, C=1/3, all dtypes, different out shapes, out-of-bounds translation!)
    auto test_affine_dims = [&](const std::vector<Shape>& shapes, const char* dim_tag) -> bool {
        for (std::size_t si = 0; si < shapes.size(); ++si) {
            const auto& sh = shapes[si];
            for (bool border : {false, true}) {
                for (int mode_idx = 0; mode_idx < 3; ++mode_idx) {
                    Affine aff;
                    aff.degrees = Uniform{-35, 35};
                    aff.scale = Uniform{0.7, 1.35};
                    aff.shear = Uniform{-0.2, 0.2};
                    aff.translate = (mode_idx == 2) ? Scalar(Uniform{-40, 40}) : Scalar(Uniform{-3, 3});
                    aff.border = border;
                    if (mode_idx == 1 && sh.back() > 3) {
                        Shape out_sh = sh; out_sh.back() += 3;
                        aff.shape = out_sh;
                    }
                    auto dummy = make_typed_array(sh, 1, 'f', 4, 100 + cases, 0);
                    auto s0 = wrap_image(dummy);
                    Random rng{std::uint64_t(200 + cases)};
                    auto p = sample(aff, s0, rng);
                    p.nearest_mode = (mode_idx == 1) ? 2 : 0;

                    for (std::size_t C : {std::size_t(1), std::size_t(3)}) {
                        if (C == 3 && si > 4) continue;
                        // float32 (normal + extreme overflow/subnormal/-0.0)
                        auto af32 = make_typed_array(sh, C, 'f', 4, 300 + cases, int(si % 2));
                        if (!check_case(af32, p, false, -9.25, false, dim_tag)) return false;
                        if (!check_case(af32, p, true, -9.25, false, dim_tag)) return false;
                        // float64
                        auto af64 = make_typed_array(sh, C, 'f', 8, 400 + cases, 0);
                        if (!check_case(af64, p, false, 3.5, false, dim_tag)) return false;
                        if (!check_case(af64, p, true, 3.5, false, dim_tag)) return false;
                        // uint8, int16, int64 labels (nearest)
                        auto au8 = make_typed_array(sh, C, 'u', 1, 500 + cases, 0);
                        if (!check_case(au8, p, true, 7.0, false, dim_tag)) return false;
                        auto ai16 = make_typed_array(sh, C, 'i', 2, 600 + cases, 0);
                        if (!check_case(ai16, p, true, -3.0, false, dim_tag)) return false;
                        if (si == 5 && C == 1) {
                            auto ai64 = make_typed_array(sh, 1, 'i', 8, 700 + cases, 0);
                            if (!check_case(ai64, p, true, -1.0, false, dim_tag)) return false;
                        }
                        // Validity mask
                        if (C == 1 && mode_idx == 0) {
                            auto aval = make_typed_array(sh, 1, 'u', 1, 800 + cases, 2);
                            if (!check_case(aval, p, false, 0.0, true, "validity")) return false;
                        }
                    }
                }
            }
        }
        return true;
    };
    if (!test_affine_dims(shapes2d, "affine_2d")) return false;
    if (!test_affine_dims(shapes3d, "affine_3d")) return false;

    // 2. Elastic (DisplacedIdentity + HasField) & Combined Affine + Elastic (HasField && !DisplacedId)
    for (const auto& shapes : {shapes2d, shapes3d}) {
        for (std::size_t si = 0; si < shapes.size(); ++si) {
            const auto& sh = shapes[si];
            for (bool border : {false, true}) {
                for (bool with_affine : {false, true}) {
                    auto dummy = make_typed_array(sh, 1, 'f', 4, 2000 + cases, 0);
                    auto s0 = wrap_image(dummy);
                    Random rng{std::uint64_t(3000 + cases)};
                    Elastic el; el.sigma = 4.0; el.magnitude = 2.5; el.border = border;
                    auto p = sample(el, s0, rng);
                    if (with_affine) {
                        Affine aff; aff.degrees = Uniform{-20, 20}; aff.scale = Uniform{0.85, 1.15}; aff.border = border;
                        auto pa = sample(aff, s0, rng);
                        p.matrix = pa.matrix; p.offset = pa.offset;
                    }
                    p.nearest_mode = (with_affine && border) ? 2 : 0;
                    for (std::size_t C : {std::size_t(1), std::size_t(3)}) {
                        if (C == 3 && si > 4) continue;
                        auto af32 = make_typed_array(sh, C, 'f', 4, 4000 + cases, int(si % 2));
                        if (!check_case(af32, p, false, -1.5, false, with_affine ? "aff_elastic_f32" : "elastic_f32")) return false;
                        if (!check_case(af32, p, true, -1.5, false, with_affine ? "aff_elastic_f32_nn" : "elastic_f32_nn")) return false;
                        auto af64 = make_typed_array(sh, C, 'f', 8, 4100 + cases, 0);
                        if (!check_case(af64, p, false, 2.0, false, with_affine ? "aff_elastic_f64" : "elastic_f64")) return false;
                        auto au8 = make_typed_array(sh, C, 'u', 1, 4200 + cases, 0);
                        if (!check_case(au8, p, true, 9.0, false, with_affine ? "aff_elastic_u8" : "elastic_u8")) return false;
                        if (C == 1 && !with_affine) {
                            auto aval = make_typed_array(sh, 1, 'u', 1, 4300 + cases, 2);
                            if (!check_case(aval, p, false, 0.0, true, "elastic_validity")) return false;
                        }
                    }
                }
            }
        }
    }

    // 3. Adversarial edge cases: NaN in source (interior SkipZero parity!), NaN in field/offset (throw parity!), invalid fill on u8 (lazy throw parity!)
    {
        Shape sh = {5, 6, 7};
        auto src = make_typed_array(sh, 1, 'f', 4, 9001, 0);
        static_cast<float*>(src.data())[0] = std::numeric_limits<float>::quiet_NaN();
        static_cast<float*>(src.data())[src.size() - 1] = std::numeric_limits<float>::infinity();
        auto p = geometry(sh);
        p.matrix = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        p.offset = {0.5, 0.0, 0.0}; // integer on y, x -> weight==0 on NaN corners!
        p.border = true;
        if (!check_case(src, p, false, 0.0, false, "nan_src_skipzero")) return false;
    }
    // Non-finite field throw parity (including hybrid q0 < -1, q1 = NaN!)
    for (bool nearest : {false, true}) {
        Shape sh = {4, 5, 6};
        auto src = make_typed_array(sh, 1, 'f', 4, 9002, 0);
        auto p = geometry(sh);
        p.field.assign(product(sh) * 3, 0.0f);
        p.field[10 * 3 + 0] = -100.0f;
        p.field[10 * 3 + 1] = std::numeric_limits<float>::quiet_NaN();
        p.border = false;
        bool tr = false, to = false;
        try { auto r = ref_resample(src, p, nearest, 0.0); (void)r; } catch (const std::invalid_argument&) { tr = true; }
        try { auto o = resample(src, p, nearest, 0.0); (void)o; } catch (const std::invalid_argument&) { to = true; }
        if (tr != to) { std::fprintf(stderr, "FAIL hybrid nan throw parity nearest=%d (ref=%d opt=%d)\n", int(nearest), int(tr), int(to)); return false; }
        ++cases;
    }
    // Lazy fill validation on uint8: invalid fill=1.5 MUST NOT throw when no voxel is OOB, MUST throw when OOB occurs!
    {
        Shape sh = {4, 5, 6};
        auto u8 = make_typed_array(sh, 1, 'u', 1, 9003, 0);
        auto p_in = geometry(sh); p_in.border = true; p_in.offset = {0.2, 0.2, 0.2};
        auto p_oob = geometry(sh); p_oob.border = false; p_oob.offset = {20.0, 0.0, 0.0};
        if (!check_case(u8, p_in, true, 1.5, false, "u8_lazy_fill_inbounds")) return false;
        bool tr = false, to = false;
        try { auto r = ref_resample(u8, p_oob, true, 1.5); (void)r; } catch (const std::invalid_argument&) { tr = true; }
        try { auto o = resample(u8, p_oob, true, 1.5); (void)o; } catch (const std::invalid_argument&) { to = true; }
        if (!tr || !to) { std::fprintf(stderr, "FAIL u8 lazy fill OOB throw parity\n"); return false; }
        ++cases;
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
static double bench_ms(Fn&& fn, int reps = 3) {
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
    if (!run_exhaustive_oracle(cases)) return 1;
    std::printf("[PASS] PR #4 Exhaustive 0-ULP Bit-Exact Differential Oracle: %d / %d cases passed\n", cases, cases);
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
        if (std::ifstream chk(sc.path, std::ios::binary); chk.good()) vol = load_real_ct(sc.path.c_str(), sc.nz, sc.ny, sc.nx);
        else { vol.resize(sc.nz * sc.ny * sc.nx); for (std::size_t i = 0; i < vol.size(); ++i) vol[i] = float((i * 131 + 17) % 256) / 255.0f; }

        const bool is3d = sc.nz > 1;
        Shape sp = is3d ? Shape{sc.nz, sc.ny, sc.nx} : Shape{sc.ny, sc.nx};
        Shape sh1{1}; sh1.insert(sh1.end(), sp.begin(), sp.end());
        Shape sh3{3}; sh3.insert(sh3.end(), sp.begin(), sp.end());
        Array img(sh1, 'f', 4); std::memcpy(img.data(), vol.data(), vol.size() * 4);
        Array lbl1(sh1, 'u', 1);
        Array lbl3(sh3, 'u', 1);
        {
            auto* l1 = static_cast<uint8_t*>(lbl1.data());
            auto* l3 = static_cast<uint8_t*>(lbl3.data());
            for (std::size_t i = 0; i < vol.size(); ++i) {
                const uint8_t b = vol[i] > 0.55f ? 1 : 0;
                l1[i] = b; l3[i] = b; l3[vol.size() + i] = vol[i] > 0.45f ? 1 : 0; l3[2 * vol.size() + i] = vol[i] > 0.65f ? 1 : 0;
            }
        }
        auto s0 = wrap_image(img);
        std::printf("\n=== %s (%.2f Mvox, 1T) ===\n", sc.name, double(vol.size()) / 1e6);

        for (bool border : {false, true}) {
            Affine aff; aff.degrees = Uniform{-20, 20}; aff.scale = Uniform{0.85, 1.15}; aff.border = border;
            Random rng{42}; auto p = sample(aff, s0, rng);
            auto ri = ref_resample(img, p, false, 0.0); auto oi = resample(img, p, false, 0.0);
            auto rl1 = ref_resample(lbl1, p, true, 0.0); auto ol1 = resample(lbl1, p, true, 0.0);
            auto rl3 = ref_resample(lbl3, p, true, 0.0); auto ol3 = resample(lbl3, p, true, 0.0);
            if (!arrays_bit_identical(ri, oi, "bench_aff_i") || !arrays_bit_identical(rl1, ol1, "bench_aff_l1") || !arrays_bit_identical(rl3, ol3, "bench_aff_l3")) return 1;
            double tri = bench_ms([&]() { auto o = ref_resample(img, p, false, 0.0); (void)o; });
            double toi = bench_ms([&]() { auto o = resample(img, p, false, 0.0); (void)o; });
            double trl = bench_ms([&]() { auto o = ref_resample(lbl1, p, true, 0.0); (void)o; });
            double tol = bench_ms([&]() { auto o = resample(lbl1, p, true, 0.0); (void)o; });
            double tr3 = bench_ms([&]() { auto o = ref_resample(lbl3, p, true, 0.0); (void)o; });
            double to3 = bench_ms([&]() { auto o = resample(lbl3, p, true, 0.0); (void)o; });
            std::printf("  Affine(b=%d) img f32       : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", int(border), tri, toi, tri / toi);
            std::printf("  Affine(b=%d) lbl u8 (C=1)  : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", int(border), trl, tol, trl / tol);
            std::printf("  Affine(b=%d) lbl u8 (C=3)  : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", int(border), tr3, to3, tr3 / to3);
        }
        {
            Elastic el; el.sigma = 12.0; el.magnitude = 4.0; el.border = true;
            Random rng{43}; auto p = sample(el, s0, rng);
            auto ri = ref_resample(img, p, false, 0.0); auto oi = resample(img, p, false, 0.0);
            auto rl1 = ref_resample(lbl1, p, true, 0.0); auto ol1 = resample(lbl1, p, true, 0.0);
            auto rl3 = ref_resample(lbl3, p, true, 0.0); auto ol3 = resample(lbl3, p, true, 0.0);
            if (!arrays_bit_identical(ri, oi, "bench_el_i") || !arrays_bit_identical(rl1, ol1, "bench_el_l1") || !arrays_bit_identical(rl3, ol3, "bench_el_l3")) return 1;
            double tri = bench_ms([&]() { auto o = ref_resample(img, p, false, 0.0); (void)o; });
            double toi = bench_ms([&]() { auto o = resample(img, p, false, 0.0); (void)o; });
            double trl = bench_ms([&]() { auto o = ref_resample(lbl1, p, true, 0.0); (void)o; });
            double tol = bench_ms([&]() { auto o = resample(lbl1, p, true, 0.0); (void)o; });
            double tr3 = bench_ms([&]() { auto o = ref_resample(lbl3, p, true, 0.0); (void)o; });
            double to3 = bench_ms([&]() { auto o = resample(lbl3, p, true, 0.0); (void)o; });
            std::printf("  Elastic(b=1) img f32      : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", tri, toi, tri / toi);
            std::printf("  Elastic(b=1) lbl u8 (C=1) : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", trl, tol, trl / tol);
            std::printf("  Elastic(b=1) lbl u8 (C=3) : %6.2f -> %5.2f ms (%5.2fx) [BIT-EXACT]\n", tr3, to3, tr3 / to3);
        }
    }
    return 0;
}
