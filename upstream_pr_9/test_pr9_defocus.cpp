#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#include "def_api.hpp"

template<class T>
static void check_case(const std::string& label, const std::vector<std::size_t>& shape,
                       double radius, const std::vector<T>& data, int reps = 1, bool bench = false) {
    DefReq req;
    req.shape = shape;
    req.kind = 'f';
    req.bytes = sizeof(T);
    req.radius = radius;
    req.raw.resize(data.size() * sizeof(T));
    std::memcpy(req.raw.data(), data.data(), req.raw.size());

    auto ref = run_ref_def(req, reps);
    auto opt = run_opt_def(req, reps);
    if (ref.threw != opt.threw) {
        std::cerr << "FAIL [" << label << "]: threw mismatch ref=" << ref.threw << " (" << ref.error << ") opt=" << opt.threw << " (" << opt.error << ")\n";
        std::exit(1);
    }
    if (ref.threw) return;
    const std::size_t n = data.size();
    const T* a = reinterpret_cast<const T*>(ref.raw.data());
    const T* b = reinterpret_cast<const T*>(opt.raw.data());
    double max_abs = 0.0, max_rel = 0.0;
    std::size_t exact = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) { ++exact; continue; }
        if (a[i] == b[i]) { ++exact; continue; }
        double diff = std::fabs(double(a[i]) - double(b[i]));
        double denom = std::max(1.0, std::fabs(double(a[i])));
        if (diff > max_abs) max_abs = diff;
        if (diff / denom > max_rel) max_rel = diff / denom;
    }
    const double tol = std::is_same_v<T, float> ? 1e-4 : 1e-11;
    if (max_rel > tol) {
        std::cerr << "FAIL [" << label << "]: max_abs=" << max_abs << " max_rel=" << max_rel << "\n";
        std::exit(1);
    }
    if (bench) {
        std::cout << std::left << std::setw(36) << label
                  << " | ref=" << std::fixed << std::setprecision(2) << std::setw(8) << ref.ms << " ms"
                  << " | opt=" << std::setw(7) << opt.ms << " ms"
                  << " | speedup=" << std::setprecision(2) << std::setw(6) << (ref.ms / std::max(opt.ms, 1e-6)) << "x"
                  << " | exact=" << exact << "/" << n
                  << " | max_rel=" << std::scientific << std::setprecision(2) << max_rel << "\n";
    }
}

static std::vector<float> load_ct_cube(const std::string& path, std::size_t n) {
    std::ifstream f(path, std::ios::binary);
    std::vector<float> out(n);
    if (!f) {
        std::mt19937 rng(123);
        std::uniform_int_distribution<int> d(0, 255);
        for (auto& x : out) x = float(d(rng));
        return out;
    }
    char magic[10]; f.read(magic, 10);
    std::uint16_t hlen = std::uint8_t(magic[8]) | (std::uint16_t(std::uint8_t(magic[9])) << 8);
    f.seekg(10 + hlen);
    std::vector<std::uint8_t> raw(n);
    f.read(reinterpret_cast<char*>(raw.data()), std::streamsize(n));
    for (std::size_t i = 0; i < n; ++i) out[i] = float(raw[i]);
    return out;
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> udist(-10.0, 255.0);
    int total_cases = 0;
    std::vector<std::vector<std::size_t>> shapes = {
        {1, 1, 1}, {1, 1, 7}, {1, 7, 1}, {1, 3, 5}, {1, 17, 23}, {2, 32, 33},
        {1, 1, 1, 1}, {1, 1, 3, 5}, {1, 5, 1, 3}, {1, 7, 9, 11}, {1, 16, 17, 19}
    };
    std::vector<double> radii = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.5};
    for (const auto& sh : shapes) {
        std::size_t n = 1; for (auto x : sh) n *= x;
        std::vector<float> vf(n); std::vector<double> vd(n);
        for (std::size_t i = 0; i < n; ++i) { vd[i] = udist(rng); vf[i] = float(vd[i]); }
        for (double rad : radii) {
            check_case("f32", sh, rad, vf);
            check_case("f64", sh, rad, vd);
            total_cases += 2;
        }
        if (n >= 8) {
            auto vnan = vf; vnan[n / 2] = std::numeric_limits<float>::quiet_NaN();
            check_case("f32_nan", sh, 2.0, vnan);
            auto vinf = vf; vinf[0] = std::numeric_limits<float>::infinity();
            check_case("f32_inf", sh, 2.0, vinf);
            total_cases += 2;
        }
    }
    std::cout << "CORRECTNESS SUITE PASSED: " << total_cases << " / " << total_cases << " cases!\n\n";

    const char* env_ct = std::getenv("CT_CUBE_PATH");
    auto ct128 = load_ct_cube(env_ct ? std::string(env_ct) : std::string("PHerc0172_w062_large.npy"), 128*128*128);
    for (double rad : {1.5, 2.0, 3.0, 5.0, 8.0, 12.0}) {
        int reps = (rad <= 5.0) ? 3 : 1;
        check_case("3D 128^3 CT f32 r=" + std::to_string(rad).substr(0,4), {1, 128, 128, 128}, rad, ct128, reps, true);
    }
    std::vector<float> ct2d(ct128.begin(), ct128.begin() + 512*512);
    for (double rad : {3.0, 8.0, 16.0, 32.0}) {
        check_case("2D 512^2 CT f32 r=" + std::to_string(rad).substr(0,4), {1, 512, 512}, rad, ct2d, 5, true);
    }
    return 0;
}
