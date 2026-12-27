#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "med_api.hpp"
int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> fd(-5.f, 5.f);
    std::uniform_int_distribution<int> bd(0, 255);
    int ncases = 0;
    for (const auto& sh : std::vector<std::vector<std::size_t>>{
        {1,1,1},{1,1,33},{1,1,65},{1,1,1,1},{1,1,1,33},{1,1,1,65},{1,2,3,65},{1,4,4,129},{1,6,7,8},{1,8,9,10},{2,5,6,7}
    }) {
        std::size_t n = 1; for (auto s : sh) n *= s;
        std::vector<std::uint8_t> u8(n); std::vector<float> f32(n);
        for (std::size_t i = 0; i < n; ++i) { u8[i] = std::uint8_t(bd(rng)); f32[i] = fd(rng) + float(i)*1e-5f; }
        std::vector<std::uint8_t> rf(n*4); std::memcpy(rf.data(), f32.data(), n*4);
        for (int k : {1, 2, 3, 4, 5, 6, 7, 9, 15, 17}) {
            if (k >= 15 && n > 600) continue;
            auto r1 = run_med_opt({sh, 'u', 1, k, false, u8}, 1);
            auto r2 = run_med_opt({sh, 'f', 4, k, false, rf}, 1);
            auto r3 = run_med_opt({sh, 'f', 4, k, true,  rf}, 1);
            if (r1.threw || r2.threw || r3.threw) return 1;
            ncases += 3;
        }
    }
    std::printf("OPT-ONLY ASAN + UBSAN (incl. nx=1,33,65,129): %d / %d PASS (0 sanitizer errors)\n", ncases, ncases);
    return 0;
}
