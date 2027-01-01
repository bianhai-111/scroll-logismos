#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <vector>
#include "def_api.hpp"

int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> u(-50.0, 255.0);
    std::vector<std::vector<std::size_t>> shapes = {
        {1,1,1},{1,1,5},{1,5,1},{1,4,7},{2,19,21},
        {1,1,1,1},{1,1,3,5},{1,5,3,1},{1,9,11,13},{2,16,17,19}
    };
    int cnt = 0;
    for (const auto& sh : shapes) {
        std::size_t n = 1; for (auto x : sh) n *= x;
        std::vector<float> vf(n); std::vector<double> vd(n);
        for (std::size_t i = 0; i < n; ++i) { vd[i] = u(rng); vf[i] = float(vd[i]); }
        for (double rad : {0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 7.0, 16.0}) {
            for (int is_d : {0, 1}) {
                DefReq req{sh, 'f', is_d ? 8u : 4u, rad, {}};
                if (is_d) { req.raw.resize(n*8); std::memcpy(req.raw.data(), vd.data(), n*8); }
                else      { req.raw.resize(n*4); std::memcpy(req.raw.data(), vf.data(), n*4); }
                auto r = run_ref_def(req, 1);
                auto o = run_opt_def(req, 1);
                if (r.threw != o.threw) return 2;
                ++cnt;
            }
        }
        if (n >= 4) {
            auto vnan = vf; vnan[0] = std::numeric_limits<float>::quiet_NaN();
            DefReq req{sh, 'f', 4u, 3.0, {}}; req.raw.resize(n*4); std::memcpy(req.raw.data(), vnan.data(), n*4);
            auto r = run_ref_def(req, 1); auto o = run_opt_def(req, 1);
            if (r.threw != o.threw) return 3;
            ++cnt;
        }
    }
    std::cout << "ASan+UBSan PASS: " << cnt << " / " << cnt << " cases!\n";
    return 0;
}
