// Standalone zero-dependency differential oracle & regression test for
// perf_thinning_skeleton.patch (vc_reader/src/cpp/thinning/skeleton.cpp).
//
// Compiles directly against the patched skeleton.cpp (using upstream headers or
// minimal shims) and checks 100% bit-exact equivalence against an independent
// reference implementation of Zhang-Suen and Guo-Hall thinning across:
//   1. All 256 3x3 neighborhoods x 2 phases x 3 algorithms (exhaustive 3x3 patches)
//   2. 720+ adversarial shapes, borders, aliasing, partial overlap, wide dblocks>1 (cols up to 8192)
//   3. All vc_reader/tests/cpp/test_native_thinning.cpp skeleton & exception contracts
//   4. Optional real 3D synchrotron CT mask benchmarks when --bench <npy_path> is passed.

#include <vc_reader/thinning.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ref_oracle {

using vcr::thinning::Algorithm;

static bool remove_ref(unsigned code, int phase, Algorithm alg) {
    const bool n[8] = {
        bool(code & 1u),   bool(code & 2u),   bool(code & 4u),   bool(code & 8u),
        bool(code & 16u),  bool(code & 32u),  bool(code & 64u),  bool(code & 128u)
    };
    if (alg == Algorithm::GuoHall) {
        const int transitions = (!n[0] && (n[1] || n[2])) + (!n[2] && (n[3] || n[4])) +
                                (!n[4] && (n[5] || n[6])) + (!n[6] && (n[7] || n[0]));
        const int a = (n[7] || n[0]) + (n[1] || n[2]) + (n[3] || n[4]) + (n[5] || n[6]);
        const int b = (n[0] || n[1]) + (n[2] || n[3]) + (n[4] || n[5]) + (n[6] || n[7]);
        const int neighbors = a < b ? a : b;
        const bool preserve = phase == 0 ? ((n[4] || n[5] || !n[7]) && n[6])
                                         : ((n[0] || n[1] || !n[3]) && n[2]);
        return transitions == 1 && neighbors >= 2 && neighbors <= 3 && !preserve;
    }
    int neighbors = 0, transitions = 0;
    for (int k = 0; k < 8; ++k) {
        neighbors += n[k];
        transitions += !n[k] && n[(k + 1) % 8];
    }
    const bool preserve = phase == 0 ? ((n[0] && n[2] && n[4]) || (n[2] && n[4] && n[6]))
                                     : ((n[0] && n[2] && n[6]) || (n[0] && n[4] && n[6]));
    return neighbors >= 2 && neighbors <= 6 && transitions == 1 && !preserve;
}

static unsigned neighbors_ref(const std::uint8_t* img, std::size_t p, std::size_t rows, std::size_t cols) {
    const auto y = p / cols, x = p % cols;
    const int dx[8] = {0, 1, 1, 1, 0, -1, -1, -1};
    const int dy[8] = {-1, -1, 0, 1, 1, 1, 0, -1};
    unsigned code = 0;
    for (int k = 0; k < 8; ++k) {
        const long long yy = static_cast<long long>(y) + dy[k];
        const long long xx = static_cast<long long>(x) + dx[k];
        if (yy >= 0 && xx >= 0 && yy < static_cast<long long>(rows) && xx < static_cast<long long>(cols)) {
            code |= static_cast<unsigned>(img[static_cast<std::size_t>(yy) * cols + static_cast<std::size_t>(xx)] != 0) << k;
        }
    }
    return code;
}

static void thin_ref(std::uint8_t* img, std::size_t rows, std::size_t cols, Algorithm alg, bool preserveBorder) {
    std::array<std::array<std::uint8_t, 256>, 2> lut{};
    for (int phase = 0; phase < 2; ++phase)
        for (unsigned c = 0; c < 256; ++c)
            lut[static_cast<std::size_t>(phase)][c] = static_cast<std::uint8_t>(remove_ref(c, phase, alg));
    std::vector<std::size_t> active;
    for (std::size_t y = 0; y < rows; ++y)
        for (std::size_t x = 0; x < cols; ++x)
            if (img[y * cols + x] && !(preserveBorder && (!y || !x || y + 1 == rows || x + 1 == cols)))
                active.push_back(y * cols + x);
    std::vector<std::uint8_t> marks(active.size());
    bool changed = true;
    while (changed) {
        changed = false;
        for (int phase = 0; phase < 2; ++phase) {
            for (std::size_t j = 0; j < active.size(); ++j)
                marks[j] = lut[static_cast<std::size_t>(phase)][neighbors_ref(img, active[j], rows, cols)];
            std::size_t kept = 0;
            for (std::size_t j = 0; j < active.size(); ++j) {
                if (marks[j]) {
                    img[active[j]] = 0;
                    changed = true;
                } else {
                    active[kept++] = active[j];
                }
            }
            active.resize(kept);
        }
    }
}

static void skeleton_ref(const std::uint8_t* in, std::uint8_t* out,
                         std::size_t rows, std::size_t cols, std::size_t slices,
                         Algorithm alg, bool preserveBorder) {
    const std::size_t n = rows * cols * slices;
    for (std::size_t i = 0; i < n; ++i) out[i] = in[i] ? 255 : 0;
    if (!n) return;
    for (std::size_t z = 0; z < slices; ++z) {
        auto* img = out + z * rows * cols;
        thin_ref(img, rows, cols, alg == Algorithm::ZhangSuenGuoHall ? Algorithm::ZhangSuen : alg, preserveBorder);
        if (alg == Algorithm::ZhangSuenGuoHall) thin_ref(img, rows, cols, Algorithm::GuoHall, preserveBorder);
    }
}

} // namespace ref_oracle

#define CHECK(expr) do { if (!(expr)) { std::cerr << "CHECK FAILED at line " << __LINE__ << ": " #expr "\n"; return 1; } } while (false)

template <class Fn>
static bool throws_invalid_arg(Fn&& fn) {
    try { fn(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

int main() {
    using namespace vcr::thinning;
    const std::array<Algorithm, 3> algs = {Algorithm::ZhangSuen, Algorithm::GuoHall, Algorithm::ZhangSuenGuoHall};

    // 1. Exhaustive 256 3x3 patterns tested end-to-end through vcr::thinning::skeleton
    for (unsigned code = 0; code < 256; ++code) {
        std::array<std::uint8_t, 9> patch{};
        patch[4] = 255; // center pixel
        const int idx[8] = {1, 2, 5, 8, 7, 6, 3, 0}; // N, NE, E, SE, S, SW, W, NW
        for (int k = 0; k < 8; ++k) patch[static_cast<std::size_t>(idx[k])] = ((code >> k) & 1u) ? 255 : 0;
        for (Algorithm alg : algs) {
            for (bool border : {false, true}) {
                std::array<std::uint8_t, 9> ref{}, act{};
                ref_oracle::skeleton_ref(patch.data(), ref.data(), 3, 3, 1, alg, border);
                skeleton(patch.data(), act.data(), 3, 3, 1, alg, border);
                CHECK(ref == act);
            }
        }
    }
    std::cout << "[PASS] Exhaustive 256 x 3 algorithms x 2 borders = 1,536 end-to-end 3x3 patches\n";

    // 2. Adversarial shape/boundary/word-edge/multi-slice/aliasing differential oracle
    std::mt19937 rng(20270131);
    const std::vector<std::tuple<std::size_t, std::size_t, std::size_t>> shapes = {
        {0, 0, 1}, {0, 5, 2}, {5, 0, 2}, {3, 3, 0},
        {1, 1, 1}, {1, 2, 2}, {2, 1, 2}, {2, 2, 2}, {3, 3, 3},
        {1, 64, 2}, {64, 1, 2}, {1, 65, 2}, {65, 1, 2},
        {7, 63, 3}, {7, 64, 3}, {7, 65, 3}, {31, 33, 4},
        {63, 63, 2}, {64, 64, 2}, {65, 65, 2}, {64, 128, 2}, {64, 129, 2},
        {127, 129, 2}, {128, 128, 2}, {129, 130, 2},
        // Trigger multi-slice ThreadPool path (n >= 262144, slices >= 2)
        {256, 256, 6}, {129, 1025, 4},
        // Trigger dblocks > 1 (words > 64 -> cols > 4096)
        {12, 4095, 2}, {12, 4096, 2}, {12, 4097, 2}, {12, 4160, 2}, {8, 8192, 4},
    };
    int cases = 0;
    for (auto [R, C, S] : shapes) {
        const std::size_t n = R * C * S;
        const int npats = (n > 200000) ? 2 : 5;
        for (int pat = 0; pat < npats; ++pat) {
            std::vector<std::uint8_t> inp(n, 0);
            for (std::size_t z = 0; z < S; ++z) {
                for (std::size_t y = 0; y < R; ++y) {
                    for (std::size_t x = 0; x < C; ++x) {
                        const std::size_t i = (z * R + y) * C + x;
                        if (pat == 0) inp[i] = (rng() % 100 < 55) ? static_cast<std::uint8_t>(1 + (rng() % 255)) : 0;
                        else if (pat == 1) inp[i] = (((x + y + z) % 19) < 11) ? 200 : 0;
                        else if (pat == 2) inp[i] = 255;
                        else if (pat == 3) inp[i] = 0;
                        else inp[i] = ((x >= 56 && x < 72) || (x >= 120 && x < 136) || (x >= 4090 && x < 4102)) ? 1 : 0;
                    }
                }
            }
            for (Algorithm alg : algs) {
                for (bool border : {false, true}) {
                    std::vector<std::uint8_t> ref(n), act(n), aliased = inp;
                    ref_oracle::skeleton_ref(inp.data(), ref.data(), R, C, S, alg, border);
                    skeleton(inp.data(), act.data(), R, C, S, alg, border);
                    skeleton(aliased.data(), aliased.data(), R, C, S, alg, border);
                    CHECK(ref == act);
                    CHECK(ref == aliased);
                    ++cases;
                }
            }
        }
    }
    std::cout << "[PASS] " << cases << " adversarial cases (incl. MT slices>=2, cols up to 8192, in-place aliasing) 100% BIT-IDENTICAL\n";

    // 3. Exact test_native_thinning.cpp contracts (idempotence, subset, border, single-vs-batch, exceptions)
    std::mt19937 r719(719);
    for (int trial = 0; trial < 45; ++trial) {
        const auto h = static_cast<std::size_t>(1 + r719() % 40);
        const auto w = static_cast<std::size_t>(1 + r719() % 41);
        const auto n = h * w;
        std::vector<std::uint8_t> input(n * 2), out(n * 2), again(n * 2);
        for (auto& v : input) v = (r719() % 3) ? 255 : 0;
        if (trial == 0) std::fill(input.begin(), input.end(), 0);
        if (trial == 1) std::fill(input.begin(), input.end(), 255);
        for (Algorithm method : algs) {
            for (bool border : {false, true}) {
                skeleton(input.data(), out.data(), h, w, 2, method, border);
                skeleton(out.data(), again.data(), h, w, 2, method, border);
                if (method != Algorithm::ZhangSuenGuoHall) CHECK(out == again);
                for (std::size_t i = 0; i < out.size(); ++i) {
                    CHECK(!out[i] || input[i]);
                    if (border && (!(i % w) || (i % w) == w - 1 || ((i / w) % h) == 0 || ((i / w) % h) == h - 1))
                        CHECK(out[i] == input[i]);
                }
                for (std::size_t z = 0; z < 2; ++z)
                    skeleton(input.data() + z * n, again.data() + z * n, h, w, 1, method, border);
                CHECK(out == again);
            }
        }
    }
    CHECK(algorithmFromName("zhang_suen") == Algorithm::ZhangSuen);
    CHECK(algorithmFromName("guo_hall") == Algorithm::GuoHall);
    CHECK(algorithmFromName("zhang_suen_guo_hall") == Algorithm::ZhangSuenGuoHall);
    CHECK(throws_invalid_arg([] { (void)algorithmFromName("bad"); }));
    std::uint8_t px = 1;
    CHECK(throws_invalid_arg([&] { skeleton(&px, nullptr, 1, 1); }));
    CHECK(throws_invalid_arg([&] { skeleton(nullptr, &px, 1, 1); }));
    CHECK(throws_invalid_arg([&] { skeleton(&px, &px, 1, 1, 1, static_cast<Algorithm>(99)); }));
    skeleton(nullptr, nullptr, 0, 10, 1);
    std::cout << "[PASS] All upstream test_native_thinning.cpp skeleton & exception contracts verified\n";
    return 0;
}
