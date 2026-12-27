#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include "vc_reader/src/cpp/transforms/cpu/intensity.hpp"
#include "med_api.hpp"

MedRes RUN_FN_NAME(const MedReq& req, int reps) {
    using namespace vcr::transforms;
    std::vector<double> times;
    times.reserve(std::size_t(reps));
    Sample last;
    MedRes res;
    try {
        for (int r = 0; r < reps; ++r) {
            Array a(req.shape, req.kind, req.bytes);
            std::memcpy(a.data(), req.raw.data(), req.raw.size());
            Sample s;
            s["image"] = Field{std::move(a), Target{Role::Image}, "", {}};
            MedianFilter op;
            op.options.p = 1;
            op.size = double(req.k);
            op.quantize = req.quantize;
            Random rng(42);
            auto params = sample(op, s, rng);
            auto t0 = std::chrono::steady_clock::now();
            apply(op, s, params);
            times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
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
    const std::size_t nbytes = arr.size() * arr.bytes;
    res.raw.resize(nbytes);
    std::memcpy(res.raw.data(), arr.data(), nbytes);
    return res;
}
