#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct MedReq {
    std::vector<std::size_t> shape; // C, [Z,] Y, X
    char kind = 'f';                // 'f' or 'u'
    std::size_t bytes = 4;          // 1 (u8), 4 (f32), 8 (f64)
    int k = 3;
    bool quantize = false;
    std::vector<std::uint8_t> raw;
};

struct MedRes {
    std::vector<std::uint8_t> raw;
    double ms = 0.0;
    bool threw = false;
    std::string error;
};

MedRes run_med_ref(const MedReq& req, int reps);
MedRes run_med_opt(const MedReq& req, int reps);
