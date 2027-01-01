#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct DefReq {
    std::vector<std::size_t> shape; // C, [Z,] Y, X
    char kind = 'f';
    std::size_t bytes = 4;
    double radius = 3.0;
    std::vector<std::uint8_t> raw;
};
struct DefRes {
    std::vector<std::uint8_t> raw;
    double ms = 0.0;
    bool threw = false;
    std::string error;
};
DefRes run_ref_def(const DefReq& req, int reps);
DefRes run_opt_def(const DefReq& req, int reps);
