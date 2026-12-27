#pragma once
#include <cstddef>
#include <string>
#include <vector>
struct FFTReq {
    std::vector<std::size_t> shape; // C, [Z,] Y, X
    bool is_double = false;
    bool is_fda = false;
    bool use_ref_key = false;
    double param1 = 0.6; // cutoff or blend
    double param2 = 0.1; // fraction (FDA)
    std::vector<double> img, ref;
};
struct FFTRes {
    std::vector<double> out;
    double ms = 0.0;
    bool threw = false;
    std::string error;
};
FFTRes run_fft_ref(const FFTReq& req, int reps);
FFTRes run_fft_opt(const FFTReq& req, int reps);
double check_c2c_fft_ref(const std::vector<std::size_t>& shape, bool is_double, bool inverse, const std::vector<double>& re, const std::vector<double>& im, std::vector<double>& out_re, std::vector<double>& out_im);
double check_c2c_fft_opt(const std::vector<std::size_t>& shape, bool is_double, bool inverse, const std::vector<double>& re, const std::vector<double>& im, std::vector<double>& out_re, std::vector<double>& out_im);
