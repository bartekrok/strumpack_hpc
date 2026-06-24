#include <iostream>
#include <iomanip>
#include <fstream>
#include <vector>
#include <string>
#include <complex>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <map>
#include <StrumpackSparseSolver.hpp>
#include <sparse/CSRMatrix.hpp>

using Clock = std::chrono::steady_clock;

struct CooData {
    int64_t N = 0;
    int64_t NNZ = 0;
    std::vector<int> row;
    std::vector<int> col;
    std::vector<double> val;
};

struct SymmetryReport {
    int64_t lower = 0;
    int64_t upper = 0;
    int64_t diag = 0;
    int64_t missing_mirror = 0;
    int64_t value_mismatch = 0;
    double max_abs_diff = 0.0;
    bool numerically_symmetric = false;
    bool lower_triangle_only = false;
    bool upper_triangle_only = false;
};

struct CsrMatrix {
    int N = 0;
    int64_t nnz = 0;
    std::vector<int> ptr;
    std::vector<int> cols;
    std::vector<double> vals;
};

struct Timings {
    double reorder = 0.0;
    double factor = 0.0;
    double solve = 0.0;
};

struct RunMetrics {
    std::string mode;
    int trials = 0;
    Timings avg;
    Timings stddev;
    int64_t matrix_nnz = 0;
    std::size_t factor_nnz = 0;
    std::size_t factor_memory_bytes = 0;
    double fill_ratio = 0.0;
    std::vector<std::pair<std::string, double>> rel_residual_by_rhs;
    int krylov_iterations = 0;
    double xref_rel_error = 0.0;
    bool success = false;
};

struct Args {
    std::vector<std::string> matrices;
    std::string b_project;
    std::string b_sparse2;
    std::string xref;
    int trials = 5;
    int warmup = 1;
    bool compare_lu_ldl = true;
    bool expand_symmetry = true;
    std::vector<std::string> strumpack_argv;
};

static double elapsed_sec(const Clock::time_point& t0, const Clock::time_point& t1) {
    return std::chrono::duration<double>(t1 - t0).count();
}

static void usage(const char* prog) {
    std::cerr <<
        "Usage:\n"
        "  " << prog << " [options] [-- STRUMPACK flags]\n\n"
        "Options:\n"
        "  --matrix PATH           Matrix file (repeat for multiple sizes)\n"
        "  --b-project PATH        RHS used in cuDSS tests (N doubles, mostly zeros)\n"
        "  --b-sparse2 PATH        Second sparse RHS (N doubles)\n"
        "  --xref PATH             Reference solution x (N doubles)\n"
        "  --trials N              Number of averaged runs (default: 5)\n"
        "  --warmup N              Warmup runs excluded from averages (default: 1)\n"
        "  --no-compare-lu-ldl     Skip LU vs symmetric LDL^T comparison\n"
        "  --no-expand-symmetry    Do not mirror missing symmetric entries\n\n"
        "Built-in RHS when files are omitted:\n"
        "  dense_ones      all ones (structure comparison test)\n"
        "  sparse_project  437 evenly spaced unit spikes (cuDSS-like nnz count)\n"
        "  sparse_local    single nonzero at index 0\n\n"
        "Example:\n"
        "  " << prog << " --matrix A1.bin --matrix A2.bin --b-project b.bin \\\n"
        "      --trials 5 -- --sp_verbose\n";
}

static Args parse_args(int argc, char** argv) {
    Args args;
    bool strumpack_section = false;
    args.strumpack_argv.push_back(argv[0]);

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--") {
            strumpack_section = true;
            continue;
        }
        if (strumpack_section) {
            args.strumpack_argv.push_back(argv[i]);
            continue;
        }
        if (a == "--matrix" && i + 1 < argc) {
            args.matrices.push_back(argv[++i]);
        } else if (a == "--b-project" && i + 1 < argc) {
            args.b_project = argv[++i];
        } else if (a == "--b-sparse2" && i + 1 < argc) {
            args.b_sparse2 = argv[++i];
        } else if (a == "--xref" && i + 1 < argc) {
            args.xref = argv[++i];
        } else if (a == "--trials" && i + 1 < argc) {
            args.trials = std::max(1, std::stoi(argv[++i]));
        } else if (a == "--warmup" && i + 1 < argc) {
            args.warmup = std::max(0, std::stoi(argv[++i]));
        } else if (a == "--no-compare-lu-ldl") {
            args.compare_lu_ldl = false;
        } else if (a == "--no-expand-symmetry") {
            args.expand_symmetry = false;
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            std::exit(0);
        } else {
            std::cerr << "Unknown option: " << a << "\n";
            usage(argv[0]);
            std::exit(1);
        }
    }
    if (args.matrices.empty()) {
        args.matrices.push_back(
            "/home/bartek/Downloads/combline_Filter_6pole_coarse_L1_A.bin");
    }
    return args;
}

static bool load_coo(const std::string& filename, CooData& out) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Cannot open matrix file: " << filename << "\n";
        return false;
    }

    file.seekg(0, std::ios::end);
    int64_t file_size = file.tellg();
    file.seekg(0, std::ios::beg);

    int64_t hN, hM, hNNZ;
    file.read(reinterpret_cast<char*>(&hN), 8);
    file.read(reinterpret_cast<char*>(&hM), 8);
    file.read(reinterpret_cast<char*>(&hNNZ), 8);
    char marker = 0;
    file.read(&marker, 1);

    if (hN != hM) {
        std::cerr << "Matrix is not square: " << hN << " x " << hM << "\n";
        return false;
    }
    if (25 + hNNZ * 24 != file_size) {
        std::cerr << "Unexpected file size for real COO format: "
                  << file_size << " (expected " << (25 + hNNZ * 24) << ")\n";
        return false;
    }

    out.N = hN;
    out.NNZ = hNNZ;
    out.row.resize(hNNZ);
    out.col.resize(hNNZ);
    out.val.resize(hNNZ);

    std::vector<int64_t> col64(hNNZ), row64(hNNZ);
    file.read(reinterpret_cast<char*>(col64.data()), hNNZ * 8);
    file.read(reinterpret_cast<char*>(row64.data()), hNNZ * 8);
    file.read(reinterpret_cast<char*>(out.val.data()), hNNZ * 8);
    file.close();

    for (int64_t i = 0; i < hNNZ; ++i) {
        out.row[i] = static_cast<int>(row64[i]);
        out.col[i] = static_cast<int>(col64[i]);
    }

    std::cout << ">>> Loaded " << filename << "\n";
    std::cout << "    N=" << out.N << " NNZ=" << out.NNZ
              << " marker=0x" << std::hex << (int)(unsigned char)marker << std::dec << "\n";
    return true;
}

static SymmetryReport analyze_symmetry(const CooData& coo) {
    SymmetryReport rep;
    std::map<std::pair<int,int>, double> entries;

    for (int64_t i = 0; i < coo.NNZ; ++i) {
        int r = coo.row[i];
        int c = coo.col[i];
        entries[{r, c}] += coo.val[i];
        if (r > c) ++rep.lower;
        else if (r < c) ++rep.upper;
        else ++rep.diag;
    }

    rep.lower_triangle_only = (rep.upper == 0 && rep.lower > 0);
    rep.upper_triangle_only = (rep.lower == 0 && rep.upper > 0);

    for (const auto& [rc, v] : entries) {
        auto it = entries.find({rc.second, rc.first});
        if (it == entries.end()) {
            ++rep.missing_mirror;
        } else if (rc.first != rc.second) {
            double diff = std::abs(v - it->second);
            rep.max_abs_diff = std::max(rep.max_abs_diff, diff);
            if (diff > 1e-10 * std::max(1.0, std::max(std::abs(v), std::abs(it->second)))) {
                ++rep.value_mismatch;
            }
        }
    }

    rep.numerically_symmetric =
        rep.missing_mirror == 0 && rep.value_mismatch == 0;
    return rep;
}

static CooData expand_symmetric_storage(const CooData& in) {
    CooData out = in;
    std::map<std::pair<int,int>, double> entries;
    for (int64_t i = 0; i < in.NNZ; ++i) {
        entries[{in.row[i], in.col[i]}] += in.val[i];
    }

    for (const auto& [rc, v] : entries) {
        if (rc.first == rc.second) continue;
        auto mirror = std::make_pair(rc.second, rc.first);
        if (entries.find(mirror) == entries.end()) {
            out.row.push_back(rc.second);
            out.col.push_back(rc.first);
            out.val.push_back(v);
        }
    }
    out.NNZ = static_cast<int64_t>(out.row.size());
    std::cout << ">>> Symmetry expansion: NNZ " << in.NNZ << " -> " << out.NNZ << "\n";
    return out;
}

static CsrMatrix build_csr(const CooData& coo) {
    CsrMatrix A;
    A.N = static_cast<int>(coo.N);
    A.nnz = coo.NNZ;
    A.ptr.assign(A.N + 1, 0);
    A.cols.resize(A.nnz);
    A.vals.resize(A.nnz);

    for (int64_t i = 0; i < coo.NNZ; ++i) {
        ++A.ptr[coo.row[i] + 1];
    }
    for (int i = 0; i < A.N; ++i) A.ptr[i + 1] += A.ptr[i];

    std::vector<int> head(A.ptr.begin(), A.ptr.begin() + A.N);
    for (int64_t i = 0; i < coo.NNZ; ++i) {
        int r = coo.row[i];
        int pos = head[r]++;
        A.cols[pos] = coo.col[i];
        A.vals[pos] = coo.val[i];
    }

    std::vector<std::pair<int,double>> tmp;
    for (int r = 0; r < A.N; ++r) {
        int s = A.ptr[r], e = A.ptr[r + 1];
        if (e - s <= 1) continue;
        tmp.clear();
        tmp.reserve(e - s);
        for (int k = s; k < e; ++k) tmp.push_back({A.cols[k], A.vals[k]});
        std::sort(tmp.begin(), tmp.end(),
                  [](const auto& a, const auto& b){ return a.first < b.first; });
        for (int k = 0; k < e - s; ++k) {
            A.cols[s + k] = tmp[k].first;
            A.vals[s + k] = tmp[k].second;
        }
    }
    return A;
}

static CsrMatrix extract_lower_triangle(const CsrMatrix& A) {
    CsrMatrix L;
    L.N = A.N;
    L.ptr.assign(A.N + 1, 0);
    for (int r = 0; r < A.N; ++r) {
        for (int k = A.ptr[r]; k < A.ptr[r + 1]; ++k) {
            if (A.cols[k] <= r) ++L.ptr[r + 1];
        }
    }
    for (int i = 0; i < L.N; ++i) L.ptr[i + 1] += L.ptr[i];
    L.nnz = L.ptr[L.N];
    L.cols.resize(L.nnz);
    L.vals.resize(L.nnz);

    std::vector<int> head(L.ptr.begin(), L.ptr.begin() + L.N);
    for (int r = 0; r < A.N; ++r) {
        for (int k = A.ptr[r]; k < A.ptr[r + 1]; ++k) {
            if (A.cols[k] <= r) {
                int pos = head[r]++;
                L.cols[pos] = A.cols[k];
                L.vals[pos] = A.vals[k];
            }
        }
    }
    return L;
}

static bool load_dense_vector(const std::string& path, int N, std::vector<double>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.seekg(0, std::ios::end);
    auto sz = f.tellg();
    f.seekg(0, std::ios::beg);
    if (sz != static_cast<std::streamoff>(N * sizeof(double))) return false;
    v.resize(N);
    f.read(reinterpret_cast<char*>(v.data()), N * sizeof(double));
    return static_cast<bool>(f);
}

static bool load_rhs_vector(const std::string& path, int N, std::vector<double>& v) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        std::cerr << "Cannot open RHS file: " << path << "\n";
        return false;
    }
    f.seekg(0, std::ios::end);
    int64_t file_size = f.tellg();
    f.seekg(0, std::ios::beg);

    if (file_size == static_cast<int64_t>(N) * 8) {
        v.resize(N);
        f.read(reinterpret_cast<char*>(v.data()), N * 8);
        std::cout << ">>> Loaded dense RHS (" << N << " doubles, no header)\n";
        return static_cast<bool>(f);
    }

    auto try_dense_after_header = [&](int64_t header_size, const char* label) -> bool {
        int64_t expected = header_size + static_cast<int64_t>(N) * 8;
        if (file_size != expected) return false;
        f.seekg(header_size, std::ios::beg);
        v.resize(N);
        f.read(reinterpret_cast<char*>(v.data()), N * 8);
        if (!f) return false;
        int nnz = 0;
        for (double x : v) if (x != 0.0) ++nnz;
        std::cout << ">>> Loaded dense RHS (" << label << ", header=" << header_size
                  << " B, nnz=" << nnz << ")\n";
        return true;
    };

    int64_t hN_only = 0;
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(&hN_only), 8);
    if (hN_only == N) {
        if (try_dense_after_header(9, "N int64 + 1B marker")) return true;
        if (try_dense_after_header(25, "24B header + 1B marker")) return true;
        if (try_dense_after_header(8, "N int64 only")) return true;
    }

    int64_t hN = 0, hM = 0, hNNZ = 0;
    f.read(reinterpret_cast<char*>(&hN), 8);
    f.read(reinterpret_cast<char*>(&hM), 8);
    f.read(reinterpret_cast<char*>(&hNNZ), 8);
    char marker = 0;
    f.read(&marker, 1);

    auto try_sparse = [&](int64_t header_size, const char* label) -> bool {
        if (hNNZ <= 0 || hNNZ > N) return false;
        int64_t expected = header_size + hNNZ * 8 + hNNZ * 8;
        if (file_size != expected) return false;

        f.seekg(header_size, std::ios::beg);
        std::vector<int64_t> idx(hNNZ);
        std::vector<double> val(hNNZ);
        f.read(reinterpret_cast<char*>(idx.data()), hNNZ * 8);
        f.read(reinterpret_cast<char*>(val.data()), hNNZ * 8);
        if (!f) return false;

        v.assign(N, 0.0);
        for (int64_t i = 0; i < hNNZ; ++i) {
            if (idx[i] < 0 || idx[i] >= N) {
                std::cerr << "RHS index out of range: " << idx[i] << "\n";
                return false;
            }
            v[static_cast<size_t>(idx[i])] = val[i];
        }
        std::cout << ">>> Loaded sparse RHS (" << label << ", NNZ=" << hNNZ
                  << ", header [" << hN << ", " << hM << ", " << hNNZ << "])\n";
        return true;
    };

    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(&hN), 8);
    f.read(reinterpret_cast<char*>(&hM), 8);
    f.read(reinterpret_cast<char*>(&hNNZ), 8);
    f.read(&marker, 1);
    if (try_sparse(25, "idx+val after 25B header")) return true;

    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(&hN), 8);
    f.read(reinterpret_cast<char*>(&hM), 8);
    f.read(reinterpret_cast<char*>(&hNNZ), 8);
    if (try_sparse(24, "idx+val after 24B header")) return true;

    auto try_sparse_i32 = [&](int64_t header_size, const char* label) -> bool {
        if (hNNZ <= 0 || hNNZ > N) return false;
        int64_t expected = header_size + hNNZ * 4 + hNNZ * 8;
        if (file_size != expected) return false;
        f.seekg(header_size, std::ios::beg);
        std::vector<int32_t> idx(hNNZ);
        std::vector<double> val(hNNZ);
        f.read(reinterpret_cast<char*>(idx.data()), hNNZ * 4);
        f.read(reinterpret_cast<char*>(val.data()), hNNZ * 8);
        if (!f) return false;
        v.assign(N, 0.0);
        for (int64_t i = 0; i < hNNZ; ++i) {
            if (idx[i] < 0 || idx[i] >= N) return false;
            v[static_cast<size_t>(idx[i])] = val[i];
        }
        std::cout << ">>> Loaded sparse RHS (" << label << ", int32 idx, NNZ="
                  << hNNZ << ")\n";
        return true;
    };

    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(&hN), 8);
    f.read(reinterpret_cast<char*>(&hM), 8);
    f.read(reinterpret_cast<char*>(&hNNZ), 8);
    f.read(&marker, 1);
    if (try_sparse_i32(25, "int32 idx + double val")) return true;

    if (hN == N || hM == N || hN == 1 || hM == 1) {
        std::cout << ">>> RHS header probe: [" << hN << ", " << hM << ", " << hNNZ
                  << "], file_size=" << file_size << "\n";
    }

    f.seekg(0, std::ios::beg);
    int64_t nnz_only = 0;
    f.read(reinterpret_cast<char*>(&nnz_only), 8);
    if (nnz_only > 0 && file_size == 8 + nnz_only * 16) {
        f.seekg(8, std::ios::beg);
        std::vector<int64_t> idx(nnz_only);
        std::vector<double> val(nnz_only);
        f.read(reinterpret_cast<char*>(idx.data()), nnz_only * 8);
        f.read(reinterpret_cast<char*>(val.data()), nnz_only * 8);
        v.assign(N, 0.0);
        for (int64_t i = 0; i < nnz_only; ++i) {
            if (idx[i] < 0 || idx[i] >= N) return false;
            v[static_cast<size_t>(idx[i])] = val[i];
        }
        std::cout << ">>> Loaded sparse RHS (nnz prefix, NNZ=" << nnz_only << ")\n";
        return true;
    }

    int64_t expected_sparse = 25 + 437 * 16;
    std::cerr << "Unsupported RHS format: " << path
              << " (size=" << file_size << ", expected dense "
              << (N * 8) << " or sparse e.g. " << expected_sparse << " for NNZ=437)\n";
    return false;
}

static int count_nonzeros(const std::vector<double>& v, double eps = 0.0) {
    int c = 0;
    for (double x : v) if (std::abs(x) > eps) ++c;
    return c;
}

static void make_dense_ones(int N, std::vector<double>& b) {
    b.assign(N, 1.0);
}

static void make_sparse_project_like(int N, std::vector<double>& b) {
    b.assign(N, 0.0);
    const int target_nnz = 437;
    for (int k = 0; k < target_nnz; ++k) {
        int idx = static_cast<int>((static_cast<int64_t>(k) * N) / target_nnz);
        if (idx >= N) idx = N - 1;
        b[idx] = 1.0;
    }
}

static void make_sparse_local(int N, std::vector<double>& b) {
    b.assign(N, 0.0);
    b[0] = 1.0;
}

static double relative_residual(const CsrMatrix& A,
                              const std::vector<double>& x,
                              const std::vector<double>& b) {
    double rn = 0.0, bn = 0.0;
    for (int r = 0; r < A.N; ++r) {
        double Ax = 0.0;
        for (int k = A.ptr[r]; k < A.ptr[r + 1]; ++k) {
            Ax += A.vals[k] * x[A.cols[k]];
        }
        double diff = Ax - b[r];
        rn += diff * diff;
        bn += b[r] * b[r];
    }
    if (bn <= 0.0) return std::sqrt(rn);
    return std::sqrt(rn / bn);
}

static double relative_x_error(const std::vector<double>& x,
                               const std::vector<double>& xref) {
    double dn = 0.0, xn = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double d = x[i] - xref[i];
        dn += d * d;
        xn += xref[i] * xref[i];
    }
    if (xn <= 0.0) return std::sqrt(dn);
    return std::sqrt(dn / xn);
}

static void accumulate_stats(const std::vector<Timings>& samples,
                           Timings& avg, Timings& sd) {
    auto mean = [](const std::vector<double>& v) {
        return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
    };
    auto stdev = [](const std::vector<double>& v, double m) {
        double s = 0.0;
        for (double x : v) s += (x - m) * (x - m);
        return std::sqrt(s / v.size());
    };

    std::vector<double> r, f, s;
    for (const auto& t : samples) {
        r.push_back(t.reorder);
        f.push_back(t.factor);
        s.push_back(t.solve);
    }
    avg.reorder = mean(r);
    avg.factor = mean(f);
    avg.solve = mean(s);
    sd.reorder = stdev(r, avg.reorder);
    sd.factor = stdev(f, avg.factor);
    sd.solve = stdev(s, avg.solve);
}

static RunMetrics run_solver_variant(
    const std::string& mode,
    bool use_symmetric_ldl,
    bool use_lower_triangle_storage,
    const CsrMatrix& full,
    const CsrMatrix& lower,
    const std::vector<std::string>& strumpack_argv,
    const std::vector<std::pair<std::string, std::vector<double>>>& rhs_cases,
    const std::vector<double>& xref,
    int trials,
    int warmup)
{
    RunMetrics metrics;
    metrics.mode = mode;
    metrics.trials = trials;
    metrics.matrix_nnz = full.nnz;

    std::vector<Timings> samples;
    samples.reserve(trials);

    const int total_runs = warmup + trials;
    for (int run = 0; run < total_runs; ++run) {
        std::vector<char*> av;
        av.reserve(strumpack_argv.size());
        for (auto& s : strumpack_argv) av.push_back(const_cast<char*>(s.c_str()));
        int ac = static_cast<int>(av.size());

        strumpack::StrumpackSparseSolver<double, int> solver(ac, av.data(), false);
        solver.options().set_compression(strumpack::CompressionType::NONE);
        solver.options().set_matching(strumpack::MatchingJob::NONE);
        solver.options().set_Krylov_solver(strumpack::KrylovSolver::DIRECT);

        if (use_symmetric_ldl) {
            solver.options().enable_symmetric();
            if (use_lower_triangle_storage) {
                strumpack::CSRMatrix<double, int> Alower(
                    lower.N, lower.ptr.data(), lower.cols.data(), lower.vals.data());
                solver.set_lower_triangle_matrix(Alower);
            } else {
                strumpack::CSRMatrix<double, int> Afull(
                    full.N, full.ptr.data(), full.cols.data(), full.vals.data());
                solver.set_matrix(Afull);
            }
        } else {
            strumpack::CSRMatrix<double, int> Afull(
                full.N, full.ptr.data(), full.cols.data(), full.vals.data());
            solver.set_matrix(Afull);
        }

        Timings t;
        auto t0 = Clock::now();
        if (solver.reorder() != strumpack::ReturnCode::SUCCESS) {
            std::cerr << mode << ": reorder failed on run " << run << "\n";
            return metrics;
        }
        auto t1 = Clock::now();
        if (solver.factor() != strumpack::ReturnCode::SUCCESS) {
            std::cerr << mode << ": factor failed on run " << run << "\n";
            return metrics;
        }
        auto t2 = Clock::now();

        const int nrhs = static_cast<int>(rhs_cases.size());
        const int N = full.N;
        std::vector<double> B(N * nrhs, 0.0);
        std::vector<double> X(N * nrhs, 0.0);
        for (int j = 0; j < nrhs; ++j) {
            for (int i = 0; i < N; ++i) {
                B[i + j * N] = rhs_cases[j].second[i];
            }
        }

        if (solver.solve(nrhs, B.data(), N, X.data(), N) != strumpack::ReturnCode::SUCCESS) {
            std::cerr << mode << ": solve failed on run " << run << "\n";
            return metrics;
        }
        auto t3 = Clock::now();

        if (run < warmup) {
            std::cout << "    [" << mode << "] warmup " << (run + 1) << "/" << warmup
                      << " done\n";
            continue;
        }

        t.reorder = elapsed_sec(t0, t1);
        t.factor = elapsed_sec(t1, t2);
        t.solve = elapsed_sec(t2, t3);
        samples.push_back(t);

        if (samples.size() == 1) {
            metrics.factor_nnz = solver.factor_nonzeros();
            metrics.factor_memory_bytes = solver.factor_memory();
            metrics.fill_ratio = metrics.matrix_nnz > 0
                ? static_cast<double>(metrics.factor_nnz) / metrics.matrix_nnz
                : 0.0;
            metrics.krylov_iterations = solver.Krylov_iterations();

            for (int j = 0; j < nrhs; ++j) {
                std::vector<double> xj(N);
                for (int i = 0; i < N; ++i) xj[i] = X[i + j * N];
                double rel = relative_residual(full, xj, rhs_cases[j].second);
                metrics.rel_residual_by_rhs.push_back({rhs_cases[j].first, rel});
            }
            if (!xref.empty()) {
                std::vector<double> x0(N);
                for (int i = 0; i < N; ++i) x0[i] = X[i];
                metrics.xref_rel_error = relative_x_error(x0, xref);
            }
        }
    }

    accumulate_stats(samples, metrics.avg, metrics.stddev);
    metrics.success = true;
    return metrics;
}

static void print_metrics(const RunMetrics& m) {
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "\n=== " << m.mode << " (avg of " << m.trials << " runs) ===\n";
    std::cout << "  reorder:  " << m.avg.reorder << " +/- " << m.stddev.reorder << " s\n";
    std::cout << "  factor:   " << m.avg.factor << " +/- " << m.stddev.factor << " s\n";
    std::cout << "  solve:    " << m.avg.solve << " +/- " << m.stddev.solve << " s\n";
    std::cout << "  matrix nnz:           " << m.matrix_nnz << "\n";
    std::cout << "  factor nnz:           " << m.factor_nnz << "\n";
    std::cout << "  fill ratio (L+U)/A:   " << m.fill_ratio << "\n";
    std::cout << "  factor memory (B):    "
              << (m.factor_memory_bytes / (1024.0 * 1024.0)) << "\n";
    std::cout << "  Krylov iterations:    " << m.krylov_iterations << "\n";
    for (const auto& [name, rel] : m.rel_residual_by_rhs) {
        std::cout << "  rel residual [" << name << "]: "
                  << std::scientific << rel << "\n";
    }
    if (m.xref_rel_error > 0.0) {
        std::cout << "  rel error vs xref:    " << m.xref_rel_error << "\n";
    }
    std::cout << std::defaultfloat;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);

    std::cout << "STRUMPACK benchmark driver\n";
    std::cout << "Trials per configuration: " << args.trials
              << " (warmup excluded: " << args.warmup << ")\n";

    for (const auto& matrix_path : args.matrices) {
        std::cout << "\n############################################\n";
        std::cout << "# Matrix: " << matrix_path << "\n";
        std::cout << "############################################\n";

        CooData coo;
        if (!load_coo(matrix_path, coo)) continue;

        SymmetryReport sym = analyze_symmetry(coo);
        std::cout << ">>> Symmetry analysis:\n";
        std::cout << "    lower/off-diag=" << sym.lower
                  << " upper/off-diag=" << sym.upper
                  << " diag=" << sym.diag << "\n";
        std::cout << "    lower-only storage: " << (sym.lower_triangle_only ? "yes" : "no") << "\n";
        std::cout << "    upper-only storage: " << (sym.upper_triangle_only ? "yes" : "no") << "\n";
        std::cout << "    missing mirrors:    " << sym.missing_mirror << "\n";
        std::cout << "    value mismatches:   " << sym.value_mismatch << "\n";
        std::cout << "    max |Aij-Aji|:      " << sym.max_abs_diff << "\n";
        std::cout << "    numerically sym.:   " << (sym.numerically_symmetric ? "yes" : "no") << "\n";

        if (args.expand_symmetry && sym.missing_mirror > 0) {
            std::cout << ">>> Expanding matrix by symmetry (Aji = Aij), not by zeros.\n";
            coo = expand_symmetric_storage(coo);
            sym = analyze_symmetry(coo);
            std::cout << "    after expansion: missing mirrors=" << sym.missing_mirror
                      << " value mismatches=" << sym.value_mismatch << "\n";
        }

        CsrMatrix A = build_csr(coo);
        CsrMatrix Alower = extract_lower_triangle(A);
        const bool use_lower_storage =
            sym.lower_triangle_only ||
            (sym.upper_triangle_only && sym.missing_mirror == 0);

        std::cout << ">>> LDL input mode: "
                  << (use_lower_storage
                      ? "lower-triangle CSR (set_lower_triangle_matrix)"
                      : "full symmetric CSR (set_matrix + enable_symmetric)")
                  << "\n";

        std::vector<double> b_dense, b_sparse_project, b_sparse_local, xref;
        if (!args.b_project.empty() && load_rhs_vector(args.b_project, A.N, b_sparse_project)) {
            std::cout << "    project RHS nnz=" << count_nonzeros(b_sparse_project) << "\n";
        } else if (!args.b_project.empty()) {
            make_sparse_project_like(A.N, b_sparse_project);
            std::cout << ">>> Fallback: generated project-like sparse RHS (437 spikes)\n";
        } else {
            make_sparse_project_like(A.N, b_sparse_project);
            std::cout << ">>> Generated project-like sparse RHS (437 spikes)\n";
        }

        if (!args.b_sparse2.empty() && load_rhs_vector(args.b_sparse2, A.N, b_sparse_local)) {
            std::cout << "    sparse2 RHS nnz=" << count_nonzeros(b_sparse_local) << "\n";
        } else if (!args.b_sparse2.empty() && load_dense_vector(args.b_sparse2, A.N, b_sparse_local)) {
            std::cout << "    sparse2 RHS nnz=" << count_nonzeros(b_sparse_local) << "\n";
        } else {
            make_sparse_local(A.N, b_sparse_local);
            std::cout << ">>> Generated local sparse RHS (single spike at index 0)\n";
        }

        make_dense_ones(A.N, b_dense);
        std::cout << ">>> Dense ones RHS (nnz=" << count_nonzeros(b_dense) << ")\n";

        if (!args.xref.empty()) {
            if (load_dense_vector(args.xref, A.N, xref)) {
                std::cout << ">>> Loaded reference solution from " << args.xref << "\n";
            } else {
                std::cerr << "Warning: could not load reference solution.\n";
            }
        }

        std::vector<std::pair<std::string, std::vector<double>>> rhs_cases = {
            {"dense_ones", b_dense},
            {"sparse_project", b_sparse_project},
            {"sparse_local", b_sparse_local}
        };

        std::cout << ">>> RHS summary:\n";
        for (const auto& [name, b] : rhs_cases) {
            std::cout << "    " << name << ": nnz=" << count_nonzeros(b) << "\n";
        }

        if (args.compare_lu_ldl) {
            auto lu = run_solver_variant(
                "LU (general)", false, false, A, Alower,
                args.strumpack_argv, rhs_cases, xref, args.trials, args.warmup);
            print_metrics(lu);

            auto ldl = run_solver_variant(
                "LDL^T (symmetric indefinite)", true, use_lower_storage, A, Alower,
                args.strumpack_argv, rhs_cases, xref, args.trials, args.warmup);
            print_metrics(ldl);

            if (lu.success && ldl.success) {
                std::cout << "\n--- LU vs LDL^T summary ---\n";
                std::cout << "  factor time ratio (LU/LDL): "
                          << (ldl.avg.factor > 0 ? lu.avg.factor / ldl.avg.factor : 0) << "\n";
                std::cout << "  factor memory ratio (LU/LDL): "
                          << (ldl.factor_memory_bytes > 0
                              ? static_cast<double>(lu.factor_memory_bytes) / ldl.factor_memory_bytes
                              : 0) << "\n";
                std::cout << "  fill ratio LU:  " << lu.fill_ratio << "\n";
                std::cout << "  fill ratio LDL: " << ldl.fill_ratio << "\n";
            }
        } else {
            auto lu = run_solver_variant(
                "LU (general)", false, false, A, Alower,
                args.strumpack_argv, rhs_cases, xref, args.trials, args.warmup);
            print_metrics(lu);
        }
    }

    if (args.matrices.size() < 5) {
        std::cout << "\nNOTE: Only " << args.matrices.size()
                  << " matrix file(s) provided. For scaling studies, rerun with at least 5:\n"
                  << "  --matrix A1.bin --matrix A2.bin --matrix A3.bin --matrix A4.bin --matrix A5.bin\n";
    }

    return 0;
}