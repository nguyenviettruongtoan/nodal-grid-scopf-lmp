#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace py = pybind11;

namespace {

// Dense partial-pivoting LU solver for A * X = I (computes exact inverse of n x n matrix)
std::vector<double> invert_dense_matrix(std::vector<double> a, int n) {
    std::vector<int> piv(n);
    for (int i = 0; i < n; ++i) {
        piv[i] = i;
    }

    for (int k = 0; k < n; ++k) {
        int max_row = k;
        double max_val = std::abs(a[k * n + k]);
        for (int i = k + 1; i < n; ++i) {
            double v = std::abs(a[i * n + k]);
            if (v > max_val) {
                max_val = v;
                max_row = i;
            }
        }
        if (max_val < 1e-13) {
            throw std::runtime_error("Singular or disconnected network susceptance matrix.");
        }
        if (max_row != k) {
            std::swap(piv[k], piv[max_row]);
            for (int j = 0; j < n; ++j) {
                std::swap(a[k * n + j], a[max_row * n + j]);
            }
        }
        const double diag = a[k * n + k];
        for (int i = k + 1; i < n; ++i) {
            const double factor = a[i * n + k] / diag;
            a[i * n + k] = factor;
            for (int j = k + 1; j < n; ++j) {
                a[i * n + j] -= factor * a[k * n + j];
            }
        }
    }

    std::vector<double> inv(static_cast<size_t>(n) * n, 0.0);
    std::vector<double> col(n, 0.0);
    for (int rhs = 0; rhs < n; ++rhs) {
        for (int i = 0; i < n; ++i) {
            col[i] = (piv[i] == rhs) ? 1.0 : 0.0;
        }
        for (int i = 0; i < n; ++i) {
            double sum = col[i];
            for (int j = 0; j < i; ++j) {
                sum -= a[i * n + j] * col[j];
            }
            col[i] = sum;
        }
        for (int i = n - 1; i >= 0; --i) {
            double sum = col[i];
            for (int j = i + 1; j < n; ++j) {
                sum -= a[i * n + j] * col[j];
            }
            col[i] = sum / a[i * n + i];
        }
        for (int i = 0; i < n; ++i) {
            inv[i * n + rhs] = col[i];
        }
    }
    return inv;
}

// Dense Cholesky factorization K = L * L^T (lower triangular stored in-place)
bool cholesky_factorize(std::vector<double>& kmat, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = kmat[i * n + j];
            const double* row_i = &kmat[i * n];
            const double* row_j = &kmat[j * n];
            for (int p = 0; p < j; ++p) {
                sum -= row_i[p] * row_j[p];
            }
            if (i == j) {
                if (sum <= 1e-15) {
                    return false;
                }
                kmat[i * n + j] = std::sqrt(sum);
            } else {
                kmat[i * n + j] = sum / kmat[j * n + j];
            }
        }
        for (int j = i + 1; j < n; ++j) {
            kmat[i * n + j] = 0.0;
        }
    }
    return true;
}

void cholesky_solve(const std::vector<double>& lmat, int n, const std::vector<double>& rhs,
                    std::vector<double>& out) {
    // Forward substitution: L * y = rhs
    for (int i = 0; i < n; ++i) {
        double sum = rhs[i];
        const double* row_i = &lmat[i * n];
        for (int j = 0; j < i; ++j) {
            sum -= row_i[j] * out[j];
        }
        out[i] = sum / row_i[i];
    }
    // Backward substitution: L^T * x = y
    for (int i = n - 1; i >= 0; --i) {
        double sum = out[i];
        for (int j = i + 1; j < n; ++j) {
            sum -= lmat[j * n + i] * out[j];
        }
        out[i] = sum / lmat[i * n + i];
    }
}

struct Violation {
    double viol_mw;
    int m_idx;
    int mon_line;
    int out_line;
    int sign;
};

}  // namespace

// 1. Exact DC Power Flow PTDF, Sherman-Morrison LODF, and bridge-line detector
py::tuple compute_ptdf_lodf_cpp(
    int n_buses,
    py::array_t<int, py::array::c_style | py::array::forcecast> from_bus_arr,
    py::array_t<int, py::array::c_style | py::array::forcecast> to_bus_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> reactance_arr,
    int slack_bus) {

    const int n_lines = static_cast<int>(from_bus_arr.size());
    if (to_bus_arr.size() != n_lines || reactance_arr.size() != n_lines) {
        throw std::invalid_argument("from_bus, to_bus, and reactance must have equal length.");
    }
    if (n_buses < 2 || slack_bus < 0 || slack_bus >= n_buses) {
        throw std::invalid_argument("Invalid n_buses or slack_bus.");
    }

    const int* fb = from_bus_arr.data();
    const int* tb = to_bus_arr.data();
    const double* x_react = reactance_arr.data();

    const int n_red = n_buses - 1;
    std::vector<int> bus_to_red(n_buses, -1);
    int idx = 0;
    for (int b = 0; b < n_buses; ++b) {
        if (b != slack_bus) {
            bus_to_red[b] = idx++;
        }
    }

    std::vector<double> b_red(static_cast<size_t>(n_red) * n_red, 0.0);
    for (int l = 0; l < n_lines; ++l) {
        if (x_react[l] <= 0.0) {
            throw std::invalid_argument("Branch reactance must be strictly positive.");
        }
        const double b_val = 1.0 / x_react[l];
        const int u = bus_to_red[fb[l]];
        const int v = bus_to_red[tb[l]];
        if (u >= 0) {
            b_red[u * n_red + u] += b_val;
        }
        if (v >= 0) {
            b_red[v * n_red + v] += b_val;
        }
        if (u >= 0 && v >= 0) {
            b_red[u * n_red + v] -= b_val;
            b_red[v * n_red + u] -= b_val;
        }
    }

    const std::vector<double> x_red = invert_dense_matrix(b_red, n_red);

    // Pad reduced inverse X with zero row/col at slack_bus
    std::vector<double> x_full(static_cast<size_t>(n_buses) * n_buses, 0.0);
    for (int i = 0; i < n_buses; ++i) {
        const int ri = bus_to_red[i];
        if (ri < 0) continue;
        for (int j = 0; j < n_buses; ++j) {
            const int rj = bus_to_red[j];
            if (rj < 0) continue;
            x_full[i * n_buses + j] = x_red[ri * n_red + rj];
        }
    }

    py::array_t<double> ptdf_arr({n_lines, n_buses});
    double* ptdf = ptdf_arr.mutable_data();
    for (int l = 0; l < n_lines; ++l) {
        const double b_val = 1.0 / x_react[l];
        const int u = fb[l];
        const int v = tb[l];
        const double* row_u = &x_full[u * n_buses];
        const double* row_v = &x_full[v * n_buses];
        double* out_row = &ptdf[l * n_buses];
        for (int j = 0; j < n_buses; ++j) {
            out_row[j] = b_val * (row_u[j] - row_v[j]);
        }
    }

    py::array_t<double> lodf_arr({n_lines, n_lines});
    py::array_t<bool> bridge_arr({n_lines});
    double* lodf = lodf_arr.mutable_data();
    bool* is_bridge = bridge_arr.mutable_data();

    for (int k = 0; k < n_lines; ++k) {
        const int uk = fb[k];
        const int vk = tb[k];
        const double phi_kk = ptdf[k * n_buses + uk] - ptdf[k * n_buses + vk];
        const double denom = 1.0 - phi_kk;
        if (denom <= 1e-7) {
            is_bridge[k] = true;
            for (int l = 0; l < n_lines; ++l) {
                lodf[l * n_lines + k] = (l == k) ? -1.0 : 0.0;
            }
        } else {
            is_bridge[k] = false;
            const double inv_denom = 1.0 / denom;
            for (int l = 0; l < n_lines; ++l) {
                if (l == k) {
                    lodf[l * n_lines + k] = -1.0;
                } else {
                    const double phi_lk = ptdf[l * n_buses + uk] - ptdf[l * n_buses + vk];
                    lodf[l * n_lines + k] = phi_lk * inv_denom;
                }
            }
        }
    }

    return py::make_tuple(ptdf_arr, lodf_arr, bridge_arr);
}

// 2. High-speed cache-friendly N-1 contingency screener across M states and L lines
py::dict screen_n1_contingencies_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> flows_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> lodf_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> emerg_limits_arr,
    py::array_t<bool, py::array::c_style | py::array::forcecast> is_bridge_arr,
    double tol = 1e-4,
    int max_cuts = 256) {

    if (flows_arr.ndim() != 2 || lodf_arr.ndim() != 2) {
        throw std::invalid_argument("flows must be (M, L) and lodf must be (L, L).");
    }
    const int M = static_cast<int>(flows_arr.shape(0));
    const int L = static_cast<int>(flows_arr.shape(1));
    if (lodf_arr.shape(0) != L || lodf_arr.shape(1) != L ||
        emerg_limits_arr.size() != L || is_bridge_arr.size() != L) {
        throw std::invalid_argument("Shape mismatch in screen_n1_contingencies_cpp.");
    }

    const double* flows = flows_arr.data();
    const double* lodf = lodf_arr.data();
    const double* limits = emerg_limits_arr.data();
    const bool* is_bridge = is_bridge_arr.data();

    // Transpose LODF once so lodf_t[k * L + l] = lodf[l * L + k] for contiguous inner loop
    std::vector<double> lodf_t(static_cast<size_t>(L) * L);
    for (int l = 0; l < L; ++l) {
        for (int k = 0; k < L; ++k) {
            lodf_t[k * L + l] = lodf[l * L + k];
        }
    }

    std::vector<Violation> viols;
    viols.reserve(1024);
    double max_viol = 0.0;
    int64_t total_viols = 0;

    for (int m = 0; m < M; ++m) {
        const double* f_row = &flows[m * L];
        for (int k = 0; k < L; ++k) {
            if (is_bridge[k]) continue;
            const double fk = f_row[k];
            if (std::abs(fk) < 1e-9) continue;
            const double* lodf_k = &lodf_t[k * L];
            for (int l = 0; l < L; ++l) {
                if (l == k) continue;
                const double post = f_row[l] + lodf_k[l] * fk;
                const double abs_post = std::abs(post);
                const double v = abs_post - limits[l];
                if (v > tol) {
                    ++total_viols;
                    if (v > max_viol) {
                        max_viol = v;
                    }
                    viols.push_back({v, m, l, k, post >= 0.0 ? 1 : -1});
                }
            }
        }
    }

    int out_count = static_cast<int>(viols.size());
    if (max_cuts > 0 && out_count > max_cuts) {
        std::partial_sort(
            viols.begin(), viols.begin() + max_cuts, viols.end(),
            [](const Violation& a, const Violation& b) {
                if (a.viol_mw != b.viol_mw) return a.viol_mw > b.viol_mw;
                if (a.m_idx != b.m_idx) return a.m_idx < b.m_idx;
                if (a.mon_line != b.mon_line) return a.mon_line < b.mon_line;
                return a.out_line < b.out_line;
            });
        out_count = max_cuts;
    } else {
        std::sort(
            viols.begin(), viols.end(),
            [](const Violation& a, const Violation& b) {
                if (a.viol_mw != b.viol_mw) return a.viol_mw > b.viol_mw;
                if (a.m_idx != b.m_idx) return a.m_idx < b.m_idx;
                if (a.mon_line != b.mon_line) return a.mon_line < b.mon_line;
                return a.out_line < b.out_line;
            });
    }

    py::array_t<int> m_idx({out_count});
    py::array_t<int> mon_line({out_count});
    py::array_t<int> out_line({out_count});
    py::array_t<int> sign({out_count});
    py::array_t<double> viol_mw({out_count});

    int* p_m = m_idx.mutable_data();
    int* p_mon = mon_line.mutable_data();
    int* p_out = out_line.mutable_data();
    int* p_sgn = sign.mutable_data();
    double* p_v = viol_mw.mutable_data();

    for (int i = 0; i < out_count; ++i) {
        p_m[i] = viols[i].m_idx;
        p_mon[i] = viols[i].mon_line;
        p_out[i] = viols[i].out_line;
        p_sgn[i] = viols[i].sign;
        p_v[i] = viols[i].viol_mw;
    }

    py::dict result;
    result["m_idx"] = m_idx;
    result["mon_line"] = mon_line;
    result["out_line"] = out_line;
    result["sign"] = sign;
    result["violation_mw"] = viol_mw;
    result["total_violations"] = total_viols;
    result["max_violation_mw"] = max_viol;
    return result;
}

// 3. OSQP-style Over-Relaxed ADMM Solver for Convex Quadratic/Linear DC-OPF
//    min 0.5 x^T diag(q) x + c^T x   s.t.   l <= A x <= u
//    where A is provided in CSR format (data, indices, indptr) of shape (m, n).
py::dict solve_admm_qp_cpp(
    py::array_t<double, py::array::c_style | py::array::forcecast> q_diag_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> c_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> a_data_arr,
    py::array_t<int, py::array::c_style | py::array::forcecast> a_indices_arr,
    py::array_t<int, py::array::c_style | py::array::forcecast> a_indptr_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> l_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> u_arr,
    double rho = 0.5,
    double sigma = 1e-6,
    double alpha = 1.6,
    int max_iter = 4000,
    double eps_abs = 1e-5,
    double eps_rel = 1e-5,
    int check_interval = 25,
    double eq_rho_scale = 25.0,
    py::object x0_obj = py::none(),
    py::object z0_obj = py::none(),
    py::object y0_obj = py::none()) {

    const auto t_start = std::chrono::steady_clock::now();

    const int n = static_cast<int>(c_arr.size());
    const int m = static_cast<int>(l_arr.size());
    if (q_diag_arr.size() != n || u_arr.size() != m || a_indptr_arr.size() != m + 1) {
        throw std::invalid_argument("Dimension mismatch in solve_admm_qp_cpp.");
    }

    const double* q_diag = q_diag_arr.data();
    const double* c = c_arr.data();
    const double* a_data = a_data_arr.data();
    const int* a_indices = a_indices_arr.data();
    const int* a_indptr = a_indptr_arr.data();
    const double* l_bound = l_arr.data();
    const double* u_bound = u_arr.data();

    // Constraint-specific rho vector (higher weight on equality constraints l_i == u_i)
    std::vector<double> rho_vec(m, rho);
    std::vector<double> inv_rho_vec(m, 1.0 / rho);
    std::vector<uint8_t> is_eq(m, 0);
    for (int i = 0; i < m; ++i) {
        if (std::abs(u_bound[i] - l_bound[i]) <= 1e-12) {
            is_eq[i] = 1;
            rho_vec[i] = rho * eq_rho_scale;
            inv_rho_vec[i] = 1.0 / rho_vec[i];
        }
    }

    // Helper to build and factorize K = diag(q + sigma) + A^T diag(rho_vec) A
    std::vector<double> k_chol(static_cast<size_t>(n) * n, 0.0);
    auto factorize_k = [&]() {
        std::fill(k_chol.begin(), k_chol.end(), 0.0);
        for (int j = 0; j < n; ++j) {
            k_chol[j * n + j] = q_diag[j] + sigma;
        }
        for (int i = 0; i < m; ++i) {
            const double ri = rho_vec[i];
            const int start = a_indptr[i];
            const int end = a_indptr[i + 1];
            for (int p = start; p < end; ++p) {
                const int col_a = a_indices[p];
                const double val_a = a_data[p] * ri;
                for (int q = p; q < end; ++q) {
                    const int col_b = a_indices[q];
                    const double contrib = val_a * a_data[q];
                    if (col_a >= col_b) {
                        k_chol[col_a * n + col_b] += contrib;
                    } else {
                        k_chol[col_b * n + col_a] += contrib;
                    }
                }
            }
        }
        if (!cholesky_factorize(k_chol, n)) {
            throw std::runtime_error("Cholesky factorization failed in ADMM solver.");
        }
    };

    factorize_k();

    std::vector<double> x(n, 0.0);
    std::vector<double> z(m, 0.0);
    std::vector<double> y(m, 0.0);

    if (!x0_obj.is_none()) {
        auto arr = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(x0_obj);
        if (arr.size() == n) std::copy(arr.data(), arr.data() + n, x.begin());
    }
    if (!z0_obj.is_none()) {
        auto arr = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(z0_obj);
        if (arr.size() == m) std::copy(arr.data(), arr.data() + m, z.begin());
    }
    if (!y0_obj.is_none()) {
        auto arr = py::cast<py::array_t<double, py::array::c_style | py::array::forcecast>>(y0_obj);
        if (arr.size() == m) std::copy(arr.data(), arr.data() + m, y.begin());
    }

    std::vector<double> rhs(n, 0.0);
    std::vector<double> x_tilde(n, 0.0);
    std::vector<double> z_tilde(m, 0.0);
    std::vector<double> ax(m, 0.0);
    std::vector<double> aty(n, 0.0);
    std::vector<double> tmp_m(m, 0.0);

    bool converged = false;
    int iters_done = 0;
    double prim_res = std::numeric_limits<double>::infinity();
    double dual_res = std::numeric_limits<double>::infinity();
    double cur_rho = rho;
    int refactor_count = 1;

    for (int it = 1; it <= max_iter; ++it) {
        iters_done = it;

        // rhs = sigma * x - c + A^T (rho_vec * z - y)
        for (int j = 0; j < n; ++j) {
            rhs[j] = sigma * x[j] - c[j];
        }
        for (int i = 0; i < m; ++i) {
            const double w = rho_vec[i] * z[i] - y[i];
            const int start = a_indptr[i];
            const int end = a_indptr[i + 1];
            for (int p = start; p < end; ++p) {
                rhs[a_indices[p]] += a_data[p] * w;
            }
        }

        // Solve K * x_tilde = rhs
        cholesky_solve(k_chol, n, rhs, x_tilde);

        // z_tilde = A * x_tilde
        for (int i = 0; i < m; ++i) {
            double s = 0.0;
            const int start = a_indptr[i];
            const int end = a_indptr[i + 1];
            for (int p = start; p < end; ++p) {
                s += a_data[p] * x_tilde[a_indices[p]];
            }
            z_tilde[i] = s;
        }

        // Over-relaxed updates
        const double one_minus_alpha = 1.0 - alpha;
        for (int j = 0; j < n; ++j) {
            x[j] = alpha * x_tilde[j] + one_minus_alpha * x[j];
        }

        for (int i = 0; i < m; ++i) {
            const double z_hat = alpha * z_tilde[i] + one_minus_alpha * z[i];
            double z_new = z_hat + inv_rho_vec[i] * y[i];
            if (z_new < l_bound[i]) z_new = l_bound[i];
            if (z_new > u_bound[i]) z_new = u_bound[i];
            y[i] += rho_vec[i] * (z_hat - z_new);
            z[i] = z_new;
        }

        if (it % check_interval == 0 || it == max_iter) {
            // Exact primal residual: ||A x - z||_inf
            double max_ax = 0.0;
            double max_z = 0.0;
            prim_res = 0.0;
            for (int i = 0; i < m; ++i) {
                double s = 0.0;
                const int start = a_indptr[i];
                const int end = a_indptr[i + 1];
                for (int p = start; p < end; ++p) {
                    s += a_data[p] * x[a_indices[p]];
                }
                ax[i] = s;
                const double r = std::abs(s - z[i]);
                if (r > prim_res) prim_res = r;
                if (std::abs(s) > max_ax) max_ax = std::abs(s);
                if (std::abs(z[i]) > max_z) max_z = std::abs(z[i]);
            }

            // Exact dual residual: ||Q x + c + A^T y||_inf
            std::fill(aty.begin(), aty.end(), 0.0);
            for (int i = 0; i < m; ++i) {
                const double yi = y[i];
                const int start = a_indptr[i];
                const int end = a_indptr[i + 1];
                for (int p = start; p < end; ++p) {
                    aty[a_indices[p]] += a_data[p] * yi;
                }
            }
            dual_res = 0.0;
            double max_qx = 0.0;
            double max_c = 0.0;
            double max_aty = 0.0;
            for (int j = 0; j < n; ++j) {
                const double qxj = q_diag[j] * x[j];
                const double r = std::abs(qxj + c[j] + aty[j]);
                if (r > dual_res) dual_res = r;
                if (std::abs(qxj) > max_qx) max_qx = std::abs(qxj);
                if (std::abs(c[j]) > max_c) max_c = std::abs(c[j]);
                if (std::abs(aty[j]) > max_aty) max_aty = std::abs(aty[j]);
            }

            const double eps_p = eps_abs + eps_rel * std::max(max_ax, max_z);
            const double eps_d = eps_abs + eps_rel * std::max({max_qx, max_c, max_aty});

            if (prim_res <= eps_p && dual_res <= eps_d) {
                converged = true;
                break;
            }

            // Adaptive rho update (OSQP heuristic, bounded to avoid thrashing)
            if (it % (check_interval * 8) == 0 && it < max_iter - check_interval) {
                const double p_norm = prim_res / (std::max(max_ax, max_z) + 1e-12);
                const double d_norm = dual_res / (std::max({max_qx, max_c, max_aty}) + 1e-12);
                if (p_norm > 1e-12 && d_norm > 1e-12) {
                    double ratio = std::sqrt(p_norm / d_norm);
                    if (ratio > 2.5 || ratio < 0.4) {
                        double new_rho = std::clamp(cur_rho * ratio, 1e-4, 1e4);
                        if (std::abs(new_rho - cur_rho) / cur_rho > 0.25) {
                            cur_rho = new_rho;
                            for (int i = 0; i < m; ++i) {
                                rho_vec[i] = is_eq[i] ? (cur_rho * eq_rho_scale) : cur_rho;
                                inv_rho_vec[i] = 1.0 / rho_vec[i];
                            }
                            factorize_k();
                            ++refactor_count;
                        }
                    }
                }
            }
        }
    }

    double obj = 0.0;
    for (int j = 0; j < n; ++j) {
        obj += 0.5 * q_diag[j] * x[j] * x[j] + c[j] * x[j];
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();

    py::array_t<double> x_out({n});
    py::array_t<double> z_out({m});
    py::array_t<double> y_out({m});
    std::copy(x.begin(), x.end(), x_out.mutable_data());
    std::copy(z.begin(), z.end(), z_out.mutable_data());
    std::copy(y.begin(), y.end(), y_out.mutable_data());

    py::dict res;
    res["x"] = x_out;
    res["z"] = z_out;
    res["y"] = y_out;
    res["objective"] = obj;
    res["converged"] = converged;
    res["iterations"] = iters_done;
    res["prim_res"] = prim_res;
    res["dual_res"] = dual_res;
    res["elapsed_ms"] = elapsed_ms;
    res["refactorizations"] = refactor_count;
    return res;
}

PYBIND11_MODULE(_grid_core, m) {
    m.doc() = "C++17 accelerated PTDF/LODF builder, N-1 contingency screener, and ADMM DC-OPF solver";
    m.def("compute_ptdf_lodf_cpp", &compute_ptdf_lodf_cpp,
          py::arg("n_buses"), py::arg("from_bus"), py::arg("to_bus"),
          py::arg("reactance"), py::arg("slack_bus") = 0);
    m.def("screen_n1_contingencies_cpp", &screen_n1_contingencies_cpp,
          py::arg("flows"), py::arg("lodf"), py::arg("emerg_limits"),
          py::arg("is_bridge"), py::arg("tol") = 1e-4, py::arg("max_cuts") = 256);
    m.def("solve_admm_qp_cpp", &solve_admm_qp_cpp,
          py::arg("q_diag"), py::arg("c"), py::arg("a_data"),
          py::arg("a_indices"), py::arg("a_indptr"), py::arg("l"), py::arg("u"),
          py::arg("rho") = 0.5, py::arg("sigma") = 1e-6, py::arg("alpha") = 1.6,
          py::arg("max_iter") = 4000, py::arg("eps_abs") = 1e-5, py::arg("eps_rel") = 1e-5,
          py::arg("check_interval") = 25, py::arg("eq_rho_scale") = 25.0,
          py::arg("x0") = py::none(), py::arg("z0") = py::none(), py::arg("y0") = py::none());
}
