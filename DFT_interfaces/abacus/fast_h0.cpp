// Copyright (c) 2021-2026 HamGNN Team
// SPDX-License-Identifier: GPL-3.0-only

// Native scalar ABACUS 3.11 HContainer bodies. Python validates the headers,
// orbital basis and geometry before passing the two memory maps here.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace py = pybind11;
namespace {
template <class T> using Array = py::array_t<T, py::array::c_style>;
using Bytes = Array<uint8_t>;
using Shift = std::array<int, 3>;
using Pair = std::pair<int, int>;
using Index = py::ssize_t;
using Graph = std::map<Shift, std::map<Pair, Index>>;

void require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}

bool space(char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
bool digit(char c) { return unsigned(c - '0') < 10; }

struct Cursor {
    const char *p, *end;

    void skip() { while (p < end && space(*p)) ++p; }
    void done() {
        skip();
        require(p == end, "unexpected trailing CSR data");
    }
    void line_end() {
        while (p < end && (*p == ' ' || *p == '\t')) ++p;
        require(p == end || *p == '\n' || *p == '\r', "expected end of CSR line");
        skip();
    }
    void label(std::string_view name) {
        require(std::string_view(p, end - p).substr(0, name.size()) == name,
                "expected standard ABACUS 3.11 CSR label");
        p += name.size();
        line_end();
    }
    Cursor before_label() {
        auto q = static_cast<const char*>(std::memchr(p, '#', end - p));
        require(q, "missing next CSR label");
        const char* last = q;
        while (last > p && (last[-1] == ' ' || last[-1] == '\t')) --last;
        require(last == p || last[-1] == '\n' || last[-1] == '\r', "misplaced CSR label");
        Cursor payload{p, q};
        p = q;
        return payload;
    }
    int integer() {
        skip();
        if (p < end && *p == '+') {
            ++p;
            require(p < end && digit(*p), "invalid signed CSR integer");
        }
        int value = 0;
        auto result = std::from_chars(p, end, value);
        require(result.ec == std::errc() && (result.ptr == end || space(*result.ptr)),
                "invalid or truncated CSR integer");
        p = result.ptr;
        return value;
    }
    int column(int previous, int nao) {
        int j = integer();
        require(j > previous && j < nao, "out-of-range, duplicate or unsorted CSR columns");
        return j;
    }
    double real() {
        skip();
        const bool negative = p < end && *p == '-';
        const char* t = p + negative;
        // H0Lite's %.8e output has an exactly representable significand and
        // decimal divisor in binary64. One division gives the rounded double.
        if (end - t >= 15 && digit(t[0]) && t[1] == '.' && t[10] == 'e' &&
            (t[11] == '-' || t[11] == '+') && digit(t[12]) && digit(t[13]) && space(t[14])) {
            int m = t[0] - '0';
            for (int j = 2; j < 10; ++j) {
                require(digit(t[j]), "invalid CSR significand");
                m = 10 * m + (t[j] - '0');
            }
            int exponent = 10 * (t[12] - '0') + (t[13] - '0');
            int e = 8 + (t[11] == '-' ? exponent : -exponent);
            static constexpr double powers[] = {
                1., 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
                1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};
            if (e >= 0 && e <= 22) {
                p = t + 14;
                return (negative ? -double(m) : double(m)) / powers[e];
            }
        }
        // GCC 10 lacks floating-point from_chars. Bound strtod to one token
        // and exclude non-decimal syntax (e.g. C hexadecimal floats).
        const char* start = p;
        while (p < end && !space(*p)) {
            char c = *p++;
            require(digit(c) || c == '+' || c == '-' || c == '.' || c == 'e' || c == 'E',
                    "expected finite, real decimal CSR values");
        }
        require(start < p, "truncated CSR values");
        std::string token(start, p);
        char* tail = nullptr;
        double v = std::strtod(token.c_str(), &tail);
        require(tail == token.c_str() + token.size() && std::isfinite(v), "invalid CSR number");
        return v;
    }
};

struct Record {
    Shift r;
    bool h0;
    Cursor values, columns;
    std::vector<int> rows;
    std::vector<int> h_columns;
    std::vector<Pair> pairs;
};

void index_file(const Bytes& file, int count, int nao, bool h0, std::vector<Record>& records) {
    require(file.ndim() == 1 && file.size() > 0 && count > 0, "expected nonempty CSR body");
    auto base = reinterpret_cast<const char*>(file.data());
    Cursor c{base, base + file.size()};
    std::set<Shift> shifts;
    c.skip();
    for (int k = 0; k < count; ++k) {
        auto& a = records.emplace_back();
        a.h0 = h0;
        const char* begin = c.p;
        for (int& x : a.r) {
            x = c.integer();
            require(x != INT32_MIN, "CSR translation cannot be inverted");
        }
        require(shifts.insert(a.r).second, "duplicate CSR translation");
        int nnz = c.integer();
        require(std::find_if(begin, c.p, [](char ch) { return ch == '\n' || ch == '\r'; }) == c.p,
                "expected one CSR translation header per line");
        require(nnz >= 0 && nnz <= int64_t(nao) * nao, "invalid CSR nnz");
        c.line_end();
        c.label("# CSR values");
        a.values = c.before_label();
        c.label("# CSR column indices");
        a.columns = c.before_label();
        c.label("# CSR row pointers");
        require(nnz <= a.columns.end - a.columns.p && nnz <= a.values.end - a.values.p,
                "truncated CSR payload");
        a.rows.resize(Index(nao) + 1);
        for (int& x : a.rows) x = c.integer();
        require(a.rows.front() == 0 && a.rows.back() == nnz &&
                std::is_sorted(a.rows.begin(), a.rows.end()), "invalid CSR row pointers");
        c.line_end();
    }
    c.done();
    require(shifts.count({0, 0, 0}), "missing CSR translation R=0");
}

// Each worker owns a translation, including all writes to its output blocks.
template <class Fn>
void parallel(std::vector<Record*> tasks, int threads, Fn fn) {
    py::gil_scoped_release release;  // Workers touch only native buffers.
    std::sort(tasks.begin(), tasks.end(), [](auto a, auto b) {
        return a->rows.back() > b->rows.back();
    });
    threads = std::min<size_t>(threads, tasks.size());
    std::atomic<size_t> next{0};
    std::vector<std::exception_ptr> errors(threads);
    auto worker = [&](int id) {
        try {
            for (;;) {
                auto i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                fn(*tasks[i]);
            }
        } catch (...) { errors[id] = std::current_exception(); }
    };
    std::vector<std::thread> pool;
    try {
        for (int k = 1; k < threads; ++k) pool.emplace_back(worker, k);
    } catch (...) {
        for (auto& t : pool) t.join();
        throw;
    }
    worker(0);
    for (auto& t : pool) t.join();
    for (auto& e : errors) if (e) std::rethrow_exception(e);
}

py::tuple read_pair(const Bytes& h, const Bytes& s, int nh, int ns,
                    const Array<int>& counts, const Array<int>& slots, const Array<int>& extra,
                    int pad, float ry2ha, int threads) {
    require(threads > 0 && ry2ha > 0 && std::isfinite(ry2ha), "invalid thread count or Ry to Ha scale");
    if (auto limit = std::thread::hardware_concurrency()) threads = std::min<unsigned>(threads, limit);
    require(counts.ndim() == 1 && counts.size() > 0 && counts.size() <= INT32_MAX,
            "expected one orbital count per atom");
    require(slots.ndim() == 1 && slots.size() > 0 && slots.size() <= INT32_MAX, "invalid AO slots");
    require(extra.ndim() == 2 && extra.shape(1) == 5, "expected (i,j,Rx,Ry,Rz) geometry");
    const int nat = counts.size(), nao = slots.size();
    const int* slot = slots.data();
    std::vector<int> atom(nao);
    int k = 0;
    for (int i = 0; i < nat; ++i) {
        int n = counts.data()[i];
        require(n > 0 && n <= pad && n <= nao - k, "invalid orbital count");
        for (int j = 0; j < n; ++j, ++k) {
            require(slot[k] >= 0 && slot[k] < pad && (!j || slot[k - 1] < slot[k]),
                    "AO slots must be in range and strictly increasing per atom");
            atom[k] = i;
        }
    }
    require(k == nao, "orbital counts do not match AO slots");

    std::vector<Record> records;
    index_file(h, nh, nao, true, records);
    index_file(s, ns, nao, false, records);
    std::vector<Record*> tasks;
    for (auto& a : records) if (a.h0) tasks.push_back(&a);
    // H0 storage determines the native edges, including explicitly stored zeros.
    // A per-worker stamp array avoids a dense (R, atom, atom) occupancy table.
    parallel(tasks, threads, [&](Record& a) {
        std::vector<int> seen(nat, -1);
        a.h_columns.resize(a.rows.back());
        for (int i = 0; i < nao; ++i) {
            int prev = -1;
            for (int e = a.rows[i]; e < a.rows[i + 1]; ++e) {
                int j = a.columns.column(prev, nao);
                prev = a.h_columns[e] = j;
                if (seen[atom[j]] != atom[i]) {
                    seen[atom[j]] = atom[i];
                    a.pairs.emplace_back(atom[i], atom[j]);
                }
            }
        }
        a.columns.done();
        std::sort(a.pairs.begin(), a.pairs.end());
    });

    // Assign indices in reference order: onsite, H0 record then pair order,
    // and finally the sorted geometry difference supplied by Python.
    Graph graph;
    Index n = 0;
    auto insert = [&](Shift r, Pair pair) {
        if (graph[r].emplace(pair, n).second) ++n;
    };
    for (int i = 0; i < nat; ++i) insert({}, {i, i});
    for (auto a : tasks) for (auto pair : a->pairs) insert(a->r, pair);
    const Index native = n - nat;
    for (Index i = 0; i < extra.shape(0); ++i) {
        const int* q = extra.data() + 5 * i;
        require(q[0] >= 0 && q[0] < nat && q[1] >= 0 && q[1] < nat, "invalid geometry pair");
        Shift r{q[2], q[3], q[4]};
        for (int x : r) require(x != INT32_MIN, "geometry translation cannot be inverted");
        require(q[0] != q[1] || r != Shift{}, "unexpected onsite geometry edge");
        require(!i || !std::lexicographical_compare(q, q + 5, q - 5, q), "unsorted geometry edges");
        insert(r, {q[0], q[1]});
    }
    const Index ne = n - nat, width = Index(pad) * pad;
    require(width <= std::numeric_limits<Index>::max() / n / Index(sizeof(float)),
            "padded graph exceeds array size limit");
    Array<int64_t> ei({Index(2), ne}), shift({ne, Index(3)}), inv(ne);
    for (const auto& [r, pairs] : graph) {
        auto reverse = graph.find({-r[0], -r[1], -r[2]});
        require(reverse != graph.end(), "missing inverse translation");
        for (const auto& [pair, index] : pairs) {
            if (index < nat) continue;
            Index e = index - nat;
            auto back = reverse->second.find({pair.second, pair.first});
            require(back != reverse->second.end() && (e < native) == (back->second - nat < native),
                    "missing inverse edge in H0 or added geometry");
            ei.mutable_data()[e] = pair.first;
            ei.mutable_data()[ne + e] = pair.second;
            std::copy(r.begin(), r.end(), shift.mutable_data() + 3 * e);
            inv.mutable_data()[e] = back->second - nat;
        }
    }

    Array<float> ho({n, width}), so({n, width});
    float *hout = ho.mutable_data(), *sout = so.mutable_data();
    std::fill_n(hout, n * width, 0.f);
    std::fill_n(sout, n * width, 0.f);
    for (auto& a : records) if (!a.h0) tasks.push_back(&a);
    parallel(tasks, threads, [&](Record& a) {
        const auto block = graph.find(a.r);
        const Graph::mapped_type empty;
        const auto& pairs = block == graph.end() ? empty : block->second;
        auto next = pairs.begin();
        // Each destination is valid only for the source atom that set it.
        std::vector<std::pair<int, Index>> target(nat, {-1, 0});
        auto out = a.h0 ? hout : sout;
        const float scale = a.h0 ? ry2ha : 1.f;
        for (int i = 0; i < nao; ++i) {
            while (next != pairs.end() && next->first.first == atom[i]) {
                target[next->first.second] = {atom[i], next->second * width};
                ++next;
            }
            int prev = -1;
            for (int e = a.rows[i]; e < a.rows[i + 1]; ++e) {
                int j = a.h0 ? a.h_columns[e] : a.columns.column(prev, nao);
                prev = j;
                // Match SciPy's float32 CSR before scaling and addition to zero.
                float value = float(a.values.real()) * scale;
                require(std::isfinite(value), "non-finite float32 graph value");
                auto [source, offset] = target[atom[j]];
                if (source == atom[i]) out[offset + Index(slot[i]) * pad + slot[j]] += value;
            }
        }
        a.values.done();
        a.columns.done();
    });
    return py::make_tuple(ei, shift, inv, ho, so, native);
}
}  // namespace

PYBIND11_MODULE(_fast_h0, m) {
    m.def("read_pair", &read_pair, "Pack scalar ABACUS 3.11 H0/S0 CSR bodies into a padded graph.",
          py::arg("h_bytes").noconvert(), py::arg("s_bytes").noconvert(), py::arg("nh"),
          py::arg("ns"), py::arg("counts").noconvert(), py::arg("slots").noconvert(),
          py::arg("extra").noconvert(), py::arg("nao_max"), py::arg("ry2ha"), py::arg("threads"));
}
