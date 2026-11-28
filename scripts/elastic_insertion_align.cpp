// Earliest legal finish for every pair of ordered program prefixes.
// A returned path uses 1 for the left operation, 2 for the right, 3 for both.
#include <algorithm>
#include <cstdint>
#include <vector>

using Time = std::int64_t;
struct Op {
    Time kind, width, heads, body, release, latest;
};
static_assert(sizeof(Op) == 6 * sizeof(Time));

extern "C" int align_native(const Op* a, int n, const Op* b, int m, const Time* core,
                            const Time* head, int quantum, int mode, int discount, std::uint8_t* output) {
    constexpr Time inf = Time{1} << 61;
    const int stride = m + 1;
    std::vector<Time> clock((n + 1) * stride, inf);
    std::vector<std::uint8_t> parent(clock.size());
    clock[0] = 0;
    auto enter = [&](int index, Time t, Time due, std::uint8_t kind) {
        if (t <= due && t < clock[index]) {
            clock[index] = t;
            parent[index] = kind;
        }
    };
    for (int i = 0; i <= n; ++i) {
        const Time refund = i < n && a[i].kind == 1 ? a[i].body * discount / 1000000 : 0;
        for (int j = 0; j <= m; ++j) {
            const int cell = i * stride + j;
            const Time now = clock[cell];
            if (now == inf) continue;
            if (i < n) enter(cell + stride, std::max(now, a[i].release) + a[i].body - refund + head[a[i].heads],
                             a[i].latest, 1);
            if (j < m) enter(cell + 1, std::max(now, b[j].release) + b[j].body + head[b[j].heads],
                             b[j].latest, 2);
            if (!mode || i == n || j == m) continue;
            const Op& x = a[i];
            const Op& y = b[j];
            if (!x.kind || !y.kind || x.width + y.width > 64 || x.heads + y.heads > 64) continue;
            Time body;
            if (x.kind == 1 && y.kind == 1) body = std::max(y.body, quantum * core[x.width + y.width] - refund);
            else if (mode == 2 && quantum == 1 && x.kind != y.kind) body = std::max(x.body-refund, y.body);
            else continue;
            enter(cell + stride + 1, std::max({now, x.release, y.release}) + body + head[x.heads + y.heads],
                  std::min(x.latest, y.latest), 3);
        }
    }
    if (clock.back() == inf) return 0;
    int i = n, j = m, count = 0;
    while (i || j) {
        const int action = parent[i * stride + j];
        output[count++] = action;
        if (action & 1) --i;
        if (action & 2) --j;
    }
    std::reverse(output, output + count);
    return count;
}

// Exact ordered-prefix interleavings for three requests/programs. Only the
// middle program buys drafts. The small third program is a real two-token request.
extern "C" int align_three(const Op* a, int n, const Op* b, int m, const Op* c, int l,
                           const Time* core, const Time* head, int mode, std::uint8_t* output) {
    constexpr Time inf = Time{1} << 61;
    const int strides[] = {(m + 1) * (l + 1), l + 1, 1};
    std::vector<Time> times((n + 1) * strides[0], inf);
    std::vector<std::uint8_t> parents(times.size());
    times[0] = 0;
    for (int i = 0; i <= n; ++i) for (int j = 0; j <= m; ++j) for (int k = 0; k <= l; ++k) {
        const int ix = i * strides[0] + j * strides[1] + k;
        if (times[ix] == inf) continue;
        const Op* ops[] = {i < n ? a+i : nullptr, j < m ? b+j : nullptr, k < l ? c+k : nullptr};
        for (int mask = 1; mask < 8; ++mask) {
            const bool joined = (mask & (mask-1)) != 0;
            if (joined && !mode) continue;
            Time start = times[ix], due = inf, target_width = 0, heads = 0, rows = 0, draft = 0, prefill = 0;
            int dest = ix;
            bool allowed = true;
            for (int t = 0; t < 3; ++t) {
                if (!(mask & (1 << t))) continue;
                const Op* op = ops[t];
                if (!op || (joined && !op->kind)) { allowed = false; break; }
                start = std::max(start, op->release);
                due = std::min(due, op->latest);
                heads += op->heads;
                rows += op->width;
                if (op->kind == 1) target_width += op->width;
                else if (op->kind == 2) draft = op->body;
                else prefill = op->body;
                dest += strides[t];
            }
            if (!allowed || rows > 64 || heads > 64 || (target_width && draft && mode < 2)) continue;
            const Time finish = start + prefill + std::max(core[target_width], draft) + head[heads];
            if (finish <= due && finish < times[dest]) { times[dest] = finish; parents[dest] = mask; }
        }
    }
    if (times.back() == inf) return 0;
    int ix = static_cast<int>(times.size())-1, length = 0;
    while (ix) {
        const int mask = parents[ix];
        output[length++] = mask;
        for (int t = 0; t < 3; ++t) if (mask & (1 << t)) ix -= strides[t];
    }
    std::reverse(output, output + length);
    return length;
}
