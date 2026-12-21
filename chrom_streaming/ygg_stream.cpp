// Per-base bits of the timed int8 kernel over a long stream, with the state carried and optional resets.
//
//   ygg_stream bits model.bin x.u8 reset.u8 out.f32   out[t] = -log2 p(x[t] | state after x[..t-1]), NaN at t = 0
//   ygg_stream time ...                                 same as `cpu/ygg time` (Section J latency)
//
// x.u8 holds tokens 0..V-1 (hg38: ACGT = 0..3, N = 4) and reset.u8 one byte per token: a nonzero reset[t] zeroes
// every layer's state before x[t] is consumed, so x[t] is still predicted from the old state and x[t+1] from x[t]
// alone. This is the windowed protocol of the paper: tasks.text.windows resets before the first input of every
// window, and that token is scored as the last target of the window before it.
//
// The kernel itself is cpu/ygg.cpp, included unchanged, so the bits and the time come from the code the paper times.
#define main ygg_main
#include "../cpu/ygg.cpp"
#undef main

static std::vector<uint8_t> read_u8_all(const char *path) {
    FILE *f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END); const size_t n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v(n);
    if (fread(v.data(), 1, n, f) != n) die("%s: short read", path);
    fclose(f); return v;
}

static int cmd_bits(char **argv) {  // argv = model x reset out
    const Model m = load(argv[0]);
    const StepFn fn = dispatch_state(m);
    State st = make_state(m);
    const std::vector<uint8_t> x = read_u8_all(argv[1]), rs = read_u8_all(argv[2]);
    if (rs.size() != x.size()) die("reset mask has %zu bytes, tokens %zu", rs.size(), x.size());
    for (auto v : x) if (v >= m.vocab) die("token %d out of range [0, %d)", v, m.vocab);
    const size_t n = x.size(); const int V = m.vocab;
    std::vector<float> out(n);
    out[0] = NAN;
    double nll = 0; const double t0 = now();
    for (size_t t = 0; t < n; t++) {
        if (t > 0) {  // score x[t] from the state after x[..t-1], in double as `ygg score` does
            double mx = -1e300; for (int c = 0; c < V; c++) mx = st.lg[c] > mx ? st.lg[c] : mx;
            double se = 0; for (int c = 0; c < V; c++) se += exp((double)st.lg[c] - mx);
            const double b = (log(se) + mx - (double)st.lg[x[t]]) / log(2.0);
            out[t] = (float)b; nll += b;
        }
        if (rs[t]) reset(m, st);
        fn(m, st, x[t]);
    }
    const double secs = now() - t0;
    FILE *o = fopen(argv[3], "wb");
    if (!o || fwrite(out.data(), 4, n, o) != n) { perror(argv[3]); return 1; }
    fclose(o);
    printf("{\"tokens\": %zu, \"bits_per_token\": %.6f, \"seconds\": %.3f, \"us_per_token\": %.4f, \"cpu\": %d}\n",
           n, nll / (double)(n - 1), secs, secs * 1e6 / n, sched_getcpu());
    return 0;
}

int main(int argc, char **argv) {
    if (argc == 6 && !strcmp(argv[1], "bits")) return cmd_bits(argv + 2);
    if (argc >= 2 && strcmp(argv[1], "bits")) return ygg_main(argc, argv);
    fputs("usage: ygg_stream bits model.bin x.u8 reset.u8 out.f32\n       ygg_stream time model.bin x.i32 [--seg S] "
          "[--warm K]\n", stderr);
    return 1;
}
