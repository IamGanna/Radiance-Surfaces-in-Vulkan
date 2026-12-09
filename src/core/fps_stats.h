#pragma once
// CPU frame times for the FPS readout and graph in the UI.
// A frame time is the wall-clock time between two consecutive calls to `add`, so it includes
// the vsync wait when vsync is on: it is what the user sees, not the GPU work (the per-pass GPU
// timestamps above it in the UI show that).
//
// Two summaries:
// - recent: the last WINDOW_S seconds (whatever the frame rate), also what the graph shows.
// - since reset: every frame since the last `reset`, except the first WARMUP_S seconds, whose
//   hitches (swapchain rebuild, first use of a pipeline) would otherwise pin the minimum.
//   It keeps no per-frame list, only a histogram, so it can run for hours at any frame rate.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

class FpsStats {
 public:
  static constexpr double WINDOW_S = 5.0;
  static constexpr double WARMUP_S = 0.5;
  static constexpr double REFRESH_S = 0.1;  // summaries are recomputed at most this often

  struct Summary {
    size_t frames = 0;
    double seconds = 0.0;  // time the frames cover
    double avgFps = 0.0;   // frames / seconds, not the mean of per-frame FPS
    double minFps = 0.0;   // slowest frame
    double maxFps = 0.0;   // fastest frame
    double low1Fps = 0.0;  // "1% low": FPS over the slowest 1% of frames (at least one frame)
    double avgMs = 0.0;
  };

  // Call once per frame with the current time in seconds. The first call only starts the clock.
  void add(double now) {
    now_ = now;
    if (resetAt_ < 0.0) resetAt_ = now;
    if (last_ >= 0.0) {
      const float ms = static_cast<float>((now - last_) * 1000.0);
      ring_[next_] = ms;
      next_ = (next_ + 1) % RING;
      ringCount_ = std::min(ringCount_ + 1, RING);
      if (now - resetAt_ >= WARMUP_S) addToSession(ms);
    }
    last_ = now;
  }

  // Forget every frame, e.g. after switching path or render size, so the numbers describe only
  // the new setting. The warm-up starts again.
  void reset() {
    ringCount_ = 0;
    next_ = 0;
    count_ = 0;
    totalMs_ = 0.0;
    minMs_ = maxMs_ = 0.f;
    hist_.fill(0);
    slow_.clear();
    resetAt_ = last_ >= 0.0 ? last_ : -1.0;
    computedAt_ = -1.0;
  }

  // Forget the previous frame's time, so the gap until the next `add` (a pause) is not a frame.
  void stopClock() { last_ = -1.0; }

  // Seconds of warm-up left before "since reset" starts counting (0 once it has started).
  double warmupLeft() const {
    return resetAt_ < 0.0 ? WARMUP_S : std::max(0.0, WARMUP_S - (now_ - resetAt_));
  }

  const Summary& recent() { refresh(); return recent_; }
  const Summary& sinceReset() { refresh(); return session_; }

  // The recent window's frame times (ms), oldest first, squeezed into at most `buckets` values
  // for a graph that many pixels wide. Each bucket keeps its slowest frame so spikes stay visible.
  void plot(std::vector<float>& out, size_t buckets) const {
    out.clear();
    const size_t n = windowFrames();
    if (n == 0 || buckets == 0) return;
    const size_t first = (next_ + RING - n) % RING;
    auto at = [&](size_t i) { return ring_[(first + i) % RING]; };
    if (n <= buckets) {
      for (size_t i = 0; i < n; ++i) out.push_back(at(i));
      return;
    }
    for (size_t b = 0; b < buckets; ++b) {
      const size_t lo = b * n / buckets, hi = std::max(lo + 1, (b + 1) * n / buckets);
      float m = 0.f;
      for (size_t i = lo; i < hi; ++i) m = std::max(m, at(i));
      out.push_back(m);
    }
  }

 private:
  // Enough for WINDOW_S seconds at about 6500 FPS; above that the window gets shorter.
  static constexpr size_t RING = size_t(1) << 15;
  // Histogram of the "since reset" frame times: BIN_MS wide bins up to HIST_MS. Slower frames
  // are kept one by one in slow_ (they are rare, and they are the ones the 1% low needs).
  static constexpr double BIN_MS = 0.01;
  static constexpr double HIST_MS = 100.0;
  static constexpr size_t BINS = static_cast<size_t>(HIST_MS / BIN_MS);

  static double fps(double ms) { return ms > 0.0 ? 1000.0 / ms : 0.0; }

  void addToSession(float ms) {
    minMs_ = count_ == 0 ? ms : std::min(minMs_, ms);
    maxMs_ = count_ == 0 ? ms : std::max(maxMs_, ms);
    ++count_;
    totalMs_ += ms;
    if (ms < HIST_MS)
      ++hist_[std::min(BINS - 1, static_cast<size_t>(ms / BIN_MS))];
    else
      slow_.push_back(ms);
  }

  // Frames in the last WINDOW_S seconds, counted back from the newest.
  size_t windowFrames() const {
    double total = 0.0;
    size_t n = 0;
    while (n < ringCount_ && total < WINDOW_S * 1000.0) {
      total += ring_[(next_ + RING - 1 - n) % RING];
      ++n;
    }
    return n;
  }

  void refresh() {
    if (computedAt_ >= 0.0 && now_ - computedAt_ < REFRESH_S) return;
    computedAt_ = now_;

    // recent: exact, from the ring
    recent_ = {};
    const size_t n = windowFrames();
    if (n > 0) {
      sorted_.resize(n);
      for (size_t i = 0; i < n; ++i) sorted_[i] = ring_[(next_ + RING - 1 - i) % RING];
      std::sort(sorted_.begin(), sorted_.end(), std::greater<float>());  // slowest first
      double total = 0.0;
      for (float v : sorted_) total += v;
      const size_t worst = std::max<size_t>(1, n / 100);
      double worstTotal = 0.0;
      for (size_t i = 0; i < worst; ++i) worstTotal += sorted_[i];
      recent_ = summary(n, total, sorted_.back(), sorted_.front(), worstTotal / worst);
    }

    // since reset: min, max and avg exact; the 1% low from the slow list, then the histogram
    // (bin centres, so within BIN_MS / 2 per frame)
    session_ = {};
    if (count_ > 0) {
      const size_t worst = std::max<size_t>(1, count_ / 100);
      std::sort(slow_.begin(), slow_.end(), std::greater<float>());
      double worstTotal = 0.0;
      size_t taken = 0;
      for (size_t i = 0; i < slow_.size() && taken < worst; ++i, ++taken) worstTotal += slow_[i];
      for (size_t b = BINS; b-- > 0 && taken < worst;) {
        const size_t k = std::min<size_t>(hist_[b], worst - taken);
        worstTotal += static_cast<double>(k) * (static_cast<double>(b) + 0.5) * BIN_MS;
        taken += k;
      }
      session_ = summary(count_, totalMs_, minMs_, maxMs_, worstTotal / worst);
    }
  }

  static Summary summary(size_t n, double totalMs, double minMs, double maxMs, double worstMs) {
    Summary s;
    s.frames = n;
    s.seconds = totalMs / 1000.0;
    s.avgMs = totalMs / static_cast<double>(n);
    s.avgFps = fps(s.avgMs);
    s.minFps = fps(maxMs);
    s.maxFps = fps(minMs);
    s.low1Fps = fps(worstMs);
    return s;
  }

  // recent
  std::array<float, RING> ring_{};
  size_t next_ = 0;       // slot the next frame goes in
  size_t ringCount_ = 0;  // filled slots

  // since reset
  size_t count_ = 0;
  double totalMs_ = 0.0;
  float minMs_ = 0.f, maxMs_ = 0.f;
  std::array<uint32_t, BINS> hist_{};
  std::vector<float> slow_;

  double last_ = -1.0;     // time of the previous frame, -1 = clock stopped
  double now_ = 0.0;       // time of the newest frame
  double resetAt_ = -1.0;  // warm-up start
  double computedAt_ = -1.0;
  Summary recent_, session_;
  std::vector<float> sorted_;
};
