#pragma once
#include "evaluation_policy.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib>

namespace bb::searching {

  class AspirationWindow {
    static constexpr int kMinAspirationDepth = 5;
    static constexpr int kMaxIncrementalAttempts = 3;
    static constexpr int32_t kMateImplicationThreshold = 23'000;

    int32_t alpha_ = evaluation::kCheckmateLossScore;
    int32_t beta_ = evaluation::kCheckmateWinScore;
    const int32_t window_;
    const int32_t divisor_;
    int attempt_ = 0;

  public:
    AspirationWindow(int depth, int32_t score, int32_t aspirationWindow, int32_t divisor) noexcept
      : window_(aspirationWindow), divisor_(divisor) {
      assert(aspirationWindow > 0);
      assert(divisor > 0);
      if (depth < kMinAspirationDepth) {
        return;
      }

      const int32_t delta = std::max(window_, std::abs(score) / divisor_);
      if (score >= kMateImplicationThreshold) {
        alpha_ = score - delta;
      } else if (score <= -kMateImplicationThreshold) {
        beta_ = score + delta;
      } else {
        alpha_ = score - delta;
        beta_ = score + delta;
      }
    }

    [[nodiscard]] constexpr int32_t alpha() const noexcept { return alpha_; }
    [[nodiscard]] constexpr int32_t beta() const noexcept { return beta_; }

    bool expand(int32_t score) noexcept {
      if ((score > alpha_ && score < beta_) ||
          score >= evaluation::kCheckmateWinScore ||
          score <= evaluation::kCheckmateLossScore) {
        return false;
      }

      // Extend and cap to mating score if expand too many times or close enough.
      if (++attempt_ >= kMaxIncrementalAttempts || std::abs(score) >= kMateImplicationThreshold) {
        if (score >= beta_) {
          beta_ = evaluation::kCheckmateWinScore;
        } else {
          alpha_ = evaluation::kCheckmateLossScore;
        }
        return true;
      }

      // Expand the window proportionally to the fail-soft score magnitude.
      const int32_t scale = 1 << attempt_;
      const int32_t delta = std::max(window_ * scale, (std::abs(score) * scale) / divisor_);
      if (score >= beta_) {
        beta_ = std::min(evaluation::kCheckmateWinScore, score + delta);
      } else {
        alpha_ = std::max(evaluation::kCheckmateLossScore, score - delta);
      }
      return true;
    }
  };

}  // namespace bb::searching
