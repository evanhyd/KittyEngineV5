#pragma once
#include "time_control_policy.h"
#include <algorithm>
#include <chrono>

namespace bb::time_control {
  class EqualPercentageTimeControlPolicy {
    const float percentage_;
    bool isTimeControlSet_ = false;
    bool isMoveTime_ = false;
    std::array<std::chrono::milliseconds, kSideSize> searchingTime_{};
    std::chrono::high_resolution_clock::time_point start_{};
    std::chrono::high_resolution_clock::time_point lastSearchStart_{};

    std::chrono::milliseconds computeBudget(std::chrono::milliseconds time, std::chrono::milliseconds inc, std::optional<int> movesToGo) const noexcept {
      using namespace std::chrono;
      static constexpr milliseconds kMoveOverhead = 3ms;
      const auto safeTime = (time > 0ms) ? std::max(0ms, time - kMoveOverhead) : inc;
      const auto base = movesToGo ? (safeTime / std::max(1, *movesToGo)) : duration_cast<milliseconds>(safeTime * percentage_);
      return std::min(safeTime, base + inc);
    }

  public:
    explicit EqualPercentageTimeControlPolicy(float percentage) noexcept
      : percentage_(percentage) {
    }

    void set(const std::optional<TimeControl>& timeControl) {
      using namespace std::chrono;

      isTimeControlSet_ = timeControl.has_value();
      isMoveTime_ = false;
      if (isTimeControlSet_) {
        start_ = high_resolution_clock::now();
        lastSearchStart_ = start_;

        // Calculate the allowed thinking time.
        if (timeControl->moveTime) {
          isMoveTime_ = true;
          searchingTime_.fill(*timeControl->moveTime);
        } else {
          searchingTime_[White] = computeBudget(timeControl->wtime.value_or(0ms), timeControl->winc.value_or(0ms), timeControl->movesToGo);
          searchingTime_[Black] = computeBudget(timeControl->btime.value_or(0ms), timeControl->binc.value_or(0ms), timeControl->movesToGo);
        }
      }
    }

    bool isTimeUpSoft(Side side) {
      if (!isTimeControlSet_) {
        return false;
      }
      if (isMoveTime_) {
        return isTimeUpHard(side);
      }

      const auto now = std::chrono::high_resolution_clock::now();
      const auto remainingTime = searchingTime_[side] - (now - start_);
      const auto lastUsedTime = now - lastSearchStart_;

      // Not enough time for higher depth, stop searching.
      if (remainingTime < lastUsedTime * 1.5) {
        isTimeControlSet_ = false;
        return true;
      }

      // Continue searching. Update the last searching time.
      lastSearchStart_ = now;
      return false;
    }

    bool isTimeUpHard(Side side) const noexcept {
      if (!isTimeControlSet_) {
        return false;
      }
      return (std::chrono::high_resolution_clock::now() - start_) >= searchingTime_[side];
    }
  };

  static_assert(TimeControlPolicy<EqualPercentageTimeControlPolicy>, "Must satisfy TimeControlPolicy");
}
