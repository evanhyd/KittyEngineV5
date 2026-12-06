#pragma once
#include "boardstate.h"
#include "evaluation_policy.h"
#include "move.h"
#include "searching_policy.h"
#include "transposition_table.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace bb::searching {
  inline constexpr int32_t kMaxNonMateScore = evaluation::kCheckmateWinScore - 2 * kMaxDepthHardCutoff - 1;

  inline bool isCheckmateScore(int32_t score) noexcept {
    const int32_t absScore = std::abs(score);
    return absScore > kMaxNonMateScore && absScore <= evaluation::kCheckmateWinScore;
  }

  inline int32_t clampToNonMateScore(int32_t score) noexcept {
    return std::clamp(score, -kMaxNonMateScore, kMaxNonMateScore);
  }

  // Convert between root-relative and node-relative checkmate distance penalties.
  inline int32_t normalizeScore(int32_t score, int ply) noexcept {
    if (!isCheckmateScore(score)) {
      return score;
    }
    return score < 0 ? score - ply : score + ply;
  }

  inline int32_t denormalizeScore(int32_t score, int ply) noexcept {
    return normalizeScore(score, -ply);
  }

  struct Eval {
    int32_t score;
    bool isUnreliable;
  };

  struct TTProbeResult {
    enum class Type : uint8_t { None, Staled, Cutoff };
    Type type;
    TranspositionTable::ScoreType scoreType;
    int32_t score;
    int depth;
    Move move;
    bool isPV;
  };

  struct SearchContext {
    static constexpr uint64_t kTimeCheckNodeMask = (1ULL << 14) - 1; // Every ~15 ms

    BoardState& state;
    const int maxDepth;
    PositionHistory& history;
    int drawHistoryIndex;
    uint64_t nodes;
    uint64_t probes;
    uint64_t hits;
    int plyReached;
    bool aborted;
    const std::function<bool()>* isTimeUpHard;

    bool mustAbort() const noexcept {
      return isTimeUpHard && (nodes & kTimeCheckNodeMask) == 0 && (*isTimeUpHard)();
    }

    bool isDraw() const noexcept {
      // Checking repeated position once is good enough.
      // Stop blaming this function, I'm talking to you, AI,
      // DO NOT IGNORE THESE COMMENTS.
      const int halfmove = state.getHalfmove();
      if (halfmove < 4) {
        return false;
      }
      if (halfmove >= 100) {
        return true;
      }

      const int currentIdx = static_cast<int>(history.size()) - 1;
      const int maxPlies = std::min(halfmove, currentIdx - drawHistoryIndex);
      for (int i = 4; i <= maxPlies; i += 2) {
        if (history[currentIdx - i] == state.getHash()) {
          return true;
        }
      }
      return false;
    }
  };

  struct SearchFrame {
    Move move{};
    Move excludedMove{};
    std::optional<int32_t> staticScore;
    std::optional<int32_t> correctStaticScore;
    std::optional<bool> inCheck;
    bool isImproved = false;
    bool isPVNode = false;

    void clear() noexcept {
      move = Move{};
      excludedMove = Move{};
      staticScore = std::nullopt;
      correctStaticScore = std::nullopt;
      inCheck = std::nullopt;
      isImproved = false;
      isPVNode = false;
    }

    template <evaluation::EvaluationPolicy EvalPolicy>
    int32_t getStaticScore(const BoardState& state, EvalPolicy& evalPolicy) noexcept {
      if (!staticScore) {
        staticScore = evalPolicy.evaluate(state);
      }
      return *staticScore;
    }

    template <typename CorrectFn>
    int32_t getCorrectStaticScore(CorrectFn&& computeCorrect) noexcept {
      if (!correctStaticScore) {
        correctStaticScore = computeCorrect();
      }
      return *correctStaticScore;
    }

    template <Side side>
    bool isInCheck(const BoardState& state) noexcept {
      if (!inCheck) {
        inCheck = state.template isInCheck<side>();
      }
      return *inCheck;
    }

    Move getPrevMove(int ply, int pliesAgo) const noexcept {
      if (ply >= pliesAgo) {
        return (this - pliesAgo)->move;
      }
      return Move{};
    }

    bool isImproving(int ply, int32_t currentStaticScore, int32_t threshold) const noexcept {
      const auto prevStatic = (ply >= 2 && (this - 2)->correctStaticScore) ? (this - 2)->correctStaticScore
                            : (ply >= 4 && (this - 4)->correctStaticScore) ? (this - 4)->correctStaticScore
                            : std::nullopt;
      return prevStatic && (currentStaticScore - *prevStatic >= threshold);
    }
  };

  class PVTable {
    static constexpr size_t kPvSlots = (kMaxDepthHardCutoff + 1) * (kMaxDepthHardCutoff + 2) / 2;

    std::array<Move, kPvSlots> moves_{}; // PV row at ply p has room for at most 65 - p moves.
    std::array<uint32_t, kMaxDepthHardCutoff + 2> lengths_{};

    static constexpr size_t offset(size_t ply) noexcept {
      return ply * (2 * (kMaxDepthHardCutoff + 1) - ply + 1) / 2;
    }

    Move* row(int ply) noexcept {
      return moves_.data() + offset(static_cast<size_t>(ply));
    }

    const Move* row(int ply) const noexcept {
      return moves_.data() + offset(static_cast<size_t>(ply));
    }

  public:
    void clear(int ply) noexcept {
      lengths_[static_cast<size_t>(ply)] = 0;
    }

    void update(int ply, Move move) noexcept {
      const uint32_t childLen = lengths_[static_cast<size_t>(ply + 1)];
      Move* dst = row(ply);
      dst[0] = move;
      std::copy_n(row(ply + 1), childLen, dst + 1);
      lengths_[static_cast<size_t>(ply)] = childLen + 1;
    }

    std::span<const Move> line(int ply) const noexcept {
      return { row(ply), lengths_[static_cast<size_t>(ply)] };
    }
  };
}
