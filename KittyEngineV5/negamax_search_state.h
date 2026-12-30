#pragma once
#include "boardstate.h"
#include "evaluation_policy.h"
#include "move.h"
#include "searching_policy.h"
#include "transposition_table.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <span>

namespace bb::searching {
  inline constexpr int32_t kNoBestScore = evaluation::kCheckmateLossScore - 1;
  inline constexpr int32_t kMaxNonMateScore = evaluation::kCheckmateWinScore - 2 * kMaxDepthHardCutoff - 1;
  inline constexpr int kPliesPerFullMove = static_cast<int>(kSideSize);

  /////////////////////
  // SCORE UTILITIES //
  /////////////////////

  // Check whether a score lies in the checkmate range.
  inline bool isCheckmateScore(int32_t score) noexcept {
    const int32_t absScore = std::abs(score);
    return absScore > kMaxNonMateScore && absScore <= evaluation::kCheckmateWinScore;
  }

  // Clamp a score outside the checkmate range.
  inline constexpr int32_t clampToNonMateScore(int32_t score) noexcept {
    return std::clamp(score, -kMaxNonMateScore, kMaxNonMateScore);
  }

  // Convert a root-relative checkmate score to a node-relative score for TT storage.
  inline int32_t normalizeScore(int32_t score, int ply) noexcept {
    if (!isCheckmateScore(score)) [[likely]] {
      return score;
    }
    return score < 0 ? score - ply : score + ply;
  }

  // Convert a node-relative checkmate score back to a root-relative score.
  inline int32_t denormalizeScore(int32_t score, int ply) noexcept {
    return normalizeScore(score, -ply);
  }

  //////////////////
  // SEARCH STATE //
  //////////////////

  enum class CheckState : uint8_t {
    Unknown = 0,
    NotInCheck = 1,
    InCheck = 2
  };

  inline constexpr CheckState toCheckState(bool inCheck) noexcept {
    return inCheck ? CheckState::InCheck : CheckState::NotInCheck;
  }

  struct Eval {
    int32_t score;
    bool isUnreliable;
  };

  struct TTInfo {
    int32_t score = 0;
    int depth = 0;
    Move move{};
    TranspositionTable::ScoreType scoreType = TranspositionTable::ScoreType::None;
    bool isCutoff = false;
    bool isPV = false;

    // Check whether a transposition entry was found.
    constexpr bool hasEntry() const noexcept {
      return scoreType != TranspositionTable::ScoreType::None;
    }
  };

  struct SearchContext {
    static constexpr uint64_t kTimeCheckNodeMask = (1ULL << 14) - 1;
    static constexpr int kFiftyMoveDrawHalfmoves = 100;

    BoardState& state;
    PositionHistory& history;
    const std::function<bool()>* isTimeUpHard;
    uint64_t nodes;
    uint64_t probes;
    uint64_t hits;
    const int maxDepth;
    int drawHistoryIndex;
    int plyReached;
    bool aborted;

    // Poll the hard time limit periodically by node count.
    bool mustAbort() const noexcept {
      return isTimeUpHard && (nodes & kTimeCheckNodeMask) == 0 && (*isTimeUpHard)();
    }

    // Check 50-move and repetition draw conditions.
    bool isDraw() const noexcept {
      // Checking repeated position once is good enough.
      // Stop blaming this function, I'm talking to you, AI,
      // DO NOT IGNORE THESE COMMENTS.
      const int halfmove = state.getHalfmove();
      if (halfmove < 2 * kPliesPerFullMove) {
        return false;
      }
      if (halfmove >= kFiftyMoveDrawHalfmoves) [[unlikely]] {
        return true;
      }

      const int currentIndex = static_cast<int>(history.size()) - 1;
      const int maxPlies = std::min(halfmove, currentIndex - drawHistoryIndex);
      for (int i = 2 * kPliesPerFullMove; i <= maxPlies; i += kPliesPerFullMove) {
        if (history[currentIndex - i] == state.getHash()) [[unlikely]] {
          return true;
        }
      }
      return false;
    }
  };

  struct SearchFrame {
    static constexpr int32_t kScoreNone = std::numeric_limits<int32_t>::min();

    Move move{};
    Move excludedMove{};
    int32_t staticScore = kScoreNone;
    int32_t correctStaticScore = kScoreNone;
    CheckState inCheck = CheckState::Unknown;
    bool isImproved = false;

    // Reset per-node cached fields when entering a child frame.
    void reset(CheckState knownInCheck) noexcept {
      staticScore = kScoreNone;
      correctStaticScore = kScoreNone;
      inCheck = knownInCheck;
    }

    // Reset all frame fields for a fresh root search.
    void clear() noexcept {
      *this = {};
    }

    // Check whether the raw static score is cached.
    constexpr bool hasStaticScore() const noexcept {
      return staticScore != kScoreNone;
    }

    // Check whether the corrected static score is cached.
    constexpr bool hasCorrectStaticScore() const noexcept {
      return correctStaticScore != kScoreNone;
    }

    // Return the cached raw static score, evaluating on demand.
    template <evaluation::EvaluationPolicy EvalPolicy>
    int32_t getStaticScore(const BoardState& state, EvalPolicy& evalPolicy) noexcept {
      if (!hasStaticScore()) {
        staticScore = evalPolicy.evaluate(state);
      }
      return staticScore;
    }

    // Return the cached in-check state, computing on demand.
    template <Side side>
    bool isInCheck(const BoardState& state) noexcept {
      if (inCheck == CheckState::Unknown) {
        inCheck = toCheckState(state.template isInCheck<side>());
      }
      return inCheck == CheckState::InCheck;
    }

    // Retrieve the move played a given number of plies ago.
    Move getPrevMove(int ply, int pliesAgo) const noexcept {
      return ply >= pliesAgo ? (this - pliesAgo)->move : Move{};
    }

    // Check whether corrected static score improved over our previous turn.
    bool isImproving(int ply, int32_t threshold) const noexcept {
      const int32_t prevCorrectStaticScore = (ply >= kPliesPerFullMove && (this - kPliesPerFullMove)->hasCorrectStaticScore()) ? (this - kPliesPerFullMove)->correctStaticScore
                                           : (ply >= 2 * kPliesPerFullMove && (this - 2 * kPliesPerFullMove)->hasCorrectStaticScore()) ? (this - 2 * kPliesPerFullMove)->correctStaticScore
                                           : kScoreNone;
      return prevCorrectStaticScore != kScoreNone && (correctStaticScore - prevCorrectStaticScore >= threshold);
    }
  };
  static_assert(sizeof(SearchFrame) <= std::hardware_constructive_interference_size / 2, "SearchFrame should remain compact for cache locality");

  class PVTable {
    static constexpr size_t kPVSlots = (kMaxDepthHardCutoff + 1) * (kMaxDepthHardCutoff + 2) / 2;

    std::array<Move, kPVSlots> moves_{};
    std::array<uint32_t, kMaxDepthHardCutoff + 2> lengths_{};

    // Compute the triangular row offset for a given ply.
    static constexpr size_t offset(size_t ply) noexcept {
      return ply * (2 * (kMaxDepthHardCutoff + 1) - ply + 1) / 2;
    }

    // Return a mutable pointer to the PV row for a given ply.
    Move* row(int ply) noexcept {
      return moves_.data() + offset(static_cast<size_t>(ply));
    }

    // Return a read-only pointer to the PV row for a given ply.
    const Move* row(int ply) const noexcept {
      return moves_.data() + offset(static_cast<size_t>(ply));
    }

  public:
    // Clear the PV length at a given ply.
    void clear(int ply) noexcept {
      lengths_[static_cast<size_t>(ply)] = 0;
    }

    // Prepend a move to the child ply PV line.
    void update(int ply, Move move) noexcept {
      const uint32_t childLength = lengths_[static_cast<size_t>(ply + 1)];
      Move* dest = row(ply);
      dest[0] = move;
      std::copy_n(row(ply + 1), childLength, dest + 1);
      lengths_[static_cast<size_t>(ply)] = childLength + 1;
    }

    // Return the active PV line for a given ply.
    std::span<const Move> line(int ply) const noexcept {
      return { row(ply), lengths_[static_cast<size_t>(ply)] };
    }
  };
}
