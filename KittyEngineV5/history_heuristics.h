#pragma once
#include "bitboard.h"
#include "move.h"
#include "negamax_search_config.h"
#include "searching_policy.h"
#include "transposition_table.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324) // structure was padded due to alignment specifier
#endif

namespace bb::searching {
  class HistoryHeuristics {
    static constexpr size_t kMaxKillers = 2;
    static constexpr int32_t kMaxHistoryScore = 4096;
    static constexpr size_t kCorrectionTableSize = 16384; // 2^14
    static constexpr int32_t kCorrectionScale = 64;       // 1/64 cp fixed-point
    static constexpr int32_t kCorrectionWeightScale = 256;
    static constexpr int32_t kCorrectionUpdateScale = 1024;
    static constexpr int32_t kMaxCorrectionUpdateWeight = 128;
    static constexpr int32_t kMaxCorrectionCp = 256;
    static constexpr int32_t kMaxCorrection = kMaxCorrectionCp * kCorrectionScale;
    static constexpr int32_t kMaxCorrectionError = 512; // clamp single-node error to +/- 512 cp

    using PieceToHistory = std::array<std::array<int16_t, kSquareSize>, kPieceSize>;
    using ContinuationHistory = std::array<std::array<PieceToHistory, kSquareSize>, kPieceSize>;

    int32_t maxQuietHistory_;
    int32_t maxRefutationHistory_;
    int32_t maxFollowupHistory_;
    int32_t maxCaptureHistory_;
    int32_t maxQuietScore_;
    int32_t pawnCorrectionWeightInt_;

    // Hot move ordering and LMR tables.
    alignas(std::hardware_destructive_interference_size) std::array<std::array<Move, kMaxKillers>, kMaxDepthHardCutoff + 1> killerMoves_{};
    alignas(std::hardware_destructive_interference_size) std::array<int8_t, 2 * kMaxHistoryScore + 1> lateMoveHistoryAdjustments_{};
    alignas(std::hardware_destructive_interference_size) std::array<std::array<std::array<std::array<int16_t, kPieceSize>, kSquareSize>, kPieceSize>, kSideSize> captureHistory_{};
    alignas(std::hardware_destructive_interference_size) std::array<std::array<std::array<int16_t, kSquareSize>, kSquareSize>, kSideSize> quietHistory_{};

    // Evaluation correction table.
    // Indexed with [sideToMove] innermost because pawn hash is less volatile.
    alignas(std::hardware_destructive_interference_size) std::array<std::array<int16_t, kSideSize>, kCorrectionTableSize> pawnCorrection_{};

    // Large continuation tables.
    alignas(std::hardware_destructive_interference_size) std::array<ContinuationHistory, kSideSize> refutation_{}; // Move ordering: 1-ply [side][prev1][candidate]
    alignas(std::hardware_destructive_interference_size) std::array<ContinuationHistory, kSideSize> followup_{};   // Move ordering: 2-ply [side][prev2][candidate]

    static void applyOffset(int16_t& entry, int32_t offset, int32_t limit) noexcept {
      const int32_t clampedOffset = std::clamp(offset, -limit + 1, limit - 1);
      entry = static_cast<int16_t>(entry + clampedOffset - std::abs(clampedOffset) * entry / limit);
    }

    void recordKiller(int ply, Move move) noexcept {
      auto& killers = killerMoves_[ply];
      if (killers[0] == move) {
        return;
      }
      killers[1] = killers[0];
      killers[0] = move;
    }

    template <Side side>
    void updateQuietHistories(Move move, int32_t offset, Move prev1, Move prev2) noexcept {
      applyOffset(quietHistory_[side][move.from()][move.to()], offset, maxQuietHistory_);
      const Piece piece = move.getMovedPiece();
      const Square to = move.to();
      if (prev1) {
        applyOffset(refutation_[side][prev1.getMovedPiece()][prev1.to()][piece][to], offset, maxRefutationHistory_);
      }
      if (prev2) {
        applyOffset(followup_[side][prev2.getMovedPiece()][prev2.to()][piece][to], offset, maxFollowupHistory_);
      }
    }

  public:
    explicit HistoryHeuristics(const NegamaxSearchConfig& config) noexcept
      : maxQuietHistory_(config.maxQuietHistory),
        maxRefutationHistory_(config.maxRefutationHistory),
        maxFollowupHistory_(config.maxFollowupHistory),
        maxCaptureHistory_(config.maxCaptureHistory),
        maxQuietScore_(config.maxQuietHistory + config.maxRefutationHistory + config.maxFollowupHistory),
        pawnCorrectionWeightInt_(static_cast<int32_t>(std::lround(config.pawnCorrectionWeight * kCorrectionWeightScale))) {
      for (int score = -kMaxHistoryScore; score <= kMaxHistoryScore; ++score) {
        const double raw = std::round(-config.lateMoveReductionHistoryK * score + config.lateMoveReductionHistoryB);
        lateMoveHistoryAdjustments_[score + kMaxHistoryScore] =
            static_cast<int8_t>(std::clamp<double>(raw, std::numeric_limits<int8_t>::min(), std::numeric_limits<int8_t>::max()));
      }
    }

    void clear() noexcept {
      killerMoves_ = {};
      std::memset(quietHistory_.data(), 0, sizeof(quietHistory_));
      std::memset(refutation_.data(), 0, sizeof(refutation_));
      std::memset(followup_.data(), 0, sizeof(followup_));
      std::memset(captureHistory_.data(), 0, sizeof(captureHistory_));
      std::memset(pawnCorrection_.data(), 0, sizeof(pawnCorrection_));
    }

    void clearKillers() noexcept {
      killerMoves_ = {};
    }

    Move getKiller(int ply, size_t index) const noexcept {
      return killerMoves_[ply][index];
    }

    int getHistoryReduction(int32_t historyScore) const noexcept {
      const int32_t clampedScore = std::clamp(historyScore, -kMaxHistoryScore, kMaxHistoryScore);
      return lateMoveHistoryAdjustments_[static_cast<size_t>(clampedScore + kMaxHistoryScore)];
    }

    template <Side side>
    void recordQuietCutoff(int ply, int depth, Move move, const MoveList& moves, size_t moveIndex, Move prev1 = {}, Move prev2 = {}) noexcept {
      recordKiller(ply, move);
      const int32_t reward = depth * depth;
      updateQuietHistories<side>(move, reward, prev1, prev2);

      for (size_t i = 0; i < moveIndex; ++i) {
        if (!moves[i].isViolentMove()) {
          updateQuietHistories<side>(moves[i], -reward, prev1, prev2);
        }
      }
    }

    template <Side side>
    int32_t getQuietScore(Move move, Move prev1 = {}, Move prev2 = {}) const noexcept {
      int32_t score = quietHistory_[side][move.from()][move.to()];
      const Piece piece = move.getMovedPiece();
      const Square to = move.to();
      if (prev1) {
        score += refutation_[side][prev1.getMovedPiece()][prev1.to()][piece][to];
      }
      if (prev2) {
        score += followup_[side][prev2.getMovedPiece()][prev2.to()][piece][to];
      }
      return std::clamp(score, -maxQuietScore_, maxQuietScore_);
    }

    template <Side side>
    void recordCaptureCutoff(Piece attacker, Square to, Piece victim, int depth) noexcept {
      applyOffset(captureHistory_[side][attacker][to][victim], depth * depth, maxCaptureHistory_);
    }

    template <Side side>
    int16_t getCaptureScore(Piece attacker, Square to, Piece victim) const noexcept {
      return captureHistory_[side][attacker][to][victim];
    }

    template <Side side>
    int32_t getPawnCorrection(ZobristHash::Hash pawnHash) const noexcept {
      return (pawnCorrection_[pawnHash % kCorrectionTableSize][side] * pawnCorrectionWeightInt_) /
             (kCorrectionScale * kCorrectionWeightScale);
    }

    template <Side side, TranspositionTable::ScoreType scoreType>
    void updatePawnCorrection(ZobristHash::Hash pawnHash, int depth, int32_t error) noexcept {
      int16_t& entry = pawnCorrection_[pawnHash % kCorrectionTableSize][side];
      if constexpr (scoreType == TranspositionTable::ScoreType::LowerBound) {
        if (error * kCorrectionScale <= entry) {
          return;
        }
      } else if constexpr (scoreType == TranspositionTable::ScoreType::UpperBound) {
        if (error * kCorrectionScale >= entry) {
          return;
        }
      }
      const int32_t clampedError = std::clamp(error, -kMaxCorrectionError, kMaxCorrectionError);
      const int32_t weight = std::min(kMaxCorrectionUpdateWeight, depth * depth + 2 * depth + 1);
      const int32_t delta = (clampedError * kCorrectionScale - entry) * weight / kCorrectionUpdateScale;
      entry = static_cast<int16_t>(std::clamp(entry + delta, -kMaxCorrection, kMaxCorrection));
    }
  };
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
