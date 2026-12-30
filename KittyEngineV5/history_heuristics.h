#pragma once
#include "bitboard.h"
#include "boardstate.h"
#include "move.h"
#include "negamax_search_config.h"
#include "searching_policy.h"
#include "static_exchange_evaluation.h"
#include "transposition_table.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <span>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4324)
#endif

namespace bb::searching {
  class HistoryHeuristics {
  public:
    static constexpr int32_t kLMRScale = 256;

  private:
    static constexpr size_t kMaxKillers = 2;
    static constexpr int32_t kMaxHistoryBonus = 320;
    static constexpr int32_t kHistoryLinearBonus = 16;
    static constexpr size_t kCorrectionTableSize = 1ULL << 14;

    static constexpr int32_t kCorrectionScale = 64;
    static constexpr int32_t kCorrectionWeightScale = 256;
    static constexpr int32_t kCorrectionUpdateScale = 1024;
    static constexpr int32_t kMaxCorrectionUpdateWeight = 128;
    static constexpr int32_t kMaxCorrectionCp = 256;
    static constexpr int32_t kMaxCorrection = kMaxCorrectionCp * kCorrectionScale;
    static constexpr int32_t kMaxCorrectionError = 512;
    static constexpr int kLMRFixedShift = 16;

    using PieceToHistory = std::array<std::array<int16_t, kSquareSize>, kPieceSize>;
    using ContinuationHistory = std::array<std::array<PieceToHistory, kSquareSize>, kPieceSize>;
    static constexpr PieceToHistory kZeroHistory{};

    int32_t maxQuietHistory_;
    int32_t maxRefutationHistory_;
    int32_t maxFollowupHistory_;
    int32_t maxCaptureHistory_;
    int32_t maxQuietScore_;
    int32_t pawnCorrectionWeightInt_;
    int32_t lmrHistorySlope_;
    int32_t lmrHistoryBias_;

    alignas(std::hardware_destructive_interference_size) std::array<std::array<Move, kMaxKillers>, kMaxDepthHardCutoff + 2> killerMoves_{};
    alignas(std::hardware_destructive_interference_size) std::array<std::array<std::array<std::array<int16_t, kPieceSize>, kSquareSize>, kPieceSize>, kSideSize> captureHistory_{};
    alignas(std::hardware_destructive_interference_size) std::array<std::array<std::array<int16_t, kSquareSize>, kSquareSize>, kSideSize> quietHistory_{};
    alignas(std::hardware_destructive_interference_size) std::array<std::array<int16_t, kSideSize>, kCorrectionTableSize> pawnCorrection_{};
    alignas(std::hardware_destructive_interference_size) std::array<ContinuationHistory, kSideSize> refutation_{};
    alignas(std::hardware_destructive_interference_size) std::array<ContinuationHistory, kSideSize> followup_{};

    static constexpr int32_t computeBonus(int depth) noexcept {
      assert(depth > 0);
      return std::min(depth * depth + kHistoryLinearBonus * depth, kMaxHistoryBonus);
    }

    template <bool isPositive>
    static void applyOffset(int16_t& entry, int32_t magnitude, int32_t limit) noexcept {
      assert(magnitude >= 0 && magnitude < limit);
      const int32_t signedOffset = isPositive ? magnitude : -magnitude;
      entry = static_cast<int16_t>(entry + signedOffset - magnitude * entry / limit);
    }

    void recordKiller(int ply, Move move) noexcept {
      auto& killers = killerMoves_[static_cast<size_t>(ply)];
      if (killers[0] != move) {
        std::shift_right(killers.begin(), killers.end(), 1);
        killers[0] = move;
      }
    }

    template <Side side, bool isPositive>
    void updateQuiet(Move move, int32_t quietBonus, int32_t refutationBonus, int32_t followupBonus,
                     PieceToHistory* refutationTable, PieceToHistory* followupTable) noexcept {
      const Piece piece = move.getMovedPiece();
      const Square to = move.to();
      applyOffset<isPositive>(quietHistory_[side][move.from()][to], quietBonus, maxQuietHistory_);
      if (refutationTable) {
        applyOffset<isPositive>((*refutationTable)[piece][to], refutationBonus, maxRefutationHistory_);
      }
      if (followupTable) {
        applyOffset<isPositive>((*followupTable)[piece][to], followupBonus, maxFollowupHistory_);
      }
    }

    template <Side side>
    int32_t computeQuietScore(Move move, const PieceToHistory& refutationTable, const PieceToHistory& followupTable) const noexcept {
      const Piece piece = move.getMovedPiece();
      const Square to = move.to();
      const int32_t score = quietHistory_[side][move.from()][to] + refutationTable[piece][to] + followupTable[piece][to];
      assert(score >= -maxQuietScore_ && score <= maxQuietScore_);
      return score;
    }

    template <Side side, bool isPositive>
    void updateCapture(Piece attacker, Square to, Piece victim, int32_t captureBonus) noexcept {
      applyOffset<isPositive>(captureHistory_[side][attacker][to][victim], captureBonus, maxCaptureHistory_);
    }

  public:
    explicit HistoryHeuristics(const NegamaxSearchConfig& config) noexcept
      : maxQuietHistory_(config.maxQuietHistory),
        maxRefutationHistory_(config.maxRefutationHistory),
        maxFollowupHistory_(config.maxFollowupHistory),
        maxCaptureHistory_(config.maxCaptureHistory),
        maxQuietScore_(config.maxQuietHistory + config.maxRefutationHistory + config.maxFollowupHistory),
        pawnCorrectionWeightInt_(static_cast<int32_t>(std::lround(config.pawnCorrectionWeight * kCorrectionWeightScale))),
        lmrHistorySlope_(static_cast<int32_t>(std::lround(-config.lateMoveReductionHistoryK * kLMRScale * (1 << kLMRFixedShift)))),
        lmrHistoryBias_(static_cast<int32_t>(std::lround(config.lateMoveReductionHistoryB * kLMRScale * (1 << kLMRFixedShift)))) {
      assert(maxQuietHistory_ > 0);
      assert(maxRefutationHistory_ > 0);
      assert(maxFollowupHistory_ > 0);
      assert(maxCaptureHistory_ > 0);
      assert(maxQuietScore_ <= std::numeric_limits<int16_t>::max());
    }

    void clear() noexcept {
      killerMoves_ = {};
      std::memset(quietHistory_.data(), 0, sizeof(quietHistory_));
      std::memset(refutation_.data(), 0, sizeof(refutation_));
      std::memset(followup_.data(), 0, sizeof(followup_));
      std::memset(captureHistory_.data(), 0, sizeof(captureHistory_));
      std::memset(pawnCorrection_.data(), 0, sizeof(pawnCorrection_));
    }

    void clearKillers() noexcept { killerMoves_ = {}; }
    void clearKillers(int ply) noexcept { killerMoves_[static_cast<size_t>(ply)] = {}; }
    Move getKiller(int ply, size_t index) const noexcept { return killerMoves_[static_cast<size_t>(ply)][index]; }

    // Compute fractional LMR adjustment for a quiet history score in fixed-point (zero LUT memory).
    int getHistoryReduction(int32_t historyScore) const noexcept {
      assert(historyScore >= -maxQuietScore_ && historyScore <= maxQuietScore_);
      const int64_t rounded = (static_cast<int64_t>(historyScore) * lmrHistorySlope_ + lmrHistoryBias_ + (1LL << (kLMRFixedShift - 1))) >> kLMRFixedShift;
      assert(rounded >= std::numeric_limits<int16_t>::min() && rounded <= std::numeric_limits<int16_t>::max());
      return static_cast<int>(rounded);
    }

    // Score a contiguous range of quiet moves with hoisted continuation table references.
    template <Side side>
    void scoreQuiets(std::span<const Move> moves, int16_t* outScores, Move prev1, Move prev2) const noexcept {
      const PieceToHistory& refutationTable = prev1 ? refutation_[side][prev1.getMovedPiece()][prev1.to()] : kZeroHistory;
      const PieceToHistory& followupTable = prev2 ? followup_[side][prev2.getMovedPiece()][prev2.to()] : kZeroHistory;
      std::transform(moves.begin(), moves.end(), outScores, [&](Move move) noexcept {
        return static_cast<int16_t>(computeQuietScore<side>(move, refutationTable, followupTable));
      });
    }

    template <Side side>
    int16_t getCaptureScore(Piece attacker, Square to, Piece victim) const noexcept {
      return captureHistory_[side][attacker][to][victim];
    }

    template <Side side>
    void recordQuietCutoff(const BoardState& state, int ply, int depth, Move move,
                           std::span<const Move> triedMoves, Move prev1, Move prev2) noexcept {
      recordKiller(ply, move);
      const int32_t bonus = computeBonus(depth);
      const int32_t quietBonus = std::min(bonus, maxQuietHistory_ - 1);
      const int32_t refutationBonus = std::min(bonus, maxRefutationHistory_ - 1);
      const int32_t followupBonus = std::min(bonus, maxFollowupHistory_ - 1);
      const int32_t captureBonus = std::min(bonus, maxCaptureHistory_ - 1);
      PieceToHistory* refutationTable = prev1 ? &refutation_[side][prev1.getMovedPiece()][prev1.to()] : nullptr;
      PieceToHistory* followupTable = prev2 ? &followup_[side][prev2.getMovedPiece()][prev2.to()] : nullptr;

      updateQuiet<side, true>(move, quietBonus, refutationBonus, followupBonus, refutationTable, followupTable);
      for (const Move tried : triedMoves) {
        assert(tried != move);
        if (!tried.isViolentMove()) {
          updateQuiet<side, false>(tried, quietBonus, refutationBonus, followupBonus, refutationTable, followupTable);
        } else if (const Piece victim = StaticExchangeEvaluator::resolveVictim<side>(state, tried); victim != NoPiece) {
          updateCapture<side, false>(tried.getMovedPiece(), tried.to(), victim, captureBonus);
        }
      }
    }

    template <Side side>
    void recordCaptureCutoff(const BoardState& state, int depth, Move move, Piece victim,
                             std::span<const Move> triedMoves) noexcept {
      const int32_t captureBonus = std::min(computeBonus(depth), maxCaptureHistory_ - 1);
      const Piece attacker = move.getMovedPiece();
      const Square to = move.to();
      updateCapture<side, true>(attacker, to, victim, captureBonus);
      for (const Move tried : triedMoves) {
        if (!tried.isViolentMove()) {
          continue;
        }
        const Piece triedVictim = StaticExchangeEvaluator::resolveVictim<side>(state, tried);
        if (triedVictim != NoPiece &&
            (tried.getMovedPiece() != attacker || tried.to() != to || triedVictim != victim)) {
          updateCapture<side, false>(tried.getMovedPiece(), tried.to(), triedVictim, captureBonus);
        }
      }
    }

    template <Side side>
    int32_t getPawnCorrection(ZobristHash::Hash pawnHash) const noexcept {
      return (pawnCorrection_[pawnHash & (kCorrectionTableSize - 1)][side] * pawnCorrectionWeightInt_) /
             (kCorrectionScale * kCorrectionWeightScale);
    }

    template <Side side, TranspositionTable::ScoreType scoreType>
    void updatePawnCorrection(ZobristHash::Hash pawnHash, int depth, int32_t error) noexcept {
      int16_t& entry = pawnCorrection_[pawnHash & (kCorrectionTableSize - 1)][side];
      if constexpr (scoreType == TranspositionTable::ScoreType::LowerBound) {
        if (error * kCorrectionScale <= entry) return;
      } else if constexpr (scoreType == TranspositionTable::ScoreType::UpperBound) {
        if (error * kCorrectionScale >= entry) return;
      }
      const int32_t delta = (std::clamp(error, -kMaxCorrectionError, kMaxCorrectionError) * kCorrectionScale - entry) *
                            std::min(kMaxCorrectionUpdateWeight, (depth + 1) * (depth + 1)) /
                            kCorrectionUpdateScale;
      entry = static_cast<int16_t>(std::clamp(entry + delta, -kMaxCorrection, kMaxCorrection));
    }
  };
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
