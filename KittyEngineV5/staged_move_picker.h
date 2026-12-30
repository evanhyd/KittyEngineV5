#pragma once
#include "bitboard.h"
#include "boardstate.h"
#include "history_heuristics.h"
#include "negamax_search_config.h"
#include "static_exchange_evaluation.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <utility>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 26495)
#endif

namespace bb::searching {

  // Lazily yields moves in priority stages using compact SoA selection.
  class StagedMovePicker {
    enum class Stage : uint8_t {
      TTMove,
      GoodViolent,
      YieldGoodViolent,
      Killer1,
      Killer2,
      Quiets,
      YieldQuiets,
      BadViolent
    };

    static constexpr int32_t kQueenPromotionBaseScore = 16'000;
    static constexpr int32_t kUnderpromotionBaseScore = -20'000;

    static_assert(kQueenPromotionBaseScore <= std::numeric_limits<int16_t>::max());
    static_assert(kUnderpromotionBaseScore >= std::numeric_limits<int16_t>::min());

    const HistoryHeuristics& historyHeuristics_;
    const NegamaxSearchConfig& config_;
    size_t current_;
    size_t goodViolentEnd_;
    size_t badViolentBegin_;
    int ply_;
    Move prev1_;
    Move prev2_;
    Stage stage_ = Stage::TTMove;

    MoveList moves_;
    int16_t scores_[MoveList{}.capacity()];
    int16_t sees_[MoveList{}.capacity()];

    // Swap the highest-scoring move in [begin, end) to index begin.
    template <bool copySee>
    void pickNextBest(size_t begin, size_t end) noexcept {
      const size_t bestIndex = static_cast<size_t>(std::max_element(scores_ + begin, scores_ + end) - scores_);
      if (bestIndex != begin) {
        std::swap(moves_[begin], moves_[bestIndex]);
        std::swap(scores_[begin], scores_[bestIndex]);
        if constexpr (copySee) {
          std::swap(sees_[begin], sees_[bestIndex]);
        }
      }
    }

    // Score a good violent move using a pre-resolved victim piece.
    template <Side side>
    int16_t scoreGoodViolent(Move move, Piece victim, int32_t see) const noexcept {
      if (move.getPromotedPieceType() == Queen) [[unlikely]] {
        const int32_t total = kQueenPromotionBaseScore + see;
        assert(total >= std::numeric_limits<int16_t>::min() && total <= std::numeric_limits<int16_t>::max());
        return static_cast<int16_t>(total);
      }
      const int32_t total = see + (victim != NoPiece ? historyHeuristics_.getCaptureScore<side>(move.getMovedPiece(), move.to(), victim) : 0);
      assert(total >= std::numeric_limits<int16_t>::min() && total < kQueenPromotionBaseScore);
      return static_cast<int16_t>(total);
    }

    // Score a bad violent move (losing capture or underpromotion).
    static constexpr int16_t scoreBadViolent(Move move, int32_t see) noexcept {
      const Piece promotion = move.getPromotedPieceType();
      if (promotion != NoPiece) [[unlikely]] {
        return static_cast<int16_t>(kUnderpromotionBaseScore + static_cast<int32_t>(promotion));
      }
      assert(see > kUnderpromotionBaseScore + static_cast<int32_t>(kPieceSize) && see <= std::numeric_limits<int16_t>::max());
      return static_cast<int16_t>(see);
    }

  public:
    enum class Mode : uint8_t {
      Internal,
      InternalReSearch,
      QuiescenceAll,
      QuiescenceViolent
    };

    struct PickResult {
      enum class Category : uint8_t { TTMove, GoodViolent, Killer, Quiet, BadViolent };

      Move move;
      int32_t heuristicScore = 0;
      Category category = Category::Quiet;

      constexpr bool isQuiet() const noexcept { return category == Category::Quiet; }
      constexpr bool isBadViolent() const noexcept { return category == Category::BadViolent; }
    };

    explicit StagedMovePicker(int ply, Move prev1, Move prev2, const HistoryHeuristics& historyHeuristics,
                              const NegamaxSearchConfig& config) noexcept
      : historyHeuristics_(historyHeuristics), config_(config), ply_(ply), prev1_(prev1), prev2_(prev2) {}

    MoveList& moves() noexcept { return moves_; }

    // Reset stage to re-iterate existing moves on aspiration re-search.
    void restart() noexcept {
      stage_ = Stage::TTMove;
    }

    // Move the already-searched TT move to index 0 after lazy move generation.
    void prepareAfterTTMove(Move ttMove) noexcept {
      auto it = std::find(moves_.begin(), moves_.end(), ttMove);
      assert(it != moves_.end());
      std::iter_swap(moves_.begin(), it);
      current_ = 1;
    }

    // Yield the next highest-priority move across staging phases.
    template <Side side, Mode mode>
    PickResult pick(Move ttMove, const BoardState& state) noexcept {
      assert(stage_ == Stage::TTMove ? (static_cast<bool>(ttMove) || !moves_.empty()) : (current_ < moves_.size()));
      constexpr bool isInternal = (mode == Mode::Internal || mode == Mode::InternalReSearch);
      constexpr bool isReSearchRoot = (mode == Mode::InternalReSearch);
      constexpr bool onlyViolent = (mode == Mode::QuiescenceViolent);
      auto pickKiller = [&](Move killer) noexcept -> bool {
        if (!killer) {
          return false;
        }
        Move* first = moves_.data() + current_;
        Move* last = moves_.data() + badViolentBegin_;
        if (Move* it = std::find(first, last, killer); it != last) {
          std::iter_swap(first, it);
          return true;
        }
        return false;
      };

      while (true) {
        switch (stage_) {
        case Stage::TTMove: {
          stage_ = Stage::GoodViolent;
          current_ = 0;
          if constexpr (!isReSearchRoot) {
            if (ttMove) {
              if (!moves_.empty()) {
                prepareAfterTTMove(ttMove);
              }
              return { ttMove, 0, PickResult::Category::TTMove };
            }
          }
          [[fallthrough]];
        }

        case Stage::GoodViolent: {
          stage_ = Stage::YieldGoodViolent;
          assert(current_ < moves_.size());
          size_t front = current_;
          size_t scan = current_;
          size_t badViolentBegin = moves_.size();
          const int32_t seeMargin = isInternal ? config_.goodCaptureSeeMargin : 0;

          auto classifyViolent = [&](Move move, StaticExchangeEvaluator::Context& seeContext) noexcept {
            const Piece victim = StaticExchangeEvaluator::resolveVictim<side>(state, move);
            const int32_t see = StaticExchangeEvaluator::evaluate<side>(state, move, victim, seeContext, config_.seePieceValues);
            const Piece promotion = move.getPromotedPieceType();
            if (promotion == Queen || (promotion == NoPiece && see >= seeMargin)) {
              moves_[scan] = moves_[front];
              moves_[front] = move;
              scores_[front] = scoreGoodViolent<side>(move, victim, see);
              sees_[front] = static_cast<int16_t>(see);
              ++front;
              ++scan;
            } else {
              --badViolentBegin;
              moves_[scan] = moves_[badViolentBegin];
              moves_[badViolentBegin] = move;
              scores_[badViolentBegin] = scoreBadViolent(move, see);
              sees_[badViolentBegin] = static_cast<int16_t>(see);
            }
          };

          if constexpr (onlyViolent) {
            auto seeContext = StaticExchangeEvaluator::Context::build(state);
            while (scan < badViolentBegin) {
              classifyViolent(moves_[scan], seeContext);
            }
          } else {
            std::optional<StaticExchangeEvaluator::Context> seeContext;
            while (scan < badViolentBegin) {
              const Move move = moves_[scan];
              if (move.isViolentMove()) {
                if (!seeContext) {
                  seeContext.emplace(StaticExchangeEvaluator::Context::build(state));
                }
                classifyViolent(move, *seeContext);
              } else {
                ++scan;
              }
            }
          }

          goodViolentEnd_ = front;
          badViolentBegin_ = badViolentBegin;
          [[fallthrough]];
        }

        case Stage::YieldGoodViolent: {
          if (current_ < goodViolentEnd_) {
            pickNextBest<true>(current_, goodViolentEnd_);
            const size_t index = current_++;
            return { moves_[index], sees_[index], PickResult::Category::GoodViolent };
          }
          if constexpr (onlyViolent) {
            stage_ = Stage::BadViolent;
            break;
          } else {
            stage_ = Stage::Killer1;
          }
          [[fallthrough]];
        }

        case Stage::Killer1: {
          stage_ = Stage::Killer2;
          if constexpr (isInternal) {
            if (pickKiller(historyHeuristics_.getKiller(ply_, 0))) {
              return { moves_[current_++], 0, PickResult::Category::Killer };
            }
          }
          [[fallthrough]];
        }

        case Stage::Killer2: {
          stage_ = Stage::Quiets;
          if constexpr (isInternal) {
            if (pickKiller(historyHeuristics_.getKiller(ply_, 1))) {
              return { moves_[current_++], 0, PickResult::Category::Killer };
            }
          }
          [[fallthrough]];
        }

        case Stage::Quiets: {
          stage_ = Stage::YieldQuiets;
          if constexpr (!onlyViolent) {
            if (current_ < badViolentBegin_) {
              historyHeuristics_.scoreQuiets<side>(
                std::span<const Move>{ moves_.data() + current_, badViolentBegin_ - current_ },
                scores_ + current_,
                prev1_,
                prev2_);
            }
          }
          [[fallthrough]];
        }

        case Stage::YieldQuiets: {
          if constexpr (!onlyViolent) {
            if (current_ < badViolentBegin_) {
              pickNextBest<false>(current_, badViolentBegin_);
              const size_t index = current_++;
              return { moves_[index], scores_[index], PickResult::Category::Quiet };
            }
          }
          stage_ = Stage::BadViolent;
          [[fallthrough]];
        }

        case Stage::BadViolent:
        default: {
          assert(stage_ == Stage::BadViolent);
          assert(current_ < moves_.size());
          if constexpr (!onlyViolent) {
            pickNextBest<true>(current_, moves_.size());
          }
          const size_t index = current_++;
          return { moves_[index], sees_[index], PickResult::Category::BadViolent };
        }
        }
      }
    }
  };

}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
