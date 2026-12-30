#pragma once
#include "aspiration_window.h"
#include "boardstate.h"
#include "check_info.h"
#include "evaluation_policy.h"
#include "history_heuristics.h"
#include "negamax_search_config.h"
#include "negamax_search_state.h"
#include "node_meta.h"
#include "searching_policy.h"
#include "staged_move_picker.h"
#include "static_exchange_evaluation.h"
#include "transposition_table.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

namespace bb::searching {
  template <evaluation::EvaluationPolicy EvalPolicy>
  class NegamaxSearchPolicy {
    static constexpr int kLMRMaxDepth = 32;
    static constexpr size_t kLMRMaxMoves = 64;
    static constexpr double kLMRMaxReductionOffset = 1.9;
    static constexpr size_t kMaxTriedMoves = 64;
    static constexpr size_t kMaxProbCutCandidates = 32;
    static constexpr int32_t kHalfmoveScaleDenominator = 200;
    static constexpr int kTTCutoffMaxHalfmove = 90;
    static constexpr int kTTSameAgeHalfmoveThreshold = 40;
    static constexpr int kMaxExtensionDepthMultiplier = 2;

    EvalPolicy evalPolicy_;
    const NegamaxSearchConfig config_;
    TranspositionTable ttTable_;
    std::unique_ptr<HistoryHeuristics> historyHeuristics_;
    int drawHistoryIndex_ = 0;
    std::array<SearchFrame, kMaxDepthHardCutoff + 2> frames_{};
    std::array<std::array<int16_t, kLMRMaxMoves>, kLMRMaxDepth> lateMoveReductions_{};
    PVTable pvTable_{};
    MoveList rootMoves_;

    //////////////////////////
    // EVALUATION & SCORING //
    //////////////////////////

    static constexpr int32_t scaleStaticScore(const BoardState& state, int32_t staticScore) noexcept {
      return staticScore * (kHalfmoveScaleDenominator - state.getHalfmove()) / kHalfmoveScaleDenominator;
    }

    template <Side side>
    int32_t computeCorrectStaticScore(const BoardState& state, int32_t staticScore) const noexcept {
      return clampToNonMateScore(scaleStaticScore(state, staticScore) + historyHeuristics_->template getPawnCorrection<side>(state.getPawnHash()));
    }

    static int32_t computeTTCorrectStaticScore(int32_t correctStaticScore, const TTInfo& ttInfo) noexcept {
      if (!ttInfo.hasEntry() || isCheckmateScore(ttInfo.score)) {
        return correctStaticScore;
      }
      if (ttInfo.scoreType == TranspositionTable::ScoreType::Exact ||
          (ttInfo.scoreType == TranspositionTable::ScoreType::LowerBound && ttInfo.score > correctStaticScore) ||
          (ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound && ttInfo.score < correctStaticScore)) {
        return ttInfo.score;
      }
      return correctStaticScore;
    }

    /////////////////////////
    // TRANSPOSITION TABLE //
    /////////////////////////

    template <bool isPV>
    TTInfo probeTT(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) noexcept {
      ++context.probes;
      const auto* ttEntry = ttTable_.get(context.state.getHash());
      if (!ttEntry) {
        return {};
      }
      ++context.hits;

      if (ttEntry->hasStaticScore) {
        frame->staticScore = ttEntry->staticScore;
      }
      frame->inCheck = toCheckState(ttEntry->inCheck);

      const int32_t score = denormalizeScore(ttEntry->score, getPly(frame));
      bool isCutoff = false;
      if constexpr (!isPV) {
        const int halfmove = context.state.getHalfmove();
        if (halfmove < kTTCutoffMaxHalfmove &&
            (halfmove < kTTSameAgeHalfmoveThreshold || ttEntry->age == ttTable_.getAge()) &&
            ttEntry->depth >= depth) {
          isCutoff = ttEntry->isExact() || (ttEntry->isLowerBound() && score >= beta) || (ttEntry->isUpperBound() && score <= alpha);
        }
      }

      return TTInfo{
        .score = score,
        .depth = ttEntry->depth,
        .move = ttEntry->bestMove,
        .scoreType = ttEntry->scoreType,
        .isCutoff = isCutoff,
        .isPV = ttEntry->isPV
      };
    }

    template <bool isPV, TranspositionTable::ScoreType scoreType>
    void storeTT(const SearchContext& context, SearchFrame* frame, int depth,
                 Eval eval, Move bestMove, bool inCheck) noexcept {
      if (!eval.isUnreliable) {
        ttTable_.put(TranspositionTable::Entry{
          .key = context.state.getHash(),
          .score = normalizeScore(eval.score, getPly(frame)),
          .staticScore = frame->hasStaticScore() ? frame->staticScore : 0,
          .bestMove = bestMove,
          .depth = static_cast<int16_t>(depth),
          .age = 0,
          .scoreType = scoreType,
          .hasStaticScore = frame->hasStaticScore(),
          .inCheck = inCheck,
          .isPV = isPV,
        });
      }
    }

    template <Side side, bool isPV, TranspositionTable::ScoreType scoreType, bool inCheck>
    void storeNode(const SearchContext& context, SearchFrame* frame, int depth,
                   Eval eval, Move ttMove, int32_t staticScore) noexcept {
      storeTT<isPV, scoreType>(context, frame, depth, eval, ttMove, inCheck);
      if constexpr (!inCheck) {
        if (!eval.isUnreliable && !isCheckmateScore(eval.score) &&
            (scoreType == TranspositionTable::ScoreType::UpperBound || !ttMove.isViolentMove())) {
          historyHeuristics_->template updatePawnCorrection<side, scoreType>(
            context.state.getPawnHash(), depth, eval.score - scaleStaticScore(context.state, staticScore));
        }
      }
    }

    /////////////
    // HISTORY //
    /////////////

    template <Side side>
    void recordCutoff(const BoardState& state, int ply, int depth, Move move,
                      std::span<const Move> triedMoves, Move prev1, Move prev2) noexcept {
      if (!move.isViolentMove()) {
        historyHeuristics_->template recordQuietCutoff<side>(state, ply, depth, move, triedMoves, prev1, prev2);
      } else if (const Piece victim = StaticExchangeEvaluator::resolveVictim<side>(state, move); victim != NoPiece) {
        historyHeuristics_->template recordCaptureCutoff<side>(state, depth, move, victim, triedMoves);
      }
    }

    //////////////////////////
    // PRUNING & EXTENSIONS //
    //////////////////////////

    template <NodeMeta meta>
    bool tryPreMovePruning(SearchContext& context, SearchFrame* frame, int depth, int32_t beta,
                           int32_t correctStaticScore, bool isImproved,
                           const TTInfo& ttInfo, Eval& outEval) {
      static_assert(meta.isInternal() && !meta.isPV && !meta.isReSearchRoot());
      if (isCheckmateScore(beta)) [[unlikely]] {
        return false;
      }

      if (context.state.template countMMPiece<meta.side>() >= config_.kNullMoveMinPieces) {
        // Reverse futility pruning.
        if (depth <= config_.reverseFutilityDepth) {
          const int32_t margin = config_.reverseFutilityMultiplier * depth + config_.reverseFutilityBase + (isImproved ? 0 : config_.reverseFutilityImprovingBonus);
          if (correctStaticScore >= beta + margin) {
            outEval = Eval(std::max(beta, (correctStaticScore + beta) / 2), false);
            storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, outEval, ttInfo.move, false);
            return true;
          }
        }

        // Null move.
        if constexpr (meta.canNullMove()) {
          if (tryNullMovePruning<meta>(context, frame, depth, beta, correctStaticScore, isImproved, outEval)) {
            return true;
          }
        }
      }

      // Prob cut.
      if (depth >= config_.probCutDepth) {
        const int32_t probCutBeta = std::min(kMaxNonMateScore, beta + config_.probCutMargin);
        const int probCutDepth = depth - config_.probCutReduction;
        assert(probCutDepth >= 1);
        const bool ttFailsLow =
          (ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound || ttInfo.scoreType == TranspositionTable::ScoreType::Exact) &&
          ttInfo.depth >= probCutDepth + 1 &&
          ttInfo.score < probCutBeta;
        if (!ttFailsLow && tryProbCut<meta.flip().advanceNullMoveMode()>(context, frame, probCutDepth, correctStaticScore, probCutBeta, outEval)) {
          return true;
        }
      }

      return false;
    }

    template <NodeMeta meta>
    bool tryNullMovePruning(SearchContext& context, SearchFrame* frame, int depth, int32_t beta,
                            int32_t correctStaticScore, bool isImproved, Eval& outEval) {
      if (depth < config_.nullMoveDepth || correctStaticScore < beta) {
        return false;
      }

      const int evalBonus = (isImproved && correctStaticScore - beta >= config_.nullMoveEvalDivisor) ? 1 : 0;
      const int reduction = std::clamp(config_.nullMoveBase + depth / config_.nullMoveDepthDivisor + evalBonus, 1, depth - 1);
      assert(depth - reduction >= 1);

      Eval eval = withMove<meta.side, true>(context, frame, Move{}, [&] {
        return searchChild<meta.flip().disableNullMove()>(context, frame + 1, depth - reduction, beta - 1, beta, CheckState::Unknown);
      });
      if (context.aborted) [[unlikely]] {
        outEval = {};
        return true;
      }
      if (eval.score < beta) {
        return false;
      }
      if (isCheckmateScore(eval.score)) [[unlikely]] {
        eval.score = beta;
      }

      if (depth >= config_.nullMoveVerificationDepth) {
        const Eval verificationEval = reSearch<meta.setNullMoveMode(NodeMeta::NullMoveMode::VerificationRoot)>(
          context, frame, depth - reduction, beta - 1, beta);
        if (context.aborted) [[unlikely]] {
          outEval = {};
          return true;
        }
        if (verificationEval.score < beta) {
          return false;
        }
      }

      outEval = eval;
      return true;
    }

    template <NodeMeta childMeta>
    bool tryProbCut(SearchContext& context, SearchFrame* frame, int probCutDepth,
                    int32_t correctStaticScore, int32_t probCutBeta, Eval& outEval) {
      constexpr Side ally = getOtherSide(childMeta.side);
      MoveList violentMoves;
      context.state.template generateMoves<ally, true, false>(violentMoves);
      if (violentMoves.empty()) {
        return false;
      }

      struct ScoredCapture {
        Move move;
        int32_t see;
      };
      SmallVec<ScoredCapture, kMaxProbCutCandidates> candidates;
      const int32_t minSee = std::max<int32_t>(1, probCutBeta - correctStaticScore);
      std::optional<StaticExchangeEvaluator::Context> seeContext;

      for (const Move move : violentMoves) {
        const Piece victim = StaticExchangeEvaluator::resolveVictim<ally>(context.state, move);
        const Piece promotion = move.getPromotedPieceType();
        const int32_t promotionGain = promotion == NoPiece ? 0 : (config_.seePieceValues[promotion] - config_.seePieceValues[Pawn]);
        if ((victim == NoPiece ? 0 : config_.seePieceValues[victim]) + promotionGain < minSee) {
          continue;
        }
        if (!seeContext) {
          seeContext.emplace(StaticExchangeEvaluator::Context::build(context.state));
        }
        const int32_t see = StaticExchangeEvaluator::evaluate<ally>(context.state, move, victim, *seeContext, config_.seePieceValues);
        if (see >= minSee && candidates.size() < candidates.capacity()) {
          candidates.push({ move, see });
        }
      }
      if (candidates.empty()) {
        return false;
      }

      for (auto it = candidates.begin(); it != candidates.end(); ++it) {
        std::iter_swap(it, std::max_element(it, candidates.end(), [](const ScoredCapture& a, const ScoredCapture& b) {
          return a.see < b.see;
        }));

        const Move move = it->move;
        const Eval eval = withMove<ally, false>(context, frame, move, [&] {
          Eval quiescenceEval = searchChild<childMeta.toQuiescence()>(context, frame + 1, 0, probCutBeta - 1, probCutBeta, CheckState::Unknown);
          if (!context.aborted && quiescenceEval.score >= probCutBeta) {
            return searchChild<childMeta>(context, frame + 1, probCutDepth, probCutBeta - 1, probCutBeta, CheckState::Unknown);
          }
          return quiescenceEval;
        });

        if (context.aborted) [[unlikely]] {
          outEval = {};
          return true;
        }
        if (eval.score >= probCutBeta) {
          storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, probCutDepth + 1, eval, move, false);
          outEval = eval;
          return true;
        }
      }
      return false;
    }

    template <NodeMeta meta>
    bool trySingularExtension(SearchContext& context, SearchFrame* frame, int ply, int depth,
                              int32_t beta, Move move, const TTInfo& ttInfo,
                              int& extension, Eval& outCutoff) {
      // Eligibility check.
      if (depth < config_.singularExtensionDepth ||
          ttInfo.depth < depth - config_.singularExtensionDepthMargin ||
          ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound ||
          isCheckmateScore(ttInfo.score) ||
          ply >= kMaxExtensionDepthMultiplier * context.maxDepth) {
        return false;
      }

      // Reduced search excluding the TT move.
      const int32_t singularBeta = std::max(evaluation::kCheckmateLossScore + 1, ttInfo.score - config_.singularExtensionBase);
      const int singularDepth = (depth - 1) / 2;
      assert(singularDepth >= 1);

      frame->excludedMove = move;
      const Eval eval = reSearch<meta.setPV(false).disableNullMove().setSingularSearch(true)>(
        context, frame, singularDepth, singularBeta - 1, singularBeta);
      frame->excludedMove = Move{};
      if (context.aborted) [[unlikely]] {
        outCutoff = {};
        return true;
      }

      if (eval.score < singularBeta) {
        // Singular extension (double if far below margin).
        if constexpr (!meta.isPV) {
          extension = (eval.score < singularBeta - config_.singularExtensionDoubleMargin) ? 2 : 1;
        } else {
          extension = 1;
        }
      } else if constexpr (!meta.isPV) {
        // Multi-cut pruning.
        if (singularBeta >= beta && !isCheckmateScore(beta)) {
          outCutoff = Eval(singularBeta, false);
          return true;
        }
        // Negative extension.
        if (ttInfo.score >= beta) {
          extension = -1;
        }
      }
      return false;
    }

    template <Side side>
    bool canPruneMove(const BoardState& state, int depth, int quietCount, bool isImproved,
                      int32_t correctStaticScore, int32_t alpha, int32_t bestScore,
                      const StagedMovePicker::PickResult& picked, CheckInfo& checkInfo,
                      CheckState& outChildCheck) const noexcept {
      if (picked.isQuiet()) {
        const bool lmp = depth <= config_.lateMovePruningDepth &&
                         quietCount >= (depth * depth + config_.lateMovePruningBase) * (isImproved ? 2 : 1);
        const bool futility = depth <= config_.futilityDepth &&
                              correctStaticScore + config_.futilityMultiplier * depth + config_.futilityBase + (isImproved ? config_.futilityImprovingBonus : 0) <= alpha;
        if (!(lmp || futility) || isCheckmateScore(bestScore)) {
          return false;
        }
        const bool givesCheck = checkInfo.template givesCheck<side, true>(state, picked.move);
        outChildCheck = toCheckState(givesCheck);
        return !givesCheck;
      }
      return picked.move.isViolentMove() &&
             depth <= config_.seePruningDepth &&
             picked.heuristicScore < config_.seePruningMultiplier * depth + config_.seePruningBase &&
             picked.move.getPromotedPieceType() == NoPiece;
    }

    /////////////////
    // CORE SEARCH //
    /////////////////

    int getPly(const SearchFrame* frame) const noexcept {
      return static_cast<int>(frame - frames_.data());
    }

    static SearchResult makeSearchResult(const SearchContext& context, int32_t score, Move move, std::span<const Move> pvLine) noexcept {
      return SearchResult{
        .score = score,
        .move = move,
        .pvLine = pvLine,
        .nodes = context.nodes,
        .searchingTime = {},
        .probes = context.probes,
        .hits = context.hits,
        .plyReached = context.plyReached,
        .aborted = false
      };
    }

    template <Side side, bool isNullMove, typename Func>
    auto withMove(SearchContext& context, SearchFrame* frame, Move move, Func&& func) {
      const MoveUndo undo = context.state.template makeMove<side, isNullMove>(move, evalPolicy_);
      if constexpr (!isNullMove) {
        ttTable_.prefetch(context.state.getHash());
        frame->move = move;
      } else {
        frame->move = Move{};
      }
      context.history.push(context.state.getHash());
      auto result = func();
      context.history.pop();
      context.state.template unmakeMove<side, isNullMove>(move, undo, evalPolicy_);
      return result;
    }

    template <NodeMeta reSearchMeta>
    Eval reSearch(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) {
      const Move savedMove = frame->move;
      const Eval eval = searchInternal<reSearchMeta>(context, frame, depth, alpha, beta);
      frame->move = savedMove;
      return eval;
    }

    template <NodeMeta meta>
    Eval searchChild(SearchContext& context, SearchFrame* childFrame, int childDepth,
                     int32_t alpha, int32_t beta, CheckState knownInCheck) {
      childFrame->reset(knownInCheck);
      if constexpr (meta.isPV) {
        pvTable_.clear(getPly(childFrame));
      }
      Eval eval = searchInternal<meta>(context, childFrame, childDepth, -beta, -alpha);
      eval.score = -eval.score;
      return eval;
    }

    template <NodeMeta meta, bool isRoot, bool inCheck>
    Eval searchPVS(SearchContext& context, SearchFrame* frame, int depth, int childDepth,
                   size_t searchedIndex, const StagedMovePicker::PickResult& picked,
                   CheckState childCheckState, bool isTTPV, int32_t alpha, int32_t beta) {
      constexpr auto childMeta = meta.flip().advanceNullMoveMode().setSingularSearch(false);
      SearchFrame* childFrame = frame + 1;

      if (searchedIndex == 0 || childDepth <= 0) {
        return searchChild<childMeta.setPV(meta.isPV)>(context, childFrame, childDepth, alpha, beta, childCheckState);
      }

      int reduction = 0;
      if constexpr (!inCheck) {
        if (depth >= config_.lateMoveReductionDepth && (picked.isQuiet() || picked.isBadViolent())) {
          int scaledReduction = lateMoveReductions_[std::min(depth, kLMRMaxDepth - 1)][std::min<size_t>(searchedIndex, kLMRMaxMoves - 1)];
          scaledReduction += picked.isBadViolent() ? HistoryHeuristics::kLMRScale : historyHeuristics_->getHistoryReduction(picked.heuristicScore);
          if constexpr (!isRoot) {
            scaledReduction += frame->isImproved ? -HistoryHeuristics::kLMRScale : HistoryHeuristics::kLMRScale;
          }
          if constexpr (meta.isPV) {
            scaledReduction -= HistoryHeuristics::kLMRScale;
          } else if (isTTPV) {
            scaledReduction -= HistoryHeuristics::kLMRScale;
          }
          if (scaledReduction >= HistoryHeuristics::kLMRScale) {
            if (childCheckState == CheckState::Unknown) {
              childCheckState = toCheckState(context.state.template isInCheck<childMeta.side>());
            }
            if (childCheckState == CheckState::InCheck) {
              scaledReduction -= HistoryHeuristics::kLMRScale;
            }
          }
          assert(childDepth >= 1);
          reduction = std::clamp(scaledReduction / HistoryHeuristics::kLMRScale, 0, childDepth - 1);
        }
      }

      // Reduced depth + null-window search.
      Eval eval = searchChild<childMeta.setPV(false)>(context, childFrame, childDepth - reduction, alpha, alpha + 1, childCheckState);
      if (context.aborted) [[unlikely]] {
        return {};
      }
      if constexpr (!inCheck) {
        // Raised alpha, do a full-depth null-window search.
        if (reduction > 0 && eval.score > alpha) {
          eval = searchChild<childMeta.setPV(false)>(context, childFrame, childDepth, alpha, alpha + 1, childCheckState);
        }
      }
      if constexpr (meta.isPV) {
        // Raised alpha again, do a full-depth full-window search.
        if (!context.aborted && eval.score > alpha) {
          eval = searchChild<childMeta.setPV(true)>(context, childFrame, childDepth, alpha, beta, childCheckState);
        }
      }
      return eval;
    }

    // Search an internal or quiescence node specialized on side, metadata, and check state.
    template <NodeMeta meta, bool inCheck>
    Eval searchNode(SearchContext& context, SearchFrame* frame, int ply, int depth,
                    int32_t alpha, int32_t beta, TTInfo ttInfo) {
      if constexpr (meta.isInternal() && !meta.isPV) {
        assert(beta == alpha + 1);
      }
      if constexpr (meta.isQuiescence()) {
        // 50 moves, 3 fold, and a little bit of perpetual.
        if constexpr (inCheck) {
          if (context.isDraw()) [[unlikely]] {
            return Eval(0, true);
          }
        } else if (ttInfo.move && !ttInfo.move.isViolentMove()) {
          ttInfo.move = Move{};
        }
      }

      Eval bestEval(kNoBestScore, false);
      int32_t staticScore = 0;
      int32_t correctStaticScore = 0;
      bool isImproved = false;

      if constexpr (!inCheck) {
        if constexpr (!meta.isReSearchRoot()) {
          // Pawn + other static correction.
          assert(!frame->hasCorrectStaticScore());
          staticScore = frame->getStaticScore(context.state, evalPolicy_);
          frame->correctStaticScore = computeCorrectStaticScore<meta.side>(context.state, staticScore);
        } else {
          assert(frame->hasCorrectStaticScore());
        }
        correctStaticScore = frame->correctStaticScore;
        if constexpr (!meta.isPV && !meta.isReSearchRoot()) {
          // TT static correction.
          correctStaticScore = computeTTCorrectStaticScore(correctStaticScore, ttInfo);
        }
      }

      if constexpr (meta.isInternal()) {
        if constexpr (!meta.isReSearchRoot()) {
          if constexpr (!inCheck) {
            isImproved = frame->isImproving(ply, config_.improvingThreshold);
          }
          frame->isImproved = isImproved;
        } else {
          isImproved = frame->isImproved;
          assert(isImproved == frame->isImproving(ply, config_.improvingThreshold));
        }

        // Pre-move pruning (RFP, NMP, ProbCut).
        if constexpr (!meta.isPV && !meta.isReSearchRoot() && !inCheck) {
          Eval cutoffEval;
          if (tryPreMovePruning<meta>(context, frame, depth, beta, correctStaticScore, isImproved, ttInfo, cutoffEval)) {
            return cutoffEval;
          }
        }
      } else if constexpr (!inCheck) {
        // Stand pat.
        if (correctStaticScore >= beta) {
          return Eval(correctStaticScore, false);
        }
        bestEval = Eval(correctStaticScore, false);
        alpha = std::max(alpha, correctStaticScore);
      }

      const Move prev1 = meta.isInternal() ? frame->getPrevMove(ply, 1) : Move{};
      const Move prev2 = meta.isInternal() ? frame->getPrevMove(ply, 2) : Move{};
      StagedMovePicker picker(ply, prev1, prev2, *historyHeuristics_, config_);
      auto generateMoves = [&]() noexcept {
        context.state.template generateMoves<meta.side, !inCheck && meta.isQuiescence(), inCheck>(picker.moves());
      };

      // Move generation (deferred if TT move is available).
      const bool hasTTMove = !meta.isReSearchRoot() && ttInfo.move;
      if (!hasTTMove) {
        generateMoves();
        // Checkmate, stalemate, or quiet leaf.
        if (picker.moves().empty()) {
          if constexpr (inCheck) {
            return Eval(evaluation::kCheckmateLossScore + ply, false);
          } else if constexpr (meta.isInternal()) {
            return Eval(evaluation::kStalemateScore, false);
          } else {
            return bestEval;
          }
        }
      }

      if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
        historyHeuristics_->clearKillers(ply + 1);
      }

      Move bestMove{};
      int quietCount = 0;
      size_t searchedMoves = 0;
      size_t totalMoves = hasTTMove ? 1 : picker.moves().size();
      std::conditional_t<meta.isInternal() && !meta.isPV && !inCheck, CheckInfo, std::monostate> checkInfo;
      std::conditional_t<meta.isInternal() && !meta.isReSearchRoot(), SmallVec<Move, kMaxTriedMoves>, std::monostate> triedMoves;

      constexpr auto pickerMode = meta.isInternal()
        ? (meta.isReSearchRoot() ? StagedMovePicker::Mode::InternalReSearch : StagedMovePicker::Mode::Internal)
        : (inCheck ? StagedMovePicker::Mode::QuiescenceAll : StagedMovePicker::Mode::QuiescenceViolent);

      for (size_t moveIndex = 0; moveIndex < totalMoves; ++moveIndex) {
        const auto picked = picker.pick<meta.side, pickerMode>(ttInfo.move, context.state);
        const Move move = picked.move;
        if constexpr (meta.isSingularSearch) {
          if (move == frame->excludedMove) [[unlikely]] {
            continue;
          }
        }

        CheckState childCheckState = CheckState::Unknown;
        if constexpr (!inCheck) {
          if constexpr (meta.isInternal() && !meta.isPV) {
            if (!move.isViolentMove()) {
              ++quietCount;
            }
            if (searchedMoves > 0 &&
                canPruneMove<meta.side>(context.state, depth, quietCount, isImproved, correctStaticScore, alpha, bestEval.score, picked, checkInfo, childCheckState)) {
              // Late move pruning.
              continue;
            }
          } else if constexpr (meta.isQuiescence()) {
            if (picked.isBadViolent()) {
              // SEE pruning.
              break;
            }
          }
        }

        // Check and singular extensions.
        int extension = (inCheck && ply < kMaxExtensionDepthMultiplier * context.maxDepth) ? 1 : 0;
        if constexpr (meta.isInternal() && !meta.isReSearchRoot() && !inCheck) {
          Eval cutoffEval;
          if (hasTTMove && moveIndex == 0 && trySingularExtension<meta>(context, frame, ply, depth, beta, move, ttInfo, extension, cutoffEval)) {
            return cutoffEval;
          }
        }

        // Make move and search.
        const size_t searchedIndex = searchedMoves++;
        const Eval eval = withMove<meta.side, false>(context, frame, move, [&] {
          if constexpr (meta.isInternal()) {
            return searchPVS<meta, false, inCheck>(context, frame, depth, depth - 1 + extension, searchedIndex, picked, childCheckState, ttInfo.isPV, alpha, beta);
          } else {
            return searchChild<meta.flip().setPV(false)>(context, frame + 1, depth - 1, alpha, beta, CheckState::Unknown);
          }
        });

        if (context.aborted) [[unlikely]] {
          return {};
        }

        if (eval.score > bestEval.score) {
          bestEval = eval;
          // Beta cutoff.
          if (eval.score >= beta) {
            if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
              recordCutoff<meta.side>(context.state, ply, depth, move, { triedMoves.begin(), triedMoves.size() }, prev1, prev2);
              storeNode<meta.side, meta.isPV, TranspositionTable::ScoreType::LowerBound, inCheck>(context, frame, depth, bestEval, move, staticScore);
            }
            return bestEval;
          }
          if constexpr (meta.isPV || meta.isQuiescence()) {
            if (eval.score > alpha) {
              alpha = eval.score;
              if constexpr (meta.isPV) {
                bestMove = move;
                pvTable_.update(ply, bestMove);
              }
            }
          }
        }

        if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
          if (triedMoves.size() < triedMoves.capacity()) {
            triedMoves.push(move);
          }
        }

        // Lazily generate remaining moves after TT move.
        if constexpr (!meta.isReSearchRoot()) {
          if (moveIndex == 0 && picker.moves().empty()) {
            generateMoves();
            totalMoves = picker.moves().size();
            if (totalMoves > 1) {
              picker.prepareAfterTTMove(ttInfo.move);
            }
          }
        }
      }

      // Store node result in TT and update correction history.
      if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
        assert(bestEval.score > kNoBestScore);
        if constexpr (meta.isPV) {
          if (bestMove) {
            storeNode<meta.side, true, TranspositionTable::ScoreType::Exact, inCheck>(context, frame, depth, bestEval, bestMove, staticScore);
            return bestEval;
          }
        }
        storeNode<meta.side, meta.isPV, TranspositionTable::ScoreType::UpperBound, inCheck>(context, frame, depth, bestEval, ttInfo.move, staticScore);
      }
      return bestEval;
    }

    template <NodeMeta meta>
    Eval searchInternal(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) {
      ++context.nodes;
      if (context.mustAbort()) [[unlikely]] {
        context.aborted = true;
        return {};
      }
      const int ply = getPly(frame);
      TTInfo ttInfo{};
      assert(!meta.isReSearchRoot() || depth > 0);
      if constexpr (!meta.isReSearchRoot()) {
        context.plyReached = std::max(context.plyReached, ply);
        if (ply >= kMaxDepthHardCutoff) [[unlikely]] {
          return Eval(computeCorrectStaticScore<meta.side>(context.state, frame->getStaticScore(context.state, evalPolicy_)), false);
        }
        if constexpr (meta.isInternal()) {
          if (context.isDraw()) [[unlikely]] {
            return Eval(0, true);
          }

          // Mate pruning.
          alpha = std::max(alpha, evaluation::kCheckmateLossScore + ply);
          beta = std::min(beta, evaluation::kCheckmateWinScore - ply - 1);
          if (alpha >= beta) [[unlikely]] {
            return Eval(alpha, false);
          }

          if (depth <= 0) {
            --context.nodes;
            return searchInternal<meta.toQuiescence()>(context, frame, 0, alpha, beta);
          }
        }

        ttInfo = probeTT<meta.isPV>(context, frame, meta.isInternal() ? depth : 0, alpha, beta);
        if (ttInfo.isCutoff) {
          return Eval(ttInfo.score, false);
        }

        if constexpr (meta.isInternal()) {
          if (depth >= config_.internalIterativeReductionDepth && !ttInfo.move) {
            --depth;
          }
        }

        if (frame->template isInCheck<meta.side>(context.state)) [[unlikely]] {
          return searchNode<meta, true>(context, frame, ply, depth, alpha, beta, ttInfo);
        }
        return searchNode<meta, false>(context, frame, ply, depth, alpha, beta, ttInfo);
      } else {
        assert(ply < kMaxDepthHardCutoff);
        assert(frame->inCheck == CheckState::NotInCheck);
        return searchNode<meta, false>(context, frame, ply, depth, alpha, beta, ttInfo);
      }
    }

  public:
    ///////////////
    // LIFECYCLE //
    ///////////////

    explicit NegamaxSearchPolicy(EvalPolicy evalPolicy, NegamaxSearchConfig searchConfig, size_t transpositionTableSize)
      : evalPolicy_(std::move(evalPolicy)),
        config_(searchConfig),
        ttTable_(transpositionTableSize),
        historyHeuristics_(std::make_unique<HistoryHeuristics>(searchConfig)) {
      assert(config_.probCutDepth > config_.probCutReduction);
      static_assert(NegamaxSearchConfig::lateMoveReductionDepth >= 0);
      for (int depth = config_.lateMoveReductionDepth; depth < kLMRMaxDepth; ++depth) {
        const double lnDepth = std::log(double(depth));
        const double maxReduction = (double(depth) - kLMRMaxReductionOffset) * HistoryHeuristics::kLMRScale;
        for (size_t i = 1; i < kLMRMaxMoves; ++i) {
          const double raw = (config_.lateMoveReductionBase + lnDepth * std::log(double(i)) / config_.lateMoveReductionDivisor) * HistoryHeuristics::kLMRScale;
          lateMoveReductions_[depth][i] = static_cast<int16_t>(std::round(std::min(maxReduction, raw)));
        }
      }
    }

    void reset() {
      evalPolicy_.reset();
      ttTable_.clear();
      historyHeuristics_->clear();
      rootMoves_.clear();
      drawHistoryIndex_ = 0;
    }

    void resetTurn() {
      evalPolicy_.reset();
      rootMoves_.clear();
    }

    /////////////////
    // ROOT SEARCH //
    /////////////////

    template <Side side>
    SearchResult search(BoardState& state, const SearchParam& param) {
      constexpr NodeMeta meta(side, NodeMeta::NodeType::Internal, true, NodeMeta::NullMoveMode::Allowed, false);
      SearchFrame* frame = frames_.data();

      // Lazily generate the moves.
      if (rootMoves_.empty()) {
        state.template generateMoves<side>(rootMoves_);
        historyHeuristics_->clearKillers();
        ttTable_.age();
        drawHistoryIndex_ = std::max(0, static_cast<int>(param.history.size()) - 1 - state.getHalfmove());

        frame->clear();
        frame->staticScore = evalPolicy_.evaluate(state);
        frame->inCheck = toCheckState(state.template isInCheck<side>());
      }

      frame->correctStaticScore = computeCorrectStaticScore<side>(state, frame->staticScore);

      SearchContext context{
        .state = state,
        .history = param.history,
        .isTimeUpHard = param.isTimeUpHard ? &param.isTimeUpHard : nullptr,
        .nodes = 1,
        .probes = 0,
        .hits = 0,
        .maxDepth = param.maxDepth,
        .drawHistoryIndex = drawHistoryIndex_,
        .plyReached = 0,
        .aborted = false
      };

      const bool inCheck = (frame->inCheck == CheckState::InCheck);
      if (rootMoves_.empty()) [[unlikely]] {
        return makeSearchResult(context, inCheck ? evaluation::kCheckmateLossScore : evaluation::kStalemateScore, Move{}, {});
      }

      TTInfo ttInfo = probeTT<true>(context, frame, context.maxDepth, 0, 0);
      AspirationWindow window(context.maxDepth, ttInfo.score, config_.aspirationWindow, config_.aspirationWindowDivisor);
      StagedMovePicker picker(0, Move{}, Move{}, *historyHeuristics_, config_);
      picker.moves() = rootMoves_;

      for (;;) {
        int32_t alpha = window.alpha();
        const int32_t beta = window.beta();
        Eval bestEval(kNoBestScore, false);
        Move bestMove{};
        pvTable_.clear(0);
        historyHeuristics_->clearKillers(1);

        picker.restart();

        for (size_t moveIndex = 0; moveIndex < picker.moves().size(); ++moveIndex) {
          const auto picked = picker.pick<side, StagedMovePicker::Mode::Internal>(ttInfo.move, state);
          const Move move = picked.move;
          assert(picker.moves()[moveIndex] == move);

          const Eval eval = withMove<side, false>(context, frame, move, [&] {
            return inCheck
              ? searchPVS<meta, true, true>(context, frame, context.maxDepth, context.maxDepth, moveIndex, picked, CheckState::Unknown, false, alpha, beta)
              : searchPVS<meta, true, false>(context, frame, context.maxDepth, context.maxDepth - 1, moveIndex, picked, CheckState::Unknown, false, alpha, beta);
          });

          if (context.aborted) [[unlikely]] {
            return SearchResult{ .aborted = true };
          }

          if (eval.score > bestEval.score) {
            bestEval = eval;
            if (eval.score > alpha) {
              alpha = eval.score;
              bestMove = move;
              pvTable_.update(0, bestMove);
              if (eval.score >= beta) {
                recordCutoff<side>(state, 0, context.maxDepth, move, { picker.moves().data(), moveIndex }, Move{}, Move{});
                ttInfo.move = bestMove;
                break;
              }
            }
          }
        }

        if (window.expand(bestEval.score)) {
          continue;
        }

        assert(static_cast<bool>(bestMove));
        bestEval.isUnreliable = false;
        storeTT<true, TranspositionTable::ScoreType::Exact>(context, frame, context.maxDepth, bestEval, bestMove, inCheck);
        return makeSearchResult(context, bestEval.score, bestMove, pvTable_.line(0));
      }
    }
  };

  template <typename EvalPolicy>
  NegamaxSearchPolicy(EvalPolicy, NegamaxSearchConfig, size_t) -> NegamaxSearchPolicy<std::decay_t<EvalPolicy>>;
}
