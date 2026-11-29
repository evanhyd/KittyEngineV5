#pragma once
#include "evaluation_policy.h"
#include "searching_policy.h"
#include "boardstate.h"
#include "transposition_table.h"
#include "node_meta.h"
#include "staged_move_picker.h"
#include "history_heuristics.h"
#include "negamax_search_config.h"
#include "aspiration_window.h"
#include "search_types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

namespace bb::searching {
  template <evaluation::EvaluationPolicy EvalPolicy>
  class NegamaxSearchPolicy {
    // PRIVATE MEMBERS
    EvalPolicy evalPolicy_;
    const NegamaxSearchConfig config_;
    const int32_t aspirationWindow_;
    std::array<SearchFrame, kMaxDepthHardCutoff + 2> frames_;
    PVTable pvTable_{};
    std::array<std::array<uint8_t, MoveList{}.capacity()>, kMaxDepthHardCutoff + 1> lateMoveReductions_{};
    TranspositionTable ttTable_;
    HistoryHeuristics historyHeuristics_;
    MoveList rootMoves_;
    int drawHistoryIndex_ = 0;

    int getPly(const SearchFrame* frame) const noexcept {
      return static_cast<int>(frame - frames_.data());
    }


    // HEURISTICS CONDITION CHECK // 
    bool canApplyInternalIterativeReduction(int depth, Move ttMove) const noexcept {
      return depth >= config_.internalIterativeDeepeningDepth && !ttMove;
    }

    template <Side side>
    bool canApplyStaticPruning(const BoardState& state, bool inCheck, int32_t beta) const noexcept {
      return !inCheck &&
             !isCheckmateScore(beta) &&
             state.template countMMPiece<side>() >= config_.kNullMoveMinPieces;
    }

    bool canApplyReverseFutilityPruning(int depth, int32_t staticScore, int32_t beta, bool isImproved) const noexcept {
      if (depth > config_.reverseFutilityDepth) {
        return false;
      }
      const int32_t margin = config_.reverseFutilityMultiplier * depth + config_.reverseFutilityBase + (isImproved ? 0 : config_.reverseFutilityImprovingBonus);
      return staticScore >= beta + margin;
    }

    bool canApplyNullMovePruning(int depth, int32_t staticScore, int32_t beta) const noexcept {
      return depth >= config_.nullMoveDepth && staticScore >= beta;
    }

    bool canApplyLateMovePruning(int depth, int ply, int quietCount, bool isImproved, int32_t bestScore, Move move) const noexcept {
      if (depth > config_.lateMovePruningDepth) {
        return false;
      }
      const int lmpThreshold = (config_.lateMovePruningMultiplier * depth * depth + config_.lateMovePruningBase) * (isImproved ? 2 : 1);
      return quietCount >= lmpThreshold &&
             !isCheckmateScore(bestScore) &&
             !historyHeuristics_.isKillerMove(ply, move);
    }

    bool canApplyFutilityPruning(int depth, int ply, int32_t staticScore, int32_t bestScore, bool isImproved, Move move) const noexcept {
      if (depth > config_.futilityDepth) {
        return false;
      }
      const int32_t margin = config_.futilityMultiplier * depth + config_.futilityBase + (isImproved ? config_.futilityImprovingBonus : 0);
      return staticScore + margin <= bestScore &&
             !historyHeuristics_.isKillerMove(ply, move);
    }

    bool canApplySeePruning(int depth, Move move, int32_t heuristicScore) const noexcept {
      return depth <= config_.seePruningDepth &&
             heuristicScore < config_.seePruningMultiplier * depth + config_.seePruningBase &&
             move.getPromotedPieceType() == NoPiece;
    }

    bool canApplySingularExtension(size_t moveIndex, int depth, int ply, int maxDepth,
                                   bool inCheck, int32_t beta, const TTProbeResult& ttEval) const noexcept {
      return moveIndex == 0 &&
             depth >= config_.singularExtensionDepth &&
             ttEval.depth >= depth - config_.singularExtensionDepthMargin &&
             ttEval.move &&
             !inCheck &&
             ttEval.score >= beta &&
             ttEval.scoreType != TranspositionTable::ScoreType::UpperBound &&
             !isCheckmateScore(ttEval.score) &&
             ply < 2 * maxDepth;
    }

    static bool canApplyMultiCut(int32_t singularBeta, int32_t beta) noexcept {
      return singularBeta >= beta && !isCheckmateScore(beta);
    }

    bool canApplyLateMoveReduction(int depth, int ply, bool inCheck, bool isViolent, bool isBadViolent, Move move) const noexcept {
      return depth >= config_.lateMoveReductionDepth &&
             !inCheck &&
             (isBadViolent || (!isViolent && !historyHeuristics_.isKillerMove(ply, move)));
    }

    template <Side side>
    int32_t computeCorrectStaticScore(int32_t staticScore, ZobristHash::Hash pawnHash) const noexcept {
      return clampToNonMateScore(staticScore + historyHeuristics_.template getPawnCorrection<side>(pawnHash));
    }

    static bool canUpdatePawnCorrection(bool inCheck, Move bestMove, int32_t score,
                                        int32_t correctStaticScore, TranspositionTable::ScoreType scoreType) noexcept {
      if (inCheck || isCheckmateScore(score) || (bestMove && bestMove.isViolentMove())) {
        return false;
      }
      if (scoreType == TranspositionTable::ScoreType::LowerBound) {
        return score > correctStaticScore;
      }
      if (scoreType == TranspositionTable::ScoreType::UpperBound) {
        return score < correctStaticScore;
      }
      return true;
    }


    // History heuristics.
    template <Side side>
    void recordCutoff(int ply, int depth, const MoveList& moves, size_t moveIndex,
                      Move move, Piece capturedPiece, Move prev1, Move prev2) noexcept {
      if (!move.isViolentMove()) {
        historyHeuristics_.template recordQuietCutoff<side>(ply, depth, moves, moveIndex, prev1, prev2);
      } else if (capturedPiece != NoPiece) {
        historyHeuristics_.template recordCaptureCutoff<side>(move.getMovedPiece(), move.to(), capturedPiece, depth);
      }
    }

    /////////////////////////
    // TRANSPOSITION TABLE //
    /////////////////////////
    template <bool isPV, TranspositionTable::ScoreType scoreType>
    void storeTT(const SearchContext& context, SearchFrame* frame, int depth,
                 Eval eval, Move bestMove, bool inCheck) noexcept {
      if (!eval.isUnreliable) {
        ttTable_.put(TranspositionTable::Entry{
          .key = context.state.getHash(),
          .score = normalizeScore(eval.score, getPly(frame)),
          .staticScore = frame->staticScore.value_or(0),
          .bestMove = bestMove,
          .depth = static_cast<int16_t>(depth),
          .age = 0,
          .scoreType = scoreType,
          .hasStaticScore = frame->staticScore.has_value(),
          .inCheck = inCheck,
          .hasInCheck = true,
          .isPV = isPV,
        });
      }
    }

    template <NodeMeta meta>
    TTProbeResult probeTT(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) noexcept {
      ++context.probes;
      auto ttEntry = ttTable_.get(context.state.getHash());
      if (!ttEntry) {
        return TTProbeResult{ .type = TTProbeResult::Type::None };
      }
      ++context.hits;

      if (ttEntry->hasStaticScore) {
        frame->staticScore = ttEntry->staticScore;
      }
      if (ttEntry->hasInCheck) {
        frame->inCheck = ttEntry->inCheck;
      }

      const int ply = getPly(frame);
      const int32_t score = denormalizeScore(ttEntry->score, ply);
      typename TTProbeResult::Type type = TTProbeResult::Type::None;

      if (meta.isPV) {
        type = TTProbeResult::Type::Staled;
      } else if ((ttEntry->isLowerBound() && score >= beta) || (ttEntry->isUpperBound() && score <= alpha) || ttEntry->isExact()) {
        type = (ttEntry->depth >= depth) ? TTProbeResult::Type::Cutoff : TTProbeResult::Type::Staled;
      }

      return TTProbeResult{ .type = type, .scoreType = ttEntry->scoreType, .score = score, .depth = ttEntry->depth, .move = ttEntry->bestMove };
    }

    //////////////////
    // SEARCH CHILD //
    //////////////////
    template <NodeMeta meta>
    Eval searchChild(SearchContext& context, SearchFrame* childFrame, const int childDepth, const int32_t childAlpha, const int32_t childBeta) {
      if (context.aborted) [[unlikely]] {
        return {};
      }
      childFrame->clear();
      pvTable_.clear(getPly(childFrame));
      Eval result = searchInternal<meta>(context, childFrame, childDepth, -childBeta, -childAlpha);
      if (context.aborted) [[unlikely]] {
        return {};
      }
      result.score = -result.score;
      return result;
    }

    template <NodeMeta meta, bool isRoot>
    Eval searchPVS(SearchContext& context, SearchFrame* frame, int depth, int childDepth, int ply,
                       size_t moveIndex, bool isFirstMove, bool inCheck, bool isImproved,
                       bool isViolent, bool isBadViolent, Move move, int32_t heuristicScore,
                       int32_t alpha, int32_t beta) {
      constexpr auto childMeta = meta.flip().setCanNullMove(true).setSingularSearch(false);

      // First move or root move always full window.
      if (isFirstMove || (isRoot && depth < config_.lateMoveReductionDepth)) {
        return searchChild<childMeta.setPV(meta.isPV)>(context, frame + 1, childDepth, alpha, beta);
      }

      // Late move reduction.
      // If reduction > 0, then LMR (narrow window + reduced depth).
      // If reduction == 0, then scout (narrow window).
      int reduction = 0;
      if (canApplyLateMoveReduction(depth, ply, inCheck, isViolent, isBadViolent, move)) {
        reduction = int(lateMoveReductions_[depth][moveIndex]);
        if (isBadViolent) {
          ++reduction;
        } else if (!isViolent) {
          reduction += historyHeuristics_.getHistoryReduction(heuristicScore);
        }
        if constexpr (!isRoot) {
          reduction += (isImproved ? -1 : 1);
        }
        reduction = std::clamp(reduction, 0, childDepth - 1);
      }

      Eval result = searchChild<childMeta.setPV(false)>(context, frame + 1, childDepth - reduction, alpha, alpha + 1);
      if (context.aborted) [[unlikely]] {
        return {};
      }

      // If LMR improves alpha, research with scout.
      if (reduction > 0 && result.score > alpha) {
        result = searchChild<childMeta.setPV(false)>(context, frame + 1, childDepth, alpha, alpha + 1);
        if (context.aborted) [[unlikely]] {
          return {};
        }
      }

      // If within window, full search.
      // Non PV can stop, because it only needed to prove improvement.
      if constexpr (meta.isPV) {
        if (alpha < result.score && result.score < beta) {
          result = searchChild<childMeta.setPV(true)>(context, frame + 1, childDepth, alpha, beta);
        }
      }
      return result;
    }

    template <NodeMeta meta>
    Eval searchInternal(SearchContext& context, SearchFrame* frame, int depth, const int32_t alpha, const int32_t beta) {
      // Update tracked stats and check search deadline.
      ++context.nodes;
      if (context.mustAbort()) [[unlikely]] {
        context.aborted = true;
        return {};
      }
      const int ply = getPly(frame);
      context.plyReached = std::max(context.plyReached, ply);
      if (ply >= kMaxDepthHardCutoff) {
        return Eval(frame->getStaticScore(context.state, evalPolicy_), false);
      }

      // Main logic.
      TTProbeResult ttEval{};
      assert(!meta.isSingularSearch || depth > 0);
      if constexpr (!meta.isSingularSearch) {
        if constexpr (meta.isInternal()) {
          if (auto drawEval = context.checkDraw(ply)) {
            return *drawEval;
          }
          if (depth <= 0) {
            --context.nodes;
            return searchInternal<meta.toQuiescence()>(context, frame, 0, alpha, beta);
          }
        }

        if (ttEval = probeTT<meta>(context, frame, meta.isInternal() ? depth : 0, alpha, beta);
            ttEval.type == TTProbeResult::Type::Cutoff) {
          return Eval(ttEval.score, false);
        }

        if constexpr (meta.isInternal()) {
          // Internal Iterative Reduction.
          if (canApplyInternalIterativeReduction(depth, ttEval.move)) {
            --depth;
          }
        } else if (ttEval.move && !ttEval.move.isViolentMove() && !frame->template isInCheck<meta.side>(context.state)) {
          ttEval.move = Move{};
        }
      }

      Eval bestEval(alpha, false);
      const Move prev1 = frame->getPrevMove(ply, 1);
      const Move prev2 = frame->getPrevMove(ply, 2);
      StagedMovePicker picker(ply, prev1, prev2, historyHeuristics_);
      const bool inCheck = frame->template isInCheck<meta.side>(context.state);
      const int32_t staticScore = !inCheck ? frame->getStaticScore(context.state, evalPolicy_) : 0;
      const int32_t correctStaticScore = !inCheck
        ? frame->getCorrectStaticScore([&]() noexcept { return computeCorrectStaticScore<meta.side>(staticScore, context.state.getPawnHash()); })
        : 0;
      const bool isImproved = meta.isInternal() && !inCheck && frame->isImproving(ply, correctStaticScore, config_.improvingThreshold);


      if constexpr (meta.isInternal()) {
        if constexpr (!meta.isPV && !meta.isSingularSearch) {
          // Disable when in check, or low material (zugzwang risk).
          if (canApplyStaticPruning<meta.side>(context.state, inCheck, beta)) {

            // Reverse Futility Pruning.
            if (canApplyReverseFutilityPruning(depth, correctStaticScore, beta, isImproved)) {
              const Eval eval(beta, false);
              storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, eval, ttEval.move, inCheck);
              return eval;
            }

            // Null Move Pruning. Disable near leaves. Disable consecutive null moves.
            if constexpr (meta.canNullMove) {
              if (canApplyNullMovePruning(depth, correctStaticScore, beta)) {
                const int evalBonus = isImproved ? std::min(config_.nullMoveMaxEvalBonus, static_cast<int>((correctStaticScore - beta) / config_.nullMoveEvalDivisor)) : 0;
                int reduction = config_.nullMoveBase + depth / config_.nullMoveDepthDivisor + evalBonus;
                reduction = std::clamp(reduction, 1, depth - 1);
                assert(depth - reduction >= 1);

                MoveUndo undo = context.state.template makeMove<meta.side, true>(Move{}, evalPolicy_);
                context.history.push(context.state.getHash());
                Eval eval = searchChild<meta.flip().setCanNullMove(false)>(context, frame + 1, depth - reduction, beta - 1, beta);
                context.history.pop();
                context.state.template unmakeMove<meta.side, true>(Move{}, undo, evalPolicy_);

                if (context.aborted) [[unlikely]] {
                  return {};
                }

                if (eval.score >= beta) {
                  if (isCheckmateScore(eval.score)) {
                    eval.score = beta;
                  }
                  storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, eval, ttEval.move, inCheck);
                  return eval;
                }
              }
            }
          }
        }

        context.state.template generateMoves<meta.side>(picker.moves());

        // Checkmate or draw.
        if (picker.moves().empty()) {
          return Eval(inCheck ? evaluation::kCheckmateLossScore + ply : evaluation::kStalemateScore, false);
        }
      } else {
        // Quiescence search: no stand-pat when in check.
        // Allow quiescence to ignore stalemate check, since it is too rare.
        if (inCheck) {
          context.state.template generateMoves<meta.side>(picker.moves());
          if (picker.moves().empty()) {
            return Eval(evaluation::kCheckmateLossScore + ply, false);
          }
        } else {
          if (correctStaticScore >= beta) {
            return Eval(beta, false);
          }
          bestEval.score = std::max(alpha, correctStaticScore);
          context.state.template generateMoves<meta.side, true>(picker.moves());
          if (picker.moves().empty()) {
            return bestEval;
          }
        }
      }

      
      // Main Search.
      Move bestMove{};
      int quietCount = 0;
      int searchedMoves = 0;
      for (size_t i = 0; i < picker.moves().size(); ++i) {
        const auto [move, heuristicScore] = picker.pick<meta>(ttEval.move, context.state);
        if constexpr (meta.isSingularSearch) {
          if (move == frame->excludedMove) {
            continue;
          }
        }
        frame->move = move;
        const bool isViolent = move.isViolentMove();

        // Forward pruning.
        if constexpr (meta.isInternal() && !meta.isPV) {
          if (!isViolent) {
            ++quietCount;
          }

          if (!inCheck && searchedMoves > 0) {
            if (!isViolent) {
              // Late Move Pruning.
              if (canApplyLateMovePruning(depth, ply, quietCount, isImproved, bestEval.score, move)) {
                continue;
              }
              // Futility Pruning.
              if (canApplyFutilityPruning(depth, ply, correctStaticScore, bestEval.score, isImproved, move)) {
                continue;
              }
            } else if (canApplySeePruning(depth, move, heuristicScore)) {
              // SEE Pruning.
              continue;
            }
          }
        } else if constexpr (meta.isQuiescence()) {
          // Prune bad violent move in queiscence search.
          if (!inCheck && picker.isBadViolentMove()) {
            break;
          }
        }

        // Singular extension.
        int extension = (inCheck ? 1 : 0);
        if constexpr (meta.isInternal() && !meta.isSingularSearch) {
          if (canApplySingularExtension(i, depth, ply, context.maxDepth, inCheck, beta, ttEval)) {
            const int32_t singularBeta = std::max(evaluation::kCheckmateLossScore + 1, ttEval.score - (config_.singularExtensionBase + depth * config_.singularExtensionMultiplier));
            const int singularDepth = std::max(1, (depth - 1) / 2);

            frame->excludedMove = move;
            const Eval singularEval = searchInternal<meta.setPV(false).setCanNullMove(false).setSingularSearch(true)>(
                context, frame, singularDepth, singularBeta - 1, singularBeta);
            frame->excludedMove = Move{};
            frame->move = move;

            if (context.aborted) [[unlikely]] {
              return {};
            }

            if (singularEval.score < singularBeta) {
              extension = 1;
            } else if (canApplyMultiCut(singularBeta, beta)) {
              return Eval(singularBeta, false);
            }
          }
        }

        // Search PVS if internal.
        // Search full window if queiscence.
        const bool isFirstMove = (searchedMoves == 0);
        ++searchedMoves;
        const MoveUndo undo = context.state.template makeMove<meta.side>(move, evalPolicy_);
        context.history.push(context.state.getHash());
        //ttTable_.prefetch(context.state.getHash());
        const Eval eval = [&]() -> Eval {
          if constexpr (meta.isInternal()) {
            const int childDepth = depth - 1 + extension;
            return searchPVS<meta, false>(context, frame, depth, childDepth, ply, i, isFirstMove, inCheck,
                                          isImproved, isViolent, picker.isBadViolentMove(), move, heuristicScore,
                                          bestEval.score, beta);
          } else {
            return searchChild<meta.flip().setPV(false)>(context, frame + 1, depth - 1, bestEval.score, beta);
          }
        }();
        context.history.pop();
        context.state.template unmakeMove<meta.side>(move, undo, evalPolicy_);

        // Check deadline.
        if (context.aborted) [[unlikely]] {
          return {};
        }

        // Fail high.
        if (eval.score >= beta) {
          if constexpr (meta.isInternal() && !meta.isSingularSearch) {
            storeTT<meta.isPV, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, eval, move, inCheck);
            recordCutoff<meta.side>(ply, depth, picker.moves(), i, move, undo.capturedPiece, prev1, prev2);
            if (canUpdatePawnCorrection(inCheck, move, eval.score, correctStaticScore, TranspositionTable::ScoreType::LowerBound)) {
              historyHeuristics_.template updatePawnCorrection<meta.side>(context.state.getPawnHash(), depth, eval.score - staticScore);
            }
          }
          return eval;
        }

        if (eval.score > bestEval.score) {
          bestEval = eval;
          if constexpr (meta.isInternal()) {
            bestMove = move;
            if constexpr (meta.isPV) {
              pvTable_.update(ply, bestMove);
            }
          }
        }
      }
      
      // Fail low or improved alpha.
      if constexpr (meta.isInternal() && !meta.isSingularSearch) {
        const Move storedMove = bestMove ? bestMove : ttEval.move;
        const auto scoreType = (meta.isPV && bestEval.score > alpha) ? TranspositionTable::ScoreType::Exact : TranspositionTable::ScoreType::UpperBound;
        if (scoreType == TranspositionTable::ScoreType::Exact) {
          storeTT<true, TranspositionTable::ScoreType::Exact>(context, frame, depth, bestEval, storedMove, inCheck);
        } else {
          storeTT<meta.isPV, TranspositionTable::ScoreType::UpperBound>(context, frame, depth, bestEval, storedMove, inCheck);
        }
        if (canUpdatePawnCorrection(inCheck, bestMove, bestEval.score, correctStaticScore, scoreType)) {
          historyHeuristics_.template updatePawnCorrection<meta.side>(context.state.getPawnHash(), depth, bestEval.score - staticScore);
        }
      }
      return bestEval;
    }

  public:
    explicit NegamaxSearchPolicy(EvalPolicy evalPolicy, NegamaxSearchConfig searchConfig, int32_t aspirationWindow, size_t tranpositionTableSize)
      : evalPolicy_(std::move(evalPolicy)),
        config_(searchConfig),
        aspirationWindow_(aspirationWindow),
        ttTable_(tranpositionTableSize),
        historyHeuristics_(searchConfig.maxQuietHistory,
                 searchConfig.maxRefutationHistory,
                 searchConfig.maxFollowupHistory,
                 searchConfig.maxCaptureHistory,
                 searchConfig.lateMoveReductionHistoryK,
                 searchConfig.lateMoveReductionHistoryB,
                 searchConfig.pawnCorrectionWeight) {
      for (int depth = std::max(0, config_.lateMoveReductionDepth); depth < lateMoveReductions_.size(); ++depth) {
        const double lnDepth = std::log(double(depth));
        for (int i = 1; i < lateMoveReductions_[depth].size(); ++i) {
          lateMoveReductions_[depth][i] = uint8_t(std::min(double(depth - 2 + 0.1), config_.lateMoveReductionBase + lnDepth * std::log(double(i)) / config_.lateMoveReductionDivisor));
        }
      }
    }

    void reset() {
      evalPolicy_.reset();
      ttTable_.clear();
      historyHeuristics_.clear();
      rootMoves_.clear();
      drawHistoryIndex_ = 0;
    }

    void resetTurn() {
      evalPolicy_.reset();
      rootMoves_.clear();
    }

    template <Side side>
    SearchResult search(BoardState& state, const SearchParam& param) {
      constexpr NodeMeta meta(side, NodeMeta::NodeType::Internal, true, true, false);
      SearchFrame* frame = frames_.data();

      // Lazy move generation.
      if (rootMoves_.empty()) {
        state.template generateMoves<side>(rootMoves_);
        historyHeuristics_.clearKillers();
        ttTable_.age();
        drawHistoryIndex_ = std::max(0, static_cast<int>(param.history.size()) - 1 - state.getHalfmove());
        
        // Always call evaluate to sync NNUE state. Otherwise it desyncs in make/unmake.
        // TODO: Fix this brittle design.
        frame->clear();
        frame->staticScore = evalPolicy_.evaluate(state);
        frame->correctStaticScore = computeCorrectStaticScore<side>(*frame->staticScore, state.getPawnHash());
        frame->inCheck = state.template isInCheck<side>();
      }

      SearchContext context{
        .state = state,
        .maxDepth = param.maxDepth,
        .history = param.history,
        .drawHistoryIndex = drawHistoryIndex_,
        .nodes = 1,
        .probes = 0,
        .hits = 0,
        .plyReached = 0,
        .aborted = false,
        .isTimeUpHard = param.isTimeUpHard ? &param.isTimeUpHard : nullptr
      };

      // Check checkmate and stalemate.
      const bool inCheck = *frame->inCheck;
      if (rootMoves_.empty()) [[unlikely]] {
        const int32_t score = inCheck ? evaluation::kCheckmateLossScore : evaluation::kStalemateScore;
        return SearchResult{
          .score = score,
          .move = Move{},
          .pvLine = {},
          .nodes = context.nodes,
          .searchingTime = {},
          .probes = context.probes,
          .hits = context.hits,
          .plyReached = context.plyReached,
          .aborted = false
        };
      }

      // Root node invariants: ply is guaranteed 0, prev1 and prev2 are empty.
      constexpr int ply = 0;
      TTProbeResult ttEval = probeTT<meta>(context, frame, context.maxDepth, 0, 0);

      // Aspiration window.
      const int32_t ttScore = (ttEval.type != TTProbeResult::Type::None ? ttEval.score : 0);
      AspirationWindow window(context.maxDepth, ttScore, aspirationWindow_, config_.aspirationWindowDivisor);

      StagedMovePicker movePicker(0, {}, {}, historyHeuristics_);
      movePicker.moves() = rootMoves_;

      // Search for the best move.
      for (;;) {
        Eval bestEval(window.alpha(), false);
        Move bestMove{};
        pvTable_.clear(0);

        movePicker.rePick();
        const size_t totalMoves = movePicker.moves().size();
        for (size_t i = 0; i < totalMoves; ++i) {
          const auto [move, heuristicScore] = movePicker.pick<meta>(ttEval.move, state);

          const MoveUndo undo = state.template makeMove<side>(move, evalPolicy_);
          context.history.push(state.getHash());
          frame->move = move;

          const int depth = context.maxDepth;
          const int childDepth = depth - 1 + (inCheck ? 1 : 0);
          const Eval eval = searchPVS<meta, true>(context, frame, depth, childDepth, ply, i, i == 0, inCheck,
                                                      false, move.isViolentMove(), movePicker.isBadViolentMove(),
                                                      move, heuristicScore, bestEval.score, window.beta());

          context.history.pop();
          state.template unmakeMove<side>(move, undo, evalPolicy_);

          if (context.aborted) [[unlikely]] {
            return SearchResult{.aborted = true};
          }

          // Check cutoff.
          if (eval.score > bestEval.score) {
            bestEval = eval;
            bestMove = move;
            pvTable_.update(0, bestMove);
            if (bestEval.score >= window.beta()) {
              recordCutoff<meta.side>(ply, context.maxDepth, movePicker.moves(), i, move, undo.capturedPiece, Move{}, Move{});
              ttEval.move = bestMove;
              break;
            }
          }
        }

        if (window.expand(bestEval.score)) {
          continue;
        }

        // Update TT and PV.
        if (!bestMove) {
          // Not reachable, because it can not fail lower on checkmate in 0.
          // But just in case...
          bestMove = movePicker.moves()[0];
        }
        bestEval.isUnreliable = false;
        storeTT<true, TranspositionTable::ScoreType::Exact>(context, frame, context.maxDepth, bestEval, bestMove, inCheck);
        return SearchResult{
          .score = bestEval.score,
          .move = bestMove,
          .pvLine = pvTable_.line(0),
          .nodes = context.nodes,
          .searchingTime = {},
          .probes = context.probes,
          .hits = context.hits,
          .plyReached = context.plyReached,
          .aborted = false
        };
      }
    }
  };

  template <typename EvalPolicy>
  NegamaxSearchPolicy(EvalPolicy, NegamaxSearchConfig, int32_t, size_t) -> NegamaxSearchPolicy<std::decay_t<EvalPolicy>>;
}
