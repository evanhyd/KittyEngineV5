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
#include "negamax_search_state.h"
#include "check_info.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>

namespace bb::searching {
  template <evaluation::EvaluationPolicy EvalPolicy>
  class NegamaxSearchPolicy {
    EvalPolicy evalPolicy_;
    const NegamaxSearchConfig config_;
    std::array<SearchFrame, kMaxDepthHardCutoff + 2> frames_;
    PVTable pvTable_{};
    std::array<std::array<uint8_t, MoveList{}.capacity()>, kMaxDepthHardCutoff + 1> lateMoveReductions_{};
    TranspositionTable ttTable_;
    std::unique_ptr<HistoryHeuristics> historyHeuristics_;
    MoveList rootMoves_;
    int drawHistoryIndex_ = 0;

    int getPly(const SearchFrame* frame) const noexcept {
      return static_cast<int>(frame - frames_.data());
    }

    // Scale raw static score by the 50-move clock before correction history so both sides match leaf scale.
    static int32_t scaleStaticScore(const BoardState& state, int32_t staticScore) noexcept {
      return staticScore * (200 - state.getHalfmove()) / 200;
    }

    // Apply correction history to the 50-move-scaled static score.
    template <Side side>
    int32_t computeCorrectStaticScore(const BoardState& state, int32_t scaledStaticScore) const noexcept {
      const int32_t corrected = scaledStaticScore + historyHeuristics_->template getPawnCorrection<side>(state.getPawnHash());
      return clampToNonMateScore(corrected);
    }

    // Refine static evaluation using a tighter non-mate TT bound when available.
    static int32_t computeAdjustedEval(int32_t correctStaticScore, const TTInfo& ttInfo) noexcept {
      if (ttInfo.scoreType != TranspositionTable::ScoreType::None && !isCheckmateScore(ttInfo.score)) {
        if (ttInfo.scoreType == TranspositionTable::ScoreType::Exact ||
            (ttInfo.scoreType == TranspositionTable::ScoreType::LowerBound && ttInfo.score > correctStaticScore) ||
            (ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound && ttInfo.score < correctStaticScore)) {
          return ttInfo.score;
        }
      }
      return correctStaticScore;
    }

    // Update history heuristics after a beta cutoff.
    template <Side side>
    void recordCutoff(int ply, int depth, const MoveList& moves, size_t moveIndex,
                      Move move, Piece capturedPiece, Move prev1, Move prev2) noexcept {
      if (!move.isViolentMove()) {
        historyHeuristics_->template recordQuietCutoff<side>(ply, depth, move, moves, moveIndex, prev1, prev2);
      } else if (capturedPiece != NoPiece) {
        historyHeuristics_->template recordCaptureCutoff<side>(move.getMovedPiece(), move.to(), capturedPiece, depth);
      }
    }

    /////////////////////////
    // TRANSPOSITION TABLE //
    /////////////////////////

    // Store to the transposition table.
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

    // Store to the transposition table and update correction history.
    template <NodeMeta meta, TranspositionTable::ScoreType scoreType, bool inCheck>
    void storeNode(const SearchContext& context, SearchFrame* frame, int depth,
                   Eval eval, Move storedMove, Move bestMove, int32_t staticScore) noexcept {
      storeTT<meta.isPV, scoreType>(context, frame, depth, eval, storedMove, inCheck);
      if constexpr (!inCheck) {
        if (!eval.isUnreliable && !isCheckmateScore(eval.score) && !(bestMove && bestMove.isViolentMove())) {
          historyHeuristics_->template updatePawnCorrection<meta.side, scoreType>(context.state.getPawnHash(), depth, eval.score - staticScore);
        }
      }
    }

    // Probe the transposition table, populate cached frame fields, and classify cutoff eligibility.
    template <NodeMeta meta>
    TTInfo probeTT(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) noexcept {
      ++context.probes;
      auto ttEntry = ttTable_.get(context.state.getHash());
      if (!ttEntry) {
        return TTInfo{ .type = TTInfo::Type::None };
      }
      ++context.hits;

      if (ttEntry->hasStaticScore) {
        frame->staticScore = ttEntry->staticScore;
      }
      frame->inCheck = ttEntry->inCheck;

      const int32_t score = denormalizeScore(ttEntry->score, getPly(frame));
      typename TTInfo::Type type = TTInfo::Type::None;

      if constexpr (meta.isPV) {
        type = TTInfo::Type::Staled; // Must full search PV node.
      } else {
        const int halfmove = context.state.getHalfmove();
        if (halfmove >= 90 || (halfmove >= 40 && ttEntry->age != ttTable_.getAge())) {
          type = TTInfo::Type::Staled;
        } else if ((ttEntry->isLowerBound() && score >= beta) || (ttEntry->isUpperBound() && score <= alpha) || ttEntry->isExact()) {
          type = (ttEntry->depth >= depth) ? TTInfo::Type::Cutoff : TTInfo::Type::Staled;
        }
      }

      return TTInfo{ .score = score, .depth = ttEntry->depth, .move = ttEntry->bestMove, .type = type, .scoreType = ttEntry->scoreType, .isPV = ttEntry->isPV };
    }

    ///////////////////////
    // SEARCH PRIMITIVES //
    ///////////////////////

    // Wrapper function to make/unmake move and update the frame + history.
    template <Side side, bool isNullMove, typename Func>
    auto withMove(SearchContext& context, SearchFrame* frame, Move move, Func&& func) {
      const MoveUndo undo = context.state.template makeMove<side, isNullMove>(move, evalPolicy_);
      if constexpr (!isNullMove) {
        ttTable_.prefetch(context.state.getHash());
        frame->move = move;
      }
      context.history.push(context.state.getHash());
      auto result = func(undo);
      context.history.pop();
      context.state.template unmakeMove<side, isNullMove>(move, undo, evalPolicy_);
      return result;
    }

    // Search agian on the same ply while preserving the original frame data.
    template <NodeMeta reSearchMeta>
    Eval reSearch(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) {
      const Move savedMove = frame->move;
      const bool savedIsImproved = frame->isImproved;
      const bool savedIsPVNode = frame->isPVNode;
      const Eval eval = searchInternal<reSearchMeta>(context, frame, depth, alpha, beta);
      frame->move = savedMove;
      frame->isImproved = savedIsImproved;
      frame->isPVNode = savedIsPVNode;
      return eval;
    }

    // Search the child node.
    template <NodeMeta meta>
    Eval searchChild(SearchContext& context, SearchFrame* childFrame, int childDepth, int32_t alpha, int32_t beta) {
      childFrame->clear();
      if constexpr (meta.isPV) {
        pvTable_.clear(getPly(childFrame));
      }
      Eval eval = searchInternal<meta>(context, childFrame, childDepth, -beta, -alpha);
      eval.score = -eval.score;
      return eval;
    }

    // Search a child node with PVS and LMR.
    template <NodeMeta meta, bool isRoot, bool inCheck>
    Eval searchPVS(SearchContext& context, SearchFrame* frame, int depth, int childDepth,
                   size_t moveIndex, const StagedMovePicker::PickResult& picked,
                   int32_t alpha, int32_t beta) {
      constexpr auto childMeta = meta.flip().advanceNullMoveMode().setSingularSearch(false);

      // First move or leaf-depth move always full window.
      if (moveIndex == 0 || depth <= 1) {
        return searchChild<childMeta.setPV(meta.isPV)>(context, frame + 1, childDepth, alpha, beta);
      }

      // Late move reduction (only when not in check).
      int reduction = 0;
      if constexpr (!inCheck) {
        if (depth >= config_.lateMoveReductionDepth && (picked.isQuiet() || picked.isBadViolent())) {
          reduction = int(lateMoveReductions_[depth][moveIndex]);
          if (picked.isBadViolent()) {
            ++reduction;
          } else {
            reduction += historyHeuristics_->getHistoryReduction(picked.heuristicScore);
          }
          if constexpr (!isRoot) {
            reduction += (frame->isImproved ? -1 : 1);
          }
          if constexpr (meta.isPV) {
            --reduction;
          } else if (frame->isPVNode) {
            --reduction;
          }
          reduction = std::clamp(reduction, 0, childDepth - 1);
        }
      }

      Eval eval = searchChild<childMeta.setPV(false)>(context, frame + 1, childDepth - reduction, alpha, alpha + 1);
      if (context.aborted) [[unlikely]] {
        return {};
      }

      // If LMR improves alpha, research with scout.
      if constexpr (!inCheck) {
        if (reduction > 0 && eval.score > alpha) {
          eval = searchChild<childMeta.setPV(false)>(context, frame + 1, childDepth, alpha, alpha + 1);
        }
      }

      // If scout beats alpha on a PV node, re-search with full window (required under fail-soft even if eval >= beta).
      if constexpr (meta.isPV) {
        if (!context.aborted && eval.score > alpha) {
          eval = searchChild<childMeta.setPV(true)>(context, frame + 1, childDepth, alpha, beta);
        }
      }
      return eval;
    }

    //////////////////////
    // PRUNING HELPERS  //
    //////////////////////

    // Try a shallow tactical cutoff by filtering captures with SEE, quiescene search, and a reduced null-window search.
    template <NodeMeta meta>
    bool tryProbCut(SearchContext& context, SearchFrame* frame, int probCutDepth,
                    int32_t staticEval, int32_t probCutBeta, Eval& outEval) {
      MoveList violentMoves;
      context.state.template generateMoves<meta.side, true, false>(violentMoves);
      if (violentMoves.empty()) {
        return false;
      }

      const int32_t minSee = std::max<int32_t>(1, probCutBeta - staticEval);
      auto seeContext = StagedMovePicker::SeeContext::build(context.state);

      for (const Move move : violentMoves) {
        // SEE filtering.
        if (StagedMovePicker::staticExchangeEvaluation<meta.side>(context.state, move, seeContext, config_.seePieceValues) < minSee) {
          continue;
        }

        const Eval eval = withMove<meta.side, false>(context, frame, move, [&](const MoveUndo&) {
          // Quiescene search verification.
          Eval qEval = searchChild<meta.flip().toQuiescence()>(context, frame + 1, 0, probCutBeta - 1, probCutBeta);
          if (!context.aborted && qEval.score >= probCutBeta) {
            // Reduced depth verification.
            return searchChild<meta.flip().advanceNullMoveMode()>(context, frame + 1, probCutDepth, probCutBeta - 1, probCutBeta);
          }
          return qEval;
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

    // Try Null Move Pruning with a reduced-depth verification search at high depth.
    template <NodeMeta meta>
    bool tryNullMovePruning(SearchContext& context, SearchFrame* frame, int depth, int32_t beta,
                            int32_t staticEval, bool isImproved, Move ttMove, Eval& outEval) {
      if (depth < config_.nullMoveDepth || staticEval < beta) {
        return false;
      }

      const int evalBonus = (isImproved && staticEval - beta >= config_.nullMoveEvalDivisor) ? 1 : 0;
      const int reduction = std::clamp(config_.nullMoveBase + depth / config_.nullMoveDepthDivisor + evalBonus, 1, depth - 1);
      assert(depth - reduction >= 1);

      Eval eval = withMove<meta.side, true>(context, frame, Move{}, [&](const MoveUndo&) {
        // Reduced depth verification.
        return searchChild<meta.flip().disableNullMove()>(context, frame + 1, depth - reduction, beta - 1, beta);
      });
      if (context.aborted) [[unlikely]] {
        outEval = {};
        return true;
      }

      if (eval.score < beta) {
        return false;
      }
      if (isCheckmateScore(eval.score)) {
        eval.score = beta;
      }

      if (depth >= config_.nullMoveVerificationDepth) {
        const Eval verificationEval = reSearch<meta.setNullMoveMode(NodeMeta::NullMoveMode::VerificationRoot)>(context, frame, depth - reduction, beta - 1, beta);
        if (context.aborted) [[unlikely]] {
          outEval = {};
          return true;
        }
        if (verificationEval.score < beta) {
          return false;
        }
      }

      storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, eval, ttMove, false);
      outEval = eval;
      return true;
    }

    // Run pre-move pruning heuristics (RFP, NMP, and ProbCut) on non-PV internal nodes.
    template <NodeMeta meta>
    bool tryPreMovePruning(SearchContext& context, SearchFrame* frame, int depth, int32_t beta,
                           int32_t staticEval, bool isImproved,
                           const TTInfo& ttInfo, Eval& outEval) {
      static_assert(meta.isInternal() && !meta.isPV && !meta.isReSearchRoot());
      if (isCheckmateScore(beta)) {
        return false;
      }

      // Static pruning disabled in low material (zugzwang risk).
      if (context.state.template countMMPiece<meta.side>() >= config_.kNullMoveMinPieces) {
        // Reverse Futility Pruning (fail-soft).
        if (depth <= config_.reverseFutilityDepth) {
          const int32_t margin = config_.reverseFutilityMultiplier * depth + config_.reverseFutilityBase + (isImproved ? 0 : config_.reverseFutilityImprovingBonus);
          if (staticEval >= beta + margin) {
            outEval = Eval(std::max(beta, (staticEval + beta) / 2), false);
            storeTT<false, TranspositionTable::ScoreType::LowerBound>(context, frame, depth, outEval, ttInfo.move, false);
            return true;
          }
        }

        // Null Move Pruning (with high-depth verification).
        if constexpr (meta.canNullMove()) {
          if (tryNullMovePruning<meta>(context, frame, depth, beta, staticEval, isImproved, ttInfo.move, outEval)) {
            return true;
          }
        }
      }

      // ProbCut.
      if (depth >= config_.probCutDepth) {
        const int32_t probCutBeta = std::min(kMaxNonMateScore, beta + config_.probCutMargin);
        const int probCutDepth = std::max(1, depth - config_.probCutReduction);
        const bool ttFailsLow =
          (ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound || ttInfo.scoreType == TranspositionTable::ScoreType::Exact) &&
          ttInfo.depth >= probCutDepth + 1 &&
          ttInfo.score < probCutBeta;
        if (!ttFailsLow && tryProbCut<meta>(context, frame, probCutDepth, staticEval, probCutBeta, outEval)) {
          return true;
        }
      }

      return false;
    }

    // Test whether the TT move is singular.
    template <NodeMeta meta>
    bool trySingularExtension(SearchContext& context, SearchFrame* frame, int ply, int depth,
                              int32_t beta, Move move, const TTInfo& ttInfo,
                              int& extension, Eval& outCutoff) {
      if (depth < config_.singularExtensionDepth ||
          ttInfo.depth < depth - config_.singularExtensionDepthMargin ||
          !ttInfo.move ||
          ttInfo.scoreType == TranspositionTable::ScoreType::UpperBound ||
          isCheckmateScore(ttInfo.score) ||
          ply >= 2 * context.maxDepth) {
        return false;
      }

      const int32_t singularBeta = std::max(evaluation::kCheckmateLossScore + 1, ttInfo.score - config_.singularExtensionBase);
      const int singularDepth = std::max(1, (depth - 1) / 2);

      frame->excludedMove = move;
      const Eval eval = reSearch<meta.setPV(false).disableNullMove().setSingularSearch(true)>(
          context, frame, singularDepth, singularBeta - 1, singularBeta);
      frame->excludedMove = Move{};
      if (context.aborted) [[unlikely]] {
        outCutoff = {};
        return true;
      }

      if (eval.score < singularBeta) {
        if constexpr (!meta.isPV) {
          extension = (eval.score < singularBeta - config_.singularExtensionDoubleMargin) ? 2 : 1;
        } else {
          extension = 1;
        }
      } else if (singularBeta >= beta && !isCheckmateScore(beta)) {
        outCutoff = Eval(singularBeta, false);
        return true;
      } else if (ttInfo.score >= beta) {
        extension = -1;
      }
      return false;
    }

    // Decide whether a non-PV move can be pruned by LMP, futility pruning, or SEE pruning.
    template <Side side>
    bool canPruneMove(const BoardState& state, int depth, int quietCount, bool isImproved,
                      int32_t eval, int32_t alpha, int32_t bestScore,
                      const StagedMovePicker::PickResult& picked, CheckInfo& checkInfo) const noexcept {
      if (picked.isQuiet()) {
        const bool lmp = depth <= config_.lateMovePruningDepth &&
                         quietCount >= (depth * depth + config_.lateMovePruningBase) * (isImproved ? 2 : 1);
        const bool futility = depth <= config_.futilityDepth &&
                              eval + config_.futilityMultiplier * depth + config_.futilityBase + (isImproved ? config_.futilityImprovingBonus : 0) <= alpha;
        return (lmp || futility) && !isCheckmateScore(bestScore) && !checkInfo.template givesCheck<side, true>(state, picked.move);
      }
      return picked.move.isViolentMove() &&
             depth <= config_.seePruningDepth &&
             picked.heuristicScore < config_.seePruningMultiplier * depth + config_.seePruningBase &&
             picked.move.getPromotedPieceType() == NoPiece;
    }

    // Search an internal or quiescence node specialized on side, node metadata, and check state.
    template <NodeMeta meta, bool inCheck>
    Eval searchNode(SearchContext& context, SearchFrame* frame, int ply, int depth,
                    int32_t alpha, int32_t beta, TTInfo ttInfo) {
      if constexpr (meta.isQuiescence() && !inCheck) {
        if (ttInfo.move && !ttInfo.move.isViolentMove()) {
          ttInfo.move = Move{};
        }
      }

      const int32_t origAlpha = alpha;
      Eval bestEval(-kSearchInfinity, false);
      int32_t staticScore = 0;
      int32_t scaledStaticScore = 0;
      int32_t correctStaticScore = 0;
      int32_t adjustedEval = 0;
      bool isImproved = false;

      if constexpr (!inCheck) {
        staticScore = frame->getStaticScore(context.state, evalPolicy_);
        scaledStaticScore = scaleStaticScore(context.state, staticScore);
        correctStaticScore = frame->getCorrectStaticScore([&]() noexcept {
          return computeCorrectStaticScore<meta.side>(context.state, scaledStaticScore);
        });
        adjustedEval = computeAdjustedEval(correctStaticScore, ttInfo);
      }

      if constexpr (meta.isInternal()) {
        if constexpr (!inCheck) {
          isImproved = frame->isImproving(ply, config_.improvingThreshold);
        }
        frame->isImproved = isImproved;
        frame->isPVNode = meta.isPV || ttInfo.isPV;

        if constexpr (!meta.isPV && !meta.isReSearchRoot() && !inCheck) {
          Eval cutoffEval;
          if (tryPreMovePruning<meta>(context, frame, depth, beta, adjustedEval, isImproved, ttInfo, cutoffEval)) {
            return cutoffEval;
          }
        }
      } else if constexpr (!inCheck) {
        if (adjustedEval >= beta) {
          return Eval(adjustedEval, false);
        }
        bestEval = Eval(adjustedEval, false);
        alpha = std::max(alpha, adjustedEval);
      }

      // Move picker and lazy move generation.
      const Move prev1 = meta.isInternal() ? frame->getPrevMove(ply, 1) : Move{};
      const Move prev2 = meta.isInternal() ? frame->getPrevMove(ply, 2) : Move{};
      StagedMovePicker picker(ply, prev1, prev2, *historyHeuristics_, config_);
      auto generateMoves = [&]() noexcept {
        context.state.template generateMoves<meta.side, !inCheck && meta.isQuiescence(), inCheck>(picker.moves());
      };

      const bool hasTTMove = !meta.isReSearchRoot() && ttInfo.move;
      if (!hasTTMove) {
        generateMoves();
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

      // Main move loop.
      Move bestMove{};
      int quietCount = 0;
      size_t searchedMoves = 0;
      size_t totalMoves = hasTTMove ? 1 : picker.moves().size();
      CheckInfo checkInfo;
      for (size_t moveIndex = 0; moveIndex < totalMoves; ++moveIndex) {
        const auto picked = picker.pick<meta, inCheck>(ttInfo.move, context.state);
        const Move move = picked.move;
        if constexpr (meta.isSingularSearch) {
          if (move == frame->excludedMove) {
            continue;
          }
        }

        // Forward pruning (only when not in check).
        if constexpr (!inCheck) {
          if constexpr (meta.isInternal() && !meta.isPV) {
            if (!move.isViolentMove()) {
              ++quietCount;
            }
            if (searchedMoves > 0 &&
                canPruneMove<meta.side>(context.state, depth, quietCount, isImproved, adjustedEval, alpha, bestEval.score, picked, checkInfo)) {
              continue;
            }
          } else if constexpr (meta.isQuiescence()) {
            if (picked.isBadViolent()) {
              break;
            }
          }
        }

        // Singular extension (internal, non-re-search, not in check).
        int extension = inCheck ? 1 : 0;
        if constexpr (meta.isInternal() && !meta.isReSearchRoot() && !inCheck) {
          Eval cutoffEval;
          if (moveIndex == 0 && trySingularExtension<meta>(context, frame, ply, depth, beta, move, ttInfo, extension, cutoffEval)) {
            return cutoffEval;
          }
        }

        // Search child (PVS for internal, full window for quiescence).
        const bool isFirstMove = (searchedMoves++ == 0);
        Piece capturedPiece = NoPiece;
        const Eval eval = withMove<meta.side, false>(context, frame, move, [&](const MoveUndo& undo) {
          capturedPiece = undo.capturedPiece;
          if constexpr (meta.isInternal()) {
            return searchPVS<meta, false, inCheck>(context, frame, depth, depth - 1 + extension, isFirstMove ? 0 : moveIndex, picked, alpha, beta);
          } else {
            return searchChild<meta.flip().setPV(false)>(context, frame + 1, depth - 1, alpha, beta);
          }
        });

        if (context.aborted) [[unlikely]] {
          return {};
        }

        if (eval.score > bestEval.score) {
          bestEval = eval;
          if (eval.score > alpha) {
            alpha = eval.score;
            if constexpr (meta.isInternal()) {
              bestMove = move;
              if constexpr (meta.isPV) {
                pvTable_.update(ply, bestMove);
              }
            }
            if (eval.score >= beta) {
              if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
                recordCutoff<meta.side>(ply, depth, picker.moves(), moveIndex, move, capturedPiece, prev1, prev2);
                storeNode<meta, TranspositionTable::ScoreType::LowerBound, inCheck>(context, frame, depth, bestEval, move, move, scaledStaticScore);
              }
              return bestEval;
            }
          }
        }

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

      // Fail low or improved alpha.
      if constexpr (meta.isInternal() && !meta.isReSearchRoot()) {
        assert(bestEval.score > -kSearchInfinity);
        const Move storedMove = bestMove ? bestMove : ttInfo.move;
        if constexpr (meta.isPV) {
          if (bestEval.score > origAlpha) {
            storeNode<meta, TranspositionTable::ScoreType::Exact, inCheck>(context, frame, depth, bestEval, storedMove, bestMove, scaledStaticScore);
            return bestEval;
          }
        }
        storeNode<meta, TranspositionTable::ScoreType::UpperBound, inCheck>(context, frame, depth, bestEval, storedMove, bestMove, scaledStaticScore);
      }
      return bestEval;
    }

    // Handle node entry checks (abort, draw, qsearch drop, TT probe, IIR) and dispatch on check state.
    template <NodeMeta meta>
    Eval searchInternal(SearchContext& context, SearchFrame* frame, int depth, int32_t alpha, int32_t beta) {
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

      TTInfo ttInfo{};
      assert(!meta.isReSearchRoot() || depth > 0);
      if constexpr (!meta.isReSearchRoot()) {
        if constexpr (meta.isInternal()) {
          if (context.isDraw()) {
            return Eval(0, true);
          }
          if (depth <= 0) {
            --context.nodes;
            return searchInternal<meta.toQuiescence()>(context, frame, 0, alpha, beta);
          }
        }

        if (ttInfo = probeTT<meta>(context, frame, meta.isInternal() ? depth : 0, alpha, beta);
            ttInfo.type == TTInfo::Type::Cutoff) {
          return Eval(ttInfo.score, false);
        }

        if constexpr (meta.isInternal()) {
          if (depth >= config_.internalIterativeReductionDepth && !ttInfo.move) {
            --depth;
          }
        }
      }

      const bool inCheck = frame->template isInCheck<meta.side>(context.state);
      return inCheck
        ? searchNode<meta, true>(context, frame, ply, depth, alpha, beta, ttInfo)
        : searchNode<meta, false>(context, frame, ply, depth, alpha, beta, ttInfo);
    }

    // Build a completed SearchResult from the current search statistics and PV line.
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

  public:
    // Construct the search policy and precompute the LMR reduction table.
    explicit NegamaxSearchPolicy(EvalPolicy evalPolicy, NegamaxSearchConfig searchConfig, size_t transpositionTableSize)
      : evalPolicy_(std::move(evalPolicy)),
        config_(searchConfig),
        ttTable_(transpositionTableSize),
        historyHeuristics_(std::make_unique<HistoryHeuristics>(searchConfig)) {
      for (int depth = std::max(0, config_.lateMoveReductionDepth); depth < lateMoveReductions_.size(); ++depth) {
        const double lnDepth = std::log(double(depth));
        for (int i = 1; i < lateMoveReductions_[depth].size(); ++i) {
          lateMoveReductions_[depth][i] = uint8_t(std::min(double(depth - 2 + 0.1), config_.lateMoveReductionBase + lnDepth * std::log(double(i)) / config_.lateMoveReductionDivisor));
        }
      }
    }

    // Reset all persistent search state (evaluation, TT, history, and root moves) for a new game.
    void reset() {
      evalPolicy_.reset();
      ttTable_.clear();
      historyHeuristics_->clear();
      rootMoves_.clear();
      drawHistoryIndex_ = 0;
    }

    // Reset per-turn state (evaluation cache and root moves) while keeping TT and history.
    void resetTurn() {
      evalPolicy_.reset();
      rootMoves_.clear();
    }

    // Run a root aspiration-window search for the given side and depth.
    template <Side side>
    SearchResult search(BoardState& state, const SearchParam& param) {
      constexpr NodeMeta meta(side, NodeMeta::NodeType::Internal, true, NodeMeta::NullMoveMode::Allowed, false);
      SearchFrame* frame = frames_.data();

      // Lazy move generation.
      if (rootMoves_.empty()) {
        state.template generateMoves<side>(rootMoves_);
        historyHeuristics_->clearKillers();
        ttTable_.age();
        drawHistoryIndex_ = std::max(0, static_cast<int>(param.history.size()) - 1 - state.getHalfmove());

        // Always call evaluate to sync NNUE state. Otherwise it desyncs in make/unmake.
        // TODO: Fix this brittle design.
        frame->clear();
        frame->staticScore = evalPolicy_.evaluate(state);
        frame->correctStaticScore = computeCorrectStaticScore<side>(state, scaleStaticScore(state, frame->staticScore));
        frame->inCheck = state.template isInCheck<side>();
        frame->isPVNode = true;
      }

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

      const bool inCheck = *frame->inCheck;
      if (rootMoves_.empty()) [[unlikely]] {
        const int32_t score = inCheck ? evaluation::kCheckmateLossScore : evaluation::kStalemateScore;
        return makeSearchResult(context, score, Move{}, {});
      }

      TTInfo ttInfo = probeTT<meta>(context, frame, context.maxDepth, 0, 0);
      const int32_t ttScore = (ttInfo.type != TTInfo::Type::None ? ttInfo.score : 0);
      AspirationWindow window(context.maxDepth, ttScore, config_.aspirationWindow, config_.aspirationWindowDivisor);

      StagedMovePicker picker(0, {}, {}, *historyHeuristics_, config_);
      picker.moves() = rootMoves_;

      for (;;) {
        int32_t alpha = window.alpha();
        Eval bestEval(-kSearchInfinity, false);
        Move bestMove{};
        pvTable_.clear(0);

        picker.rePick();
        const size_t totalMoves = picker.moves().size();
        for (size_t moveIndex = 0; moveIndex < totalMoves; ++moveIndex) {
          const auto picked = picker.pick<meta, false>(ttInfo.move, state);
          const Move move = picked.move;

          Piece capturedPiece = NoPiece;
          const Eval eval = withMove<side, false>(context, frame, move, [&](const MoveUndo& undo) {
            capturedPiece = undo.capturedPiece;
            return inCheck
              ? searchPVS<meta, true, true>(context, frame, context.maxDepth, context.maxDepth, moveIndex, picked, alpha, window.beta())
              : searchPVS<meta, true, false>(context, frame, context.maxDepth, context.maxDepth - 1, moveIndex, picked, alpha, window.beta());
          });

          if (context.aborted) [[unlikely]] {
            return SearchResult{.aborted = true};
          }

          if (eval.score > bestEval.score) {
            bestEval = eval;
            if (eval.score > alpha) {
              alpha = eval.score;
              bestMove = move;
              pvTable_.update(0, bestMove);
              if (eval.score >= window.beta()) {
                recordCutoff<meta.side>(0, context.maxDepth, picker.moves(), moveIndex, move, capturedPiece, Move{}, Move{});
                ttInfo.move = bestMove;
                break;
              }
            }
          }
        }

        if (window.expand(bestEval.score)) {
          continue;
        }

        if (!bestMove) {
          bestMove = picker.moves()[0];
        }
        bestEval.isUnreliable = false;
        storeTT<true, TranspositionTable::ScoreType::Exact>(context, frame, context.maxDepth, bestEval, bestMove, inCheck);
        return makeSearchResult(context, bestEval.score, bestMove, pvTable_.line(0));
      }
    }
  };

  template <typename EvalPolicy>
  NegamaxSearchPolicy(EvalPolicy, NegamaxSearchConfig, size_t) -> NegamaxSearchPolicy<std::decay_t<EvalPolicy>>;
}
