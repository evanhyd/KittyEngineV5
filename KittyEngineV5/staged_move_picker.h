#pragma once
#include "bitboard.h"
#include "boardstate.h"
#include "node_meta.h"
#include "history_heuristics.h"
#include "negamax_search_config.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <optional>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 26495) // scores_ elements are intentionally uninitialized until written
#endif

namespace bb::searching {

  // Lazily pick moves in priority stages entirely in-place:
  // TT Move -> Good Violent (Queen promos & SEE >= margin) -> Killers -> Good Quiets -> Bad Quiets -> Bad Violent (SEE < margin & Underpromos).
  class StagedMovePicker {
    enum class Stage : uint8_t {
      TTMove,
      GoodViolent,
      YieldGoodViolent,
      Killer1,
      Killer2,
      Quiets,
      YieldQuiets,
      SortBadViolent,
      BadViolent
    };

    static constexpr int32_t kPromotionPriority = 2'000'000;
    static constexpr int32_t kGoodCapturePriority = 1'000'000;
    static constexpr int32_t kBadViolentPriority = -1'000'000;
    static constexpr int32_t kUnderpromotionPriority = -2'000'000;

    struct ScoreEntry {
      int32_t score;
      int16_t see;
    };

    template <bool CopySee>
    void insertionSort(size_t begin, size_t end) noexcept {
      for (size_t i = begin + 1; i < end; ++i) {
        const Move keyMove = moves_[i];
        const auto keyScore = scores_[i];
        size_t j = i;
        while (j > begin && scores_[j - 1].score < keyScore.score) {
          moves_[j] = moves_[j - 1];
          if constexpr (CopySee) {
            scores_[j] = scores_[j - 1];
          } else {
            scores_[j].score = scores_[j - 1].score;
          }
          --j;
        }
        moves_[j] = keyMove;
        if constexpr (CopySee) {
          scores_[j] = keyScore;
        } else {
          scores_[j].score = keyScore.score;
        }
      }
    }

    template <NodeMeta meta>
    int32_t scoreViolent(const BoardState& state, Move m, int32_t see) const noexcept {
      const Piece promo = m.getPromotedPieceType();
      if (promo == Queen) {
        return kPromotionPriority + see;
      }
      if (promo != NoPiece) {
        return kUnderpromotionPriority + static_cast<int32_t>(promo);
      }
      const int32_t seeMargin = meta.isInternal() ? config_.goodCaptureSeeMargin : 0;
      if (see < seeMargin) {
        return kBadViolentPriority + see;
      }
      constexpr Side enemy = getOtherSide(meta.side);
      const Piece victim = m.isCapture() ? state.getPieceAt<enemy>(m.to()) : (m.isEnpassant() ? Pawn : NoPiece);
      const int32_t capScore = victim != NoPiece ? historyHeuristics_.getCaptureScore<meta.side>(m.getMovedPiece(), m.to(), victim) : 0;
      return kGoodCapturePriority + see + capScore;
    }

    const HistoryHeuristics& historyHeuristics_;
    const NegamaxSearchConfig& config_;
    size_t current_ = 0;
    size_t goodViolentEnd_ = 0;
    size_t badViolentBegin_ = 0;
    int ply_;
    Move prev1_;
    Move prev2_;
    Stage stage_ = Stage::TTMove;

    MoveList moves_;
    ScoreEntry scores_[MoveList{}.capacity()];

  public:
    // Node-invariant board context hoisted out of per-move SEE evaluations.
    struct SeeContext {
      std::array<Bitboard, kSideSize> occupancy;
      std::array<Square, kSideSize> kingSquares;
      Bitboard bothOccupancy;
      std::array<std::optional<Bitboard>, kSideSize> pinned{};

      static constexpr SeeContext build(const BoardState& state) noexcept {
        const std::array<Bitboard, kSideSize> occupancy = { state.getOccupancy(White), state.getOccupancy(Black) };
        return {
          .occupancy = occupancy,
          .kingSquares = { peekPiece(state.getPieces(White, King)), peekPiece(state.getPieces(Black, King)) },
          .bothOccupancy = occupancy[White] | occupancy[Black]
        };
      }

      constexpr Bitboard getPinned(const BoardState& state, Side side) noexcept {
        if (!pinned[side]) {
          pinned[side] = (side == White)
            ? state.getPinnedMask<White>(kingSquares[White], occupancy)
            : state.getPinnedMask<Black>(kingSquares[Black], occupancy);
        }
        return *pinned[side];
      }
    };

    struct PickResult {
      enum class Category : uint8_t { TTMove, GoodViolent, Killer, Quiet, BadViolent };

      Move move;
      int32_t heuristicScore = 0;
      Category category = Category::Quiet;

      constexpr bool isQuiet() const noexcept { return category == Category::Quiet; }
      constexpr bool isBadViolent() const noexcept { return category == Category::BadViolent; }
      constexpr operator Move() const noexcept { return move; }
    };

    template <Side ally>
    static int32_t staticExchangeEvaluation(const BoardState& state, Move move, SeeContext& ctx,
                                            const std::array<int32_t, kPieceSize>& pieceValues) noexcept {
      constexpr Side enemy = getOtherSide(ally);
      const Square square = move.to();
      Bitboard occupancy = moveSquare(ctx.bothOccupancy, move.from(), square);
      if (move.isEnpassant()) {
        occupancy = unsetSquare(occupancy, ally == White ? squareDown(square) : squareUp(square));
      }

      const Piece promotion = move.getPromotedPieceType();
      const Piece attacker = promotion == NoPiece ? move.getMovedPiece() : promotion;
      const Piece victim = move.isCapture() ? state.getPieceAt<enemy>(square) : (move.isEnpassant() ? Pawn : NoPiece);
      std::array<Piece, kSideSize> pieceIndex{ Pawn, Pawn };

      // Constant attacks on 'square' that do not change as occupancy changes
      const std::array<Bitboard, kSideSize> pawnAttacks = { getAttack<Pawn, Black>(square), getAttack<Pawn, White>(square) };
      const Bitboard knightAttacks = getAttack<Knight>(square);
      const Bitboard kingAttacks   = getAttack<King>(square);
      const auto& kingSquares = ctx.kingSquares;

      auto popLVA = [&](Side side) -> Piece {
        // Cache slider ray lookups for this ply so Queen reuses Bishop and Rook rays
        std::optional<Bitboard> bAttacks;
        std::optional<Bitboard> rAttacks;
        auto getBishopAttacks = [&] {
          if (!bAttacks) bAttacks = getAttack<Bishop>(square, occupancy);
          return *bAttacks;
        };
        auto getRookAttacks = [&] {
          if (!rAttacks) rAttacks = getAttack<Rook>(square, occupancy);
          return *rAttacks;
        };

        for (Piece piece = pieceIndex[side]; piece < kPieceSize; ++piece) {
          Bitboard attackers = 0;
          switch (piece) {
          case Pawn:   attackers = pawnAttacks[side] & state.getPieces(side, Pawn); break;
          case Knight: attackers = knightAttacks & state.getPieces(side, Knight); break;
          case Bishop: attackers = getBishopAttacks() & state.getPieces(side, Bishop); break;
          case Rook:   attackers = getRookAttacks() & state.getPieces(side, Rook); break;
          case Queen:  attackers = (getBishopAttacks() | getRookAttacks()) & state.getPieces(side, Queen); break;
          case King:   attackers = kingAttacks & state.getPieces(side, King); break;
          default: break;
          }
          attackers &= occupancy;

          if (attackers && piece != King) {
            for (Bitboard bb = attackers & ctx.getPinned(state, side); bb; bb = popPiece(bb)) {
              const Square sq = peekPiece(bb);
              if (piece == Knight || !isSquareSet(kLineOfSightMasks[kingSquares[side]][sq], square)) {
                attackers = unsetSquare(attackers, sq);
              }
            }
          }

          if (attackers) {
            occupancy = unsetSquare(occupancy, peekPiece(attackers));
            return piece;
          }
          // Pawn and knight attacks cannot be uncovered by removing blockers.
          if (piece < Bishop) {
            pieceIndex[side] = piece + 1;
          }
        }
        return NoPiece;
      };

      // https://chess.stackexchange.com/questions/44853/whats-the-maximum-number-of-pieces-attacking-a-single-square
      const int32_t promoGain = promotion == NoPiece ? 0 : (pieceValues[promotion] - pieceValues[Pawn]);
      SmallVec<int32_t, 32> gains;
      gains.push((victim == NoPiece ? 0 : pieceValues[victim]) + promoGain);
      Piece exchangedPiece = attacker;
      Side side = enemy;

      while (gains.size() < gains.capacity()) {
        const Piece nextAttacker = popLVA(side);
        if (nextAttacker == NoPiece) {
          break;
        }
        gains.push(pieceValues[exchangedPiece]);
        if (exchangedPiece == King) {
          break;
        }
        exchangedPiece = nextAttacker;
        side = getOtherSide(side);
      }

      int32_t reply = 0;
      for (size_t i = gains.size() - 1; i > 0; --i) {
        reply = std::max(0, gains[i] - reply); // Each side may decline to recapture.
      }
      return gains.front() - reply;
    }

    explicit StagedMovePicker(int ply, Move prev1, Move prev2, const HistoryHeuristics& historyHeuristics,
                              const NegamaxSearchConfig& config) noexcept
      : historyHeuristics_(historyHeuristics), config_(config), ply_(ply), prev1_(prev1), prev2_(prev2) {}

    MoveList& moves() noexcept { return moves_; }

    const MoveList& moves() const noexcept { return moves_; }

    void rePick() noexcept {
      stage_ = Stage::TTMove;
      current_ = 0;
      goodViolentEnd_ = 0;
      badViolentBegin_ = moves_.size();
    }

    void prepareAfterTTMove(Move ttMove) noexcept {
      auto it = std::find(moves_.begin(), moves_.end(), ttMove);
      assert(it != moves_.end());
      std::swap(moves_[0], *it);
      current_ = 1;
      goodViolentEnd_ = 0;
      badViolentBegin_ = moves_.size();
    }

    template <NodeMeta meta, bool inCheck>
    PickResult pick(Move ttMove, const BoardState& state) noexcept {
      assert((stage_ == Stage::TTMove && ttMove) || current_ < moves_.size());
      constexpr bool onlyViolent = meta.isQuiescence() && !inCheck;
      auto pickKiller = [&](Move killer) noexcept -> bool {
        if (killer) {
          for (size_t i = current_; i < badViolentBegin_; ++i) {
            if (moves_[i] == killer) {
              std::swap(moves_[current_], moves_[i]);
              return true;
            }
          }
        }
        return false;
      };

      while (true) {
        switch (stage_) {
        case Stage::TTMove: {
          stage_ = Stage::GoodViolent;
          current_ = 0;
          goodViolentEnd_ = 0;
          badViolentBegin_ = moves_.size();
          // The TT move must exist in the movelist if non null.
          // We always assume transposition hash collision don't occur because it it too rare.
          // In the case of quiescence search that probes a TT-entry recorded by non-quiescene search for the same position,
          // we simply set it to null in the search loop.
          // So can we STOP arguing that this code is bugged, I'm talking to you, gemini.
          if constexpr (!meta.isReSearchRoot()) {
            if (ttMove) {
              if (moves_.empty()) {
                current_ = 1;
                badViolentBegin_ = MoveList{}.capacity();
              } else {
                prepareAfterTTMove(ttMove);
              }
              return { ttMove, 0, PickResult::Category::TTMove };
            }
          }
          [[fallthrough]];
        }

        case Stage::GoodViolent: {
          stage_ = Stage::YieldGoodViolent;
          const size_t totalMoves = moves_.size();
          if (current_ < totalMoves) {
            size_t front = current_;
            size_t scan = current_;
            size_t badViolentBegin = totalMoves;

            auto classifyViolent = [&](Move m, SeeContext& seeCtx) noexcept {
              const int32_t see = staticExchangeEvaluation<meta.side>(state, m, seeCtx, config_.seePieceValues);
              const int32_t score = scoreViolent<meta>(state, m, see);
              if (score >= 0) {
                moves_[scan] = moves_[front];
                moves_[front] = m;
                scores_[front] = { score, static_cast<int16_t>(see) };
                ++front;
                ++scan;
              } else {
                --badViolentBegin;
                moves_[scan] = moves_[badViolentBegin];
                moves_[badViolentBegin] = m;
                scores_[badViolentBegin] = { score, static_cast<int16_t>(see) };
              }
            };

            if constexpr (onlyViolent) {
              SeeContext seeCtx = SeeContext::build(state);
              while (scan < badViolentBegin) {
                classifyViolent(moves_[scan], seeCtx);
              }
            } else {
              std::optional<SeeContext> seeCtx;
              while (scan < badViolentBegin) {
                const Move m = moves_[scan];
                if (m.isViolentMove()) {
                  if (!seeCtx) {
                    seeCtx.emplace(SeeContext::build(state));
                  }
                  classifyViolent(m, *seeCtx);
                } else {
                  ++scan;
                }
              }
            }

            goodViolentEnd_ = front;
            badViolentBegin_ = badViolentBegin;

            // Sort good violent moves [current_, goodViolentEnd_) by score descending.
            // Bad violent sorting is deferred to Stage::SortBadViolent so early cutoffs and QSearch skip it.
            insertionSort<true>(current_, goodViolentEnd_);
          } else {
            goodViolentEnd_ = current_;
            badViolentBegin_ = current_;
          }
          [[fallthrough]];
        }

        case Stage::YieldGoodViolent: {
          if (current_ < goodViolentEnd_) {
            const size_t idx = current_++;
            return { moves_[idx], scores_[idx].see, PickResult::Category::GoodViolent };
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
          if constexpr (meta.isInternal()) {
            if (pickKiller(historyHeuristics_.getKiller(ply_, 0))) {
              const size_t idx = current_++;
              return { moves_[idx], 0, PickResult::Category::Killer };
            }
          }
          [[fallthrough]];
        }

        case Stage::Killer2: {
          stage_ = Stage::Quiets;
          if constexpr (meta.isInternal()) {
            const Move k1 = historyHeuristics_.getKiller(ply_, 0);
            const Move k2 = historyHeuristics_.getKiller(ply_, 1);
            if (k2 != k1 && pickKiller(k2)) {
              const size_t idx = current_++;
              return { moves_[idx], 0, PickResult::Category::Killer };
            }
          }
          [[fallthrough]];
        }

        case Stage::Quiets: {
          stage_ = Stage::YieldQuiets;
          if constexpr (!onlyViolent) {
            const size_t n = badViolentBegin_ - current_;
            if (n > 1) {
              for (size_t i = current_; i < badViolentBegin_; ++i) {
                scores_[i].score = historyHeuristics_.getQuietScore<meta.side>(moves_[i], prev1_, prev2_);
              }

              insertionSort<false>(current_, badViolentBegin_);
            } else if (n == 1) {
              scores_[current_].score = historyHeuristics_.getQuietScore<meta.side>(moves_[current_], prev1_, prev2_);
            }
          }
          [[fallthrough]];
        }

        case Stage::YieldQuiets: {
          if constexpr (!onlyViolent) {
            if (current_ < badViolentBegin_) {
              const size_t idx = current_++;
              return { moves_[idx], scores_[idx].score, PickResult::Category::Quiet };
            }
          }
          stage_ = Stage::SortBadViolent;
          [[fallthrough]];
        }

        case Stage::SortBadViolent: {
          stage_ = Stage::BadViolent;
          if constexpr (!onlyViolent) {
            insertionSort<true>(badViolentBegin_, moves_.size());
          }
          [[fallthrough]];
        }

        case Stage::BadViolent: {
          assert(current_ < moves_.size());
          const size_t idx = current_++;
          return { moves_[idx], scores_[idx].see, PickResult::Category::BadViolent };
        }
        default:
          assert(false);
#if defined(_MSC_VER)
          __assume(false);
#elif defined(__GNUC__) || defined(__clang__)
          __builtin_unreachable();
#endif
        }
      }
    }
  };
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
