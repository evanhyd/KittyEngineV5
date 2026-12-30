#pragma once
#include "bitboard.h"
#include "boardstate.h"
#include "move.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iterator>
#include <numeric>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 26495)
#endif

namespace bb::searching {

  // Evaluates static material exchange sequences on a move's target square.
  class StaticExchangeEvaluator {
    static constexpr int kMaxExchangeDepth = 32;

  public:
    // Per-node shared occupancy and lazily cached pin masks.
    class Context {
      friend class StaticExchangeEvaluator;

      std::array<Bitboard, kSideSize> occupancy_;
      std::array<Square, kSideSize> kingSquares_;
      Bitboard bothOccupancy_;
      std::array<Bitboard, kSideSize> pinned_;
      uint8_t pinnedValidMask_ = 0;

      constexpr Context(const std::array<Bitboard, kSideSize>& occupancy,
                        const std::array<Square, kSideSize>& kingSquares,
                        Bitboard bothOccupancy) noexcept
        : occupancy_(occupancy), kingSquares_(kingSquares), bothOccupancy_(bothOccupancy) {}

      constexpr Bitboard getPinned(const BoardState& state, Side side) noexcept {
        const uint8_t bit = static_cast<uint8_t>(1u << side);
        if ((pinnedValidMask_ & bit) == 0) {
          pinned_[side] = (side == White)
            ? state.getPinnedMask<White>(kingSquares_[White], occupancy_)
            : state.getPinnedMask<Black>(kingSquares_[Black], occupancy_);
          pinnedValidMask_ |= bit;
        }
        return pinned_[side];
      }

    public:
      // Build shared occupancy and king context for SEE calls at a node.
      static constexpr Context build(const BoardState& state) noexcept {
        const std::array<Bitboard, kSideSize> occupancy = { state.getOccupancy(White), state.getOccupancy(Black) };
        const std::array<Square, kSideSize> kingSquares = { peekPiece(state.getPieces(White, King)), peekPiece(state.getPieces(Black, King)) };
        return Context(occupancy, kingSquares, occupancy[White] | occupancy[Black]);
      }
    };

    // Resolve the captured piece type for a move (or NoPiece if non-capturing).
    template <Side ally>
    static constexpr Piece resolveVictim(const BoardState& state, Move move) noexcept {
      constexpr Side enemy = getOtherSide(ally);
      if (move.isCapture()) [[likely]] {
        return state.getPieceAt<enemy>(move.to());
      }
      return move.isEnpassant() ? Pawn : NoPiece;
    }

    // Evaluate the exact static material exchange balance using a pre-resolved victim piece.
    template <Side ally>
    static int32_t evaluate(const BoardState& state, Move move, Piece victim, Context& context,
                            const std::array<int32_t, kPieceSize>& pieceValues) noexcept {
      constexpr Side enemy = getOtherSide(ally);
      const Square square = move.to();
      Bitboard occupancy = moveSquare(context.bothOccupancy_, move.from(), square);
      if (move.isEnpassant()) [[unlikely]] {
        occupancy = unsetSquare(occupancy, ally == White ? squareDown(square) : squareUp(square));
      }

      const Piece promotion = move.getPromotedPieceType();
      int32_t gains[kMaxExchangeDepth];
      gains[0] = (victim == NoPiece ? 0 : pieceValues[victim])
               + (promotion == NoPiece ? 0 : pieceValues[promotion] - pieceValues[Pawn]);
      Piece exchangedPiece = promotion == NoPiece ? move.getMovedPiece() : promotion;

      const std::array<Bitboard, kSideSize> pawnAttacks = { getAttack<Pawn, Black>(square), getAttack<Pawn, White>(square) };
      const Bitboard knightAttacks = getAttack<Knight>(square);
      const Bitboard kingAttacks = getAttack<King>(square);
      const Bitboard diagonalMask = kSquareToDiagonalMasks[square] | kSquareToAntiDiagonalMaskTable[square];
      const Bitboard orthogonalMask = kSquareToRankMasks[square] | kSquareToFileMasks[square];
      std::array<Piece, kSideSize> pieceIndex{ Pawn, Pawn };

      auto popLeastValuableAttacker = [&](Side side) noexcept -> Piece {
        Bitboard bishopAttacks = 0;
        Bitboard rookAttacks = 0;
        auto getBishopAttacks = [&]() noexcept -> Bitboard {
          return bishopAttacks ? bishopAttacks : (bishopAttacks = getAttack<Bishop>(square, occupancy));
        };
        auto getRookAttacks = [&]() noexcept -> Bitboard {
          return rookAttacks ? rookAttacks : (rookAttacks = getAttack<Rook>(square, occupancy));
        };

        for (Piece piece = pieceIndex[side]; piece < kPieceSize; ++piece) {
          Bitboard attackers = 0;
          switch (piece) {
          case Pawn:   attackers = pawnAttacks[side] & state.getPieces(side, Pawn) & occupancy; break;
          case Knight: attackers = knightAttacks & state.getPieces(side, Knight) & occupancy; break;
          case Bishop: {
            const Bitboard bishops = state.getPieces(side, Bishop) & diagonalMask & occupancy;
            attackers = bishops ? (getBishopAttacks() & bishops) : 0;
            break;
          }
          case Rook: {
            const Bitboard rooks = state.getPieces(side, Rook) & orthogonalMask & occupancy;
            attackers = rooks ? (getRookAttacks() & rooks) : 0;
            break;
          }
          case Queen: {
            if (const Bitboard queens = state.getPieces(side, Queen) & occupancy) {
              Bitboard queenAttacks = 0;
              if (queens & diagonalMask) queenAttacks |= getBishopAttacks();
              if (queens & orthogonalMask) queenAttacks |= getRookAttacks();
              attackers = queenAttacks & queens;
            }
            break;
          }
          case King:
          default:
            assert(piece == King);
            attackers = kingAttacks & state.getPieces(side, King) & occupancy;
            break;
          }

          if (attackers && piece != King) {
            if (Bitboard pinned = attackers & context.getPinned(state, side)) [[unlikely]] {
              const Square kingSquare = context.kingSquares_[side];
              for (; pinned; pinned = popPiece(pinned)) {
                const Square pinnedSquare = peekPiece(pinned);
                if (!isSquareSet(kLineOfSightMasks[kingSquare][pinnedSquare], square)) {
                  attackers = unsetSquare(attackers, pinnedSquare);
                }
              }
            }
          }

          if (attackers) {
            occupancy = unsetSquare(occupancy, peekPiece(attackers));
            return piece;
          }
          if (piece < Bishop) {
            pieceIndex[side] = piece + 1;
          }
        }
        return NoPiece;
      };

      int depth = 1;
      Side side = enemy;
      while (depth < kMaxExchangeDepth) {
        const Piece nextAttacker = popLeastValuableAttacker(side);
        if (nextAttacker == NoPiece) {
          break;
        }
        gains[depth++] = pieceValues[exchangedPiece];
        if (exchangedPiece == King) [[unlikely]] {
          break;
        }
        exchangedPiece = nextAttacker;
        side = getOtherSide(side);
      }

      return gains[0] - std::accumulate(
        std::make_reverse_iterator(gains + depth),
        std::make_reverse_iterator(gains + 1),
        int32_t{0},
        [](int32_t bestReply, int32_t gain) noexcept { return std::max<int32_t>(0, gain - bestReply); });
    }
  };

}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
