#pragma once
#include "bitboard.h"
#include "boardstate.h"
#include "move.h"
#include <array>

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 26495) // checkSquares_ and discoveredCheckBlockers_ are lazily initialized on first use
#endif

namespace bb::searching {
  // Lazy per-node cache for fast O(1) check detection.
  class CheckInfo {
  private:
    std::array<Bitboard, kPieceSize> checkSquares_;
    Bitboard discoveredCheckBlockers_;
    Square enemyKingSquare_ = NoSquare;

    constexpr bool isInitialized() const noexcept {
      return enemyKingSquare_ != NoSquare;
    }

    constexpr bool givesCastlingCheck(const BoardState& state, Square srce, Square dest) const noexcept {
      const Square rookTo = dest > srce ? dest - 1 : dest + 1;
      const Bitboard bothOccupancy = state.getOccupancy(White) | state.getOccupancy(Black);
      const Bitboard occupancy = setSquare(unsetSquare(bothOccupancy, srce), dest);
      return isSquareSet(getAttack<Rook>(enemyKingSquare_, occupancy), rookTo);
    }

    template <Side ally>
    constexpr void init(const BoardState& state) noexcept {
      constexpr Side enemy = getOtherSide(ally);
      const Square enemyKingSquare = peekPiece(state.getPieces(enemy, King));
      const Bitboard allyOccupancy = state.getOccupancy(ally);
      const Bitboard enemyOccupancy = state.getOccupancy(enemy);
      const Bitboard bothOccupancy = allyOccupancy | enemyOccupancy;
      const Bitboard diagonalSliders = state.getPieces(ally, Bishop) | state.getPieces(ally, Queen);
      const Bitboard orthogonalSliders = state.getPieces(ally, Rook) | state.getPieces(ally, Queen);

      // Direct check target squares per piece type.
      enemyKingSquare_ = enemyKingSquare;
      checkSquares_[Pawn] = getAttack<Pawn, enemy>(enemyKingSquare);
      checkSquares_[Knight] = getAttack<Knight>(enemyKingSquare);
      checkSquares_[Bishop] = diagonalSliders ? getAttack<Bishop>(enemyKingSquare, bothOccupancy) : 0;
      checkSquares_[Rook] = orthogonalSliders ? getAttack<Rook>(enemyKingSquare, bothOccupancy) : 0;
      checkSquares_[Queen] = checkSquares_[Bishop] | checkSquares_[Rook];
      checkSquares_[King] = 0;

      // Ally pieces blocking an ally slider aimed at the enemy king.
      Bitboard discoveredCheckBlockers = 0;
      Bitboard sliders =
        (diagonalSliders ? (getAttack<Bishop>(enemyKingSquare, enemyOccupancy) & diagonalSliders) : 0) |
        (orthogonalSliders ? (getAttack<Rook>(enemyKingSquare, enemyOccupancy) & orthogonalSliders) : 0);
      for (; sliders; sliders = popPiece(sliders)) {
        const Square sliderSquare = peekPiece(sliders);
        const Bitboard blockers = kSquareBetweenMasks[enemyKingSquare][sliderSquare] & allyOccupancy;
        if (popPiece(blockers) == 0) {
          discoveredCheckBlockers |= blockers;
        }
      }
      discoveredCheckBlockers_ = discoveredCheckBlockers;
    }

  public:
    template <Side ally, bool quietOnly = false>
    constexpr bool givesCheck(const BoardState& state, Move move) noexcept {
      if (!isInitialized()) [[unlikely]] {
        init<ally>(state);
      }

      const Square srce = move.from();
      const Square dest = move.to();

      // Direct check.
      if (isSquareSet(checkSquares_[move.getMovedPiece()], dest)) {
        return true;
      }

      // Discovered check.
      if (isSquareSet(discoveredCheckBlockers_, srce) &&
          !isSquareSet(kLineOfSightMasks[enemyKingSquare_][srce], dest)) {
        return true;
      }

      if constexpr (quietOnly) {
        // Only castling can still give check among quiet moves.
        if (!move.isCastling()) [[likely]] {
          return false;
        }
        return givesCastlingCheck(state, srce, dest);
      } else {
        const Piece promotion = move.getPromotedPieceType();
        if (promotion == NoPiece && !move.isEnpassant() && !move.isCastling()) [[likely]] {
          return false;
        }

        // Castling rook check.
        if (move.isCastling()) {
          return givesCastlingCheck(state, srce, dest);
        }

        const Bitboard bothOccupancy = state.getOccupancy(White) | state.getOccupancy(Black);

        // Promotion check.
        if (promotion != NoPiece) {
          const Bitboard occupancy = unsetSquare(bothOccupancy, srce);
          switch (promotion) {
            case Knight: return isSquareSet(checkSquares_[Knight], dest);
            case Bishop: return isSquareSet(getAttack<Bishop>(enemyKingSquare_, occupancy), dest);
            case Rook:   return isSquareSet(getAttack<Rook>(enemyKingSquare_, occupancy), dest);
            case Queen:  return isSquareSet(getAttack<Bishop>(enemyKingSquare_, occupancy) | getAttack<Rook>(enemyKingSquare_, occupancy), dest);
            default:     return false;
          }
        }

        // En passant discovered check.
        const Square capturedSquare = (ally == White ? squareDown(dest) : squareUp(dest));
        const Bitboard occupancy = unsetSquare(setSquare(unsetSquare(bothOccupancy, srce), dest), capturedSquare);
        return (getAttack<Bishop>(enemyKingSquare_, occupancy) & (state.getPieces(ally, Bishop) | state.getPieces(ally, Queen))) ||
               (getAttack<Rook>(enemyKingSquare_, occupancy) & (state.getPieces(ally, Rook) | state.getPieces(ally, Queen)));
      }
    }
  };
  static_assert(sizeof(CheckInfo) == 64, "CheckInfo should fit in a single cache line");
}

#ifdef _MSC_VER
#pragma warning(pop)
#endif
