#pragma once
#include "bitboard.h"

namespace bb::searching {
  struct NodeMeta {
    enum class NodeType {
      Internal,
      Quiescence,
    };

    enum class NullMoveMode {
      Allowed,           // Can perform null move.
      Disabled,          // Disable null move temporarily this ply.
      VerificationRoot,  // Null move verification at root node.
      VerificationChild, // Null move verification at internal node.
    };

    const Side side;
    const NodeType type;
    const bool isPV;
    const NullMoveMode nullMoveMode;
    const bool isSingularSearch;

    consteval NodeMeta(Side side, NodeType type, bool isPV, NullMoveMode nullMoveMode, bool isSingularSearch) noexcept
      : side(side), type(type), isPV(isPV), nullMoveMode(nullMoveMode), isSingularSearch(isSingularSearch) {}
    consteval NodeMeta flip() const noexcept { return NodeMeta{ getOtherSide(side), type, isPV, nullMoveMode, isSingularSearch }; }
    consteval NodeMeta toQuiescence() const noexcept { return NodeMeta{ side, NodeType::Quiescence, false, NullMoveMode::Disabled, false }; }
    consteval NodeMeta setPV(bool pv) const noexcept { return NodeMeta{ side, type, pv, nullMoveMode, isSingularSearch }; }
    consteval NodeMeta setNullMoveMode(NullMoveMode mode) const noexcept { return NodeMeta{ side, type, isPV, mode, isSingularSearch }; }
    consteval NodeMeta disableNullMove() const noexcept {
      return setNullMoveMode(nullMoveMode == NullMoveMode::Allowed ? NullMoveMode::Disabled : nullMoveMode);
    }
    consteval NodeMeta advanceNullMoveMode() const noexcept {
      const NullMoveMode nextMode = (nullMoveMode == NullMoveMode::VerificationRoot || nullMoveMode == NullMoveMode::VerificationChild)
        ? NullMoveMode::VerificationChild
        : NullMoveMode::Allowed;
      return setNullMoveMode(nextMode);
    }
    consteval NodeMeta setSingularSearch(bool enable) const noexcept { return NodeMeta{ side, type, isPV, nullMoveMode, enable }; }
    consteval bool isInternal() const noexcept { return type == NodeType::Internal; }
    consteval bool isQuiescence() const noexcept { return type == NodeType::Quiescence; }
    consteval bool canNullMove() const noexcept { return nullMoveMode == NullMoveMode::Allowed; }
    consteval bool isReSearchRoot() const noexcept { return isSingularSearch || nullMoveMode == NullMoveMode::VerificationRoot; }
  };
}
