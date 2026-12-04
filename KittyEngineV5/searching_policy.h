#pragma once
#include "move.h"
#include "small_vec.h"
#include <cstdint>
#include <optional>
#include <chrono>
#include <functional>
#include <span>

namespace bb {
  class BoardState;

  namespace searching {
    inline constexpr int kMaxDepthHardCutoff = 64;
    inline constexpr size_t kMaxMovePerGame = 512;
    using PositionHistory = SmallVec<ZobristHash::Hash, kMaxMovePerGame>;
    using PVLine = SmallVec<Move, kMaxDepthHardCutoff + 1>;

    struct SearchParam {
      int maxDepth;
      PositionHistory& history;
      std::function<bool()> isTimeUpHard;
    };

    struct SearchResult {
      int32_t score;
      Move move{};
      std::span<const Move> pvLine{};
      uint64_t nodes;
      std::chrono::nanoseconds searchingTime{};
      uint64_t probes;
      uint64_t hits;
      int plyReached;
      bool aborted;
    };


    template <typename SearchPolicy>
    concept SearchingPolicy = requires(SearchPolicy policy, BoardState& state, const SearchParam& param) {
      { policy.template search<White>(state, param) } -> std::same_as<SearchResult>;
      { policy.template search<Black>(state, param) } -> std::same_as<SearchResult>;
      { policy.reset() } -> std::same_as<void>;
      { policy.resetTurn() } -> std::same_as<void>;
    };
  }
}
