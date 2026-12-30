#pragma once

#include "move.h"
#include "zobrist_hash.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <type_traits>
#include <xmmintrin.h>

namespace bb {

  class TranspositionTable {
  public:
    enum class ScoreType : uint8_t {
      None = 0,
      LowerBound = 1,
      Exact = 2,
      UpperBound = 3,
    };

    static constexpr size_t kEntrySizeBytes = 32;

    struct alignas(kEntrySizeBytes) Entry {
      ZobristHash::Hash key = 0;              // 8 bytes (0..7)
      int32_t score = 0;                      // 4 bytes (8..11)
      int32_t staticScore = 0;                // 4 bytes (12..15)
      Move bestMove{};                        // 4 bytes (16..19)
      int16_t depth = 0;                      // 2 bytes (20..21)
      uint16_t age = 0;                       // 2 bytes (22..23)
      ScoreType scoreType = ScoreType::None;  // 1 byte  (24)
      bool hasStaticScore = false;            // 1 byte  (25)
      bool inCheck = false;                   // 1 byte  (26)
      bool isPV = false;                      // 1 byte  (27)
      // 4 bytes padding (28..31)

      [[nodiscard]] constexpr bool isExact() const noexcept {
        return scoreType == ScoreType::Exact;
      }

      [[nodiscard]] constexpr bool isLowerBound() const noexcept {
        return scoreType == ScoreType::LowerBound;
      }

      [[nodiscard]] constexpr bool isUpperBound() const noexcept {
        return scoreType == ScoreType::UpperBound;
      }

      [[nodiscard]] constexpr bool isValid() const noexcept {
        return scoreType != ScoreType::None;
      }
    };
    static_assert(std::is_aggregate_v<Entry>, "Entry must remain an aggregate for designated initializers");
    static_assert(std::is_trivially_copyable_v<Entry>, "Entry must be trivially copyable");
    static_assert(sizeof(Entry) == kEntrySizeBytes, "Entry must be exactly 32 bytes to fit into a cache");

    static constexpr size_t kBucketSize = std::hardware_constructive_interference_size / sizeof(Entry);

    struct alignas(std::hardware_destructive_interference_size) TTBucket {
      std::array<Entry, kBucketSize> entries{};
    };
    static_assert(sizeof(TTBucket) <= std::hardware_constructive_interference_size, "TTBucket must fit into a cache line");

  private:
    static constexpr int kAgePenaltyPerTurn = 4;
    static constexpr int kPVDepthBonus = 4;
    static constexpr int kExactDepthBonus = 1;

    const size_t numBuckets_;
    std::unique_ptr<TTBucket[]> buckets_;
    uint16_t currentAge_ = 0;

    [[nodiscard]] constexpr size_t getIndex(ZobristHash::Hash key) const noexcept {
      return key & (numBuckets_ - 1);
    }

    [[nodiscard]] constexpr int getAgeDiff(uint16_t entryAge) const noexcept {
      return static_cast<int>(static_cast<uint16_t>(currentAge_ - entryAge));
    }

    [[nodiscard]] constexpr int getEffectiveDepth(const Entry& slot) const noexcept {
      if (!slot.isValid()) {
        return std::numeric_limits<int16_t>::min();
      }
      return slot.depth
           + (slot.isPV ? kPVDepthBonus : 0)
           + (slot.isExact() ? kExactDepthBonus : 0)
           - kAgePenaltyPerTurn * getAgeDiff(slot.age);
    }

    void updateSlot(Entry& slot, const Entry& entry) noexcept {
      if ((entry.isExact() && !slot.isExact()) || (entry.isPV && !slot.isPV) || (entry.depth > slot.depth - kAgePenaltyPerTurn * getAgeDiff(slot.age))) {
        slot.score = entry.score;
        slot.depth = entry.depth;
        slot.scoreType = entry.scoreType;
        slot.age = currentAge_;
        if (entry.bestMove) {
          slot.bestMove = entry.bestMove;
        }
      } else if (!slot.bestMove) {
        slot.bestMove = entry.bestMove;
      }

      if (entry.hasStaticScore) {
        slot.staticScore = entry.staticScore;
        slot.hasStaticScore = true;
      }
      slot.inCheck = entry.inCheck;
      slot.isPV |= entry.isPV;
    }

  public:
    explicit TranspositionTable(size_t capacity)
      : numBuckets_(capacity / kBucketSize) {
      if (!std::has_single_bit(capacity) || capacity < kBucketSize) {
        throw std::invalid_argument("transposition table entry size must be a power of two and at least bucket size");
      }
      buckets_ = std::make_unique<TTBucket[]>(numBuckets_);
    }

    void age() noexcept {
      ++currentAge_;
    }

    [[nodiscard]] uint16_t getAge() const noexcept {
      return currentAge_;
    }

    void prefetch(ZobristHash::Hash key) noexcept {
      _mm_prefetch(reinterpret_cast<const char*>(&buckets_[getIndex(key)]), _MM_HINT_T0);
    }

    void put(const Entry& entry) noexcept {
      auto& entries = buckets_[getIndex(entry.key)].entries;

      // Update existing entry if present
      if (const auto it = std::find_if(entries.begin(), entries.end(), [&entry](const Entry& slot) noexcept {
            return slot.isValid() && slot.key == entry.key;
          }); it != entries.end()) {
        updateSlot(*it, entry);
        return;
      }

      // Pick slot with lower retention value (empty slots have lowest value)
      const auto target = std::min_element(entries.begin(), entries.end(), [this](const Entry& a, const Entry& b) noexcept {
        return getEffectiveDepth(a) < getEffectiveDepth(b);
      });
      if (entry.depth + (entry.isPV ? kPVDepthBonus : 0) >= getEffectiveDepth(*target)) {
        *target = entry;
        target->age = currentAge_;
      }
    }

    [[nodiscard]] const Entry* get(ZobristHash::Hash key) const noexcept {
      const auto& entries = buckets_[getIndex(key)].entries;
      const auto it = std::find_if(entries.begin(), entries.end(), [key](const Entry& slot) noexcept {
        return slot.isValid() && slot.key == key;
      });
      return it != entries.end() ? &*it : nullptr;
    }

    void clear() noexcept {
      currentAge_ = 0;
      std::fill_n(buckets_.get(), numBuckets_, TTBucket{});
    }
  };
}
