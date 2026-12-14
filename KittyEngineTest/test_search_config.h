#pragma once
#include "negamax_search_config.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string_view>

namespace bb::testing_support {
  inline searching::NegamaxSearchConfig makeTestSearchConfig() {
    searching::NegamaxSearchConfig config{};

    const auto yamlPath = std::filesystem::path(__FILE__).parent_path().parent_path()
      / "KittyEngineV5" / "search_config.yaml";
    std::ifstream file{yamlPath};
    if (file.is_open()) {
      config.deserialize(file);
      return config;
    }

    constexpr std::string_view baselineYaml = R"(
aspiration_window: 100
aspiration_window_divisor: 5
improving_threshold: 40

reverse_futility_pruning:
  multiplier: 100
  base: 0
  improving_bonus: 30

null_move_pruning:
  base: 3
  depth_divisor: 6
  eval_divisor: 200
  max_eval_bonus: 2

futility_pruning:
  multiplier: 100
  base: 0
  improving_bonus: 20

move_ordering:
  good_capture_see_margin: 0

see_piece_values:
  knight: 300
  bishop: 300
  rook: 500
  queen: 900

see_pruning:
  multiplier: -100
  base: 0

late_move_pruning:
  multiplier: 2
  base: 6

late_move_reduction:
  base: 0.7844
  divisor: 2.69
  history_k: 0.001
  history_b: 0.0

internal_iterative_reduction:
  depth: 4

singular_extension:
  depth: 8
  multiplier: 2
  base: 30

history_heuristics:
  max_quiet_history: 770
  max_refutation_history: 1230
  max_followup_history: 500
  max_capture_history: 400
  pawn_correction_weight: 0.5
)";
    std::istringstream fallbackStream{std::string(baselineYaml)};
    config.deserialize(fallbackStream);
    return config;
  }
}
