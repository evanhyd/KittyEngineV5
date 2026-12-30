#pragma once
#include "bitboard.h"
#include <array>
#include <cstdint>
#include <charconv>
#include <format>
#include <istream>
#include <ostream>
#include <string>
#include <string_view>

namespace bb::searching {
  struct NegamaxSearchConfig {
    // Hot per-node search parameters (QSearch + internal nodes first)
    // SEE Piece Values (Pawn and King are fixed anchors; Knight..Queen are tunable)
    std::array<int32_t, kPieceSize> seePieceValues{ 100, 300, 325, 500, 900, 10000 };

    // Move Ordering
    int32_t goodCaptureSeeMargin;

    // Improving Heuristic
    int32_t improvingThreshold;

    // Reverse Futility Pruning (Static Null Move Pruning)
    static constexpr int reverseFutilityDepth = 7;
    int32_t reverseFutilityMultiplier;
    int32_t reverseFutilityBase;
    int32_t reverseFutilityImprovingBonus;

    // Null Move Pruning
    static constexpr int nullMoveDepth = 3;
    static constexpr int nullMoveBase = 6;
    static constexpr int nullMoveDepthDivisor = 5;
    int nullMoveVerificationDepth = 12;
    int32_t nullMoveEvalDivisor;

    // ProbCut
    int probCutDepth = 5;
    static constexpr int probCutReduction = 4;
    int32_t probCutMargin = 200;

    // Futility Pruning
    static constexpr int futilityDepth = 6;
    int32_t futilityMultiplier;
    int32_t futilityBase;
    int32_t futilityImprovingBonus;

    // SEE Pruning
    static constexpr int seePruningDepth = 6;
    int32_t seePruningMultiplier;
    int32_t seePruningBase;

    // Singular Extension
    static constexpr int singularExtensionDepth = 9;
    static constexpr int singularExtensionDepthMargin = 3;
    int32_t singularExtensionBase;
    int32_t singularExtensionDoubleMargin;

    // Late Move Pruning
    static constexpr int lateMovePruningDepth = 6;
    static constexpr int lateMovePruningBase = 3;

    // Internal Iterative Reduction
    static constexpr int internalIterativeReductionDepth = 3;

    // Cold root-only and constructor-only parameters
    // Aspiration Window
    static constexpr int32_t aspirationWindowDivisor = 6;
    int32_t aspirationWindow;

    // History Heuristics Limits
    int32_t maxQuietHistory;
    int32_t maxRefutationHistory;
    int32_t maxFollowupHistory;
    int32_t maxCaptureHistory;

    // Late Move Reductions
    static constexpr int lateMoveReductionDepth = 3;
    double lateMoveReductionBase;
    double lateMoveReductionDivisor;
    double lateMoveReductionHistoryK;
    double lateMoveReductionHistoryB;
    double pawnCorrectionWeight;

    // Safety and Stability Invariants
    static constexpr int kNullMoveMinPieces = 2;

    void serialize(std::ostream& stream) const {
      std::string out;
      out.reserve(2048);
      std::format_to(std::back_inserter(out),
        "# KittyEngine Negamax Search Configuration\n"
        "aspiration_window: {}\n"
        "improving_threshold: {}\n\n"
        "reverse_futility_pruning:\n"
        "  multiplier: {}\n"
        "  base: {}\n"
        "  improving_bonus: {}\n\n"
        "null_move_pruning:\n"
        "  verification_depth: {}\n"
        "  eval_divisor: {}\n\n"
        "prob_cut:\n"
        "  depth: {}\n"
        "  margin: {}\n\n"
        "futility_pruning:\n"
        "  multiplier: {}\n"
        "  base: {}\n"
        "  improving_bonus: {}\n\n"
        "move_ordering:\n"
        "  good_capture_see_margin: {}\n\n"
        "see_piece_values:\n"
        "  knight: {}\n"
        "  bishop: {}\n"
        "  rook: {}\n"
        "  queen: {}\n\n"
        "see_pruning:\n"
        "  multiplier: {}\n"
        "  base: {}\n\n"
        "late_move_reduction:\n"
        "  base: {}\n"
        "  divisor: {}\n"
        "  history_k: {}\n"
        "  history_b: {}\n\n"
        "singular_extension:\n"
        "  base: {}\n"
        "  double_margin: {}\n\n"
        "history_heuristics:\n"
        "  max_quiet_history: {}\n"
        "  max_refutation_history: {}\n"
        "  max_followup_history: {}\n"
        "  max_capture_history: {}\n"
        "  pawn_correction_weight: {}\n",
        aspirationWindow,
        improvingThreshold,
        reverseFutilityMultiplier,
        reverseFutilityBase,
        reverseFutilityImprovingBonus,
        nullMoveVerificationDepth,
        nullMoveEvalDivisor,
        probCutDepth,
        probCutMargin,
        futilityMultiplier,
        futilityBase,
        futilityImprovingBonus,
        goodCaptureSeeMargin,
        seePieceValues[Knight],
        seePieceValues[Bishop],
        seePieceValues[Rook],
        seePieceValues[Queen],
        seePruningMultiplier,
        seePruningBase,
        lateMoveReductionBase,
        lateMoveReductionDivisor,
        lateMoveReductionHistoryK,
        lateMoveReductionHistoryB,
        singularExtensionBase,
        singularExtensionDoubleMargin,
        maxQuietHistory,
        maxRefutationHistory,
        maxFollowupHistory,
        maxCaptureHistory,
        pawnCorrectionWeight
      );
      stream << out;
    }

    void deserialize(std::istream& stream) {
      auto trim = [](std::string_view s) noexcept -> std::string_view {
        constexpr std::string_view kWhitespace = " \t\r\n";
        const size_t first = s.find_first_not_of(kWhitespace);
        if (first == std::string_view::npos) return {};
        return s.substr(first, s.find_last_not_of(kWhitespace) - first + 1);
      };

      auto parseValue = [](std::string_view s, auto& out) noexcept {
        s = s.substr(0, s.find_first_of(" \t\r\n#"));
        if (!s.empty()) {
          std::from_chars(s.data(), s.data() + s.size(), out);
        }
      };

      auto matchesKey = [](std::string_view section, std::string_view key, std::string_view targetNormalized) noexcept -> bool {
        size_t i = 0, j = 0, k = 0;
        while (i < section.size() || j < key.size()) {
          char c;
          if (i < section.size()) {
            c = section[i++];
          } else {
            c = key[j++];
          }
          if (c == '_' || c == '-' || c == ' ') continue;
          if (k >= targetNormalized.size()) return false;
          if (static_cast<char>(std::tolower(static_cast<unsigned char>(c))) != targetNormalized[k++]) return false;
        }
        return k == targetNormalized.size();
      };

      std::string line;
      std::string currentSection;
      while (std::getline(stream, line)) {
        std::string_view sv = line;
        const size_t commentPos = sv.find('#');
        if (commentPos != std::string_view::npos) {
          sv = sv.substr(0, commentPos);
        }
        sv = trim(sv);
        if (sv.empty()) continue;

        const size_t colonPos = sv.find(':');
        if (colonPos == std::string_view::npos) continue;

        const std::string_view rawKey = trim(sv.substr(0, colonPos));
        const std::string_view rawVal = trim(sv.substr(colonPos + 1));

        if (rawVal.empty()) {
          currentSection = rawKey;
          continue;
        }

        const std::string_view section = currentSection;

        // Top-level
        if (matchesKey(section, rawKey, "aspirationwindow")) {
          parseValue(rawVal, aspirationWindow);
        } else if (matchesKey(section, rawKey, "improvingthreshold")) {
          parseValue(rawVal, improvingThreshold);
        }
        // RFP
        else if (matchesKey(section, rawKey, "reversefutilitypruningmultiplier")) {
          parseValue(rawVal, reverseFutilityMultiplier);
        } else if (matchesKey(section, rawKey, "reversefutilitypruningbase")) {
          parseValue(rawVal, reverseFutilityBase);
        } else if (matchesKey(section, rawKey, "reversefutilitypruningimprovingbonus")) {
          parseValue(rawVal, reverseFutilityImprovingBonus);
        }
        // NMP
        else if (matchesKey(section, rawKey, "nullmovepruningverificationdepth")) {
          parseValue(rawVal, nullMoveVerificationDepth);
        } else if (matchesKey(section, rawKey, "nullmovepruningevaldivisor")) {
          parseValue(rawVal, nullMoveEvalDivisor);
        }
        // ProbCut
        else if (matchesKey(section, rawKey, "probcutdepth")) {
          parseValue(rawVal, probCutDepth);
        } else if (matchesKey(section, rawKey, "probcutmargin")) {
          parseValue(rawVal, probCutMargin);
        }
        // FP
        else if (matchesKey(section, rawKey, "futilitypruningmultiplier")) {
          parseValue(rawVal, futilityMultiplier);
        } else if (matchesKey(section, rawKey, "futilitypruningbase")) {
          parseValue(rawVal, futilityBase);
        } else if (matchesKey(section, rawKey, "futilitypruningimprovingbonus")) {
          parseValue(rawVal, futilityImprovingBonus);
        }
        // Move Ordering
        else if (matchesKey(section, rawKey, "moveorderinggoodcaptureseemargin")) {
          parseValue(rawVal, goodCaptureSeeMargin);
        }
        // SEE Piece Values
        else if (matchesKey(section, rawKey, "seepiecevaluesknight")) {
          parseValue(rawVal, seePieceValues[Knight]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesbishop")) {
          parseValue(rawVal, seePieceValues[Bishop]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesrook")) {
          parseValue(rawVal, seePieceValues[Rook]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesqueen")) {
          parseValue(rawVal, seePieceValues[Queen]);
        }
        // SEE
        else if (matchesKey(section, rawKey, "seepruningmultiplier")) {
          parseValue(rawVal, seePruningMultiplier);
        } else if (matchesKey(section, rawKey, "seepruningbase")) {
          parseValue(rawVal, seePruningBase);
        }
        // LMR
        else if (matchesKey(section, rawKey, "latemovereductionbase")) {
          parseValue(rawVal, lateMoveReductionBase);
        } else if (matchesKey(section, rawKey, "latemovereductiondivisor")) {
          parseValue(rawVal, lateMoveReductionDivisor);
        } else if (matchesKey(section, rawKey, "latemovereductionhistoryk")) {
          parseValue(rawVal, lateMoveReductionHistoryK);
        } else if (matchesKey(section, rawKey, "latemovereductionhistoryb")) {
          parseValue(rawVal, lateMoveReductionHistoryB);
        }
        // Singular Extension
        else if (matchesKey(section, rawKey, "singularextensionbase")) {
          parseValue(rawVal, singularExtensionBase);
        } else if (matchesKey(section, rawKey, "singularextensiondoublemargin")) {
          parseValue(rawVal, singularExtensionDoubleMargin);
        }
        // History Limits
        else if (matchesKey(section, rawKey, "historyheuristicsmaxquiethistory")) {
          parseValue(rawVal, maxQuietHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxrefutationhistory")) {
          parseValue(rawVal, maxRefutationHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxfollowuphistory")) {
          parseValue(rawVal, maxFollowupHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxcapturehistory")) {
          parseValue(rawVal, maxCaptureHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicspawncorrectionweight")) {
          parseValue(rawVal, pawnCorrectionWeight);
        }
      }
    }
  };
}
