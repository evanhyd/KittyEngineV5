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
    // Aspiration Window
    int32_t aspirationWindow;
    int32_t aspirationWindowDivisor;

    // Reverse Futility Pruning (Static Null Move Pruning)
    static constexpr int reverseFutilityDepth = 7;
    int32_t reverseFutilityMultiplier;
    int32_t reverseFutilityBase;
    int32_t reverseFutilityImprovingBonus;

    // Null Move Pruning
    static constexpr int nullMoveDepth = 3;
    int nullMoveBase;
    int nullMoveDepthDivisor;
    int32_t nullMoveEvalDivisor;
    int nullMoveMaxEvalBonus;

    // Futility Pruning
    static constexpr int futilityDepth = 6;
    int32_t futilityMultiplier;
    int32_t futilityBase;
    int32_t futilityImprovingBonus;

    // Move Ordering
    int32_t goodCaptureSeeMargin;

    // SEE Piece Values (Pawn and King are fixed anchors; Knight..Queen are tunable)
    std::array<int32_t, kPieceSize> seePieceValues{ 100, 300, 300, 500, 900, 10000 };

    // SEE Pruning
    static constexpr int seePruningDepth = 6;
    int32_t seePruningMultiplier;
    int32_t seePruningBase;

    // Late Move Pruning
    static constexpr int lateMovePruningDepth = 6;
    int lateMovePruningMultiplier;
    int lateMovePruningBase;

    // Late Move Reductions
    static constexpr int lateMoveReductionDepth = 3;
    double lateMoveReductionBase;
    double lateMoveReductionDivisor;
    double lateMoveReductionHistoryK;
    double lateMoveReductionHistoryB;

    // Internal Iterative Reduction
    int internalIterativeReductionDepth;

    // Singular Extension
    int singularExtensionDepth;
    static constexpr int singularExtensionDepthMargin = 3;
    int32_t singularExtensionMultiplier;
    int32_t singularExtensionBase;
    int32_t singularExtensionDoubleMargin;

    // Improving Heuristic
    int32_t improvingThreshold;

    // History Heuristics Limits
    int32_t maxQuietHistory;
    int32_t maxRefutationHistory;
    int32_t maxFollowupHistory;
    int32_t maxCaptureHistory;
    double pawnCorrectionWeight;

    // Safety and Stability Invariants
    static constexpr int kNullMoveMinPieces = 2;

    void serialize(std::ostream& stream) const {
      std::string out;
      out.reserve(2048);
      std::format_to(std::back_inserter(out),
        "# KittyEngine Negamax Search Configuration\n"
        "aspiration_window: {}\n"
        "aspiration_window_divisor: {}\n"
        "improving_threshold: {}\n\n"
        "reverse_futility_pruning:\n"
        "  multiplier: {}\n"
        "  base: {}\n"
        "  improving_bonus: {}\n\n"
        "null_move_pruning:\n"
        "  base: {}\n"
        "  depth_divisor: {}\n"
        "  eval_divisor: {}\n"
        "  max_eval_bonus: {}\n\n"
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
        "late_move_pruning:\n"
        "  multiplier: {}\n"
        "  base: {}\n\n"
        "late_move_reduction:\n"
        "  base: {}\n"
        "  divisor: {}\n"
        "  history_k: {}\n"
        "  history_b: {}\n\n"
        "internal_iterative_reduction:\n"
        "  depth: {}\n\n"
        "singular_extension:\n"
        "  depth: {}\n"
        "  multiplier: {}\n"
        "  base: {}\n"
        "  double_margin: {}\n\n"
        "history_heuristics:\n"
        "  max_quiet_history: {}\n"
        "  max_refutation_history: {}\n"
        "  max_followup_history: {}\n"
        "  max_capture_history: {}\n"
        "  pawn_correction_weight: {}\n",
        aspirationWindow,
        aspirationWindowDivisor,
        improvingThreshold,
        reverseFutilityMultiplier,
        reverseFutilityBase,
        reverseFutilityImprovingBonus,
        nullMoveBase,
        nullMoveDepthDivisor,
        nullMoveEvalDivisor,
        nullMoveMaxEvalBonus,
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
        lateMovePruningMultiplier,
        lateMovePruningBase,
        lateMoveReductionBase,
        lateMoveReductionDivisor,
        lateMoveReductionHistoryK,
        lateMoveReductionHistoryB,
        internalIterativeReductionDepth,
        singularExtensionDepth,
        singularExtensionMultiplier,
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
        while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n')) {
          s.remove_prefix(1);
        }
        while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n')) {
          s.remove_suffix(1);
        }
        return s;
      };

      auto parseInt = [](std::string_view s, auto& out) noexcept {
        s = s.substr(0, s.find_first_of(" \t\r\n#"));
        if (!s.empty()) {
          std::from_chars(s.data(), s.data() + s.size(), out);
        }
      };

      auto parseDouble = [](std::string_view s, double& out) noexcept {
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
        if (matchesKey(section, rawKey, "aspirationwindowdivisor")) {
          parseInt(rawVal, aspirationWindowDivisor);
        } else if (matchesKey(section, rawKey, "aspirationwindow")) {
          parseInt(rawVal, aspirationWindow);
        } else if (matchesKey(section, rawKey, "improvingthreshold")) {
          parseInt(rawVal, improvingThreshold);
        }
        // RFP
        else if (matchesKey(section, rawKey, "reversefutilitypruningmultiplier")) {
          parseInt(rawVal, reverseFutilityMultiplier);
        } else if (matchesKey(section, rawKey, "reversefutilitypruningbase")) {
          parseInt(rawVal, reverseFutilityBase);
        } else if (matchesKey(section, rawKey, "reversefutilitypruningimprovingbonus")) {
          parseInt(rawVal, reverseFutilityImprovingBonus);
        }
        // NMP
        else if (matchesKey(section, rawKey, "nullmovepruningbase")) {
          parseInt(rawVal, nullMoveBase);
        } else if (matchesKey(section, rawKey, "nullmovepruningdepthdivisor")) {
          parseInt(rawVal, nullMoveDepthDivisor);
        } else if (matchesKey(section, rawKey, "nullmovepruningevaldivisor")) {
          parseInt(rawVal, nullMoveEvalDivisor);
        } else if (matchesKey(section, rawKey, "nullmovepruningmaxevalbonus")) {
          parseInt(rawVal, nullMoveMaxEvalBonus);
        }
        // FP
        else if (matchesKey(section, rawKey, "futilitypruningmultiplier")) {
          parseInt(rawVal, futilityMultiplier);
        } else if (matchesKey(section, rawKey, "futilitypruningbase")) {
          parseInt(rawVal, futilityBase);
        } else if (matchesKey(section, rawKey, "futilitypruningimprovingbonus")) {
          parseInt(rawVal, futilityImprovingBonus);
        }
        // Move Ordering
        else if (matchesKey(section, rawKey, "moveorderinggoodcaptureseemargin")) {
          parseInt(rawVal, goodCaptureSeeMargin);
        }
        // SEE Piece Values
        else if (matchesKey(section, rawKey, "seepiecevaluesknight")) {
          parseInt(rawVal, seePieceValues[Knight]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesbishop")) {
          parseInt(rawVal, seePieceValues[Bishop]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesrook")) {
          parseInt(rawVal, seePieceValues[Rook]);
        } else if (matchesKey(section, rawKey, "seepiecevaluesqueen")) {
          parseInt(rawVal, seePieceValues[Queen]);
        }
        // SEE
        else if (matchesKey(section, rawKey, "seepruningmultiplier")) {
          parseInt(rawVal, seePruningMultiplier);
        } else if (matchesKey(section, rawKey, "seepruningbase")) {
          parseInt(rawVal, seePruningBase);
        }
        // LMP
        else if (matchesKey(section, rawKey, "latemovepruningmultiplier")) {
          parseInt(rawVal, lateMovePruningMultiplier);
        } else if (matchesKey(section, rawKey, "latemovepruningbase")) {
          parseInt(rawVal, lateMovePruningBase);
        }
        // LMR
        else if (matchesKey(section, rawKey, "latemovereductionbase")) {
          parseDouble(rawVal, lateMoveReductionBase);
        } else if (matchesKey(section, rawKey, "latemovereductiondivisor")) {
          parseDouble(rawVal, lateMoveReductionDivisor);
        } else if (matchesKey(section, rawKey, "latemovereductionhistoryk")) {
          parseDouble(rawVal, lateMoveReductionHistoryK);
        } else if (matchesKey(section, rawKey, "latemovereductionhistoryb")) {
          parseDouble(rawVal, lateMoveReductionHistoryB);
        }
        // Internal Iterative Reduction
        else if (matchesKey(section, rawKey, "internaliterativereductiondepth")) {
          parseInt(rawVal, internalIterativeReductionDepth);
        }
        // Singular Extension
        else if (matchesKey(section, rawKey, "singularextensiondepth")) {
          parseInt(rawVal, singularExtensionDepth);
        } else if (matchesKey(section, rawKey, "singularextensionmultiplier")) {
          parseInt(rawVal, singularExtensionMultiplier);
        } else if (matchesKey(section, rawKey, "singularextensionbase")) {
          parseInt(rawVal, singularExtensionBase);
        } else if (matchesKey(section, rawKey, "singularextensiondoublemargin")) {
          parseInt(rawVal, singularExtensionDoubleMargin);
        }
        // History Limits
        else if (matchesKey(section, rawKey, "historyheuristicsmaxquiethistory")) {
          parseInt(rawVal, maxQuietHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxrefutationhistory")) {
          parseInt(rawVal, maxRefutationHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxfollowuphistory")) {
          parseInt(rawVal, maxFollowupHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicsmaxcapturehistory")) {
          parseInt(rawVal, maxCaptureHistory);
        } else if (matchesKey(section, rawKey, "historyheuristicspawncorrectionweight")) {
          parseDouble(rawVal, pawnCorrectionWeight);
        }
      }
    }
  };
}
