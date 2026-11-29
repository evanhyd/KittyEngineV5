#include "board.h"
#include "equal_percentage_time_control_policy.h"
#include "handcraft_evaluation_policy.h"
#include "nnue_evaluation_policy.h"
#include "negamax_search_policy.h"
#include "nnue_serializer.h"
#include "notation.h"
#include "test_search_config.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include <gtest/gtest.h>

using namespace bb;

namespace {
  std::filesystem::path weightsPath() {
    return std::filesystem::path(__FILE__).parent_path().parent_path()
      / "KittyEngineV5" / "weights.bin";
  }

  struct TemporaryFile {
    std::filesystem::path path = std::filesystem::temp_directory_path() /
      ("kitty_nnue_test_" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()) + ".bin");

    ~TemporaryFile() {
      std::error_code ignored;
      std::filesystem::remove(path, ignored);
    }
  };

  void writeHeader(std::ostream& output, uint64_t inputSize) {
    constexpr std::array<char, 8> magic{'N', 'N', 'U', 'E', 'S', 'G', 'D', '8'};
    constexpr std::array<uint64_t, 3> progress{};
    output.write(magic.data(), magic.size());
    for (uint64_t dimension : {
      inputSize,
      static_cast<uint64_t>(nnue::NnueModel::kAccumulatorSize),
      static_cast<uint64_t>(nnue::NnueModel::kHidden1Size),
      static_cast<uint64_t>(nnue::NnueModel::kHidden2Size),
      static_cast<uint64_t>(nnue::NnueModel::kOutputBuckets)
    }) {
      output.write(reinterpret_cast<const char*>(&dimension), sizeof(dimension));
    }
    output.write(reinterpret_cast<const char*>(progress.data()), sizeof(progress));
  }

  void writeTestCheckpoint(const std::filesystem::path& path) {
    std::ofstream out(path, std::ios::binary);
    writeHeader(out, nnue::NnueModel::kInputSize);

    std::vector<float> l0b(nnue::NnueModel::kAccumulatorSize, 0.0f);
    l0b[0] = 0.25f;
    l0b[nnue::NnueModel::kAccumulatorSize / 2] = 0.50f;
    out.write(reinterpret_cast<const char*>(l0b.data()), l0b.size() * sizeof(float));

    std::vector<float> l0wRow(nnue::NnueModel::kAccumulatorSize, 0.0f);
    for (size_t f = 0; f < nnue::NnueModel::kInputSize; ++f) {
      l0wRow[0] = static_cast<float>(f % 17) / 100.0f;
      l0wRow[nnue::NnueModel::kAccumulatorSize / 2] = static_cast<float>((f + 5) % 13) / 100.0f;
      out.write(reinterpret_cast<const char*>(l0wRow.data()), l0wRow.size() * sizeof(float));
    }

    std::vector<float> l1b(nnue::NnueModel::kOutputBuckets * nnue::NnueModel::kHidden1Size, 0.0f);
    out.write(reinterpret_cast<const char*>(l1b.data()), l1b.size() * sizeof(float));

    std::vector<float> l1w(nnue::NnueModel::kOutputBuckets * nnue::NnueModel::kHidden1Size * nnue::NnueModel::kPairwiseSize, 0.0f);
    for (size_t b = 0; b < nnue::NnueModel::kOutputBuckets; ++b) {
      const size_t base = b * nnue::NnueModel::kHidden1Size * nnue::NnueModel::kPairwiseSize;
      l1w[base + 0] = 1.0f;
      l1w[base + nnue::NnueModel::kAccumulatorSize / 2] = 0.5f;
    }
    out.write(reinterpret_cast<const char*>(l1w.data()), l1w.size() * sizeof(float));

    std::vector<float> l2b(nnue::NnueModel::kOutputBuckets * nnue::NnueModel::kHidden2Size, 0.0f);
    out.write(reinterpret_cast<const char*>(l2b.data()), l2b.size() * sizeof(float));

    std::vector<float> l2w(nnue::NnueModel::kOutputBuckets * nnue::NnueModel::kHidden2Size * nnue::NnueModel::kHidden1Size, 0.0f);
    for (size_t b = 0; b < nnue::NnueModel::kOutputBuckets; ++b) {
      l2w[b * nnue::NnueModel::kHidden2Size * nnue::NnueModel::kHidden1Size + 0] = 1.0f;
    }
    out.write(reinterpret_cast<const char*>(l2w.data()), l2w.size() * sizeof(float));

    std::vector<float> l3b(nnue::NnueModel::kOutputBuckets, 0.0f);
    out.write(reinterpret_cast<const char*>(l3b.data()), l3b.size() * sizeof(float));

    std::vector<float> l3w(nnue::NnueModel::kOutputBuckets * nnue::NnueModel::kHidden2Size, 0.0f);
    for (size_t b = 0; b < nnue::NnueModel::kOutputBuckets; ++b) {
      l3w[b * nnue::NnueModel::kHidden2Size + 0] = 1.0f;
    }
    out.write(reinterpret_cast<const char*>(l3w.data()), l3w.size() * sizeof(float));
  }

  std::filesystem::path testWeightsPath() {
    static TemporaryFile checkpoint;
    static const bool saved = [] {
      writeTestCheckpoint(checkpoint.path);
      return true;
    }();
    (void)saved;
    return checkpoint.path;
  }

  void expectFreshScore(evaluation::NNUEEvaluationPolicy& incremental,
                        evaluation::NNUEEvaluationPolicy& fresh,
                        const BoardState& state) {
    fresh.reset();
    EXPECT_EQ(incremental.evaluate(state), fresh.evaluate(state));
  }
}

TEST(Nnue, DeepBucketedHeadMatchesScalarReference) {
  constexpr size_t N = nnue::NnueModel::kAccumulatorSize;
  constexpr size_t Half = N / 2;
  constexpr size_t H1 = nnue::NnueModel::kHidden1Size;
  constexpr size_t H2 = nnue::NnueModel::kHidden2Size;
  constexpr size_t B = nnue::NnueModel::kOutputBuckets;

  auto model = std::make_unique<nnue::NnueModel>();
  uint32_t rng = 133742u;
  const auto random = [&] { return rng = rng * 1664525u + 1013904223u; };

  alignas(32) std::array<int16_t, N> stmAcc{};
  alignas(32) std::array<int16_t, N> ntmAcc{};
  for (size_t i = 0; i < N; ++i) {
    stmAcc[i] = static_cast<int16_t>(static_cast<int>(random() % 600) - 250);
    ntmAcc[i] = static_cast<int16_t>(static_cast<int>(random() % 600) - 250);
  }

  using L1Layer = nnue::BucketedL1Layer<H1, N, B>;
  using L2Layer = nnue::BucketedL2Layer<H2, H1, B>;
  for (size_t b = 0; b < B; ++b) {
    for (size_t r = 0; r < H1; ++r) {
      model->firstHidden().biases(b)[r] = static_cast<int32_t>(static_cast<int>(random() % 4001) - 1000);
      for (size_t c = 0; c < N; ++c) {
        model->firstHidden().weights(b)[L1Layer::weightIndex(r, c)] = static_cast<int8_t>(static_cast<int>(random() % 129) - 64);
      }
    }
    for (size_t r = 0; r < H2; ++r) {
      model->secondHidden().biases(b)[r] = static_cast<int32_t>(static_cast<int>(random() % 4001) - 1000);
      for (size_t c = 0; c < H1; ++c) {
        model->secondHidden().weights(b)[L2Layer::weightIndex(r, c)] = static_cast<int16_t>(static_cast<int>(random() % 129) - 64);
      }
    }
    model->outputLayer().biases()[b] = static_cast<int32_t>(static_cast<int>(random() % 4001) - 2000);
    for (size_t c = 0; c < H2; ++c) {
      model->outputLayer().weights(b)[c] = static_cast<int16_t>(static_cast<int>(random() % 129) - 64);
    }
  }

  auto screluScalar = [](int32_t x) -> uint8_t {
    const int32_t c = std::clamp(x, 0, nnue::internal::kDenseClamp);
    const int32_t v = c >> nnue::internal::kDenseScaleShift;
    return static_cast<uint8_t>(std::min<int32_t>((v * v) >> nnue::internal::kDenseSquareShift, nnue::internal::kActMax));
  };

  for (uint32_t b = 0; b < B; ++b) {
    std::array<uint8_t, N> pw{};
    for (size_t i = 0; i < Half; ++i) {
      const uint32_t sLo = static_cast<uint32_t>(std::clamp<int32_t>(stmAcc[i], 0, nnue::internal::kQA));
      const uint32_t sHi = static_cast<uint32_t>(std::clamp<int32_t>(stmAcc[Half + i], 0, nnue::internal::kQA));
      const uint32_t nLo = static_cast<uint32_t>(std::clamp<int32_t>(ntmAcc[i], 0, nnue::internal::kQA));
      const uint32_t nHi = static_cast<uint32_t>(std::clamp<int32_t>(ntmAcc[Half + i], 0, nnue::internal::kQA));
      pw[i] = static_cast<uint8_t>((sLo * sHi) >> 9);
      pw[Half + i] = static_cast<uint8_t>((nLo * nHi) >> 9);
    }

    std::array<uint8_t, H1> h1{};
    for (size_t r = 0; r < H1; ++r) {
      int32_t sum = model->firstHidden().biases(b)[r];
      for (size_t c = 0; c < N; ++c) sum += static_cast<int32_t>(pw[c]) * model->firstHidden().weights(b)[L1Layer::weightIndex(r, c)];
      h1[r] = screluScalar(sum);
    }

    std::array<uint8_t, H2> h2{};
    for (size_t r = 0; r < H2; ++r) {
      int32_t sum = model->secondHidden().biases(b)[r];
      for (size_t c = 0; c < H1; ++c) sum += static_cast<int32_t>(h1[c]) * model->secondHidden().weights(b)[L2Layer::weightIndex(r, c)];
      h2[r] = screluScalar(sum);
    }

    int64_t total = model->outputLayer().biases()[b];
    for (size_t c = 0; c < H2; ++c) total += static_cast<int64_t>(h2[c]) * model->outputLayer().weights(b)[c];
    constexpr int64_t kDenom = static_cast<int64_t>(nnue::internal::kDenseClamp);
    const int64_t scaled = total * nnue::internal::kEvalScale;
    const int32_t expectedCp = static_cast<int32_t>((scaled >= 0 ? (scaled + kDenom / 2) : (scaled - kDenom / 2)) / kDenom);

    EXPECT_EQ(model->evaluate(stmAcc.data(), ntmAcc.data(), b), expectedCp) << "bucket " << b;
  }
}


TEST(Nnue, BenchmarkSpeed) {
  const auto path = weightsPath();
  if (!std::filesystem::exists(path)) {
    GTEST_SKIP() << "weights.bin not found";
  }
  std::unique_ptr<evaluation::NNUEEvaluationPolicy> policy;
  try {
    policy = std::make_unique<evaluation::NNUEEvaluationPolicy>(path);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "weights.bin incompatible with current architecture: " << e.what();
  }
  BoardState startState{fen::kStartPosition};
  constexpr size_t N = 200'000;

  const auto start = std::chrono::high_resolution_clock::now();
  int32_t score = 0;
  for (size_t i = 0; i < N; ++i) {
    score += policy->evaluate(startState);
  }
  const auto end = std::chrono::high_resolution_clock::now();
  const double seconds = std::chrono::duration<double>(end - start).count();
  const double mevalsPerSec = (static_cast<double>(N) / 1e6) / seconds;

  std::cout << "[ BENCHMARK ] NNUE Evaluation: " << N << " evals in "
            << seconds << "s (" << mevalsPerSec << " M evals/sec)\n";
  std::cout << "           Per eval: " << (seconds / N * 1e9) << " ns\n";
  EXPECT_GT(score + 100000, 0);
}


TEST(Nnue, KingRelativeFeaturesUseBothPerspectives) {
  const BoardState state{"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"};
  const auto white = evaluation::NnueLayout::encode(
    state, White, evaluation::NnueLayout::kingSquare(state, White));
  const auto black = evaluation::NnueLayout::encode(
    state, Black, evaluation::NnueLayout::kingSquare(state, Black));

  ASSERT_EQ(white.size(), 3u);
  ASSERT_EQ(black.size(), 3u);
  // HalfKA-16 HM: E1/E8 fold to D1 (bucket 3 -> base 2304).
  EXPECT_EQ(white[0], 2'355u);
  EXPECT_EQ(black[1], 2'699u);
  EXPECT_EQ(white[0], evaluation::NnueLayout::pieceIndex(White, White, Pawn, E1, E2));
  EXPECT_EQ(black[1], evaluation::NnueLayout::pieceIndex(Black, White, Pawn, E8, E2));

  // Total-piece output bucketing (includes pawns):
  EXPECT_EQ(evaluation::NnueLayout::outputBucket(BoardState{fen::kStartPosition}), 7u);
  EXPECT_EQ(evaluation::NnueLayout::outputBucket(BoardState{"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"}), 0u);
  EXPECT_EQ(evaluation::NnueLayout::outputBucket(BoardState{"4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1"}), 4u);

  const BoardState differentRights{"4k3/8/8/8/8/8/4P3/4K3 w Kq e3 0 1"};
  const auto sameWhite = evaluation::NnueLayout::encode(
    differentRights, White, evaluation::NnueLayout::kingSquare(differentRights, White));
  ASSERT_EQ(sameWhite.size(), 3u);
  EXPECT_EQ(sameWhite[0], white[0]);
  EXPECT_EQ(sameWhite[1], white[1]);
  EXPECT_EQ(sameWhite[2], white[2]);
}

TEST(Nnue, DenseInputPutsMoverBeforeOpponent) {
  auto model = std::make_unique<nnue::NnueModel>();
  constexpr size_t Half = nnue::NnueModel::kAccumulatorSize / 2;
  auto weights = model->featureTransformer().weights();
  weights[7 * nnue::NnueModel::kAccumulatorSize + 0] = 255;
  weights[7 * nnue::NnueModel::kAccumulatorSize + Half] = 255;
  weights[9 * nnue::NnueModel::kAccumulatorSize + 0] = 128;
  weights[9 * nnue::NnueModel::kAccumulatorSize + Half] = 128;
  model->firstHidden().weights(0)[0] = 64;
  model->secondHidden().weights(0)[0] = 64;
  model->outputLayer().weights(0)[0] = 64;

  alignas(32) std::array<int16_t, nnue::NnueModel::kAccumulatorSize> whiteAcc{};
  alignas(32) std::array<int16_t, nnue::NnueModel::kAccumulatorSize> blackAcc{};
  const std::array<uint32_t, 1> whiteFeature{7};
  const std::array<uint32_t, 1> blackFeature{9};
  model->featureTransformer().feedFull(whiteFeature, whiteAcc.data());
  model->featureTransformer().feedFull(blackFeature, blackAcc.data());
  EXPECT_GT(model->evaluate(whiteAcc.data(), blackAcc.data(), 0),
            model->evaluate(blackAcc.data(), whiteAcc.data(), 0));
}

TEST(Nnue, PairwiseCReLUClampsNegativeAndSaturatesAtQA) {
  auto model = std::make_unique<nnue::NnueModel>();
  constexpr size_t Half = nnue::NnueModel::kAccumulatorSize / 2;
  model->featureTransformer().weights()[7 * nnue::NnueModel::kAccumulatorSize + 0] = 255;
  model->featureTransformer().weights()[7 * nnue::NnueModel::kAccumulatorSize + Half] = 255;
  model->firstHidden().weights(0)[0] = 64;
  model->secondHidden().weights(0)[0] = 64;
  model->outputLayer().weights(0)[0] = 64;

  alignas(32) std::array<int16_t, nnue::NnueModel::kAccumulatorSize> stmAcc{};
  alignas(32) std::array<int16_t, nnue::NnueModel::kAccumulatorSize> ntmAcc{};
  const std::array<uint32_t, 1> active{7};
  const std::array<uint32_t, 0> empty{};
  model->featureTransformer().feedFull(active, stmAcc.data());
  model->featureTransformer().feedFull(empty, ntmAcc.data());
  const int32_t satScore = model->evaluate(stmAcc.data(), ntmAcc.data(), 0);
  EXPECT_GT(satScore, 350);

  model->featureTransformer().weights()[7 * nnue::NnueModel::kAccumulatorSize + 0] = -255;
  model->featureTransformer().feedFull(active, stmAcc.data());
  EXPECT_EQ(model->evaluate(stmAcc.data(), ntmAcc.data(), 0), 0);

  model->featureTransformer().weights()[7 * nnue::NnueModel::kAccumulatorSize + 0] = 500;
  model->featureTransformer().feedFull(active, stmAcc.data());
  EXPECT_EQ(model->evaluate(stmAcc.data(), ntmAcc.data(), 0), satScore);
}

TEST(Nnue, CheckpointRequiresV8Version) {
  TemporaryFile legacyCheckpoint;
  {
    std::ofstream out(legacyCheckpoint.path, std::ios::binary);
    constexpr std::string_view legacyMagic = "NNUESGD7";
    out.write(legacyMagic.data(), legacyMagic.size());
    std::vector<char> dummy(1024, 0);
    out.write(dummy.data(), dummy.size());
  }
  EXPECT_THROW((void)nnue::NnueSerializer::load(legacyCheckpoint.path), std::runtime_error);
  TemporaryFile checkpoint;
  writeTestCheckpoint(checkpoint.path);
  std::array<char, 8> magic{};
  std::ifstream input(checkpoint.path, std::ios::binary);
  input.read(magic.data(), magic.size());
  EXPECT_EQ(std::string_view(magic.data(), magic.size()), "NNUESGD8");

  EXPECT_NO_THROW((void)nnue::NnueSerializer::load(checkpoint.path));
}

TEST(Nnue, NewCheckpointLoadsAndReportsCorruption) {
  const auto trainedWeights = testWeightsPath();
  ASSERT_TRUE(std::filesystem::exists(trainedWeights));
  EXPECT_EQ(std::filesystem::file_size(trainedWeights), 38'164'072u);
  EXPECT_NO_THROW((void)nnue::NnueSerializer::load(trainedWeights));

  TemporaryFile malformed;
  {
    std::ofstream output(malformed.path, std::ios::binary);
    writeHeader(output, nnue::NnueModel::kInputSize + 1);
  }
  try {
    (void)nnue::NnueSerializer::load(malformed.path);
    FAIL() << "Expected a dimension error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("dimension 0"), std::string::npos);
  }

  {
    std::fstream file(malformed.path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(0);
    file.put('X');
  }
  try {
    (void)nnue::NnueSerializer::load(malformed.path);
    FAIL() << "Expected a signature error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("header magic"), std::string::npos);
  }

  {
    std::ofstream output(malformed.path, std::ios::binary | std::ios::trunc);
    writeHeader(output, nnue::NnueModel::kInputSize);
    output.put('x');
  }
  try {
    (void)nnue::NnueSerializer::load(malformed.path);
    FAIL() << "Expected truncated accumulator biases";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("accumulator biases"), std::string::npos);
    EXPECT_NE(std::string(error.what()).find("truncated"), std::string::npos);
  }

  std::filesystem::copy_file(trainedWeights, malformed.path,
                             std::filesystem::copy_options::overwrite_existing);
  {
    std::fstream file(malformed.path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(72);
    const float invalid = std::numeric_limits<float>::infinity();
    file.write(reinterpret_cast<const char*>(&invalid), sizeof(invalid));
  }
  try {
    (void)nnue::NnueSerializer::load(malformed.path);
    FAIL() << "Expected a non-finite accumulator bias error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("accumulator biases"), std::string::npos);
    EXPECT_NE(std::string(error.what()).find("non-finite"), std::string::npos);
  }

  {
    std::fstream file(malformed.path, std::ios::binary | std::ios::in | std::ios::out);
    file.seekp(72);
    const float valid = 0.0f;
    file.write(reinterpret_cast<const char*>(&valid), sizeof(valid));
  }
  {
    std::ofstream file(malformed.path, std::ios::binary | std::ios::app);
    file.put('x');
  }
  try {
    (void)nnue::NnueSerializer::load(malformed.path);
    FAIL() << "Expected trailing data error";
  } catch (const std::runtime_error& error) {
    EXPECT_NE(std::string(error.what()).find("trailing data"), std::string::npos);
  }
}

TEST(Nnue, DeferredMovesAndUndosMatchFreshInference) {
  evaluation::NNUEEvaluationPolicy incremental{testWeightsPath()};
  evaluation::NNUEEvaluationPolicy fresh{testWeightsPath()};
  const struct Case { std::string_view fen; Move move; } cases[] = {
    {fen::kStartPosition, Move(E2, E4, Pawn, NoPiece, Move::kDoublePushFlag)},
    {"4k3/8/8/8/8/8/4p3/4K3 w - - 0 1", Move(E1, E2, King, NoPiece, Move::kCaptureFlag)},
    {"4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", Move(E5, D6, Pawn, NoPiece, Move::kEnpassantFlag)},
    {"4k3/P7/8/8/8/8/8/4K3 w - - 0 1", Move(A7, A8, Pawn, Queen)},
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Move(E1, G1, King, NoPiece, Move::kCastlingFlag)},
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Move(A1, A2, Rook)},
    {"r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", Move(A1, A8, Rook, NoPiece, Move::kCaptureFlag)},
    {"r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", Move(H8, H7, Rook)},
  };

  for (const auto& testCase : cases) {
    SCOPED_TRACE(testCase.fen);
    BoardState state{testCase.fen};
    incremental.reset();
    fresh.reset();
    const int32_t rootScore = incremental.evaluate(state);
    EXPECT_EQ(rootScore, fresh.evaluate(state));

    if (state.getSide() == White) {
      const MoveUndo undo = state.makeMove<White>(testCase.move, incremental);
      expectFreshScore(incremental, fresh, state);
      state.unmakeMove<White>(testCase.move, undo, incremental);
    } else {
      const MoveUndo undo = state.makeMove<Black>(testCase.move, incremental);
      expectFreshScore(incremental, fresh, state);
      state.unmakeMove<Black>(testCase.move, undo, incremental);
    }
    EXPECT_EQ(incremental.evaluate(state), rootScore);

    incremental.reset();
    if (state.getSide() == White) {
      const MoveUndo undo = state.makeMove<White>(testCase.move, incremental);
      state.unmakeMove<White>(testCase.move, undo, incremental);
    } else {
      const MoveUndo undo = state.makeMove<Black>(testCase.move, incremental);
      state.unmakeMove<Black>(testCase.move, undo, incremental);
    }
    EXPECT_EQ(incremental.evaluate(state), rootScore);
  }
}

TEST(Nnue, SeveralMovesBetweenEvaluationsAndAnotherRoot) {
  evaluation::NNUEEvaluationPolicy incremental{testWeightsPath()};
  evaluation::NNUEEvaluationPolicy fresh{testWeightsPath()};
  BoardState state{fen::kStartPosition};
  expectFreshScore(incremental, fresh, state);

  const Move whitePawn(E2, E4, Pawn, NoPiece, Move::kDoublePushFlag);
  const Move blackPawn(E7, E5, Pawn, NoPiece, Move::kDoublePushFlag);
  const Move whiteKnight(G1, F3, Knight);
  const MoveUndo whitePawnUndo = state.makeMove<White>(whitePawn, incremental);
  const MoveUndo blackPawnUndo = state.makeMove<Black>(blackPawn, incremental);
  const MoveUndo whiteKnightUndo = state.makeMove<White>(whiteKnight, incremental);
  expectFreshScore(incremental, fresh, state);

  state.unmakeMove<White>(whiteKnight, whiteKnightUndo, incremental);
  state.unmakeMove<Black>(blackPawn, blackPawnUndo, incremental);
  state.unmakeMove<White>(whitePawn, whitePawnUndo, incremental);
  expectFreshScore(incremental, fresh, state);

  state.setPosition("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
  incremental.reset();
  expectFreshScore(incremental, fresh, state);
}

TEST(Nnue, LongMoveSequenceWithoutEvaluationRefreshesSafely) {
  evaluation::NNUEEvaluationPolicy incremental{testWeightsPath()};
  evaluation::NNUEEvaluationPolicy fresh{testWeightsPath()};
  BoardState state{fen::kStartPosition};
  incremental.evaluate(state);

  const Move whiteOut(G1, F3, Knight);
  const Move blackOut(G8, F6, Knight);
  const Move whiteBack(F3, G1, Knight);
  const Move blackBack(F6, G8, Knight);
  for (int cycle = 0; cycle < 30; ++cycle) {
    state.makeMove<White>(whiteOut, incremental);
    state.makeMove<Black>(blackOut, incremental);
    state.makeMove<White>(whiteBack, incremental);
    state.makeMove<Black>(blackBack, incremental);
  }

  expectFreshScore(incremental, fresh, state);
}

TEST(Nnue, RepeatedSearchesAndBoardResetKeepScores) {
  Board board{
    searching::NegamaxSearchPolicy{
      evaluation::NNUEEvaluationPolicy{testWeightsPath()}, testing_support::makeTestSearchConfig(), 80, 1u << 16
    },
    time_control::EqualPercentageTimeControlPolicy{0.05f}
  };
  searching::SearchResult first{};
  board.search(2, std::nullopt, [&](const searching::SearchResult& r) { first = r; });
  searching::SearchResult repeated{};
  board.search(2, std::nullopt, [&](const searching::SearchResult& r) { repeated = r; });
  EXPECT_EQ(repeated.score, first.score);
  EXPECT_EQ(repeated.move, first.move);

  board.newGame();
  searching::SearchResult afterReset{};
  board.search(2, std::nullopt, [&](const searching::SearchResult& r) { afterReset = r; });
  EXPECT_EQ(afterReset.score, first.score);

  board.setPosition("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
  searching::SearchResult changed{};
  board.search(1, std::nullopt, [&](const searching::SearchResult& r) { changed = r; });
  EXPECT_TRUE(static_cast<bool>(changed.move));
}

TEST(Nnue, StateNeverCorruptedAcrossMakeUnmakeTreeAndPositionChanges) {
  evaluation::NNUEEvaluationPolicy incremental{testWeightsPath()};
  evaluation::NNUEEvaluationPolicy fresh{testWeightsPath()};

  // 1. Stress test with recursive make/unmake tree traversal on Kiwipete
  BoardState kiwipete{fen::kKiwipete};
  expectFreshScore(incremental, fresh, kiwipete);

  auto explore = [&](auto& self, BoardState& state, int depth) -> void {
    if (depth == 0) {
      expectFreshScore(incremental, fresh, state);
      return;
    }
    const Side side = state.getSide();
    MoveList moves;
    if (side == White) {
      state.generateMoves<White>(moves);
      for (size_t i = 0; i < std::min<size_t>(moves.size(), 6); ++i) {
        const MoveUndo undo = state.makeMove<White>(moves[i], incremental);
        self(self, state, depth - 1);
        state.unmakeMove<White>(moves[i], undo, incremental);
        expectFreshScore(incremental, fresh, state);
      }
    } else {
      state.generateMoves<Black>(moves);
      for (size_t i = 0; i < std::min<size_t>(moves.size(), 6); ++i) {
        const MoveUndo undo = state.makeMove<Black>(moves[i], incremental);
        self(self, state, depth - 1);
        state.unmakeMove<Black>(moves[i], undo, incremental);
        expectFreshScore(incremental, fresh, state);
      }
    }
  };

  explore(explore, kiwipete, 3);
  expectFreshScore(incremental, fresh, kiwipete);

  // 2. Position changes with board.setPosition
  Board board{
    searching::NegamaxSearchPolicy{
      evaluation::NNUEEvaluationPolicy{testWeightsPath()}, testing_support::makeTestSearchConfig(), 80, 1u << 16
    },
    time_control::EqualPercentageTimeControlPolicy{0.05f}
  };

  board.setPosition(fen::kStartPosition);
  board.search(2, std::nullopt, [](const auto&) {});

  // Same king square, completely different pieces
  board.setPosition("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
  board.search(2, std::nullopt, [](const auto&) {});

  // Different king square
  board.setPosition("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1");
  board.search(2, std::nullopt, [](const auto&) {});

  // Back to startpos
  board.setPosition(fen::kStartPosition);
  board.search(2, std::nullopt, [](const auto&) {});
}

TEST(Nnue, SearchRootInCheckInitializesAccumulatorSafely) {
  evaluation::NNUEEvaluationPolicy fresh{testWeightsPath()};
  evaluation::NNUEEvaluationPolicy searchPolicy{testWeightsPath()};

  Board board{
    searching::NegamaxSearchPolicy{
      std::move(searchPolicy), testing_support::makeTestSearchConfig(), 80, 1u << 16
    },
    time_control::EqualPercentageTimeControlPolicy{0.05f}
  };

  // Position where White is in check from Black Queen on e2.
  const std::string_view fenInCheck = "rnb1kbnr/pppp1ppp/8/8/8/8/PPPPqPPP/RNBQKBNR w KQkq - 0 1";
  board.setPosition(fenInCheck);

  searching::SearchResult result{};
  board.search(3, std::nullopt, [&](const searching::SearchResult& r) { result = r; });
  EXPECT_TRUE(static_cast<bool>(result.move));

  const std::string bestMoveStr = notation::moveToString(result.move);
  EXPECT_TRUE(bestMoveStr == "d1e2" || bestMoveStr == "f1e2" || bestMoveStr == "g1e2");

  // Subsequent search and evaluation from a normal position must remain intact.
  board.setPosition(fen::kStartPosition);
  searching::SearchResult startResult{};
  board.search(2, std::nullopt, [&](const searching::SearchResult& r) { startResult = r; });
  EXPECT_TRUE(static_cast<bool>(startResult.move));

  BoardState startState{fen::kStartPosition};
  const int32_t freshScore = fresh.evaluate(startState);
  EXPECT_EQ(fresh.evaluate(startState), freshScore);
}

TEST(Nnue, HorizontalAdd32MatchesScalarMath) {
  uint32_t rng = 0xDEADBEEFu;
  const auto random32 = [&] {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<int32_t>(rng);
  };

  // 1. Extreme and edge cases
  const std::array<std::array<int32_t, 8>, 6> edgeCases = {{
    {0, 0, 0, 0, 0, 0, 0, 0},
    {1, 1, 1, 1, 1, 1, 1, 1},
    {-1, -1, -1, -1, -1, -1, -1, -1},
    {1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000},
    {1000000, 2000000, -500000, -1500000, 300000, -200000, 100000, -50000},
    {-123456, 654321, -987654, 456789, -321654, 789123, -147258, 369258}
  }};

  for (const auto& arr : edgeCases) {
    const __m256i vec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(arr.data()));
    const int32_t expected = arr[0] + arr[1] + arr[2] + arr[3] + arr[4] + arr[5] + arr[6] + arr[7];
    EXPECT_EQ(nnue::horizontalAdd32(vec), expected);
  }

  // 2. 10,000 random vectors within typical NNUE accumulator ranges
  for (size_t trial = 0; trial < 10000; ++trial) {
    alignas(32) std::array<int32_t, 8> vals{};
    int32_t expected = 0;
    for (size_t i = 0; i < 8; ++i) {
      // Scale to prevent 32-bit overflow
      vals[i] = static_cast<int32_t>(random32() % 500000);
      expected += vals[i];
    }
    const __m256i vec = _mm256_load_si256(reinterpret_cast<const __m256i*>(vals.data()));
    EXPECT_EQ(nnue::horizontalAdd32(vec), expected);
  }
}

TEST(Nnue, IncrementalMatchesRebuildExactOnProductionWeights) {
  const auto path = weightsPath();
  if (!std::filesystem::exists(path)) {
    GTEST_SKIP() << "weights.bin not found at " << path;
  }

  std::unique_ptr<evaluation::NNUEEvaluationPolicy> incrementalPtr;
  std::unique_ptr<evaluation::NNUEEvaluationPolicy> freshPtr;
  try {
    incrementalPtr = std::make_unique<evaluation::NNUEEvaluationPolicy>(path);
    freshPtr = std::make_unique<evaluation::NNUEEvaluationPolicy>(path);
  } catch (const std::exception& e) {
    GTEST_SKIP() << "weights.bin incompatible with current architecture: " << e.what();
  }
  auto& incremental = *incrementalPtr;
  auto& fresh = *freshPtr;

  const std::vector<std::string_view> fens = {
    fen::kStartPosition,
    fen::kKiwipete,
    fen::kRookEndgame,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 0 7",
    "3r2k1/5ppp/2p1p1b1/1p6/2Pq1P2/1P1PN2P/rP1Q1RP1/3R2K1 b - - 0 26",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"
  };

  auto verifyTree = [&](auto& self, BoardState& state, int depth) -> void {
    fresh.reset();
    ASSERT_EQ(incremental.evaluate(state), fresh.evaluate(state))
      << "Mismatch on FEN: " << notation::boardToFen(state);

    if (depth <= 0) return;

    const Side side = state.getSide();
    MoveList moves;
    if (side == White) {
      state.generateMoves<White>(moves);
      const size_t limit = std::min<size_t>(moves.size(), 8);
      for (size_t i = 0; i < limit; ++i) {
        const MoveUndo undo = state.makeMove<White>(moves[i], incremental);
        self(self, state, depth - 1);
        state.unmakeMove<White>(moves[i], undo, incremental);
        fresh.reset();
        ASSERT_EQ(incremental.evaluate(state), fresh.evaluate(state))
          << "Mismatch after unmake on FEN: " << notation::boardToFen(state);
      }
    } else {
      state.generateMoves<Black>(moves);
      const size_t limit = std::min<size_t>(moves.size(), 8);
      for (size_t i = 0; i < limit; ++i) {
        const MoveUndo undo = state.makeMove<Black>(moves[i], incremental);
        self(self, state, depth - 1);
        state.unmakeMove<Black>(moves[i], undo, incremental);
        fresh.reset();
        ASSERT_EQ(incremental.evaluate(state), fresh.evaluate(state))
          << "Mismatch after unmake on FEN: " << notation::boardToFen(state);
      }
    }
  };

  for (const auto fen : fens) {
    SCOPED_TRACE(fen);
    BoardState state{fen};
    incremental.reset();
    verifyTree(verifyTree, state, 3);
  }
}


// Expected to fail: at depth 10 the current engine still chooses 26...Bxd3?
// Enable this regression test when the search or evaluation can avoid g6d3.
#if 0
TEST(EvaluationDecision, AvoidsBishopCaptureBlunderAtDepth10) {
  Board board{
    searching::NegamaxSearchPolicy{evaluation::HandCraftEvaluationPolicy{}, searching::NegamaxSearchConfig{}, 80, 1u << 20},
    time_control::EqualPercentageTimeControlPolicy{0.05f}
  };
  board.setPosition("3r2k1/5ppp/2p1p1b1/1p6/2Pq1P2/1P1PN2P/rP1Q1RP1/3R2K1 b - - 0 26");

  const auto result = board.search(10, std::nullopt, [](const searching::SearchResult&) {});
  ASSERT_TRUE(result.bestMove.has_value());
  EXPECT_NE(notation::moveToString(*result.bestMove), "g6d3");
}
#endif

TEST(HandCraftEvaluation, BenchmarkSpeed) {
  evaluation::HandCraftEvaluationPolicy hce;
  std::vector<BoardState> positions = {
    BoardState{fen::kStartPosition},
    BoardState{fen::kKiwipete},
    BoardState{fen::kRookEndgame},
    BoardState{"r1bqk2r/pp2bppp/2n1pn2/2pp4/3P4/2PBPN2/PP1N1PPP/R1BQK2R w KQkq - 0 7"},
    BoardState{"3r2k1/5ppp/2p1p1b1/1p6/2Pq1P2/1P1PN2P/rP1Q1RP1/3R2K1 b - - 0 26"}
  };

  constexpr int iterationsPerPos = 200'000;
  volatile int32_t sink = 0;

  const auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < iterationsPerPos; ++iter) {
    for (const auto& pos : positions) {
      sink += hce.evaluate(pos);
    }
  }
  const auto end = std::chrono::high_resolution_clock::now();

  const double elapsedSec = std::chrono::duration<double>(end - start).count();
  const double totalEvals = static_cast<double>(iterationsPerPos * positions.size());
  const double evalsPerSec = totalEvals / elapsedSec;

  std::cout << "[ BENCHMARK ] HandCraftEvaluation: " << totalEvals << " evals in "
            << elapsedSec << "s (" << (evalsPerSec / 1'000'000.0) << " M evals/sec)\n";
  EXPECT_GT(evalsPerSec, 100'000.0);
}

TEST(HandCraftEvaluation, PositionEvaluationInvariants) {
  evaluation::HandCraftEvaluationPolicy hce;

  // 1. Equal / symmetrical positions evaluate to zero
  EXPECT_EQ(hce.evaluate(BoardState{fen::kStartPosition}), 0);
  EXPECT_EQ(hce.evaluate(BoardState{fen::kStevenAlt}), 0);
  EXPECT_EQ(hce.evaluate(BoardState{"8/8/4k3/8/8/4K3/8/8 w - - 0 1"}), 0);

  // 2. Material advantage direction: extra material gives positive score to side to move
  BoardState whiteExtraPawn{"8/8/4k3/8/8/4K3/4P3/8 w - - 0 1"};
  EXPECT_GT(hce.evaluate(whiteExtraPawn), 0);

  BoardState blackAgainstExtraPawn{"8/8/4k3/8/8/4K3/4P3/8 b - - 0 1"};
  EXPECT_LT(hce.evaluate(blackAgainstExtraPawn), 0);

  BoardState whiteExtraQueen{"4k3/8/8/8/8/5Q2/8/4K3 w - - 0 1"};
  EXPECT_GT(hce.evaluate(whiteExtraQueen), 300);

  // 3. Exact symmetry: white winning vs mirrored black winning gives identical score
  BoardState blackExtraQueen{"4k3/8/5q2/8/8/8/8/4K3 b - - 0 1"};
  EXPECT_EQ(hce.evaluate(whiteExtraQueen), hce.evaluate(blackExtraQueen));

  // 4. Repeated evaluation consistency: evaluating the same position produces stable scores
  for (const auto& fenStr : {fen::kStartPosition, fen::kKiwipete, fen::kRookEndgame}) {
    BoardState state{fenStr};
    const int32_t score1 = hce.evaluate(state);
    const int32_t score2 = hce.evaluate(state);
    EXPECT_EQ(score1, score2) << "Evaluation should be deterministic for FEN: " << fenStr;
  }
}


TEST(TranspositionTable, PVEntriesAreProtectedFromNonPVEviction) {
  constexpr size_t capacity = 1024;
  bb::TranspositionTable table(capacity);

  const bb::ZobristHash::Hash key1 = 0x12345678ULL;
  // key2 and key3 map to the exact same bucket as key1
  const bb::ZobristHash::Hash key2 = key1 + capacity;
  const bb::ZobristHash::Hash key3 = key1 + 2 * capacity;

  const bb::Move pvMove(E2, E4, Pawn);
  const bb::Move nonPvMove(D2, D4, Pawn);

  // 1. Store a PV entry at depth 10
  table.put(bb::TranspositionTable::Entry{
    .key = key1,
    .score = 50,
    .staticScore = 40,
    .bestMove = pvMove,
    .depth = 10,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::Exact,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = true,
  });

  const auto* e1 = table.get(key1);
  ASSERT_NE(e1, nullptr);
  EXPECT_TRUE(e1->isPV);
  EXPECT_EQ(e1->bestMove, pvMove);

  // 2. On collision with key2: key2 uses the adjacent slot in the bucket!
  table.put(bb::TranspositionTable::Entry{
    .key = key2,
    .score = -30,
    .staticScore = -20,
    .bestMove = nonPvMove,
    .depth = 12,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  // Both key1 (slot 0) and key2 (slot 1) are retained in the same bucket
  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);

  // 3. A 3rd collision key3 with shallow depth 11 cannot evict key1 (effective 14) or key2 (effective 12)
  table.put(bb::TranspositionTable::Entry{
    .key = key3,
    .score = -40,
    .staticScore = -30,
    .bestMove = nonPvMove,
    .depth = 11,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });
  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);
  EXPECT_EQ(table.get(key3), nullptr);

  // 4. A collision at depth 13 can evict key2 (depth 12), while key1 (PV, effective depth 14) remains protected
  table.put(bb::TranspositionTable::Entry{
    .key = key3,
    .score = -40,
    .staticScore = -30,
    .bestMove = nonPvMove,
    .depth = 13,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });
  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_EQ(table.get(key2), nullptr);
  EXPECT_NE(table.get(key3), nullptr);

  // 5. A non-PV collision key2 at depth 15 evicts key3 (effective 13 < 14)
  table.put(bb::TranspositionTable::Entry{
    .key = key2,
    .score = -30,
    .staticScore = -20,
    .bestMove = nonPvMove,
    .depth = 15,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });
  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);
  EXPECT_EQ(table.get(key3), nullptr);

  // 6. With key1 (effective 14) and key2 (effective 15) in the bucket,
  // key1 is now the weakest slot. An insertion at depth 15 finally evicts PV key1!
  table.put(bb::TranspositionTable::Entry{
    .key = key3,
    .score = -40,
    .staticScore = -30,
    .bestMove = nonPvMove,
    .depth = 15,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  EXPECT_EQ(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);
  EXPECT_NE(table.get(key3), nullptr);
}

TEST(TranspositionTable, BucketAlignmentAndExactSingleStorage) {
  static_assert(sizeof(bb::TranspositionTable::TTBucket) == std::hardware_destructive_interference_size);
  static_assert(alignof(bb::TranspositionTable::TTBucket) == std::hardware_destructive_interference_size);

  constexpr size_t capacity = 1024;
  bb::TranspositionTable table(capacity);

  const bb::ZobristHash::Hash key = 0xabcdef12ULL;
  const bb::Move move1(E2, E4, Pawn);
  const bb::Move move2(E7, E5, Pawn);

  table.put(bb::TranspositionTable::Entry{
    .key = key,
    .score = 10,
    .staticScore = 10,
    .bestMove = move1,
    .depth = 4,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::Exact,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  // Update same key at depth 6
  table.put(bb::TranspositionTable::Entry{
    .key = key,
    .score = 20,
    .staticScore = 10,
    .bestMove = move2,
    .depth = 6,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::Exact,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  const auto* e = table.get(key);
  ASSERT_NE(e, nullptr);
  EXPECT_EQ(e->depth, 6);
  EXPECT_EQ(e->bestMove, move2);
}

TEST(TranspositionTable, SameKeyPreservesPVMoveAndStatusAgainstNonPVBounds) {
  constexpr size_t capacity = 1024;
  bb::TranspositionTable table(capacity);

  const bb::ZobristHash::Hash key = 0x999999ULL;
  const bb::Move pvMove(G1, F3, Knight);
  const bb::Move scoutMove(B1, C3, Knight);

  // Store initial exact PV entry at depth 8
  table.put(bb::TranspositionTable::Entry{
    .key = key,
    .score = 25,
    .staticScore = 20,
    .bestMove = pvMove,
    .depth = 8,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::Exact,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = true,
  });

  // A non-PV scout LowerBound at depth 8 for the same key must NOT overwrite the Exact PV evaluation
  table.put(bb::TranspositionTable::Entry{
    .key = key,
    .score = 30,
    .staticScore = 20,
    .bestMove = scoutMove,
    .depth = 8,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  const auto* entry = table.get(key);
  ASSERT_NE(entry, nullptr);
  EXPECT_TRUE(entry->isPV);
  EXPECT_EQ(entry->scoreType, bb::TranspositionTable::ScoreType::Exact);
  EXPECT_EQ(entry->bestMove, pvMove);
}

namespace {
  searching::HistoryHeuristics makeTestHistory() {
    const searching::NegamaxSearchConfig config = testing_support::makeTestSearchConfig();
    return searching::HistoryHeuristics(config.maxQuietHistory,
                                        config.maxRefutationHistory,
                                        config.maxFollowupHistory,
                                        config.maxCaptureHistory,
                                        config.lateMoveReductionHistoryK,
                                        config.lateMoveReductionHistoryB,
                                        config.pawnCorrectionWeight);
  }
}

TEST(TranspositionTable, DepthComparisonReplacementRejectsShallowerCollisions) {
  constexpr size_t capacity = 1024;
  bb::TranspositionTable table(capacity);

  const bb::ZobristHash::Hash key1 = 0x111111ULL;
  const bb::ZobristHash::Hash key2 = key1 + capacity;
  const bb::ZobristHash::Hash key3 = key1 + 2 * capacity;

  const bb::Move move1(E2, E4, Pawn);
  const bb::Move move2(D2, D4, Pawn);
  const bb::Move move3(C2, C4, Pawn);

  table.put(bb::TranspositionTable::Entry{
    .key = key1,
    .score = 10,
    .staticScore = 10,
    .bestMove = move1,
    .depth = 8,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  table.put(bb::TranspositionTable::Entry{
    .key = key2,
    .score = 20,
    .staticScore = 20,
    .bestMove = move2,
    .depth = 10,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);

  table.put(bb::TranspositionTable::Entry{
    .key = key3,
    .score = 30,
    .staticScore = 30,
    .bestMove = move3,
    .depth = 5,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  EXPECT_NE(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);
  EXPECT_EQ(table.get(key3), nullptr);

  table.put(bb::TranspositionTable::Entry{
    .key = key3,
    .score = 30,
    .staticScore = 30,
    .bestMove = move3,
    .depth = 8,
    .age = 0,
    .scoreType = bb::TranspositionTable::ScoreType::LowerBound,
    .hasStaticScore = true,
    .inCheck = false,
    .hasInCheck = true,
    .isPV = false,
  });

  EXPECT_EQ(table.get(key1), nullptr);
  EXPECT_NE(table.get(key2), nullptr);
  EXPECT_NE(table.get(key3), nullptr);
}

TEST(NodeMeta, CompileTimeMutationsAndInvariants) {
  constexpr searching::NodeMeta meta{White, searching::NodeMeta::NodeType::Internal, true, true, false};
  static_assert(meta.side == White);
  static_assert(meta.isInternal());
  static_assert(!meta.isQuiescence());
  static_assert(meta.isPV);
  static_assert(meta.canNullMove);
  static_assert(!meta.isSingularSearch);

  constexpr auto flipped = meta.flip();
  static_assert(flipped.side == Black);
  static_assert(flipped.isInternal());
  static_assert(flipped.isPV);
  static_assert(flipped.canNullMove);
  static_assert(!flipped.isSingularSearch);

  constexpr auto singular = meta.setSingularSearch(true);
  static_assert(singular.side == White);
  static_assert(singular.isInternal());
  static_assert(singular.isPV);
  static_assert(singular.canNullMove);
  static_assert(singular.isSingularSearch);

  constexpr auto singularFlipped = singular.flip();
  static_assert(singularFlipped.side == Black);
  static_assert(singularFlipped.isSingularSearch);

  constexpr auto qMeta = singular.toQuiescence();
  static_assert(qMeta.side == White);
  static_assert(!qMeta.isInternal());
  static_assert(qMeta.isQuiescence());
  static_assert(!qMeta.isPV);
  static_assert(!qMeta.canNullMove);
  static_assert(!qMeta.isSingularSearch);

  constexpr auto noPV = singular.setPV(false);
  static_assert(!noPV.isPV);
  static_assert(noPV.canNullMove);
  static_assert(noPV.isSingularSearch);

  constexpr auto noNull = singular.setCanNullMove(false);
  static_assert(noNull.isPV);
  static_assert(!noNull.canNullMove);
  static_assert(noNull.isSingularSearch);

  SUCCEED();
}

TEST(SearchSingularExtension, DeepSearchExtendsObviousSingularMove) {
  Board board{
    searching::NegamaxSearchPolicy{
      evaluation::HandCraftEvaluationPolicy{}, testing_support::makeTestSearchConfig(), 80, 1u << 20
    },
    time_control::EqualPercentageTimeControlPolicy{0.05f}
  };
  board.setPosition(fen::kKiwipete);

  searching::SearchResult result{};
  board.search(8, std::nullopt, [&](const searching::SearchResult& r) { result = r; });
  EXPECT_TRUE(static_cast<bool>(result.move));
  EXPECT_GT(result.nodes, 100u);
}

TEST(StagedMovePicker, PreservesMoveCountAndIntegrityAcrossStages) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  BoardState state;
  state.setPosition(fen::kKiwipete);

  searching::HistoryHeuristics history = makeTestHistory();
  searching::StagedMovePicker picker(0, {}, {}, history);
  state.generateMoves<White>(picker.moves());
  ASSERT_GT(picker.moves().size(), 0);

  const MoveList originalMoves = picker.moves();

  MoveList pickedMoves;
  for (size_t i = 0; i < originalMoves.size(); ++i) {
    const auto [m, heuristicScore] = picker.pick<kMeta>(Move{}, state);
    ASSERT_TRUE(static_cast<bool>(m));
    pickedMoves.push(m);
  }

  EXPECT_EQ(pickedMoves.size(), originalMoves.size());

  for (const auto orig : originalMoves) {
    size_t count = 0;
    for (const auto picked : pickedMoves) {
      if (picked == orig) ++count;
    }
    EXPECT_EQ(count, 1) << "Move not found or duplicated";
  }
}

TEST(StagedMovePicker, YieldsTTMoveFirstWithCorrectSEE) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  BoardState state;
  state.setPosition(fen::kKiwipete);

  searching::HistoryHeuristics history = makeTestHistory();
  searching::StagedMovePicker picker(0, {}, {}, history);
  state.generateMoves<White>(picker.moves());

  Move ttMove{};
  for (const auto m : picker.moves()) {
    if (m.isCapture()) {
      ttMove = m;
      break;
    }
  }
  ASSERT_TRUE(static_cast<bool>(ttMove));

  const int32_t expectedSee = searching::StagedMovePicker::staticExchangeEvaluation<White>(state, ttMove);

  const auto [m, heuristicScore] = picker.pick<kMeta>(ttMove, state);
  EXPECT_EQ(m, ttMove);
  EXPECT_EQ(heuristicScore, expectedSee);
}

TEST(StagedMovePicker, CachesExactSEEForViolentMoves) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  BoardState state;
  state.setPosition(fen::kKiwipete);

  searching::HistoryHeuristics history = makeTestHistory();
  searching::StagedMovePicker picker(0, {}, {}, history);
  state.generateMoves<White>(picker.moves());
  const size_t totalMoves = picker.moves().size();

  for (size_t i = 0; i < totalMoves; ++i) {
    const auto [m, heuristicScore] = picker.pick<kMeta>(Move{}, state);
    if (m.isViolentMove()) {
      const int32_t directSee = searching::StagedMovePicker::staticExchangeEvaluation<White>(state, m);
      EXPECT_EQ(heuristicScore, directSee);
    } else {
      EXPECT_EQ(heuristicScore, history.getQuietScore<White>(m, {}, {}));
    }
  }
}

TEST(StagedMovePicker, StrictStageOrderMaintained) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  const std::vector<std::string_view> fens = {
    fen::kStartPosition,
    fen::kKiwipete,
    fen::kMirrorView,
    fen::kRookEndgame,
    fen::kTalkChessBug
  };

  searching::HistoryHeuristics history = makeTestHistory();

  for (const auto& fenStr : fens) {
    BoardState state;
    state.setPosition(fenStr);

    searching::StagedMovePicker picker(0, {}, {}, history);
    state.generateMoves<White>(picker.moves());
    const size_t totalMoves = picker.moves().size();
    if (totalMoves == 0) continue;

    int lastStage = 0; // 1: GoodViolent, 2: Quiet/Killer, 3: BadViolent
    for (size_t i = 0; i < totalMoves; ++i) {
      const auto [m, heuristicScore] = picker.pick<kMeta>(Move{}, state);
      ASSERT_TRUE(static_cast<bool>(m));

      int stage = 0;
      if (m.isViolentMove()) {
        const int32_t realSee = searching::StagedMovePicker::staticExchangeEvaluation<White>(state, m);
        const Piece promo = m.getPromotedPieceType();
        const bool isGood = (promo == Queen) || (promo == NoPiece && realSee >= 0);
        stage = isGood ? 1 : 3;
        EXPECT_EQ(heuristicScore, realSee) << "Violent move SEE mismatch for move " << i << " in FEN: " << fenStr;
      } else {
        stage = 2;
        EXPECT_EQ(heuristicScore, history.getQuietScore<White>(m, {}, {}));
      }

      if (stage == 3) {
        EXPECT_TRUE(picker.isBadViolentMove()) << "Bad violent move not reported as bad violent in FEN: " << fenStr;
      } else {
        EXPECT_FALSE(picker.isBadViolentMove()) << "Non-bad-violent move reported as bad violent in FEN: " << fenStr;
      }

      EXPECT_LE(lastStage, stage) << "Stage ordering inverted: stage " << stage << " after stage " << lastStage << " in FEN: " << fenStr;
      lastStage = stage;
    }
  }
}

TEST(StagedMovePicker, BadViolentAtEndOfListIsNotClassifiedAsQuiet) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  BoardState state;
  // Position where White Queen on d1 can capture on d7 with negative SEE, and White also has quiet moves
  state.setPosition(fen::kKiwipete);

  searching::HistoryHeuristics history = makeTestHistory();
  searching::StagedMovePicker picker(0, {}, {}, history);
  state.generateMoves<White>(picker.moves());

  MoveList& moves = picker.moves();
  // Find a quiet move and a bad capture (SEE < 0)
  std::optional<Move> quietMove;
  std::optional<Move> badCapture;

  for (const auto m : moves) {
    if (m.isViolentMove()) {
      if (searching::StagedMovePicker::staticExchangeEvaluation<White>(state, m) < 0) {
        badCapture = m;
      }
    } else if (!quietMove) {
      quietMove = m;
    }
  }

  ASSERT_TRUE(quietMove.has_value());
  ASSERT_TRUE(badCapture.has_value());

  // Set up picker with exactly [quietMove, badCapture]
  picker.moves().clear();
  picker.moves().push(*quietMove);
  picker.moves().push(*badCapture);

  // First pick must be the quiet move (since there are no good violent moves)
  const auto pick1 = picker.pick<kMeta>(Move{}, state);
  EXPECT_EQ(pick1.move, *quietMove);
  EXPECT_FALSE(picker.isBadViolentMove());

  // Second pick must be the bad capture!
  const auto pick2 = picker.pick<kMeta>(Move{}, state);
  EXPECT_EQ(pick2.move, *badCapture);
  EXPECT_TRUE(picker.isBadViolentMove()) << "BUG CONFIRMED: Bad capture at end was NOT flagged as bad violent move!";
  EXPECT_EQ(pick2.heuristicScore, searching::StagedMovePicker::staticExchangeEvaluation<White>(state, *badCapture))
    << "BUG CONFIRMED: Bad capture at end did NOT receive cached SEE!";
}

TEST(StagedMovePicker, RePickRestoresStageAndPointersWithoutLosingMoves) {
  constexpr searching::NodeMeta kMeta{White, searching::NodeMeta::NodeType::Internal, true, false, false};
  BoardState state;
  state.setPosition(fen::kKiwipete);

  searching::HistoryHeuristics history = makeTestHistory();
  searching::StagedMovePicker picker(0, {}, {}, history);
  state.generateMoves<White>(picker.moves());
  const size_t totalMoves = picker.moves().size();
  ASSERT_GT(totalMoves, 0);

  MoveList firstPass;
  for (size_t i = 0; i < totalMoves; ++i) {
    const auto [m, heuristicScore] = picker.pick<kMeta>(Move{}, state);
    firstPass.push(m);
  }
  EXPECT_EQ(firstPass.size(), totalMoves);

  // Call rePick() and pick again.
  picker.rePick();

  MoveList secondPass;
  for (size_t i = 0; i < totalMoves; ++i) {
    const auto [m, heuristicScore] = picker.pick<kMeta>(Move{}, state);
    secondPass.push(m);
  }
  EXPECT_EQ(secondPass.size(), totalMoves);
  for (const auto orig : firstPass) {
    size_t count = 0;
    for (const auto picked : secondPass) {
      if (picked == orig) ++count;
    }
    EXPECT_EQ(count, 1) << "Move not found or duplicated after rePick: " << notation::moveToString(orig);
  }
}

TEST(SearchBenchmark, DISABLED_CompareLmrAndHistoryConfigs) {
  struct BenchmarkConfig {
    std::string name;
    bb::searching::NegamaxSearchConfig config;
  };

  const std::vector<BenchmarkConfig> configs = {
    {"Baseline (Fut=100/d3, SEE=-100/d3)", bb::searching::NegamaxSearchConfig{}}
  };

  struct PositionSpec {
    std::string name;
    std::string_view fen;
    int depth;
  };

  const std::vector<PositionSpec> positions = {
    {"Startpos20", fen::kStartPosition, 20},
    {"Kiwipete16", fen::kKiwipete, 16},
    {"RookEndgame20", fen::kRookEndgame, 20}
  };

  std::cout << "\n==================================== PRUNING TUNING SCREENING BENCHMARK ====================================\n";
  std::cout << std::format("{:<45} | {:<10} | {:<10} | {:<10} | {:<12} | {:<8}\n",
                           "Configuration", "Start16", "Kiwi13", "Endgame16", "TotalNodes", "Rel %");
  std::cout << "--------------------------------------------------------------------------------------------------------------\n" << std::flush;

  uint64_t baselineTotalNodes = 0;

  for (size_t configIndex = 0; configIndex < configs.size(); ++configIndex) {
    const auto& [name, config] = configs[configIndex];
    std::cout << "\nRunning: " << name << " ...\n" << std::flush;
    uint64_t configTotalNodes = 0;
    std::vector<uint64_t> posNodes;
    std::vector<std::string> bestMoves;
    std::vector<int32_t> posScores;
    std::vector<double> elapsedTimesMs;

    for (const auto& pos : positions) {
      bb::Board board{
        bb::searching::NegamaxSearchPolicy{
          bb::evaluation::NNUEEvaluationPolicy{testWeightsPath()},
          config,
          60,
          1u << 22
        },
        bb::time_control::EqualPercentageTimeControlPolicy{0.05f}
      };

      board.setPosition(pos.fen);
      const auto start = std::chrono::high_resolution_clock::now();
      bb::searching::SearchResult result{};
      board.search(pos.depth, std::nullopt, [&](const bb::searching::SearchResult& r) { result = r; });
      const auto end = std::chrono::high_resolution_clock::now();
      const double ms = std::chrono::duration<double, std::milli>(end - start).count();

      posNodes.push_back(result.nodes);
      configTotalNodes += result.nodes;
      bestMoves.push_back(result.move ? notation::moveToString(result.move) : "none");
      posScores.push_back(result.score);
      elapsedTimesMs.push_back(ms);
      std::cout << "  -> " << pos.name << ": " << result.nodes << " nodes, "
                << (result.move ? notation::moveToString(result.move) : "none")
                << " (" << (result.score >= 0 ? "+" : "") << result.score << "), "
                << (ms / 1000.0) << "s\n" << std::flush;
    }

    if (configIndex == 0) {
      baselineTotalNodes = configTotalNodes;
    }

    const double relPercent = baselineTotalNodes > 0
      ? (100.0 * static_cast<double>(configTotalNodes) / static_cast<double>(baselineTotalNodes))
      : 100.0;

    std::cout << std::format("{:<45} | {:<10} | {:<10} | {:<10} | {:<12} | {:>6.2f}%\n",
                             name, posNodes[0], posNodes[1], posNodes[2], configTotalNodes, relPercent);
    std::cout << std::format("   summary: [Start16: {} ({:+d}, {:.1f}s), Kiwi13: {} ({:+d}, {:.1f}s), End16: {} ({:+d}, {:.1f}s)]\n",
                             bestMoves[0], posScores[0], elapsedTimesMs[0] / 1000.0,
                             bestMoves[1], posScores[1], elapsedTimesMs[1] / 1000.0,
                             bestMoves[2], posScores[2], elapsedTimesMs[2] / 1000.0) << std::flush;
  }
  std::cout << "==============================================================================================================\n\n" << std::flush;
}

TEST(AspirationWindow, ExpandsOnCheckmateFailHighAndFailLow) {
  // Failing high with a checkmate score must expand beta to kCheckmateWinScore instead of accepting a lower bound.
  searching::AspirationWindow winWindow(5, 500, 89, 5);
  ASSERT_LT(winWindow.beta(), evaluation::kCheckmateWinScore);
  const int32_t mateIn3 = evaluation::kCheckmateWinScore - 5;
  EXPECT_TRUE(winWindow.expand(mateIn3));
  EXPECT_EQ(winWindow.beta(), evaluation::kCheckmateWinScore);
  EXPECT_FALSE(winWindow.expand(mateIn3));
  // Guard against infinite loop if score reaches the hard upper bound.
  EXPECT_FALSE(winWindow.expand(evaluation::kCheckmateWinScore));

  // Failing low with a checkmate score must expand alpha to kCheckmateLossScore.
  searching::AspirationWindow lossWindow(5, -500, 89, 5);
  ASSERT_GT(lossWindow.alpha(), evaluation::kCheckmateLossScore);
  const int32_t matedIn3 = evaluation::kCheckmateLossScore + 5;
  EXPECT_TRUE(lossWindow.expand(matedIn3));
  EXPECT_EQ(lossWindow.alpha(), evaluation::kCheckmateLossScore);
  EXPECT_FALSE(lossWindow.expand(matedIn3));
  // Guard against infinite loop if score reaches the hard lower bound.
  EXPECT_FALSE(lossWindow.expand(evaluation::kCheckmateLossScore));
}
