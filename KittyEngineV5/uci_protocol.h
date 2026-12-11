#pragma once
#include "boardstate.h"
#include "evaluation_policy.h"
#include "notation.h"
#include "perft_driver.h"
#include "position_fens.h"
#include "time_control_policy.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <format>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace bb::uci {
  template <typename BoardT>
  class UciProtocol {
    static constexpr auto kSearchFlushInterval = std::chrono::seconds{1};

    BoardT& board_;
    std::istream& uciInput_;
    std::ostream& uciOutput_;
    std::ostream& humanOutput_;
    std::string printBuffer_;
    std::string uciBuffer_;
    std::string lastFrame_;
    bool enableUi_ = true;
    bool running_ = false;

    static void appendMove(std::string& out, Move move) noexcept {
      const Square from = move.from();
      const Square to = move.to();
      out.push_back(static_cast<char>('a' + getSquareFile(from)));
      out.push_back(static_cast<char>('8' - getSquareRank(from)));
      out.push_back(static_cast<char>('a' + getSquareFile(to)));
      out.push_back(static_cast<char>('8' - getSquareRank(to)));
      if (const Piece promo = move.getPromotedPieceType(); promo != NoPiece) {
        out.push_back(notation::pieceToAscii(Black, promo));
      }
    }

    static std::vector<std::string_view> splitTokens(std::string_view line) {
      constexpr std::string_view kWhitespace = " \t\r\n\f\v";
      std::vector<std::string_view> words;
      for (size_t pos = line.find_first_not_of(kWhitespace); pos != std::string_view::npos; ) {
        const size_t end = line.find_first_of(kWhitespace, pos);
        words.push_back(line.substr(pos, end - pos));
        pos = (end == std::string_view::npos) ? end : line.find_first_not_of(kWhitespace, end);
      }
      return words;
    }

    template <typename T>
    static T parseNonNegative(std::string_view text, const char* errorMessage) {
      T value{};
      const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
      if (error != std::errc{} || end != text.data() + text.size() || value < 0) {
        throw std::invalid_argument(errorMessage);
      }
      return value;
    }

    void writeUci(std::string_view text, bool flush = true) {
      uciOutput_.write(text.data(), static_cast<std::streamsize>(text.size()));
      if (flush) {
        uciOutput_.flush();
      }
    }

    void reportProtocolError(std::string_view message) {
      uciBuffer_.assign("info string error: ");
      for (const char ch : message) {
        uciBuffer_.push_back((ch == '\r' || ch == '\n') ? ' ' : ch);
      }
      uciBuffer_.push_back('\n');
      writeUci(uciBuffer_);
    }

    void render(bool force = false) {
      if (!force && !enableUi_) {
        return;
      }
      const BoardState& state = board_.getState();
      printBuffer_.clear();
      for (Square rank = 0; rank < kBoardLenSize; ++rank) {
        printBuffer_ += "  -------------------------------\n ";
        for (Square file = 0; file < kBoardLenSize; ++file) {
          const auto occupant = state.getPieceAt(rankFileToSquare(rank, file));
          const char symbol = occupant.piece != NoPiece
            ? notation::pieceToAsciiVisual(occupant.side, occupant.piece)
            : ' ';
          printBuffer_ += "| ";
          printBuffer_ += symbol;
          printBuffer_ += ' ';
        }
        printBuffer_ += "| ";
        printBuffer_ += static_cast<char>('8' - rank);
        printBuffer_ += '\n';
      }
      printBuffer_ += "  -------------------------------\n   a   b   c   d   e   f   g   h\n";
      std::format_to(std::back_inserter(printBuffer_),
                     "Side to move: {}\nCastling: {}\nEn passant: {}\nHalfmove clock: {}\nFullmove number: {}\nFEN: {}\n",
                     notation::sideToString(state.getSide()),
                     notation::castleToString(state.getCastlingRights()),
                     notation::squareToString(state.getEnpassantSquare()),
                     state.getHalfmove(), state.getFullmove(),
                     notation::boardToFen(state));

      if (!force && printBuffer_ == lastFrame_) {
        return;
      }

      humanOutput_.write(printBuffer_.data(), static_cast<std::streamsize>(printBuffer_.size()));
      humanOutput_.flush();
      if (humanOutput_) {
        lastFrame_ = printBuffer_;
      }
    }

    void handlePosition(std::span<const std::string_view> args) {
      if (args.empty()) {
        throw std::invalid_argument("position needs startpos, kiwipete, or fen");
      }

      std::string fenStorage;
      std::string_view fen;
      size_t next = 1;
      if (args[0] == "startpos") {
        fen = fen::kStartPosition;
      } else if (args[0] == "kiwipete") {
        fen = fen::kKiwipete;
      } else if (args[0] == "fen") {
        if (args.size() < 7) {
          throw std::invalid_argument("position fen needs six FEN fields");
        }
        fenStorage = std::format("{} {} {} {} {} {}", args[1], args[2], args[3], args[4], args[5], args[6]);
        fen = fenStorage;
        next = 7;
      } else {
        throw std::invalid_argument("position needs startpos, kiwipete, or fen");
      }

      if (next < args.size()) {
        if (args[next] != "moves") {
          throw std::invalid_argument("expected moves after position");
        }
        ++next;
      }
      board_.setPosition(fen, args.subspan(next));
      render();
    }

    static std::pair<int, std::optional<time_control::TimeControl>> parseGoArgs(std::span<const std::string_view> args) {
      std::optional<int> depth;
      std::optional<int64_t> whiteTime, blackTime, whiteInc, blackInc, moveTime, movesToGo;

      for (size_t i = 0; i < args.size(); i += 2) {
        if (i + 1 == args.size()) {
          throw std::invalid_argument("go option needs a value");
        }
        const std::string_view option = args[i];
        const int64_t parsed = parseNonNegative<int64_t>(args[i + 1], "go option needs a nonnegative integer");
        if (option == "depth") {
          if (depth || parsed == 0 || parsed > std::numeric_limits<int>::max()) {
            throw std::invalid_argument("go depth needs a positive integer");
          }
          depth = static_cast<int>(parsed);
          continue;
        }
        std::optional<int64_t>* target = nullptr;
        if (option == "wtime") target = &whiteTime;
        else if (option == "btime") target = &blackTime;
        else if (option == "winc") target = &whiteInc;
        else if (option == "binc") target = &blackInc;
        else if (option == "movetime") target = &moveTime;
        else if (option == "movestogo") target = &movesToGo;
        else throw std::invalid_argument("unsupported go option");

        if (*target) {
          throw std::invalid_argument("duplicate go option");
        }
        *target = parsed;
      }

      const bool hasClock = whiteTime || blackTime;
      if (hasClock != (whiteTime && blackTime) || (!hasClock && (whiteInc || blackInc))) {
        throw std::invalid_argument("go time control needs wtime and btime");
      }
      if (!depth && !hasClock && !moveTime) {
        throw std::invalid_argument("go depth or time control is required");
      }

      std::optional<time_control::TimeControl> timeControl;
      if (hasClock || moveTime) {
        if (movesToGo && *movesToGo > std::numeric_limits<int>::max()) {
          throw std::invalid_argument("go movestogo is too large");
        }
        timeControl.emplace();
        if (hasClock) {
          timeControl->wtime = std::chrono::milliseconds{*whiteTime};
          timeControl->btime = std::chrono::milliseconds{*blackTime};
        }
        if (whiteInc) timeControl->winc = std::chrono::milliseconds{*whiteInc};
        if (blackInc) timeControl->binc = std::chrono::milliseconds{*blackInc};
        if (moveTime) timeControl->moveTime = std::chrono::milliseconds{*moveTime};
        if (movesToGo) timeControl->movesToGo = static_cast<int>(*movesToGo);
      }

      const int searchDepth = std::min(depth.value_or(searching::kMaxDepthHardCutoff), searching::kMaxDepthHardCutoff);
      return { searchDepth, timeControl };
    }

    void emitSearchInfo(int depth, const searching::SearchResult& result,
                        uint64_t totalNodes, uint64_t totalProbes, uint64_t totalHits,
                        std::chrono::steady_clock::duration elapsed) {
      const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
      const uint64_t nps = static_cast<uint64_t>(totalNodes / std::max(std::chrono::duration<double>(elapsed).count(), 0.001));
      const uint64_t hashfull = totalProbes > 0 ? std::clamp((totalHits * 1000) / totalProbes, 0ULL, 1000ULL) : 0;

      constexpr int64_t mateScore = evaluation::kCheckmateWinScore;
      constexpr int64_t mateWindow = 100;
      const int64_t score = result.score;
      const int64_t magnitude = std::abs(score);
      const bool isMate = magnitude >= mateScore - mateWindow && magnitude <= mateScore;

      uciBuffer_.clear();
      if (isMate) {
        const int64_t movesToMate = (mateScore - magnitude + 1) / 2;
        std::format_to(std::back_inserter(uciBuffer_),
                       "info depth {} seldepth {} score mate {} time {} nodes {} nps {} hashfull {}",
                       depth, std::max(depth, result.plyReached), score < 0 ? -movesToMate : movesToMate, elapsedMs, totalNodes, nps, hashfull);
      } else {
        std::format_to(std::back_inserter(uciBuffer_),
                       "info depth {} seldepth {} score cp {} time {} nodes {} nps {} hashfull {}",
                       depth, std::max(depth, result.plyReached), score, elapsedMs, totalNodes, nps, hashfull);
      }
      if (!result.pvLine.empty()) {
        uciBuffer_ += " pv";
        for (const Move& move : result.pvLine) {
          uciBuffer_.push_back(' ');
          appendMove(uciBuffer_, move);
        }
      }
      uciBuffer_.push_back('\n');
    }

    void handleGo(std::span<const std::string_view> args) {
      const auto [searchDepth, timeControl] = parseGoArgs(args);

      int completedDepth = 0;
      uint64_t totalNodes = 0, totalProbes = 0, totalHits = 0;
      const auto searchStart = std::chrono::steady_clock::now();
      auto lastFlushTime = searchStart;
      searching::SearchResult lastResult{};

      board_.search(searchDepth, timeControl, [&](const auto& result) {
        lastResult = result;
        ++completedDepth;
        totalNodes += result.nodes;
        totalProbes += result.probes;
        totalHits += result.hits;

        const auto now = std::chrono::steady_clock::now();
        emitSearchInfo(completedDepth, result, totalNodes, totalProbes, totalHits, now - searchStart);
        const bool shouldFlush = (now - lastFlushTime >= kSearchFlushInterval);
        writeUci(uciBuffer_, shouldFlush);
        if (shouldFlush) {
          lastFlushTime = now;
        }
      });

      uciBuffer_.assign("bestmove ");
      if (lastResult.move) {
        appendMove(uciBuffer_, lastResult.move);
      } else {
        uciBuffer_ += "0000";
      }
      uciBuffer_.push_back('\n');
      writeUci(uciBuffer_);
    }

    void handlePerft(std::span<const std::string_view> args) {
      if ((args.size() != 2 && args.size() != 3) || args[0] != "depth" ||
          (args.size() == 3 && args[2] != "detail")) {
        throw std::invalid_argument("perft requires depth N [detail]");
      }
      const uint32_t depth = parseNonNegative<uint32_t>(args[1], "perft requires a nonnegative integer depth");
      if (args.size() == 3) {
        constexpr perft::Config config{false, false, true};
        perft::runPerft<config>(board_.getState(), depth, uciOutput_);
      } else {
        constexpr perft::Config config{false, true, false};
        perft::runPerft<config>(board_.getState(), depth, uciOutput_);
      }
    }

    void send(std::string_view line) {
      const std::vector<std::string_view> words = splitTokens(line);
      if (words.empty()) {
        return;
      }

      const std::string_view command = words.front();
      const std::span<const std::string_view> args{words.begin() + 1, words.end()};
      if (command == "uci") {
        writeUci("id name KittyEngineV5\nid author UnboxTheCat\nuciok\n");
      } else if (command == "isready") {
        writeUci("readyok\n");
      } else if (command == "ucinewgame") {
        board_.newGame();
        render();
      } else if (command == "position") {
        handlePosition(args);
      } else if (command == "go") {
        handleGo(args);
      } else if (command == "perft") {
        handlePerft(args);
      } else if (command == "play") {
        if (args.size() != 1) {
          throw std::invalid_argument("play requires one move");
        }
        board_.playMove(args[0]);
        render();
      } else if (command == "board") {
        if (!args.empty()) {
          throw std::invalid_argument("board takes no arguments");
        }
        render(true);
      } else if (command == "quit") {
        running_ = false;
      }
      // Unknown commands are ignored as required by UCI.
    }

  public:
    UciProtocol(BoardT& board, std::istream& uciInput = std::cin, std::ostream& uciOutput = std::cout,
                std::ostream& humanOutput = std::cerr, bool enableUi = true)
      : board_(board), uciInput_(uciInput), uciOutput_(uciOutput),
        humanOutput_(humanOutput), enableUi_(enableUi) {
      uciInput_.tie(&uciOutput_);
      uciBuffer_.reserve(1024);
      if (enableUi_) {
        printBuffer_.reserve(1024);
      }
    }

    void run() {
      humanOutput_ << std::format("KittyEngineV5 meow meow meow~.\nBuild Version: {} - {}\n", __DATE__, __TIME__);
      render();

      running_ = true;
      for (std::string line; running_ && std::getline(uciInput_, line); ) {
        try {
          send(line);
        } catch (const std::exception& error) {
          reportProtocolError(error.what());
        }
        uciOutput_.flush();
      }
    }
  };

  template <typename BoardT>
  UciProtocol(BoardT&, std::istream& = std::cin, std::ostream& = std::cout, std::ostream& = std::cerr, bool = true) -> UciProtocol<BoardT>;
}
