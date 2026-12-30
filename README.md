<div align="center">

# KittyEngineV5

A high-performance C++ bitboard chess engine built with compile-time template metaprogramming optimizations.

<p>
  <a href="https://lichess.org/@/KittyEngineV5"><img src="https://img.shields.io/badge/Lichess-KittyEngineV5-black?logo=lichess&logoColor=white" alt="Lichess Bot" /></a>
  <a href="https://lichess.org/@/KittyEngineV5"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FKittyEngineV5&query=%24.perfs.bullet.rating&label=Bullet&logo=lichess&logoColor=white&color=369" alt="Bullet Rating" /></a>
  <a href="https://lichess.org/@/KittyEngineV5"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FKittyEngineV5&query=%24.perfs.blitz.rating&label=Blitz&logo=lichess&logoColor=white&color=369" alt="Blitz Rating" /></a>
  <a href="https://lichess.org/@/KittyEngineV5"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FKittyEngineV5&query=%24.perfs.rapid.rating&label=Rapid&logo=lichess&logoColor=white&color=369" alt="Rapid Rating" /></a>
  <a href="https://lichess.org/@/KittyEngineV5"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Flichess.org%2Fapi%2Fuser%2FKittyEngineV5&query=%24.perfs.classical.rating&label=Classical&logo=lichess&logoColor=white&color=369" alt="Classical Rating" /></a>
</p>

</div>

## Authorship
- Coded and debugged with the assistance of AI.
- Trained with jw1912/bullet.
- Dataset from Hugging Face (Stockfish + LC0).

## CLI Usage

```text
Usage: KittyEngine [options]

Options:
  --type <hce|nnue|noop>                Evaluation policy: hce, nnue (default), noop
  --mode <bullet|blitz|rapid|classical> TT size: bullet=64MB, blitz=256MB, rapid=1GB (default), classical=2GB
  --search_config <path>                Search configuration YAML file (default: search_config.yaml)
  --ui                                  Enable ASCII board rendering on stderr
  --help, -h                            Print CLI help and exit
```

## Features & Optimizations

### Board & Move Generation
- 64-bit bitboard representation.
- Plain magic bitboards for sliding piece attacks.
- Compile-time node specialization via template metaprogramming.
- Templated legal move generation.
- Incremental Zobrist hashing and evaluation updates.

### Transposition Table
- Two-tier clustered replacement with depth preference, aging, and PV protection.
- Caches best move, score, bound type, depth, static eval, and check status.

### Search (`NegamaxSearchPolicy`)
- Principal Variation Search (PVS) with iterative deepening.
- Aspiration windows.
- In-check, singular, double, and negative extensions.
- In-place triangular PV table.
- Repetition and 50-move draw detection.
- 50-move evaluation scaling.
- In-place staged move picker with lazy move generation (tries TT move first).
- Static Exchange Evaluation (SEE).
- Fast check detection.
- History heuristics:
  - Butterfly quiet history with gravity aging
  - 1-ply continuation / refutation history
  - 2-ply followup history
  - Piece-to-victim capture history
  - Pawn correction history
  - Killer moves (2 slots per ply)
  - Improving heuristic
- Pruning and reductions:
  - Mate distance pruning
  - Adaptive null-move pruning with verification search
  - ProbCut
  - Reverse futility pruning
  - Futility pruning
  - SEE pruning
  - Late move pruning (LMP)
  - Late move reductions (LMR) with history, improving, and PV/TT-PV adjustments
  - Internal iterative reduction (IIR)
  - Multi-cut pruning
  - Quiescence search
- Runtime YAML search configuration (`--search_config`).

#### Search Control Flow (`searchInternal` / `searchNode`)

```mermaid
flowchart TD
    Entry["Enter searchInternal()"] --> Draw{"Internal node and isDraw()?"}
    Draw -- "Yes" --> RetDraw["Return draw (0)"]
    Draw -- "No" --> MDP{"Mate distance pruning\nalpha >= beta?"}
    MDP -- "Yes" --> RetMDP["Return alpha"]
    MDP -- "No" --> Leaf{"Internal node and depth <= 0?"}
    Leaf -- "Yes" --> QSearch["Drop into quiescence search"]
    Leaf -- "No" --> TT{"probeTT() cutoff?"}
    TT -- "Yes" --> RetTT["Return cached TT score"]
    TT -- "No" --> IIR["Apply IIR if no TT move at depth >= 3"]

    IIR --> Eval["Enter searchNode(): static eval, pawn/TT correction, isImproving()"]
    Eval --> NodeType{"Internal or Quiescence?"}

    NodeType -- "Quiescence" --> StandPat{"Not in check and stand-pat >= beta?"}
    StandPat -- "Yes" --> RetStandPat["Return correctStaticScore"]
    StandPat -- "No" --> MoveGen

    NodeType -- "Internal" --> StaticGate{"Non-PV, not in check, not re-search?"}
    StaticGate -- "No" --> MoveGen
    StaticGate -- "Yes" --> RFP{"Reverse futility pruning\nin tryPreMovePruning()?"}
    RFP -- "Yes" --> RetRFP["storeTT() and return fail-soft score"]
    RFP -- "No" --> NMP{"tryNullMovePruning()?"}
    NMP -- "Yes" --> NMPSearch["Null move search (+ verification at high depth)"]
    NMPSearch --> NMPCut{"Verified score >= beta?"}
    NMPCut -- "Yes" --> RetNMP["Return score"]
    NMPCut -- "No" --> ProbCut
    NMP -- "No" --> ProbCut{"tryProbCut()?"}
    ProbCut -- "Yes" --> RetPC["storeTT() and return score"]
    ProbCut -- "No" --> MoveGen

    MoveGen["Try TT move first (defer generateMoves() until needed)"] --> Loop["Pick next move via StagedMovePicker"]

    Loop --> FwdPrune{"Forward pruning?\ncanPruneMove() (LMP / futility / SEE)\nor bad violent move in qsearch"}
    FwdPrune -- "Pruned" --> Loop
    FwdPrune -- "Keep" --> SingGate{"TT move eligible for\ntrySingularExtension()?"}

    SingGate -- "No" --> ExtNormal["extension = +1 if in check, else 0"]
    SingGate -- "Yes" --> SingSearch["Shallow excluded reSearch() of all other moves"]
    SingSearch --> SingRes{"Score < singularBeta?"}
    SingRes -- "Yes" --> DblExt{"Non-PV and far below margin?"}
    DblExt -- "Yes" --> Ext2["extension = +2"]
    DblExt -- "No" --> Ext1["extension = +1"]
    SingRes -- "No" --> MultiCut{"Non-PV and singularBeta >= beta?"}
    MultiCut -- "Yes" --> RetMC["Return singularBeta"]
    MultiCut -- "No" --> NegExt{"Non-PV and ttInfo.score >= beta?"}
    NegExt -- "Yes" --> ExtNeg["extension = -1"]
    NegExt -- "No" --> Ext0["extension = 0"]

    ExtNormal --> MakeMove
    Ext2 --> MakeMove
    Ext1 --> MakeMove
    ExtNeg --> MakeMove
    Ext0 --> MakeMove

    MakeMove["withMove() and searchPVS() (full window, LMR scout, or re-search)"] --> FailHigh{"Score >= beta?"}
    FailHigh -- "Yes" --> Cutoff["recordCutoff(), storeNode() as LowerBound, return score"]
    FailHigh -- "No" --> UpdateBest["Update bestEval and PV if score > bestEval"]
    UpdateBest --> MoreMoves{"More moves?"}
    MoreMoves -- "Yes" --> Loop
    MoreMoves -- "No" --> Finish["storeNode() as Exact or UpperBound and return bestEval"]
```

### Evaluation
- **NNUE**:
  - HalfKA architecture with SCReLU activations.
  - Incremental accumulator updates with deferred king refreshes.
  - SIMD matrix operations.
  - Trained on dataset generated by **LC0**.
  - Weights loaded from `weights.bin`.
- **Handcrafted Evaluation**:
  - Tapered evaluation.
  - Material values, piece-square tables, mobility, pawn structure, and king safety.

### Time Management
- `EqualPercentageTimeControlPolicy`: Dynamic move time allocation based on clock and increment.

## UCI Commands

| Command | Action |
| --- | --- |
| `uci` | Print engine identification and `uciok`. |
| `isready` | Reply with `readyok`. |
| `ucinewgame` | Reset search, TT, and evaluation state for a new game. |
| `position startpos [moves <move> ...]` | Set the starting position and play moves. |
| `position fen <FEN> [moves <move> ...]` | Set a custom FEN position and play moves. |
| `go depth <N>` | Search up to depth `N`. |
| `go movetime <ms>` | Search with a fixed time budget. |
| `go wtime <ms> btime <ms> [winc <ms>] [binc <ms>] [movestogo <N>]` | Search with clock times and increments. |
| `quit` | Exit the engine. |
| `play <move>` | Play a move directly on the board (terminal extension). |
| `board` | Print the current ASCII board (terminal extension). |
| `perft depth <N> [detail]` | Run perft move path enumeration test. |

## Perft Benchmarks
AMD Ryzen 7 4800H, 2.90 GHz  
DDR4, 3200MT/s, L1 cache: 512 KB, L2 cache: 4.0 MB, L3 cache: 8.0 MB  

### Normalized Move Generation
#### Initial Position
FEN: `rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1`

depth 1, nodes 20, time 0 ms, speed 20 knps  
depth 2, nodes 400, time 0 ms, speed 400 knps  
depth 3, nodes 8902, time 0 ms, speed 8902 knps  
depth 4, nodes 197281, time 0 ms, speed 197281 knps  
depth 5, nodes 4865609, time 15 ms, speed 324373 knps  
depth 6, nodes 119060324, time 394 ms, speed 302183 knps  
depth 7, nodes 3195901860, time 10117 ms, speed 315894 knps  

#### Kiwipete
FEN: `r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1`

depth 1, nodes 48, time 0 ms, speed 48 knps  
depth 2, nodes 2039, time 0 ms, speed 2039 knps  
depth 3, nodes 97862, time 0 ms, speed 97862 knps  
depth 4, nodes 4085603, time 10 ms, speed 408560 knps  
depth 5, nodes 193690690, time 475 ms, speed 407769 knps  
depth 6, nodes 8031647685, time 21556 ms, speed 372594 knps  

#### Rook Endgame
FEN: `8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1`

depth 1, nodes 14, time 0 ms, speed 14 knps  
depth 2, nodes 191, time 0 ms, speed 191 knps  
depth 3, nodes 2812, time 0 ms, speed 2812 knps  
depth 4, nodes 43238, time 0 ms, speed 43238 knps  
depth 5, nodes 674624, time 2 ms, speed 337312 knps  
depth 6, nodes 11030083, time 40 ms, speed 275752 knps  
depth 7, nodes 178633661, time 652 ms, speed 273978 knps  

## Credits
- [Code Monkey King](https://www.youtube.com/channel/UClA-jNuyJKqN-xCm7KPG_XA) and [Chess Programming](https://www.youtube.com/channel/UCB9-prLkPwgvlKKqDgXhsMQ).
- [David Miller](http://www.millermattson.com/dave/)
- [Chess Programming Wiki](https://chessprogramming.org/)
- [slama.dev](https://slama.dev/)
- [BongaClang](https://www.borisvanderkruk.me/work/bongaclang)
- [Chessmate - Next Best Move Analyser](https://chessmate.cloud/guides/)
- [Introduction | Stockfish Docs](https://official-stockfish.github.io/docs/stockfish-wiki/Home.html)
