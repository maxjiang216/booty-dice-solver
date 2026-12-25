/**
 * Booty Dice Solution Verifier
 *
 * Refines a solved V-table (float32, from ./solver or ./solver_misere) in
 * double precision, proves an error bound on the refined values, and then
 * certifies every keep decision: at every state and every roll seen after the
 * 1st or 2nd throw, the best keep must beat the runner-up by more than twice
 * the error bound. It also audits the decisions implied by the input table.
 *
 * Error bound: every final roll containing a Walk the Plank die changes lives
 * (W<3 hurts the roller, W>=3 is Mutiny, Curse hits the opponent), so it leaves
 * the current layer. Under any strategy each die ends on W with probability at
 * least (1/6)^3, so a turn stays in the layer with probability at most
 * RHO = (215/216)^6. For a layer with Bellman residual r = max|T(V) - V| and
 * lower layers already accurate to E_low, |V - V*| <= E_low + r / (1 - RHO).
 *
 * Usage: ./verify booty_dice_optimal.bin [--misere] [--save-f64 refined.bin]
 *   --save-f64 writes the refined values as a version-2 (float64) table that
 *   records the variant and the proven error bound; ./cli reads it.
 *
 * This file deliberately shares no code with the solvers.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <immintrin.h>
#include <omp.h>

// -------------------------------------------------------------------------
// CONSTANTS
// -------------------------------------------------------------------------

static constexpr int MAX_SHIELDS = 30;  // total in supply
static constexpr int NUM_FACES   = 6;
static constexpr int NUM_DICE    = 6;

static constexpr int DIM_L  = 10;               // lives 1..10, stored as 0..9
static constexpr int DIM_D  = 25;               // doubloons 0..24; reaching 25 ends the game
static constexpr int DIM_S  = MAX_SHIELDS + 1;  // shields 0..30
static constexpr int DIM_DD = DIM_D * DIM_D;    // doubloon pairs

static constexpr double REFINE_THRESH  = 1e-12;  // target Bellman residual
static constexpr int    MAX_ITERATIONS = 300;
static constexpr double RHO = 0.97262363;         // >= (215/216)^6, see header
static constexpr double FP_SLACK = 1e-13;         // allowance for double rounding

// Dice faces: Doubloon, X Marks the Spot, Jolly Roger, Cutlass, Walk the Plank, Shield
enum { F_D, F_X, F_J, F_C, F_W, F_S };

static constexpr int NUM_COMBOS = 462;  // full 6-dice rolls
static constexpr int NUM_KEEPS  = 924;  // multisets of 0..6 dice

static bool misere = false;

// -------------------------------------------------------------------------
// SIMD TYPES
// -------------------------------------------------------------------------

static constexpr int LANES = 4;  // AVX2: 4 x 64 bits
typedef double    vd __attribute__((vector_size(8 * LANES)));
typedef long long vl __attribute__((vector_size(8 * LANES)));
typedef unsigned long long vu __attribute__((vector_size(8 * LANES)));

static inline vd vmax(vd a, vd b) { return (vd)_mm256_max_pd((__m256d)a, (__m256d)b); }
static inline vd vmin(vd a, vd b) { return (vd)_mm256_min_pd((__m256d)a, (__m256d)b); }
template <class V>
static inline V select(vl mask, V yes, V no) {
    return (V)_mm256_blendv_pd((__m256d)no, (__m256d)yes, (__m256d)mask);
}
static inline int lane_bits(vl mask) { return _mm256_movemask_pd((__m256d)mask); }

// -------------------------------------------------------------------------
// TABLES
// -------------------------------------------------------------------------
//
// Layout: [l1][l2][d1][d2], then a triangle of rows s1 = 0..30, each holding
// s2 = 0..30-s1 followed by ROW_PAD copies of its last entry.
//
// A turn from (.., s1, s2) reads row s1' = s2 - absorbed at column
// s2' = min(s1 + shields rolled, 30 - s1'). The padding performs that min, so
// states with consecutive s1 read consecutive entries with plain vector loads.

static constexpr int ROW_PAD = NUM_DICE;
static constexpr int BLOCK   = DIM_S * (DIM_S + 1) / 2 + DIM_S * ROW_PAD;  // one doubloon pair
static constexpr int PAIR    = DIM_DD * BLOCK;                             // one lives pair

// Constant rows in front of the table stand for finished games. Vector loads
// may touch a few entries around a row; those lanes are always discarded.
static constexpr int ROW_WIN     = 16;   // the mover won the normal game
static constexpr int ROW_LOSS    = 80;   // the mover died
static constexpr int TABLE_START = 144;
static constexpr size_t TABLE_SIZE = TABLE_START + (size_t)DIM_L * DIM_L * PAIR + 64;

static int row_start[DIM_S];

static inline int cell(int d1, int d2, int s1, int s2) {
    return (d1 * DIM_D + d2) * BLOCK + row_start[s1] + s2;
}

template <class T>
class Table {
public:
    // win_entry / loss_entry: contents of the rows for finished games.
    void allocate(T win_entry, T loss_entry) {
        size_t bytes = (TABLE_SIZE * sizeof(T) + 63) & ~(size_t)63;
        data_.reset(static_cast<T*>(std::aligned_alloc(64, bytes)));
        if (!data_) throw std::bad_alloc();
        #pragma omp parallel for schedule(static)
        for (size_t i = 0; i < TABLE_SIZE; ++i) data_.get()[i] = T(0);
        std::fill_n(data_.get(), 64, win_entry);
        std::fill_n(data_.get() + ROW_LOSS - 16, 64, loss_entry);
    }
    bool     empty() const { return !data_; }
    T*       data()        { return data_.get(); }
    const T* data()  const { return data_.get(); }
    T*       pair(int l1, int l2)       { return data() + pair_offset(l1, l2); }
    const T* pair(int l1, int l2) const { return data() + pair_offset(l1, l2); }

    static size_t pair_offset(int l1, int l2) {
        return TABLE_START + (size_t)(l1 * DIM_L + l2) * PAIR;
    }

private:
    struct Free { void operator()(void* p) const { std::free(p); } };
    std::unique_ptr<T[], Free> data_;
};

// Refresh the padding copies of one doubloon block.
template <class T>
static void pad_rows(T* block) {
    for (int s1 = 0; s1 < DIM_S; ++s1) {
        T* end = block + row_start[s1] + DIM_S - s1;
        std::fill_n(end, ROW_PAD, end[-1]);
    }
}

// Value tables hold V(S), the win probability of the player to move at S. The
// player who just moved gets 1 - V, so the rows for finished games hold 1 - result.
template <class T>
static void allocate_values(Table<T>& t) {
    const T mover_won = misere ? T(0) : T(1);
    t.allocate(T(1) - mover_won, mover_won);
}

// -------------------------------------------------------------------------
// KEEP LATTICE
// -------------------------------------------------------------------------
//
// Keeps form a lattice under adding/removing one die. Rerolling dice one at a
// time gives keep_ev[K] = (1/6) Σ_f keep_ev[K + e_f], and the best keep within
// a roll d is a running max over K - e_f.

struct DiceCombo { int c[NUM_FACES]; };  // counts per face

static std::vector<DiceCombo> keeps;    // all multisets of 0..6 dice, lexicographic
static int keep_size[NUM_KEEPS];
static int combo_keep[NUM_COMBOS];      // keep index of each full roll
static double roll_prob[NUM_COMBOS];    // P(fresh roll of 6 dice == combo)
static int    roll_ways[NUM_COMBOS];    // the same, times 6^6

// Keeps are referred to by their byte offset in an array of vectors.
static_assert(NUM_KEEPS * sizeof(vd) <= 65536, "byte offsets must fit uint16_t");
template <class V>
static inline V& at(V* array, unsigned byte_ofs) {
    return *reinterpret_cast<V*>(reinterpret_cast<char*>(array) + byte_ofs);
}

struct AddStep { uint16_t keep, child[NUM_FACES]; };   // child[f] = keep + e_f
static std::vector<AddStep> add_steps;                 // sizes 5..0: children first
struct SubStep { uint16_t keep, parent[NUM_FACES]; };  // the existing keep - e_f
struct SubRun  { int begin, end, num_parents; };       // steps with equally many parents
static std::vector<SubStep> sub_steps;                 // sizes 1..6: parents first
static std::vector<SubRun>  sub_runs;

// A chain is the keeps that differ only in c_f, by increasing c_f. face_chains[f]
// holds the chains of at least two keeps, longest first. Taking running maxima along
// the chains of one face at a time merges two disjoint sets at each step (they differ
// in c_f), so the top two values stay exact without comparing ids.
struct Chain { int length; uint16_t keep[NUM_DICE + 1]; };  // keep indices
static std::vector<Chain> face_chains[NUM_FACES];
static std::vector<uint16_t> sub_keeps[NUM_COMBOS];  // every keep K ⊆ combo d

static void enumerate_keeps(int face, int budget, DiceCombo& cur) {
    if (face == NUM_FACES) { keeps.push_back(cur); return; }
    for (int k = 0; k <= budget; ++k) {
        cur.c[face] = k;
        enumerate_keeps(face + 1, budget - k, cur);
    }
    cur.c[face] = 0;
}

static void build_lattice() {
    DiceCombo tmp{};
    enumerate_keeps(0, NUM_DICE, tmp);
    if ((int)keeps.size() != NUM_KEEPS) throw std::logic_error("bad keep count");

    auto key = [](const DiceCombo& k) {
        int r = 0;
        for (int c : k.c) r = r * 7 + c;
        return r;
    };
    std::vector<int> index_of(7*7*7*7*7*7, -1);
    std::vector<int> by_size[NUM_DICE + 1];
    int nc = 0;
    static constexpr int fact[NUM_DICE + 1] = {1, 1, 2, 6, 24, 120, 720};
    for (int k = 0; k < NUM_KEEPS; ++k) {
        index_of[key(keeps[k])] = k;
        for (int c : keeps[k].c) keep_size[k] += c;
        by_size[keep_size[k]].push_back(k);
        if (keep_size[k] == NUM_DICE) {
            int ways = fact[NUM_DICE];
            for (int c : keeps[k].c) ways /= fact[c];
            roll_ways[nc] = ways;
            roll_prob[nc] = ways / 46656.0;
            combo_keep[nc++] = k;
        }
    }
    if (nc != NUM_COMBOS) throw std::logic_error("bad combo count");

    auto neighbour = [&](int k, int f, int delta) {
        DiceCombo t = keeps[k];
        t.c[f] += delta;
        return index_of[key(t)];
    };
    auto byte_ofs = [](int k) { return (uint16_t)(k * sizeof(vd)); };
    for (int sz = NUM_DICE - 1; sz >= 0; --sz)
        for (int k : by_size[sz]) {
            AddStep s{byte_ofs(k), {}};
            for (int f = 0; f < NUM_FACES; ++f) s.child[f] = byte_ofs(neighbour(k, f, +1));
            add_steps.push_back(s);
        }
    for (int sz = 1; sz <= NUM_DICE; ++sz)
        for (int np = 1; np <= NUM_FACES; ++np) {
            const int begin = (int)sub_steps.size();
            for (int k : by_size[sz]) {
                SubStep s{byte_ofs(k), {}};
                int n = 0;
                for (int f = 0; f < NUM_FACES; ++f)
                    if (keeps[k].c[f] > 0) s.parent[n++] = byte_ofs(neighbour(k, f, -1));
                if (n == np) sub_steps.push_back(s);
            }
            const int end = (int)sub_steps.size();
            if (end > begin) sub_runs.push_back({begin, end, np});
        }
    for (int f = 0; f < NUM_FACES; ++f) {
        for (int k = 0; k < NUM_KEEPS; ++k) {
            if (keeps[k].c[f] > 0 || keep_size[k] == NUM_DICE) continue;
            Chain ch{NUM_DICE - keep_size[k] + 1, {}};
            for (int n = 0; n < ch.length; ++n) ch.keep[n] = (uint16_t)neighbour(k, f, n);
            face_chains[f].push_back(ch);
        }
        std::stable_sort(face_chains[f].begin(), face_chains[f].end(),
                         [](const Chain& x, const Chain& y) { return x.length > y.length; });
    }
    for (int i = 0; i < NUM_COMBOS; ++i)
        for (int k = 0; k < NUM_KEEPS; ++k) {
            bool sub = true;
            for (int f = 0; f < NUM_FACES; ++f)
                sub &= keeps[k].c[f] <= keeps[combo_keep[i]].c[f];
            if (sub) sub_keeps[i].push_back((uint16_t)k);
        }
}

// -------------------------------------------------------------------------
// DICE RESOLUTION
// -------------------------------------------------------------------------
//
// Resolution order (see SOLVER_NOTES.md): Doubloon (win at >= 25), X Marks
// (X < 3), Jolly Roger, Cutlass (win if opponent dies), Walk the Plank (W < 3),
// Shield, Mutiny (W >= 3), Shipwreck (X >= 3). Blackbeard's Curse overrides
// everything; it is encoded as mutiny = 2 (opponent loses 2 lives) and
// ship = 5 (opponent gives up to 5 doubloons), which yields the same result.
//
// The successor's table position splits into a doubloon part and a lives/shields
// part. A win by either decides the game before the mover can die.

struct ComboEffect { int gold, xlose, steal, cut, plank, shield, mutiny, ship; };
static ComboEffect effects[NUM_COMBOS];

static constexpr int DOUBLOON_WIN = -1;
static int doubloon_ofs[DIM_DD][NUM_COMBOS];  // DOUBLOON_WIN, or offset within a lives pair

static void build_effects() {
    for (int i = 0; i < NUM_COMBOS; ++i) {
        const int* c = keeps[combo_keep[i]].c;
        ComboEffect& e = effects[i];
        if (c[F_D]==1 && c[F_X]==1 && c[F_J]==1 && c[F_C]==1 && c[F_W]==1 && c[F_S]==1) {
            e = {0, 0, 0, 0, 0, 0, 2, 5};
        } else {
            e.gold   = 2 * c[F_D];
            e.xlose  = c[F_X] < 3 ? 2 * c[F_X] : 0;
            e.steal  = 2 * c[F_J];
            e.cut    = c[F_C];
            e.plank  = c[F_W] < 3 ? c[F_W] : 0;
            e.shield = c[F_S];
            e.mutiny = c[F_W] >= 3 ? c[F_W] - 2 : 0;
            e.ship   = c[F_X] >= 3 ? c[F_X] : 0;
        }
        for (int d1 = 0; d1 < DIM_D; ++d1)
        for (int d2 = 0; d2 < DIM_D; ++d2) {
            int md = d1 + e.gold, od = d2;
            bool win = md >= DIM_D;
            md -= std::min(md, e.xlose);
            int st = std::min(od, e.steal);
            md += st;
            od -= st;
            win |= md >= DIM_D;
            od -= std::min(od, e.ship);
            doubloon_ofs[d1 * DIM_D + d2][i] = win ? DOUBLOON_WIN : (od * DIM_D + md) * BLOCK;
        }
    }
}

// Lives/shields part for one lives pair, by opponent shields s2.
struct LivesOffsets {
    int ofs [DIM_S][NUM_COMBOS];  // table offset for s1 = 0, or ROW_WIN / ROW_LOSS
    int last[DIM_S][NUM_COMBOS];  // offset of the last real (unpadded) entry of that row
    int mask[DIM_S][NUM_COMBOS];  // -1 to add the doubloon offset, 0 if the game ended

    LivesOffsets(int l1, int l2) {
        for (int s2 = 0; s2 < DIM_S; ++s2)
        for (int i = 0; i < NUM_COMBOS; ++i) {
            const ComboEffect& e = effects[i];
            int ab = std::min(s2, e.cut), os = s2 - ab;
            int ol = l2 + 1 - (e.cut - ab) - e.mutiny;
            int ml = l1 + 1 - e.plank;
            bool over = ol <= 0 || ml <= 0;
            mask[s2][i] = over ? 0 : -1;
            if (over) {
                ofs[s2][i] = last[s2][i] = ol <= 0 ? ROW_WIN : ROW_LOSS;
            } else {
                int row = (int)Table<double>::pair_offset(ol - 1, ml - 1) + row_start[os];
                ofs[s2][i]  = row + e.shield;
                last[s2][i] = row + MAX_SHIELDS - os;
            }
        }
    }
};

// Successor offsets for one doubloon pair: lives and doubloon parts combined.
struct BlockOffsets {
    alignas(64) int ofs [DIM_S][NUM_COMBOS];
    alignas(64) int last[DIM_S][NUM_COMBOS];

    void build(int dd, const LivesOffsets& lives) {
        const int* d = doubloon_ofs[dd];
        for (int s2 = 0; s2 < DIM_S; ++s2)
            for (int i = 0; i < NUM_COMBOS; ++i) {
                int add = d[i] & lives.mask[s2][i];
                ofs[s2][i]  = d[i] == DOUBLOON_WIN ? ROW_WIN : lives.ofs[s2][i] + add;
                last[s2][i] = d[i] == DOUBLOON_WIN ? ROW_WIN : lives.last[s2][i] + add;
            }
    }
};

// -------------------------------------------------------------------------
// BATCHING
// -------------------------------------------------------------------------
//
// For fixed s2, the valid s1 values form a run of length 31-s2. Each run is cut
// into full vectors, and the leftovers of runs with lengths n and 32-n complete
// each other, so every lane of every batch is a distinct valid state.

struct Batch {
    int split;       // lanes < split belong to run a, the rest to run b
    int s2a, s1a;    // lane l < split:  s1 = s1a + l
    int s2b, s1b;    // lane l >= split: s1 = s1b + l
    vl  mask_b;
    int cell[LANES]; // position of each lane's state within its doubloon block
};
static constexpr int NUM_BATCHES = DIM_S * (DIM_S + 1) / 2 / LANES;
static std::vector<Batch> batches;

static void build_batches() {
    auto add = [](int split, int s2a, int s1a, int s2b, int s1b) {
        Batch b{split, s2a, s1a, s2b, s1b, {}, {}};
        for (int l = 0; l < LANES; ++l) {
            bool a = l < split;
            b.mask_b[l] = a ? 0 : -1;
            b.cell[l] = row_start[(a ? s1a : s1b) + l] + (a ? s2a : s2b);
        }
        batches.push_back(b);
    };
    auto add_full = [&](int s2) {
        for (int s1 = 0; s1 + LANES <= DIM_S - s2; s1 += LANES) add(LANES, s2, s1, s2, s1);
    };
    for (int s2 = 0; s2 <= 15; ++s2) {
        int len = DIM_S - s2, partner_len = 32 - len, partner_s2 = DIM_S - partner_len;
        add_full(s2);
        if (partner_s2 == s2) continue;  // length 16: no leftovers
        add_full(partner_s2);
        int rest = len % LANES;
        if (rest) add(rest, s2, len - rest, partner_s2, partner_len / LANES * LANES - rest);
    }

    std::vector<int> seen(BLOCK, 0);
    for (const Batch& b : batches) for (int c : b.cell) seen[c]++;
    for (int s1 = 0; s1 < DIM_S; ++s1)
        for (int s2 = 0; s2 < DIM_S - s1; ++s2)
            if (seen[row_start[s1] + s2] != 1) throw std::logic_error("bad batch cover");
    if ((int)batches.size() != NUM_BATCHES) throw std::logic_error("bad batch count");
}

static inline vd load4(const double* p) { return (vd)_mm256_loadu_pd(p); }
static inline vd load4(const float* p)  { return (vd)_mm256_cvtps_pd(_mm_loadu_ps(p)); }

// Calls f(i, entries) with the table entries of the successors after final roll i.
template <class T, class F>
static inline void for_successors(const Batch& b, const BlockOffsets& bo, const T* table, F f) {
    const int* oa = bo.ofs[b.s2a];
    const T*   ta = table + b.s1a;
    if (b.split == LANES) {
        for (int i = 0; i < NUM_COMBOS; ++i) f(i, load4(ta + oa[i]));
    } else {
        const int* ob = bo.ofs[b.s2b];
        const T*   tb = table + b.s1b;
        for (int i = 0; i < NUM_COMBOS; ++i)
            f(i, select(b.mask_b, load4(tb + ob[i]), load4(ta + oa[i])));
    }
}

// E[full roll] = value of ending the turn there, for the player who moved.
template <class T>
static inline void end_values(const Batch& b, const BlockOffsets& bo, const T* table, vd* E) {
    for_successors(b, bo, table, [&](int i, vd v) { E[combo_keep[i]] = 1.0 - v; });
}

// keep_ev[K] = mean over next die face of keep_ev[K + e_f]
static inline void average_down(vd* E) {
    const vd sixth = vd{} + 1.0 / 6.0;
    for (const AddStep& s : add_steps) {
        const uint16_t* c = s.child;
        at(E, s.keep) = ((at(E, c[0]) + at(E, c[1])) + (at(E, c[2]) + at(E, c[3]))
                       + (at(E, c[4]) + at(E, c[5]))) * sixth;
    }
}

// E[K] = best value over all sub-keeps of K
template <int NUM_PARENTS>
static inline void best_subkeep_run(vd* E, const SubRun& run) {
    for (int i = run.begin; i < run.end; ++i) {
        const SubStep& s = sub_steps[i];
        vd best = at(E, s.keep);
        #pragma GCC unroll 6
        for (int j = 0; j < NUM_PARENTS; ++j) best = vmax(best, at(E, s.parent[j]));
        at(E, s.keep) = best;
    }
}
static inline void best_subkeep(vd* E) {
    for (const SubRun& run : sub_runs) {
        switch (run.num_parents) {
            case 1: best_subkeep_run<1>(E, run); break;
            case 2: best_subkeep_run<2>(E, run); break;
            case 3: best_subkeep_run<3>(E, run); break;
            case 4: best_subkeep_run<4>(E, run); break;
            case 5: best_subkeep_run<5>(E, run); break;
            case 6: best_subkeep_run<6>(E, run); break;
        }
    }
}

// -------------------------------------------------------------------------
// WITHIN-TURN DP
// -------------------------------------------------------------------------

enum class Op {
    VALUE,  // Bellman operator T(V)
    ERROR,  // error propagation B(e): the largest expected successor error over all
            // keep strategies. Entries are bounds; finished games have error 0.
};

// Applies the operator to one doubloon block, writing table layout with padding.
template <Op op>
static void apply_block(int dd, const LivesOffsets& lives, const double* table, double* out) {
    alignas(64) static thread_local vd E[NUM_KEEPS];
    static thread_local BlockOffsets bo;
    bo.build(dd, lives);
    for (const Batch& b : batches) {
        if (op == Op::VALUE) end_values(b, bo, table, E);
        else for_successors(b, bo, table, [&](int i, vd e) { E[combo_keep[i]] = e; });
        for (int pass = 0; pass < 2; ++pass) {
            average_down(E);
            best_subkeep(E);
        }
        vd acc[4] = {};
        for (int i = 0; i < NUM_COMBOS; ++i) acc[i % 4] += roll_prob[i] * E[combo_keep[i]];
        vd res = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for (int l = 0; l < LANES; ++l) out[b.cell[l]] = res[l];
    }
    pad_rows(out);
}

// out[] = operator applied to every state of a lives pair, plus add[] if given.
template <Op op>
static void apply_pair(const LivesOffsets& lives, const double* table, double* out,
                       const double* add = nullptr) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int dd = 0; dd < DIM_DD; ++dd) {
        const size_t o = (size_t)dd * BLOCK;
        apply_block<op>(dd, lives, table, out + o);
        if (add) for (int i = 0; i < BLOCK; ++i) out[o + i] += add[o + i];
    }
}

// T(V)(s) in long double (64-bit mantissa) for one state, so the residual
// |T(V) - V| is measured with rounding error ~1e-17 instead of ~1e-15.
static long double turn_value_ld(const BlockOffsets& bo, int s1, int s2, const double* V) {
    static thread_local long double E[NUM_KEEPS];
    for (int i = 0; i < NUM_COMBOS; ++i)
        E[combo_keep[i]] = 1.0L - (long double)V[bo.ofs[s2][i] + s1];
    for (int pass = 0; pass < 2; ++pass) {
        auto val = [](unsigned byte_ofs) -> long double& { return E[byte_ofs / sizeof(vd)]; };
        for (const AddStep& s : add_steps) {
            long double acc = 0;
            for (int f = 0; f < NUM_FACES; ++f) acc += val(s.child[f]);
            val(s.keep) = acc / 6.0L;
        }
        for (const SubRun& run : sub_runs)
            for (int i = run.begin; i < run.end; ++i) {
                long double& best = val(sub_steps[i].keep);
                for (int j = 0; j < run.num_parents; ++j) best = std::max(best, val(sub_steps[i].parent[j]));
            }
    }
    long double acc = 0;
    for (int i = 0; i < NUM_COMBOS; ++i) acc += (long double)roll_ways[i] * E[combo_keep[i]];
    return acc / 46656.0L;
}

static double max_abs_diff(const double* a, const double* b) {
    double m = 0.0;
    #pragma omp parallel for schedule(static) reduction(max:m)
    for (int i = 0; i < PAIR; ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

// -------------------------------------------------------------------------
// ANDERSON MIXING
// -------------------------------------------------------------------------

static constexpr int M_AA = 10;

static void solve_linear(double* A, double* b, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int row = col+1; row < n; ++row)
            if (std::fabs(A[row*n+col]) > std::fabs(A[piv*n+col])) piv = row;
        if (piv != col) {
            for (int j = 0; j < n; ++j) std::swap(A[col*n+j], A[piv*n+j]);
            std::swap(b[col], b[piv]);
        }
        if (std::fabs(A[col*n+col]) < 1e-300) continue;
        for (int row = col+1; row < n; ++row) {
            double fac = A[row*n+col] / A[col*n+col];
            for (int j = col; j < n; ++j) A[row*n+j] -= fac * A[col*n+j];
            b[row] -= fac * b[col];
        }
    }
    for (int col = n-1; col >= 0; --col) {
        if (std::fabs(A[col*n+col]) < 1e-300) { b[col] = 0.0; continue; }
        b[col] /= A[col*n+col];
        for (int row = 0; row < col; ++row) b[row] -= A[row*n+col] * b[col];
    }
}

// History of the last M_AA evaluations g(x) and residuals g(x) - x of one lives pair.
class Anderson {
public:
    Anderson() : g_((size_t)M_AA * PAIR), f_((size_t)M_AA * PAIR) {}

    void    reset()  { count_ = 0; }
    double* next_g() { return g(count_ % M_AA); }

    // Given g(x) in next_g(), returns the residual max|g(x) - x|.
    double residual(const double* x) {
        const double* gn = next_g();
        double* fn = f(count_ % M_AA);
        double m = 0.0;
        #pragma omp parallel for schedule(static) reduction(max:m)
        for (int i = 0; i < PAIR; ++i) {
            fn[i] = gn[i] - x[i];
            m = std::max(m, std::fabs(fn[i]));
        }
        return m;
    }

    // Accepts the evaluation and sets x to the mixed iterate, clamped to [0, 1].
    void mix(double* x) {
        ++count_;
        const int p = std::min(count_, M_AA);
        double beta[M_AA + 1] = {};
        solve_weights(p, beta);
        #pragma omp parallel for schedule(static)
        for (int dd = 0; dd < DIM_DD; ++dd) {
            const size_t o = (size_t)dd * BLOCK;
            double acc[BLOCK] = {};
            for (int j = 0; j < p; ++j) {
                const double* gj = g(j) + o;
                for (int i = 0; i < BLOCK; ++i) acc[i] += beta[j] * gj[i];
            }
            for (int i = 0; i < BLOCK; ++i) x[o + i] = std::min(1.0, std::max(0.0, acc[i]));
        }
    }

private:
    double* g(int slot) { return g_.data() + (size_t)slot * PAIR; }
    double* f(int slot) { return f_.data() + (size_t)slot * PAIR; }

    void solve_weights(int p, double* beta) {
        const int n = p + 1;
        double A[(M_AA+1)*(M_AA+1)] = {};
        // Reduce in block order, so that results do not depend on thread scheduling.
        std::vector<double> dots((size_t)DIM_DD * p * p);
        #pragma omp parallel for schedule(static)
        for (int dd = 0; dd < DIM_DD; ++dd)
            for (int i = 0; i < p; ++i)
                for (int j = i; j < p; ++j) {
                    const double* fi = f(i) + (size_t)dd * BLOCK;
                    const double* fj = f(j) + (size_t)dd * BLOCK;
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int k = 0; k < BLOCK; ++k) dot += fi[k] * fj[k];
                    dots[((size_t)dd * p + i) * p + j] = dot;
                }
        for (int dd = 0; dd < DIM_DD; ++dd)
            for (int i = 0; i < p; ++i)
                for (int j = i; j < p; ++j) A[i*n+j] += dots[((size_t)dd * p + i) * p + j];

        // Solve for the weights of the residuals scaled to unit norm. The residuals span
        // up to 7 orders of magnitude, so regularising the unscaled system would drown
        // the newest ones and stall convergence.
        double scale[M_AA], min_norm = INFINITY;
        for (int i = 0; i < p; ++i) {
            scale[i] = 1.0 / std::sqrt(std::max(A[i*n+i], 1e-300));
            min_norm = std::min(min_norm, 1.0 / scale[i]);
        }
        for (int i = 0; i < p; ++i) {
            for (int j = i; j < p; ++j) A[j*n+i] = A[i*n+j] = A[i*n+j] * scale[i] * scale[j];
            A[i*n+i] += 1e-12;
            A[i*n+p] = A[p*n+i] = scale[i] * min_norm;
        }
        beta[p] = min_norm;
        solve_linear(A, beta, n);
        for (int j = 0; j < p; ++j) beta[j] *= scale[j];
        double l1 = 0.0;
        for (int j = 0; j < p; ++j) l1 += std::fabs(beta[j]);
        if (!(l1 <= 20.0)) {  // unstable: use the newest evaluation only
            std::fill(beta, beta + p, 0.0);
            beta[(count_ - 1) % M_AA] = 1.0;
        }
    }

    std::vector<double> g_, f_;
    int count_ = 0;
};

// -------------------------------------------------------------------------
// LAYERS
// -------------------------------------------------------------------------

// A layer is the lives pairs (a,b) and (b,a). A turn without a life lost leads
// from one to the other, so for a != b neither refers to itself.
struct Layer {
    int a, b;                         // 0-based, a <= b
    std::vector<LivesOffsets> lives;  // of (a,b) and, if different, (b,a)

    Layer(int a_, int b_) : a(a_), b(b_) {
        lives.emplace_back(a, b);
        if (a != b) lives.emplace_back(b, a);
    }
    int count() const { return (int)lives.size(); }
    template <class T> T* pair(Table<T>& t, int q) const { return q ? t.pair(b, a) : t.pair(a, b); }
};

// Solves x = add + op(x) on a layer, updating (a,b) and then (b,a) from the fresh
// values, with Anderson mixing on the latter. Stops once the residual is below
// thresh. Whoever calls this must measure or check the result itself.
template <Op op>
static int solve_layer(const Layer& layer, Table<double>& t, const double* const add[2],
                       double thresh, int max_iters, Anderson& mixer) {
    const int q = layer.count() - 1;
    double* x = layer.pair(t, q);
    mixer.reset();
    for (int iter = 1; iter <= max_iters; ++iter) {
        if (q) apply_pair<op>(layer.lives[0], t.data(), layer.pair(t, 0), add[0]);
        apply_pair<op>(layer.lives[q], t.data(), mixer.next_g(), add[q]);
        // On convergence x stays as it is: (a,b) was just computed from it.
        if (mixer.residual(x) < thresh) return iter;
        mixer.mix(x);
    }
    return max_iters;
}

// -------------------------------------------------------------------------
// SYMBOLIC TIE PROOFS
// -------------------------------------------------------------------------

// A keep's true value is a linear form: c * 1 + sum_n w_n * V*(n) over
// successor states n, with exact probability weights (outcomes reaching the
// same successor merge). Two keeps with identical forms have equal true values
// whatever V* is, so a numerical tie between them is an exact tie and every
// tied keep is optimal.
//
// Forms are compared by hashing: each atom (the constant, each V*(n), each
// unresolved best-value R(d)) gets a pseudo-random value mod the prime
// P = 2^61 - 1, and a form hashes to its weighted sum. Distinct forms collide
// with probability 1/P per comparison (Schwartz-Zippel); two independent
// seeds make that 1/P^2 ~ 2e-37.
//
// Weights are scaled by 6^6 per reroll to stay integers. The scale is the same for
// all forms that are compared, so equality is unaffected.
static constexpr uint64_t PRIME = (1ULL << 61) - 1;
static constexpr int NSEED = 2;
static constexpr uint64_t DOM_CONST = 1, DOM_STATE = 2, DOM_OPAQUE = 3;

// Any x < 2^64 to the canonical representative in [0, PRIME).
static inline vu reduce(vu x) {
    x = (x & PRIME) + (x >> 61);
    return select((vl)x >= (vl{} + (long long)PRIME), x - PRIME, x);
}
static inline vu mul32(vu a, vu b) {  // product of the low 32 bits
    return (vu)_mm256_mul_epu32((__m256i)a, (__m256i)b);
}
static inline vu mul_small(vu x, uint64_t c) {  // x < PRIME, c < 2^16
    vu cc = vu{} + c;
    vu lo = mul32(x, cc), hi = mul32(x >> 32, cc);
    // hi * 2^32 = (hi >> 29) * 2^61 + (hi mod 2^29) * 2^32, and 2^61 = 1.
    return reduce(lo + (hi >> 29) + ((hi & ((1ULL << 29) - 1)) << 32));
}
template <class U>
static inline U mix64(U x) {  // splitmix64 finaliser
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static inline uint64_t domain_key(uint64_t domain, int seed) {
    return mix64<uint64_t>(domain * 0x51ED27F1ULL + seed);
}
static inline uint64_t atom_hash(uint64_t domain, uint64_t id, int seed) {
    return mix64<uint64_t>(domain_key(domain, seed) ^ id) % PRIME;
}

// Hashes of the forms of all keeps, for one batch and one reroll at a time.
class FormHashes {
public:
    // Forms of the final rolls: 1 - V*(successor), or a constant.
    void load_final_rolls(const Batch& b, const BlockOffsets& bo) {
        const __m128i lane = _mm_setr_epi32(0, 1, 2, 3);
        const __m128i s1a  = _mm_add_epi32(_mm_set1_epi32(b.s1a), lane);
        const __m128i s1b  = _mm_add_epi32(_mm_set1_epi32(b.s1b), lane);
        const __m128i in_b = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
            (__m256i)b.mask_b, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6)));
        // Clamping undoes the row padding, so that each state has a single id.
        auto ids = [](int ofs, int last, __m128i s1) {
            return _mm_min_epi32(_mm_add_epi32(_mm_set1_epi32(ofs), s1), _mm_set1_epi32(last));
        };
        uint64_t one[NSEED], key[NSEED];
        for (int j = 0; j < NSEED; ++j) {
            one[j] = atom_hash(DOM_CONST, 0, j);
            key[j] = domain_key(DOM_STATE, j);
        }
        for (int i = 0; i < NUM_COMBOS; ++i) {
            // Finished games have ofs == last, so every kept lane (s1 >= 0) clamps to it.
            __m128i id = _mm_blendv_epi8(ids(bo.ofs[b.s2a][i], bo.last[b.s2a][i], s1a),
                                         ids(bo.ofs[b.s2b][i], bo.last[b.s2b][i], s1b), in_b);
            vl id64   = (vl)_mm256_cvtepi32_epi64(id);
            vl win    = id64 == ROW_WIN;
            vl over   = win | (id64 == ROW_LOSS);
            vl is_one = misere ? over & ~win : win;
            for (int j = 0; j < NSEED; ++j) {
                vu atom = reduce(mix64<vu>(key[j] ^ (vu)id64));
                vu form = reduce(one[j] + PRIME - atom);
                vu constant = (vu)is_one & one[j];
                scaled_[j][combo_keep[i]] = select(over, constant, form);
            }
        }
    }

    // Forms of all keeps from those of the full rolls.
    void average_down() {
        static constexpr uint64_t pow6[NUM_DICE + 1] = {1, 6, 36, 216, 1296, 7776, 46656};
        for (int j = 0; j < NSEED; ++j) {
            // sum_[K] = 6^(6-|K|) * form; six values below 2^61 sum to less than 2^64.
            vu* sum = sum_[j];
            for (int i = 0; i < NUM_COMBOS; ++i)
                sum[combo_keep[i]] = scaled_[j][combo_keep[i]];
            for (const AddStep& s : add_steps) {
                vu acc = at(sum, s.child[0]);
                #pragma GCC unroll 6
                for (int f = 1; f < NUM_FACES; ++f) acc += at(sum, s.child[f]);
                at(sum, s.keep) = reduce(acc);
            }
            for (int k = 0; k < NUM_KEEPS; ++k)
                scaled_[j][k] = mul_small(sum[k], pow6[keep_size[k]]);
        }
    }

    // Each lane's hash of a keep that may differ between lanes.
    vu lookup(int seed, vl keep) const {
        __m256i idx = (__m256i)(keep * LANES + vl{0, 1, 2, 3});
        return (vu)_mm256_i64gather_epi64(reinterpret_cast<const long long*>(scaled_[seed]), idx, 8);
    }
    vu   get(int seed, int keep) const    { return scaled_[seed][keep]; }
    void set_roll(int i, const vu (&h)[NSEED]) {
        for (int j = 0; j < NSEED; ++j) scaled_[j][combo_keep[i]] = h[j];
    }

private:
    alignas(64) vu scaled_[NSEED][NUM_KEEPS];  // 6^6 * form (full rolls: any common scale)
    alignas(64) vu sum_[NSEED][NUM_KEEPS];
};

// -------------------------------------------------------------------------
// DECISIONS
// -------------------------------------------------------------------------

struct Classes {
    long long cert = 0;       // best keep beats every other keep by > 2*err
    long long tie_form = 0;   // all keeps within 2*err have identical forms
    long long unres_zero = 0; // unresolved, computed gap exactly 0
    long long unres_pos = 0;  // unresolved, 0 < gap <= 2*err
    long long gap_hist[20] = {};  // unres_pos by floor(-log10(gap))
    double min_cert_gap = 1.0;

    void merge(const Classes& c) {
        cert += c.cert;
        tie_form += c.tie_form;
        unres_zero += c.unres_zero;
        unres_pos += c.unres_pos;
        for (int h = 0; h < 20; ++h) gap_hist[h] += c.gap_hist[h];
        min_cert_gap = std::min(min_cert_gap, c.min_cert_gap);
    }
};

struct Audit {
    long long differ = 0;    // decisions where this table's keep != refined keep
    long long wrong = 0;     // ... and the refined keep is provably better
    double max_loss = 0.0;   // largest win-probability loss over those decisions

    void merge(const Audit& a) {
        differ += a.differ;
        wrong += a.wrong;
        max_loss = std::max(max_loss, a.max_loss);
    }
};

// Classifies all decisions of a batch and audits those implied by other tables.
// Round 0 = keep after the 2nd throw (one reroll left), round 1 = keep after the
// 1st throw (two rerolls left).
class DecisionChecker {
public:
    static constexpr int MAX_AUDITS = 2;
    Classes classes;
    Audit audits[MAX_AUDITS];

    // margin: per lane, the gap above which the better keep is proven. batch_id: unique
    // over the whole run. audit_margin applies to the audits.
    void check(const Batch& b, const BlockOffsets& bo, const double* V, vd margin,
               uint64_t batch_id, const std::vector<const float*>& audit_tables,
               double audit_margin) {
        end_values(b, bo, V, E_);
        for (size_t t = 0; t < audit_tables.size(); ++t)
            end_values(b, bo, audit_tables[t], Ea_[t]);

        bool hashed = false;  // hashes_ holds the forms of this round's full rolls
        for (int r = 0; r < 2; ++r) {
            average_down(E_);
            find_top_two();

            // Classify by gap first; most decisions need no hashing.
            int num_open = 0;
            vl  cert_count{};
            vd  min_gap = vd{} + classes.min_cert_gap;
            for (int i = 0; i < NUM_COMBOS; ++i) {
                const Top& top = top_[combo_keep[i]];
                vd gap  = top.best - top.second;
                vl cert = gap > margin;
                cert_count -= cert;
                min_gap = select(cert, vmin(min_gap, gap), min_gap);
                int open = lane_bits(cert) ^ 0xF;
                open_[num_open] = {(uint16_t)i, (uint16_t)open};
                num_open += open != 0;
            }
            for (int l = 0; l < LANES; ++l) {
                classes.cert += cert_count[l];
                classes.min_cert_gap = std::min(classes.min_cert_gap, min_gap[l]);
            }

            if (num_open > 0) {
                if (!hashed) {
                    hashes_.load_final_rolls(b, bo);
                    if (r == 1) {  // round 0 was fully certified: follow its best keeps
                        hashes_.average_down();
                        for (int i = 0; i < NUM_COMBOS; ++i) best_forms(prev_id_[i], forms_[i]);
                        for (int i = 0; i < NUM_COMBOS; ++i) hashes_.set_roll(i, forms_[i]);
                    }
                    hashed = true;
                }
                hashes_.average_down();
                for (int o = 0; o < num_open; ++o) {
                    const int i = open_[o].roll;
                    best_forms(top_[combo_keep[i]].id, forms_[i]);
                    prove_tie(i, open_[o].lanes, margin, (batch_id * 2 + r) * NUM_COMBOS);
                }
                if (r == 0) {  // the next round builds on the best keeps' forms
                    for (int i = 0, o = 0; i < NUM_COMBOS; ++i) {
                        if (o < num_open && open_[o].roll == i) ++o;  // done above
                        else best_forms(top_[combo_keep[i]].id, forms_[i]);
                    }
                    for (int i = 0; i < NUM_COMBOS; ++i) hashes_.set_roll(i, forms_[i]);
                }
            }  // else if r == 0, round 1 rebuilds the forms if it needs them

            for (size_t t = 0; t < audit_tables.size(); ++t)
                audit(Ea_[t], audits[t], audit_margin);
            for (int i = 0; i < NUM_COMBOS; ++i) {
                prev_id_[i] = top_[combo_keep[i]].id;
                E_[combo_keep[i]] = top_[combo_keep[i]].best;
            }
        }
    }

private:
    struct Top  { vd best, second; vl id; };  // best two keeps of a roll; id = best keep
    struct Best { vd best; vl id; };
    struct Open { uint16_t roll, lanes; };

    // top_[K] = best two values in E_ over different sub-keeps of K.
    void find_top_two() {
        for (int k = 0; k < NUM_KEEPS; ++k) top_[k] = {E_[k], vd{} - 1.0, vl{} + k};
        for (int f = 0; f < NUM_FACES; ++f)
            for (const Chain& ch : face_chains[f]) {
                Top acc = top_[ch.keep[0]];
                for (int n = 1; n < ch.length; ++n) {
                    Top& a = top_[ch.keep[n]];
                    vl m = acc.best > a.best;
                    vd second = vmax(vmin(a.best, acc.best), vmax(a.second, acc.second));
                    a = acc = {vmax(a.best, acc.best), second, select(m, acc.id, a.id)};
                }
            }
    }

    void best_forms(vl id, vu (&out)[NSEED]) const {
        for (int j = 0; j < NSEED; ++j) out[j] = hashes_.lookup(j, id);
    }

    // For the given lanes of a roll: do all keeps within margin of the best share its form?
    void prove_tie(int roll, int lanes, vd margin, uint64_t opaque_base) {
        const Top& top = top_[combo_keep[roll]];
        vu (&best)[NSEED] = forms_[roll];
        vl other_form{};
        for (int k : sub_keeps[roll]) {
            vl near = ~(top.best - E_[k] > margin);  // not provably worse
            vl diff = (hashes_.get(0, k) != best[0]) | (hashes_.get(1, k) != best[1]);
            other_form |= near & diff;
        }
        int unresolved = lane_bits(other_form) & lanes;
        classes.tie_form += __builtin_popcount(lanes ^ unresolved);
        for (int l = 0; l < LANES; ++l) {
            if (!(unresolved >> l & 1)) continue;
            double gap = top.best[l] - top.second[l];
            if (gap == 0.0) {
                ++classes.unres_zero;
            } else {
                ++classes.unres_pos;
                int bin = std::min(19, std::max(0, (int)std::floor(-std::log10(gap))));
                ++classes.gap_hist[bin];
            }
            // The best value here is not pinned to one form: give it its own atom.
            uint64_t id = (opaque_base + roll) * LANES + l;
            for (int j = 0; j < NSEED; ++j) best[j][l] = atom_hash(DOM_OPAQUE, id, j);
        }
    }

    // Compares the best keeps of another table with those in top_, whose keep values
    // are in E_. Advances E, the other table's values, by one round.
    void audit(vd* E, Audit& au, double margin) {
        average_down(E);
        for (int k = 0; k < NUM_KEEPS; ++k) best_[k] = {E[k], vl{} + k};
        for (int f = 0; f < NUM_FACES; ++f)
            for (const Chain& ch : face_chains[f]) {
                Best acc = best_[ch.keep[0]];
                for (int n = 1; n < ch.length; ++n) {
                    Best& a = best_[ch.keep[n]];
                    vl m = acc.best > a.best;
                    a = acc = {vmax(a.best, acc.best), select(m, acc.id, a.id)};
                }
            }
        for (int i = 0; i < NUM_COMBOS; ++i) {
            const int k = combo_keep[i];
            E[k] = best_[k].best;
            int differ = lane_bits(best_[k].id != top_[k].id);
            for (; differ; differ &= differ - 1) {
                int l = __builtin_ctz(differ);
                double loss = top_[k].best[l] - E_[best_[k].id[l]][l];
                ++au.differ;
                au.wrong += loss > margin;
                au.max_loss = std::max(au.max_loss, loss);
            }
        }
    }

    alignas(64) vd E_[NUM_KEEPS];               // refined value of every keep
    alignas(64) vd Ea_[MAX_AUDITS][NUM_KEEPS];  // the same for audited tables
    alignas(64) Top  top_[NUM_KEEPS];
    alignas(64) Best best_[NUM_KEEPS];
    vl prev_id_[NUM_COMBOS];
    vu forms_[NUM_COMBOS][NSEED];
    Open open_[NUM_COMBOS + 1];
    FormHashes hashes_;
};

// -------------------------------------------------------------------------
// I/O
// -------------------------------------------------------------------------

// Files hold [l1][l2][d1][d2][s1][s2] with full 31x31 shield dimensions; entries
// with s1+s2 > 30 are unused.
static constexpr size_t FILE_PAIR = (size_t)DIM_DD * DIM_S * DIM_S;
static constexpr uint32_t MAGIC = 0x424F4F54;
static constexpr int32_t FILE_DIMS[6] = {DIM_L, DIM_L, DIM_D, DIM_D, DIM_S, DIM_S};

struct Header { uint32_t magic, version; int32_t dims[6]; };
// Version 2: float64 values, plus variant (0 normal, 1 misère) and the proven
// bound on |V - V*| so readers can tell which decisions are certified.
struct HeaderV2Extra { int32_t variant; int32_t reserved; double err_bound; };

template <class T>
static bool read_values(std::istream& in, Table<T>& t) {
    allocate_values(t);
    std::vector<T> buf(FILE_PAIR);
    for (int l1 = 0; l1 < DIM_L; ++l1)
    for (int l2 = 0; l2 < DIM_L; ++l2) {
        if (!in.read(reinterpret_cast<char*>(buf.data()), FILE_PAIR * sizeof(T))) return false;
        T* p = t.pair(l1, l2);
        for (int dd = 0; dd < DIM_DD; ++dd) {
            T* block = p + (size_t)dd * BLOCK;
            for (int s1 = 0; s1 < DIM_S; ++s1)
                std::copy_n(&buf[((size_t)dd * DIM_S + s1) * DIM_S], DIM_S - s1, block + row_start[s1]);
            pad_rows(block);
        }
    }
    return true;
}

template <class T>
static void write_values(std::ostream& out, const Table<T>& t) {
    std::vector<T> buf(FILE_PAIR, T(0.5));
    for (int l1 = 0; l1 < DIM_L; ++l1)
    for (int l2 = 0; l2 < DIM_L; ++l2) {
        const T* p = t.pair(l1, l2);
        for (int dd = 0; dd < DIM_DD; ++dd)
            for (int s1 = 0; s1 < DIM_S; ++s1)
                std::copy_n(p + (size_t)dd * BLOCK + row_start[s1], DIM_S - s1,
                            &buf[((size_t)dd * DIM_S + s1) * DIM_S]);
        out.write(reinterpret_cast<const char*>(buf.data()), FILE_PAIR * sizeof(T));
    }
}

static bool load_table(const std::string& path, Table<float>& t) {
    std::ifstream in(path, std::ios::binary);
    Header h;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in || h.magic != MAGIC || h.version != 1) return false;
    return read_values(in, t);
}

// Reads a version-2 table (or a bare float64 dump from earlier verifier runs).
static bool load_table_f64(const std::string& path, Table<double>& t) {
    std::ifstream in(path, std::ios::binary);
    Header h;
    HeaderV2Extra extra;
    in.read(reinterpret_cast<char*>(&h), sizeof(h));
    if (!in) return false;
    if (h.magic == MAGIC) {
        in.read(reinterpret_cast<char*>(&extra), sizeof(extra));
        if (!in || h.version != 2 || extra.variant != (misere ? 1 : 0)) return false;
    } else {
        in.seekg(0);
    }
    return read_values(in, t);
}

template <class T>
static bool save_table(const std::string& path, const Table<T>& t, const HeaderV2Extra* extra) {
    std::ofstream out(path, std::ios::binary);
    Header h{MAGIC, extra ? 2u : 1u, {}};
    std::copy_n(FILE_DIMS, 6, h.dims);
    out.write(reinterpret_cast<const char*>(&h), sizeof(h));
    if (extra) out.write(reinterpret_cast<const char*>(extra), sizeof(*extra));
    write_values(out, t);
    out.close();
    return out.good();
}

// -------------------------------------------------------------------------
// PER-STATE ERROR BOUNDS (--tight)
// -------------------------------------------------------------------------

// Bounds |V - V*| for each state of a layer, storing the bounds in Eb. True errors
// satisfy err <= R + B(err), where R is the residual of V per state, and B is a
// contraction, so any e >= R + B(e) is a bound. Returns a note for the log.
// fallback: the layer bound, used if no such e is found.
static std::string bound_states(const Layer& layer, Table<double>& V, Table<double>& Eb,
                                double fallback, Anderson& mixer) {
    const int np = layer.count();
    std::vector<double> R[2];
    double r_max = 0.0;
    for (int q = 0; q < np; ++q) {
        // Residual in long double; 5e-17 covers its own rounding.
        R[q].resize(PAIR);
        const double* v = layer.pair(V, q);
        #pragma omp parallel for schedule(dynamic, 1) reduction(max:r_max)
        for (int dd = 0; dd < DIM_DD; ++dd) {
            static thread_local BlockOffsets bo;
            bo.build(dd, layer.lives[q]);
            double* rb = &R[q][(size_t)dd * BLOCK];
            for (int s1 = 0; s1 < DIM_S; ++s1)
                for (int s2 = 0; s2 < DIM_S - s1; ++s2) {
                    int c = row_start[s1] + s2;
                    long double t = turn_value_ld(bo, s1, s2, V.data());
                    rb[c] = (double)fabsl(t - (long double)v[(size_t)dd * BLOCK + c]) * (1 + 1e-12) + 5e-17;
                    r_max = std::max(r_max, rb[c]);
                }
            pad_rows(rb);
        }
    }

    const double* const add[2] = {R[0].data(), R[1].data()};
    int iters = solve_layer<Op::ERROR>(layer, Eb, add, 1e-4 * r_max, 200, mixer);

    // Inflate the approximate solution and check e >= R + B(e) on every state.
    std::vector<double> e[2], g(PAIR);
    for (int q = 0; q < np; ++q) e[q].assign(layer.pair(Eb, q), layer.pair(Eb, q) + PAIR);
    bool proven = false;
    double e_max = 0.0;
    for (double delta = 1e-2; delta < 2.0 && !proven; delta *= 4) {
        e_max = 0.0;
        for (int q = 0; q < np; ++q) {
            double* x = layer.pair(Eb, q);
            for (int i = 0; i < PAIR; ++i) {
                x[i]  = e[q][i] * (1 + delta) + delta * r_max;
                e_max = std::max(e_max, x[i]);
            }
        }
        proven = true;
        for (int q = 0; q < np && proven; ++q) {
            apply_pair<Op::ERROR>(layer.lives[q], Eb.data(), g.data(), add[q]);
            const double* x = layer.pair(Eb, q);
            for (int i = 0; i < PAIR; ++i) proven &= g[i] * (1 + 1e-12) <= x[i];
        }
    }
    if (!proven) {
        for (int q = 0; q < np; ++q) std::fill_n(layer.pair(Eb, q), PAIR, fallback);
        e_max = fallback;
    }
    std::ostringstream o;
    o << std::scientific << std::setprecision(2) << "  r_ld<=" << r_max
      << "  e_max=" << e_max << (proven ? "" : " [FALLBACK]") << "  e-iters=" << iters;
    return o.str();
}

// -------------------------------------------------------------------------
// MAIN
// -------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string in_path, out_path, save_f64, load_f64;
    bool bounds_only = false;
    // --tight: refine further, measure residuals in long double, and bound the
    // error per state (residual accumulated over the rest of the game) instead
    // of per layer.
    bool tight = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--misere") misere = true;
        else if (a == "--write" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--save-f64" && i + 1 < argc) save_f64 = argv[++i];
        else if (a == "--load-f64" && i + 1 < argc) load_f64 = argv[++i];
        else if (a == "--bounds-only") bounds_only = true;
        else if (a == "--tight") tight = true;
        else in_path = a;
    }
    if (in_path.empty()) {
        std::cerr << "Usage: " << argv[0] << " TABLE.bin [--misere] [--write OUT.bin]"
                  << " [--save-f64 V.bin | --load-f64 V.bin] [--bounds-only] [--tight]" << std::endl
                  << "  --load-f64 skips refinement; the error bound is still re-derived"
                  << " from freshly measured residuals." << std::endl;
        return 1;
    }

    const double t0 = omp_get_wtime();
    std::cout << "=== Booty Dice Verifier (" << (misere ? "misere" : "normal") << ") ===" << std::endl;
    for (int s = 0, pos = 0; s < DIM_S; pos += DIM_S - s + ROW_PAD, ++s) row_start[s] = pos;
    build_lattice();
    build_effects();
    build_batches();

    Table<float> Vf;   // the input table
    Table<double> V;   // refined values
    if (!load_table(in_path, Vf)) {
        std::cerr << "Cannot read " << in_path << std::endl;
        return 1;
    }
    if (!load_f64.empty()) {
        if (!load_table_f64(load_f64, V)) {
            std::cerr << "Cannot read " << load_f64 << std::endl;
            return 1;
        }
    } else {
        allocate_values(V);
        #pragma omp parallel for schedule(static)
        for (size_t i = TABLE_START; i < TABLE_SIZE; ++i) V.data()[i] = Vf.data()[i];
    }
    const int max_iters = (load_f64.empty() || tight) ? MAX_ITERATIONS : 0;
    const double refine_thresh = tight ? 1e-14 : REFINE_THRESH;
    Table<double> Eb;  // --tight: proven error bound per state
    if (tight) Eb.allocate(0.0, 0.0);

    double eps_layer[DIM_L][DIM_L] = {};  // proven bound on |V - V*|, for a <= b

    // Phase 1: refine each layer to the threshold and bound its error. Lives never
    // increase, so layers refer only to themselves and to layers already done.
    std::cout << "Phase 1: double-precision refinement (Anderson(" << M_AA << "))..." << std::endl;
    double eps_low = 0.0;
    {
        Anderson mixer;
        std::vector<double> tv(PAIR);
        for (int b = 0; b < DIM_L; ++b)
        for (int a = 0; a <= b; ++a) {
            const Layer layer(a, b);
            const double* const no_add[2] = {nullptr, nullptr};
            int iters = solve_layer<Op::VALUE>(layer, V, no_add, refine_thresh, max_iters, mixer);

            // Certified residual of the stored V (re-measured, whatever the loop did).
            double r = 0.0;
            for (int q = 0; q < layer.count(); ++q) {
                apply_pair<Op::VALUE>(layer.lives[q], V.data(), tv.data());
                r = std::max(r, max_abs_diff(tv.data(), layer.pair(V, q)));
            }
            r += FP_SLACK;
            double eps = eps_low + r / (1.0 - RHO);
            eps_layer[a][b] = eps;
            eps_low = std::max(eps_low, eps);

            std::string tight_note;
            if (tight) tight_note = bound_states(layer, V, Eb, eps, mixer);

            std::cout << "Layer (" << std::setw(2) << a+1 << "," << std::setw(2) << b+1 << ")"
                      << "  iters=" << std::setw(3) << iters
                      << (iters == MAX_ITERATIONS ? " [CAP]" : "      ")
                      << std::scientific << std::setprecision(2)
                      << "  residual=" << r << "  |V-V*|<=" << eps << tight_note
                      << std::fixed << std::setprecision(1)
                      << "  elapsed=" << omp_get_wtime() - t0 << "s" << std::endl;
        }
    }

    if (!save_f64.empty()) {
        const HeaderV2Extra extra{misere ? 1 : 0, 0, eps_low};
        if (!save_table(save_f64, V, &extra)) {
            std::cerr << "Cannot write " << save_f64 << std::endl;
            return 1;
        }
        std::cout << "Wrote refined float64 table to " << save_f64 << std::endl;
    }

    Table<float> Vr;  // refined values rounded to float32, if requested
    if (!out_path.empty()) {
        allocate_values(Vr);
        for (size_t i = TABLE_START; i < TABLE_SIZE; ++i) Vr.data()[i] = (float)V.data()[i];
        if (!save_table(out_path, Vr, nullptr)) {
            std::cerr << "Cannot write " << out_path << std::endl;
            return 1;
        }
        std::cout << "Wrote refined float32 table to " << out_path << std::endl;
    }

    if (bounds_only) {
        std::cout << "Max proven error |V - V*|: " << std::scientific << std::setprecision(2)
                  << eps_low << std::endl;
        return 0;
    }

    // Phase 2: certify every decision and audit the float32 table(s).
    std::cout << "Phase 2: certifying decisions..." << std::endl;
    std::vector<const float*> audit_tables = {Vf.data()};
    if (!Vr.empty()) audit_tables.push_back(Vr.data());
    Classes cls;
    Audit audits[DecisionChecker::MAX_AUDITS];
    double max_state_bound = 0.0;
    for (int b = 0; b < DIM_L; ++b)
    for (int a = 0; a <= b; ++a) {
        const Layer layer(a, b);
        // Keep values inherit the error bound of the next states (this layer or lower).
        const double margin = 2.0 * eps_layer[a][b] + FP_SLACK;

        #pragma omp parallel
        {
            auto checker = std::make_unique<DecisionChecker>();
            auto bo = std::make_unique<BlockOffsets>();
            #pragma omp for collapse(2) schedule(dynamic, 1)
            for (int q = 0; q < layer.count(); ++q)
            for (int dd = 0; dd < DIM_DD; ++dd) {
                bo->build(dd, layer.lives[q]);
                const uint64_t block_id =
                    (uint64_t)(q ? b * DIM_L + a : a * DIM_L + b) * DIM_DD + dd;
                for (int bi = 0; bi < NUM_BATCHES; ++bi) {
                    vd m = vd{} + margin;
                    if (tight) {
                        // Every keep value is an average of successor values, so its
                        // error is at most the largest successor bound.
                        vd e{};
                        for_successors(batches[bi], *bo, Eb.data(), [&](int, vd x) { e = vmax(e, x); });
                        m = 2.0 * e + 1e-14;  // + rounding of the double keep values
                    }
                    checker->check(batches[bi], *bo, V.data(), m, block_id * NUM_BATCHES + bi,
                                   audit_tables, margin);
                }
            }
            #pragma omp critical
            {
                cls.merge(checker->classes);
                for (int t = 0; t < DecisionChecker::MAX_AUDITS; ++t) audits[t].merge(checker->audits[t]);
            }
        }
        if (tight)
            for (int q = 0; q < layer.count(); ++q) {
                const double* e = layer.pair(Eb, q);
                max_state_bound = std::max(max_state_bound, *std::max_element(e, e + PAIR));
            }
    }

    const int start = cell(5, 5, 0, 0);
    std::cout << std::setprecision(12) << std::fixed
              << "V(start) = " << V.pair(9, 9)[start]
              << std::scientific << std::setprecision(2) << "  +/- " << eps_layer[9][9] << std::endl;
    std::cout << "Max proven error |V - V*|: " << eps_low << std::endl;
    if (tight)
        std::cout << "Per-state bounds (--tight): |V - V*|(start) <= " << Eb.pair(9, 9)[start]
                  << ", max over states " << max_state_bound << std::endl;
    long long n_dec = cls.cert + cls.tie_form + cls.unres_zero + cls.unres_pos;
    std::cout << "Decisions checked: " << n_dec << std::endl;
    std::cout << "  proven: unique optimum (gap > 2*err):       " << cls.cert
              << "  (smallest gap " << cls.min_cert_gap << ")" << std::endl;
    std::cout << "  proven: exact tie (identical value forms):  " << cls.tie_form << std::endl;
    std::cout << "  unresolved, computed gap exactly 0:         " << cls.unres_zero << std::endl;
    std::cout << "  unresolved, 0 < gap <= 2*err:               " << cls.unres_pos << std::endl;
    for (int h = 0; h < 20; ++h)
        if (cls.gap_hist[h])
            std::cout << "      gap in [1e-" << h + 1 << ", 1e-" << h << "): " << cls.gap_hist[h] << std::endl;
    std::cout << "  (unresolved decisions: every candidate is within 2*err of optimal)" << std::endl;
    auto report = [&](const char* name, const Audit& au) {
        std::cout << name << ": keeps differing from refined = " << au.differ
                  << ", provably suboptimal = " << au.wrong
                  << ", max win-prob loss = " << au.max_loss << std::endl;
    };
    report("Input table   ", audits[0]);
    if (!Vr.empty()) report("Refined float32", audits[1]);

    std::cout << "Done. Total time: " << std::fixed << std::setprecision(1)
              << omp_get_wtime() - t0 << "s" << std::endl;
    return 0;
}
