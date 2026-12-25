/**
 * Booty Dice 2-Player Optimal Solver (normal and misère)
 *
 * State: (my_lives, opp_lives, my_doubloons, opp_doubloons, my_shields, opp_shields)
 * from the current player's perspective.
 * V(S) = win probability for the current player under optimal play.
 *
 * Compile with -DBOOTY_MISERE=1 (or via booty_dice_solver_misere.cpp) for the misère
 * variant, in which reaching 25 doubloons or killing the opponent loses.
 *
 * See SOLVER_NOTES.md for the design. In short: lives pairs are solved in layers,
 * each layer by Anderson-accelerated sweeps over 8-state AVX2 batches.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

#include <immintrin.h>
#include <omp.h>

#ifndef BOOTY_MISERE
#define BOOTY_MISERE 0
#endif

// -------------------------------------------------------------------------
// CONSTANTS
// -------------------------------------------------------------------------

static constexpr bool MISERE = BOOTY_MISERE;

static constexpr int NUM_FACES   = 6;
static constexpr int NUM_DICE    = 6;
static constexpr int MAX_SHIELDS = 30;  // total in supply

static constexpr int DIM_L  = 10;               // lives 1..10, stored as 0..9
static constexpr int DIM_D  = 25;               // doubloons 0..24; reaching 25 ends the game
static constexpr int DIM_S  = MAX_SHIELDS + 1;  // shields 0..30
static constexpr int DIM_DD = DIM_D * DIM_D;    // doubloon pairs

static constexpr float CONVERGENCE_THRESH = 1e-4f;
static constexpr int   MAX_ITERATIONS     = 1000;
static constexpr int   M_AA               = 4;   // Anderson history depth

// Dice faces: Doubloon, X Marks the Spot, Jolly Roger, Cutlass, Walk the Plank, Shield
enum { F_D, F_X, F_J, F_C, F_W, F_S };

static constexpr int NUM_COMBOS = 462;                     // full 6-dice rolls
static constexpr int NUM_KEEPS  = 924;                     // multisets of 0..6 dice
static constexpr int NUM_SMALL  = NUM_KEEPS - NUM_COMBOS;  // multisets of 0..5 dice

// -------------------------------------------------------------------------
// SOLVER TABLE
// -------------------------------------------------------------------------
//
// U[S] = 1 - V(S): the value of handing state S to the opponent, which is what the
// turn DP reads. Layout: [l1][l2][d1][d2], then a triangle of rows s1 = 0..30, each
// holding s2 = 0..30-s1 followed by ROW_PAD copies of its last entry.
//
// A turn from (.., s1, s2) reads row s1' = s2 - absorbed at column
// s2' = min(s1 + shields rolled, 30 - s1'). The padding performs that min, so states
// with consecutive s1 read consecutive floats and SIMD needs no gather instructions.

static constexpr int ROW_PAD = NUM_DICE;
static constexpr int BLOCK   = DIM_S * (DIM_S + 1) / 2 + DIM_S * ROW_PAD;  // one doubloon pair
static constexpr int PAIR    = DIM_DD * BLOCK;                             // one lives pair

// Two constant rows for finished games sit in front of the table, so that terminal
// outcomes are ordinary loads. Vector loads can start up to 7 floats before a row and
// end up to 45 floats after its start; those lanes are discarded, but must be mapped.
static constexpr int ROW_WIN     = 16;   // reached 25 doubloons or killed the opponent
static constexpr int ROW_LOSS    = 80;   // own lives gone
static constexpr int TABLE_START = 144;
static constexpr size_t TABLE_SIZE = TABLE_START + (size_t)DIM_L * DIM_L * PAIR + 64;

struct FreeDeleter { void operator()(void* p) const { std::free(p); } };
static std::unique_ptr<float[], FreeDeleter> U;

static int row_start[DIM_S];

static inline float* pair_table(int l1, int l2) {
    return U.get() + TABLE_START + (size_t)(l1 * DIM_L + l2) * PAIR;
}

static float value(int l1, int l2, int d1, int d2, int s1, int s2) {
    return 1.0f - pair_table(l1, l2)[(d1 * DIM_D + d2) * BLOCK + row_start[s1] + s2];
}

static void init_table() {
    size_t bytes = (TABLE_SIZE * sizeof(float) + 63) & ~(size_t)63;
    U.reset(static_cast<float*>(std::aligned_alloc(64, bytes)));
    if (!U) throw std::bad_alloc();
    std::fill_n(U.get(), TABLE_START, 0.0f);
    std::fill_n(U.get() + TABLE_SIZE - 64, 64, 0.0f);
    // Value to the mover of each terminal outcome (misère: winning is bad).
    std::fill_n(U.get(),               64, MISERE ? 0.0f : 1.0f);  // around ROW_WIN
    std::fill_n(U.get() + ROW_LOSS-16, 64, MISERE ? 1.0f : 0.0f);  // around ROW_LOSS

    int pos = 0;
    for (int s = 0; s < DIM_S; ++s) {
        row_start[s] = pos;
        pos += DIM_S - s + ROW_PAD;
    }
}

// -------------------------------------------------------------------------
// SIMD TYPES
// -------------------------------------------------------------------------

static constexpr int LANES = 8;  // AVX2: 8 x float32
typedef float vf __attribute__((vector_size(LANES * sizeof(float))));
typedef int   vi __attribute__((vector_size(LANES * sizeof(int))));

static inline vf vmax(vf a, vf b) { return (vf)_mm256_max_ps((__m256)a, (__m256)b); }

// -------------------------------------------------------------------------
// KEEP LATTICE
// -------------------------------------------------------------------------

struct DiceCombo { int c[NUM_FACES]; };  // counts per face

static int num_dice(const DiceCombo& k) {
    int n = 0;
    for (int c : k.c) n += c;
    return n;
}
static int num_distinct(const DiceCombo& k) {
    int n = 0;
    for (int c : k.c) n += c > 0;
    return n;
}
static bool is_curse(const DiceCombo& k) { return num_distinct(k) == NUM_FACES; }

// Sorted by dice count, then by number of distinct faces. The 6-dice keeps are the
// full rolls: combo i is keeps[NUM_SMALL + i].
static std::vector<DiceCombo> keeps;

// Lattice neighbours, stored as byte offsets into a vf[NUM_KEEPS] array.
static uint16_t keep_succ[NUM_SMALL][NUM_FACES];  // one more die of each face
static uint16_t keep_pred[NUM_KEEPS][NUM_FACES];  // one fewer die; num_distinct entries

// Ranges of keeps with the same dice count and number of predecessors.
struct Run { int begin, end, num_pred; };
static std::vector<Run> runs;

static float roll_prob[NUM_COMBOS];  // probability of each combo when rolling all 6 dice

static void enumerate_keeps(int face, int budget, DiceCombo& cur) {
    if (face == NUM_FACES) { keeps.push_back(cur); return; }
    for (int k = 0; k <= budget; ++k) {
        cur.c[face] = k;
        enumerate_keeps(face + 1, budget - k, cur);
    }
    cur.c[face] = 0;
}

static void build_keep_lattice() {
    DiceCombo tmp{};
    enumerate_keeps(0, NUM_DICE, tmp);
    std::stable_sort(keeps.begin(), keeps.end(), [](const DiceCombo& a, const DiceCombo& b) {
        int na = num_dice(a), nb = num_dice(b);
        return na != nb ? na < nb : num_distinct(a) < num_distinct(b);
    });

    auto key = [](const DiceCombo& k) {
        int r = 0;
        for (int c : k.c) r = r * 7 + c;
        return r;
    };
    std::vector<int> index_of(7*7*7*7*7*7, -1);
    for (int i = 0; i < NUM_KEEPS; ++i) index_of[key(keeps[i])] = i;

    static_assert(NUM_KEEPS * sizeof(vf) <= 65536, "byte offsets must fit uint16_t");
    for (int i = 0; i < NUM_KEEPS; ++i) {
        int np = 0;
        for (int f = 0; f < NUM_FACES; ++f) {
            DiceCombo k = keeps[i];
            if (k.c[f] > 0) {
                k.c[f]--;
                keep_pred[i][np++] = (uint16_t)(index_of[key(k)] * sizeof(vf));
                k.c[f]++;
            }
            if (i < NUM_SMALL) {
                k.c[f]++;
                keep_succ[i][f] = (uint16_t)(index_of[key(k)] * sizeof(vf));
            }
        }
        if (np == 0) continue;  // the empty keep
        if (runs.empty() || runs.back().num_pred != np ||
            num_dice(keeps[i]) != num_dice(keeps[i-1]))
            runs.push_back({i, i, np});
        runs.back().end = i + 1;
    }

    static constexpr double FACT[] = {1, 1, 2, 6, 24, 120, 720};
    for (int i = 0; i < NUM_COMBOS; ++i) {
        double p = FACT[NUM_DICE] / 46656.0;  // 6^6 ordered rolls
        for (int c : keeps[NUM_SMALL + i].c) p /= FACT[c];
        roll_prob[i] = (float)p;
    }
}

// -------------------------------------------------------------------------
// DICE RESOLUTION
// -------------------------------------------------------------------------
//
// The next state's position in U splits into a part that depends on doubloons and a
// part that depends on lives and shields, so each is tabulated separately. Resolution
// order: Doubloon, X (<3), Jolly Roger, Cutlass, Walk the Plank (<3), Shield,
// Mutiny (W>=3), Shipwreck (X>=3). One of each face is Blackbeard's Curse instead.

static constexpr int DOUBLOON_WIN = -1;
static int doubloon_ofs[DIM_DD][NUM_COMBOS];  // DOUBLOON_WIN or offset within a lives pair

static void build_doubloon_offsets() {
    for (int d1 = 0; d1 < DIM_D; ++d1)
    for (int d2 = 0; d2 < DIM_D; ++d2)
    for (int i = 0; i < NUM_COMBOS; ++i) {
        const DiceCombo& combo = keeps[NUM_SMALL + i];
        const int* c = combo.c;
        int md = d1, od = d2;
        bool win = false;
        if (is_curse(combo)) {
            od -= std::min(od, 5);
        } else {
            md += 2 * c[F_D];
            win = md >= DIM_D;  // immediate, before X can take any away
            if (c[F_X] < 3) md -= std::min(md, 2 * c[F_X]);
            int steal = std::min(od, 2 * c[F_J]);
            md += steal;
            od -= steal;
            win |= md >= DIM_D;
            if (c[F_X] >= 3) od -= std::min(od, c[F_X]);
        }
        doubloon_ofs[d1 * DIM_D + d2][i] = win ? DOUBLOON_WIN : (od * DIM_D + md) * BLOCK;
    }
}

// Lives/shields part for one lives pair, by opponent shields. The mover's shields only
// add to the offset (see SOLVER TABLE), so they are not a dimension here.
struct LivesOffsets {
    int ofs [DIM_S][NUM_COMBOS];  // offset into U, or ROW_WIN / ROW_LOSS
    int mask[DIM_S][NUM_COMBOS];  // -1 to add the doubloon offset, 0 if the game ended

    void build(int l1, int l2) {
        for (int s2 = 0; s2 < DIM_S; ++s2)
        for (int i = 0; i < NUM_COMBOS; ++i) {
            const DiceCombo& combo = keeps[NUM_SMALL + i];
            const int* c = combo.c;
            int ml = l1 + 1, ol = l2 + 1, os = s2, gained = 0;
            if (is_curse(combo)) {
                ol -= 2;
            } else {
                int absorbed = std::min(os, c[F_C]);
                os -= absorbed;
                ol -= c[F_C] - absorbed;
                if (c[F_W] < 3) ml -= c[F_W];
                else            ol -= c[F_W] - 2;
                gained = c[F_S];
            }
            bool over = ol <= 0 || ml <= 0;
            mask[s2][i] = over ? 0 : -1;
            ofs[s2][i]  = ol <= 0 ? ROW_WIN
                        : ml <= 0 ? ROW_LOSS
                        : TABLE_START + ((ol-1) * DIM_L + (ml-1)) * PAIR + row_start[os] + gained;
        }
    }
};

// -------------------------------------------------------------------------
// BATCHING
// -------------------------------------------------------------------------
//
// For fixed s2, the valid s1 values form a run of length 31-s2. Each run is cut into
// full vectors, and the leftovers of runs with lengths n and 32-n complete each other,
// so the 496 shield pairs fill exactly 62 vectors.

struct Batch {
    int split;       // lanes < split belong to run a, the rest to run b
    int s2a, s1a;    // lane l < split:  s1 = s1a + l
    int s2b, s1b;    // lane l >= split: s1 = s1b + l
    vi  mask_b;
};
static constexpr int NUM_BATCHES = DIM_S * (DIM_S + 1) / 2 / LANES;
static std::vector<Batch> batches;

static void build_batches() {
    auto add = [](int split, int s2a, int s1a, int s2b, int s1b) {
        Batch b{split, s2a, s1a, s2b, s1b, {}};
        for (int l = 0; l < LANES; ++l) b.mask_b[l] = l < split ? 0 : -1;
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
    if ((int)batches.size() != NUM_BATCHES) throw std::logic_error("bad batch cover");
}

// -------------------------------------------------------------------------
// WITHIN-TURN DP
// -------------------------------------------------------------------------

static inline vf& at(vf* ev, unsigned byte_ofs) {
    return *reinterpret_cast<vf*>(reinterpret_cast<char*>(ev) + byte_ofs);
}

template <int NUM_PRED>
static inline void subset_max(vf* ev, int begin, int end) {
    for (int k = begin; k < end; ++k) {
        vf best = ev[k];
        #pragma GCC unroll 6
        for (int j = 0; j < NUM_PRED; ++j) best = vmax(best, at(ev, keep_pred[k][j]));
        ev[k] = best;
    }
}

// One "choose dice to keep, reroll the rest" decision, in place.
// In:  ev[d] = value of ending this roll with full roll d (the 6-dice entries).
// Out: ev[d] = value of holding full roll d with one more reroll available.
static inline void reroll_step(vf* ev) {
    // Expected value of keeping K: rolling r dice = rolling one die, then r-1 dice,
    // so ev[K] = mean over faces f of ev[K + f].
    const vf sixth = vf{} + 1.0f / 6.0f;
    for (int k = NUM_SMALL - 1; k >= 0; --k) {
        const uint16_t* s = keep_succ[k];
        ev[k] = ((at(ev, s[0]) + at(ev, s[1])) + (at(ev, s[2]) + at(ev, s[3]))
               + (at(ev, s[4]) + at(ev, s[5]))) * sixth;
    }
    // Best sub-multiset to keep: running maximum up the lattice, one die at a time.
    for (const Run& r : runs) {
        switch (r.num_pred) {
            case 1: subset_max<1>(ev, r.begin, r.end); break;
            case 2: subset_max<2>(ev, r.begin, r.end); break;
            case 3: subset_max<3>(ev, r.begin, r.end); break;
            case 4: subset_max<4>(ev, r.begin, r.end); break;
            case 5: subset_max<5>(ev, r.begin, r.end); break;
            case 6: subset_max<6>(ev, r.begin, r.end); break;
        }
    }
}

// Apply the Bellman operator to all 496 shield pairs of one doubloon pair.
// Writes 1 - value to out[0..BLOCK), in table layout including the padding.
static void evaluate_block(int dd, const LivesOffsets& lives, float* out) {
    alignas(64) static thread_local vf  ev[NUM_KEEPS];  // 29 KB: stays in L1
    alignas(64) static thread_local int ofs[DIM_S][NUM_COMBOS];

    const int* dofs = doubloon_ofs[dd];
    for (int s2 = 0; s2 < DIM_S; ++s2)
        for (int i = 0; i < NUM_COMBOS; ++i) {
            int o = lives.ofs[s2][i] + (dofs[i] & lives.mask[s2][i]);
            ofs[s2][i] = dofs[i] == DOUBLOON_WIN ? ROW_WIN : o;
        }

    vf* roll = ev + NUM_SMALL;
    for (const Batch& b : batches) {
        const int*   oa = ofs[b.s2a];
        const float* ua = U.get() + b.s1a;
        if (b.split == LANES) {
            for (int i = 0; i < NUM_COMBOS; ++i) roll[i] = (vf)_mm256_loadu_ps(ua + oa[i]);
        } else {
            const int*   ob = ofs[b.s2b];
            const float* ub = U.get() + b.s1b;
            for (int i = 0; i < NUM_COMBOS; ++i)
                roll[i] = (vf)_mm256_blendv_ps(_mm256_loadu_ps(ua + oa[i]),
                                               _mm256_loadu_ps(ub + ob[i]), (__m256)b.mask_b);
        }

        reroll_step(ev);
        reroll_step(ev);

        // First roll of the turn: all six dice.
        vf sum[4] = {};
        for (int i = 0; i < NUM_COMBOS; ++i) sum[i % 4] += roll[i] * roll_prob[i];
        vf res = 1.0f - ((sum[0] + sum[1]) + (sum[2] + sum[3]));

        for (int l = 0; l < LANES; ++l) {
            bool a  = l < b.split;
            int  s1 = (a ? b.s1a : b.s1b) + l;
            out[row_start[s1] + (a ? b.s2a : b.s2b)] = res[l];
        }
    }

    for (int s1 = 0; s1 < DIM_S; ++s1) {
        float* end = out + row_start[s1] + DIM_S - s1;
        std::fill_n(end, ROW_PAD, end[-1]);
    }
}

// -------------------------------------------------------------------------
// ANDERSON MIXING
// -------------------------------------------------------------------------

// Solve the n x n row-major system A·x = b in place (Gaussian elimination, pivoting).
static void solve_linear(double* A, double* b, int n) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int row = col+1; row < n; ++row)
            if (std::fabs(A[row*n+col]) > std::fabs(A[piv*n+col])) piv = row;
        if (piv != col) {
            for (int j = 0; j < n; ++j) std::swap(A[col*n+j], A[piv*n+j]);
            std::swap(b[col], b[piv]);
        }
        if (std::fabs(A[col*n+col]) < 1e-14) continue;
        for (int row = col+1; row < n; ++row) {
            double fac = A[row*n+col] / A[col*n+col];
            for (int j = col; j < n; ++j) A[row*n+j] -= fac * A[col*n+j];
            b[row] -= fac * b[col];
        }
    }
    for (int col = n-1; col >= 0; --col) {
        if (std::fabs(A[col*n+col]) < 1e-14) { b[col] = 0.0; continue; }
        b[col] /= A[col*n+col];
        for (int row = 0; row < col; ++row) b[row] -= A[row*n+col] * b[col];
    }
}

// History of the last M_AA evaluations g(u) and residuals g(u) - u of one lives pair.
class Anderson {
public:
    Anderson() : g_((size_t)M_AA * PAIR), f_((size_t)M_AA * PAIR) {}

    void   reset()          { count_ = 0; }
    float* next_g()         { return g(count_ % M_AA); }
    float* next_f()         { return f(count_ % M_AA); }

    // Accept the entries written via next_g/next_f and set u to the mixed iterate:
    // Σ β_j g_j with β minimising ||Σ β_j f_j||² subject to Σ β_j = 1.
    void mix(float* u) {
        ++count_;
        const int p = std::min(count_, M_AA);
        double beta[M_AA + 1] = {};
        solve_weights(p, beta);

        #pragma omp parallel for schedule(static)
        for (int dd = 0; dd < DIM_DD; ++dd) {
            const size_t o = (size_t)dd * BLOCK;
            float acc[BLOCK] = {};
            for (int j = 0; j < p; ++j) {
                const float  w  = (float)beta[j];
                const float* gj = g(j) + o;
                for (int i = 0; i < BLOCK; ++i) acc[i] += w * gj[i];
            }
            for (int i = 0; i < BLOCK; ++i) u[o + i] = std::min(1.0f, std::max(0.0f, acc[i]));
        }
    }

private:
    float* g(int slot) { return g_.data() + (size_t)slot * PAIR; }
    float* f(int slot) { return f_.data() + (size_t)slot * PAIR; }

    void solve_weights(int p, double* beta) {
        const int n = p + 1;
        double A[(M_AA+1)*(M_AA+1)] = {};
        // Reduce in block order, so that results do not depend on thread scheduling.
        std::vector<double> dots((size_t)DIM_DD * p * p);
        #pragma omp parallel for schedule(static)
        for (int dd = 0; dd < DIM_DD; ++dd)
            for (int i = 0; i < p; ++i)
                for (int j = i; j < p; ++j) {
                    const float* fi = f(i) + (size_t)dd * BLOCK;
                    const float* fj = f(j) + (size_t)dd * BLOCK;
                    double dot = 0.0;
                    #pragma omp simd reduction(+:dot)
                    for (int k = 0; k < BLOCK; ++k) dot += (double)fi[k] * fj[k];
                    dots[((size_t)dd * p + i) * p + j] = dot;
                }
        for (int dd = 0; dd < DIM_DD; ++dd)
            for (int i = 0; i < p; ++i)
                for (int j = i; j < p; ++j) A[i*n+j] += dots[((size_t)dd * p + i) * p + j];

        // Scale to unit mean diagonal, then Tikhonov-regularise: nearly parallel
        // residuals make the system close to singular.
        double mean_diag = 0.0;
        for (int i = 0; i < p; ++i) mean_diag += A[i*n+i] / p;
        const double scale = mean_diag > 0.0 ? 1.0 / mean_diag : 1.0;
        for (int i = 0; i < p; ++i) {
            for (int j = i; j < p; ++j) A[j*n+i] = A[i*n+j] = A[i*n+j] * scale;
            A[i*n+i] += 1e-6;
            A[i*n+p] = A[p*n+i] = 1.0;
        }
        beta[p] = 1.0;
        solve_linear(A, beta, n);

        // If β is numerically unstable (||β||₁ >> 1), use the newest evaluation only.
        double l1 = 0.0;
        for (int j = 0; j < p; ++j) l1 += std::fabs(beta[j]);
        if (!(l1 <= 20.0)) {
            std::fill(beta, beta + p, 0.0);
            beta[(count_ - 1) % M_AA] = 1.0;
        }
    }

    std::vector<float> g_, f_;
    int count_ = 0;
};

// -------------------------------------------------------------------------
// LAYER SOLVER
// -------------------------------------------------------------------------

// Initial guess for a lives pair, extrapolated linearly from solved neighbours.
static void init_pair(int l1, int l2) {
    // guess = p + q - r
    const float *p = nullptr, *q = nullptr, *r = nullptr;
    if (l1 > 0 && l2 > 0) {
        p = pair_table(l1-1, l2); q = pair_table(l1, l2-1); r = pair_table(l1-1, l2-1);
    } else if (l1 > 0) {
        p = q = pair_table(l1-1, 0); r = pair_table(std::max(l1-2, 0), 0);
    } else if (l2 > 0) {
        p = q = pair_table(0, l2-1); r = pair_table(0, std::max(l2-2, 0));
    }
    float* u = pair_table(l1, l2);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < PAIR; ++i)
        u[i] = p ? std::min(1.0f, std::max(0.0f, p[i] + q[i] - r[i])) : 0.5f;
}

// g[] = Bellman operator applied to every state of a lives pair.
static void evaluate_pair(const LivesOffsets& lives, float* g) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int dd = 0; dd < DIM_DD; ++dd) evaluate_block(dd, lives, g + (size_t)dd * BLOCK);
}

// Solve lives pairs (a,b) and (b,a), given all lower pairs. Returns the iteration count.
//
// Without a life lost, a turn from (a,b) leads to (b,a) and vice versa, so for a != b
// neither pair refers to itself. Updating (a,b) and then (b,a) from the fresh values
// composes two Bellman steps per iteration; the only unknown is the (b,a) half.
static int solve_layer(int a, int b, Anderson& mixer) {
    static LivesOffsets lives_ab, lives_ba;
    init_pair(a, b);
    lives_ab.build(a, b);
    if (a != b) {
        init_pair(b, a);
        lives_ba.build(b, a);
    }
    const LivesOffsets& lives = a != b ? lives_ba : lives_ab;
    float* u = pair_table(b, a);

    mixer.reset();
    for (int iter = 1; ; ++iter) {
        if (a != b) evaluate_pair(lives_ab, pair_table(a, b));

        float* g = mixer.next_g();
        float* f = mixer.next_f();
        evaluate_pair(lives, g);

        float delta = 0.0f;
        #pragma omp parallel for schedule(static) reduction(max:delta)
        for (int i = 0; i < PAIR; ++i) {
            f[i]  = g[i] - u[i];
            delta = std::max(delta, std::fabs(f[i]));
        }
        if (delta < CONVERGENCE_THRESH || iter == MAX_ITERATIONS) {
            std::memcpy(u, g, PAIR * sizeof(float));
            return iter;
        }
        mixer.mix(u);
    }
}

// -------------------------------------------------------------------------
// OUTPUT
// -------------------------------------------------------------------------

// File format: header, then float32 V[l1][l2][d1][d2][s1][s2] with full 31x31 shield
// dimensions; entries with s1+s2 > 30 are unused and hold 0.5.
static bool save_table(const char* path) {
    std::ofstream out(path, std::ios::binary);
    const uint32_t header[8] = {0x424F4F54, 1, DIM_L, DIM_L, DIM_D, DIM_D, DIM_S, DIM_S};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));

    std::vector<float> buf((size_t)DIM_DD * DIM_S * DIM_S, 0.5f);
    for (int l1 = 0; l1 < DIM_L; ++l1)
    for (int l2 = 0; l2 < DIM_L; ++l2) {
        const float* u = pair_table(l1, l2);
        for (int dd = 0; dd < DIM_DD; ++dd)
        for (int s1 = 0; s1 < DIM_S; ++s1)
        for (int s2 = 0; s2 < DIM_S - s1; ++s2)
            buf[((size_t)dd * DIM_S + s1) * DIM_S + s2] =
                1.0f - u[(size_t)dd * BLOCK + row_start[s1] + s2];
        out.write(reinterpret_cast<const char*>(buf.data()), buf.size() * sizeof(float));
    }
    out.close();
    return out.good();
}

// -------------------------------------------------------------------------
// MAIN
// -------------------------------------------------------------------------

int main() {
    const char* out_path = MISERE ? "booty_dice_misere.bin" : "booty_dice_optimal.bin";
    std::cout << "=== Booty Dice 2-Player " << (MISERE ? "Misere Solver (both trying to lose)" : "Solver")
              << " ===" << std::endl;
    const double t0 = omp_get_wtime();

    init_table();
    build_keep_lattice();
    build_doubloon_offsets();
    build_batches();
    Anderson mixer;

    std::cout << "Valid states: " << (long long)DIM_L * DIM_L * DIM_DD * NUM_BATCHES * LANES
              << "  threads: " << omp_get_max_threads()
              << "  table: " << TABLE_SIZE * sizeof(float) / (1024*1024) << " MB" << std::endl;
    std::cout << "Layer-by-layer value iteration (Anderson(" << M_AA << "))..." << std::endl;

    // Lives never increase, so a layer {(a,b),(b,a)} refers only to itself and to
    // pairs already solved when layers are processed in order of max, then min lives.
    int total_iters = 0;
    for (int b = 0; b < DIM_L; ++b)
        for (int a = 0; a <= b; ++a) {
            int iters = solve_layer(a, b, mixer);
            total_iters += iters;
            std::cout << "Layer (" << std::setw(2) << a+1 << "," << std::setw(2) << b+1 << ")"
                      << "  iters=" << std::setw(3) << iters
                      << (iters == MAX_ITERATIONS ? " [CAP]" : "      ")
                      << "  elapsed=" << std::fixed << std::setprecision(1)
                      << omp_get_wtime() - t0 << "s" << std::endl;
        }
    std::cout << "Converged. Total layer-iters=" << total_iters << std::endl;

    // Sanity checks: 10 lives + 23 doubloons vs 1 life + 0 doubloons, and the reverse.
    std::cout << std::setprecision(6)
              << "V(start) = " << value(9, 9, 5, 5, 0, 0) << std::endl
              << "V(far ahead) = " << value(9, 0, 23, 0, 0, 0)
              << "  (expect ~" << (MISERE ? "0.0" : "1.0") << ")" << std::endl
              << "V(far behind) = " << value(0, 9, 0, 23, 0, 0)
              << "  (expect ~" << (MISERE ? "1.0" : "0.0") << ")" << std::endl;

    std::cout << "Saving " << out_path << "..." << std::endl;
    if (!save_table(out_path)) {
        std::cerr << "ERROR: could not write " << out_path << std::endl;
        return 1;
    }
    std::cout << "Done. Total time: " << std::setprecision(1) << omp_get_wtime() - t0 << "s"
              << std::endl;
    return 0;
}
