#include "student.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <inttypes.h>

/* Provisional minimum estimated candidate pairs per requested thread. */
#ifndef MIN_WORK_PER_THREAD
#define MIN_WORK_PER_THREAD UINT64_C(1000000)
#endif

typedef struct {
    int64_t x, y, z;
} Coord;

typedef struct {
    Coord coord;
    unsigned count;       /* count == 0: empty hash slot */
    unsigned inserted;
    unsigned *indices;
    uint64_t external;     /* bodies in lexicographically later neighboring cells */
} Cell;

typedef struct {
    Cell *slots;
    size_t capacity;
} HashTable;

/* Half-open range in (hash slot, local body index) traversal order. */
typedef struct {
    size_t slot;
    unsigned index;
} Boundary;

typedef struct {
    Boundary start, end;
    uint64_t weight;
} WorkRange;

static void *checked_calloc(size_t n, size_t size)
{
    void *p = calloc(n, size);
    if (!p) {
        fprintf(stderr, "Cannot allocate N-body auxiliary memory\n");
        exit(EXIT_FAILURE);
    }
    return p;
}

static Coord body_coord(const double p[3], double L)
{
    Coord c = {(int64_t)floor(p[0] / L),
               (int64_t)floor(p[1] / L),
               (int64_t)floor(p[2] / L)};
    return c;
}

static int coord_equal(Coord a, Coord b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

static int coord_less(Coord a, Coord b)
{
    if (a.x != b.x) return a.x < b.x;
    if (a.y != b.y) return a.y < b.y;
    return a.z < b.z;
}

/* Mix signed coordinates using unsigned arithmetic (defined wraparound). */
static uint64_t mix(uint64_t x)
{
    x ^= x >> 30;
    x *= UINT64_C(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x *= UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static size_t hash_coord(Coord c, size_t capacity)
{
    uint64_t h = mix((uint64_t)c.x);
    h = mix(h ^ (uint64_t)c.y);
    h = mix(h ^ (uint64_t)c.z);
    return (size_t)h & (capacity - 1);
}

/* Linear probing. Return the matching slot, or the first empty slot. */
static Cell *find_slot(HashTable *table, Coord c)
{
    size_t s = hash_coord(c, table->capacity);
    while (table->slots[s].count != 0 &&
           !coord_equal(table->slots[s].coord, c)) {
        s = (s + 1) & (table->capacity - 1);
    }
    return &table->slots[s];
}

static double interaction(unsigned i, unsigned j, double (*pos)[3],
                          double cut2, double (*forces)[3])
{
    double rij[3], d2 = 0.0;
    for (unsigned k = 0; k < 3; ++k) {
        rij[k] = pos[i][k] - pos[j][k];
        d2 += rij[k] * rij[k];
    }
    if (d2 <= cut2) {
        double d = sqrt(d2), d3 = d * d2;
        for (unsigned k = 0; k < 3; ++k) {
            double f = -rij[k] / d3;
            forces[i][k] += f;
            forces[j][k] -= f;
        }
        return -1.0 / d;
    }
    return 0.0;
}

/* Exact number of candidate pairs assigned to each cell. */
static uint64_t estimate_work(HashTable *table)
{
    uint64_t total = 0;
    for (size_t s = 0; s < table->capacity; ++s) {
        Cell *a = &table->slots[s];
        if (!a->count) continue;
        a->external = 0;
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    Coord c = {a->coord.x + dx, a->coord.y + dy,
                               a->coord.z + dz};
                    if (!coord_less(a->coord, c)) continue;
                    a->external += find_slot(table, c)->count;
                }
        uint64_t n = a->count;
        total += n * (n - 1) / 2 + n * a->external;
    }
    return total;
}

/* Find the next occupied slot, or the end sentinel. */
static Boundary first_body(const HashTable *table, size_t s)
{
    while (s < table->capacity && !table->slots[s].count) ++s;
    return (Boundary){s, 0};
}

static Boundary next_body(const HashTable *table, Boundary p)
{
    if (p.index + 1 < table->slots[p.slot].count) {
        ++p.index;
        return p;
    }
    return first_body(table, p.slot + 1);
}

static uint64_t body_weight(const HashTable *table, Boundary p)
{
    const Cell *a = &table->slots[p.slot];
    return a->external + (a->count - p.index - 1);
}

/* Greedy V1: target = remaining work / remaining threads.
   Do not consume the last body reserved for a future nonempty range. */
static void build_ranges(const HashTable *table, unsigned nbodies,
                         uint64_t total, int threads, WorkRange *ranges)
{
    Boundary p = first_body(table, 0);
    unsigned bodies_left = nbodies;
    uint64_t work_left = total;

    for (int t = 0; t < threads; ++t) {
        int remaining = threads - t;
        ranges[t].start = p;
        uint64_t load = 0;
        if (remaining == 1) {
            /* Last range owns every remaining body, including zero-weight ones. */
            p = (Boundary){table->capacity, 0};
            load = work_left;
        } else {
            long double target = (long double)work_left / remaining;
            unsigned used = 0;
            while (bodies_left > (unsigned)(remaining - 1)) {
                uint64_t w = body_weight(table, p);
                /* A range must contain at least one body. On a tie,
                   choose the earlier boundary. */
                if (used && (long double)load + w > target &&
                    target - (long double)load <=
                        (long double)load + w - target)
                    break;
                load += w;
                p = next_body(table, p);
                --bodies_left;
                ++used;
                if ((long double)load >= target) break;
            }
        }
        ranges[t].end = p;
        ranges[t].weight = load;
        work_left -= load;
    }
}

/* Same cell-pair traversal as the serial baseline, restricted to
   the reference bodies belonging to this range. */
static double process_range(HashTable *table, WorkRange range,
                            double (*pos)[3], double cut2,
                            double (*forces)[3])
{
    double ene = 0.0;
    for (size_t s = range.start.slot;
         s < table->capacity && s <= range.end.slot; ++s) {
        Cell *a = &table->slots[s];
        if (!a->count) continue;
        unsigned lo = s == range.start.slot ? range.start.index : 0;
        unsigned hi = s == range.end.slot ? range.end.index : a->count;
        if (lo >= hi) continue;

        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    Coord c = {a->coord.x + dx, a->coord.y + dy,
                               a->coord.z + dz};
                    if (coord_less(c, a->coord)) continue;
                    Cell *b = find_slot(table, c);
                    if (!b->count) continue;
                    for (unsigned u = lo; u < hi; ++u) {
                        for (unsigned v = 0; v < b->count; ++v) {
                            unsigned i = a->indices[u];
                            unsigned j = b->indices[v];
                            if (a == b && j <= i) continue;
                            ene += interaction(i, j, pos, cut2, forces);
                        }
                    }
                }
    }
    return ene;
}

double student_nbody(unsigned nbodies, double (*pos)[3], double cut2,
                     double (*forces)[3])
{
    double ene = 0.0;
    if (nbodies < 2) return ene;

    /* The exercise uses cut2 = 1000. Fall back for degenerate cutoffs. */
    if (!(cut2 > 0.0) || !isfinite(cut2)) {
        for (unsigned i = 0; i < nbodies; ++i)
            for (unsigned j = i + 1; j < nbodies; ++j)
                ene += interaction(i, j, pos, cut2, forces);
        return ene;
    }
    double L = sqrt(cut2);

    /* At most nbodies occupied cells; keep load factor <= 1/2. */
    HashTable table = {NULL, 1};
    while (table.capacity / 2 < nbodies) table.capacity *= 2;
    table.slots = checked_calloc(table.capacity, sizeof(Cell));

    /* 1. Count bodies in each occupied cell. */
    for (unsigned i = 0; i < nbodies; ++i) {
        Coord c = body_coord(pos[i], L);
        Cell *cell = find_slot(&table, c);
        if (cell->count == 0) cell->coord = c;
        ++cell->count;
    }

    /* 2. Allocate exactly enough indices for each cell. */
    for (size_t s = 0; s < table.capacity; ++s) {
        Cell *cell = &table.slots[s];
        if (cell->count != 0)
            cell->indices = checked_calloc(cell->count, sizeof(unsigned));
    }

    /* 3. Fill arrays with original body indices. */
    for (unsigned i = 0; i < nbodies; ++i) {
        Coord c = body_coord(pos[i], L);
        Cell *cell = find_slot(&table, c);
        cell->indices[cell->inserted++] = i;
    }

    /* 4. Estimate the candidate workload and choose team size. */
    uint64_t total = estimate_work(&table);
    int requested = omp_get_max_threads();
    if ((uint64_t)requested > nbodies) requested = (int)nbodies;
    /* A zero threshold explicitly disables the granularity restriction. */
#if MIN_WORK_PER_THREAD > 0
    uint64_t useful = total / MIN_WORK_PER_THREAD;
    if (useful < (uint64_t)requested)
        requested = useful > 0 ? (int)useful : 1;
#endif
    WorkRange *ranges = checked_calloc((size_t)requested, sizeof(*ranges));

    /* Shared directory of pointers; each thread owns one force array. */
    double (**private_forces)[3] = NULL;

    /* 5. Partition using the actual team size, then execute in parallel. */
    #pragma omp parallel num_threads(requested) if(requested > 1) reduction(+:ene)
    {
        int actual = omp_get_num_threads();
        int tid = omp_get_thread_num();
        #pragma omp single
        {
            build_ranges(&table, nbodies, total, actual, ranges);
            if (actual > 1)
                private_forces = checked_calloc((size_t)actual,
                                                sizeof(*private_forces));
#ifdef NBODY_DIAGNOSTICS
            fprintf(stderr, "Candidates: %" PRIu64 "; threads: %d\n", total, actual);
            for (int t = 0; t < actual; ++t)
                fprintf(stderr, "Thread %d: %" PRIu64 " candidate pairs\n",
                        t, ranges[t].weight);
#endif
        } /* implicit barrier publishes all ranges */
        if (actual == 1) {
            /* No competing writers: accumulate directly in the output. */
            ene += process_range(&table, ranges[tid], pos, cut2, forces);
        } else {
            /* Allocate and initialize this thread's complete force array. */
            double (*local)[3] = checked_calloc(nbodies, sizeof(*local));
            private_forces[tid] = local;

            ene += process_range(&table, ranges[tid], pos, cut2, local);

            /* Publish every pointer and all partial forces before merging. */
            #pragma omp barrier

            /* Each output body is written by exactly one thread. */
            #pragma omp for schedule(static)
            for (unsigned i = 0; i < nbodies; ++i) {
                for (unsigned k = 0; k < 3; ++k) {
                    double sum = private_forces[0][i][k];
                    for (int t = 1; t < actual; ++t)
                        sum += private_forces[t][i][k];
                    forces[i][k] += sum;
                }
            } /* implicit barrier: no reader still uses local arrays */

            free(local);
        }
    }
    free(private_forces);
    free(ranges);

    /* 6. Release auxiliary data; forces retain their original ordering. */
    for (size_t s = 0; s < table.capacity; ++s)
        free(table.slots[s].indices);
    free(table.slots);
    return ene;
}
