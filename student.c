#include "student.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <omp.h>
#include <inttypes.h>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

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
    unsigned offset;       /* first body in the packed spatial order */
    double *x, *y, *z;     /* contiguous slices of the position arrays */
    unsigned *indices;    /* original body indices */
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

/* One reference body versus a contiguous range in a neighboring cell.
   AVX-512 masked vector kernel on supported targets, scalar fallback.
   Each destination force index in the inner loop is distinct. */
static double interact_row(double xi, double yi, double zi,
                           const double *restrict x,
                           const double *restrict y,
                           const double *restrict z,
                           double *restrict fx, double *restrict fy,
                           double *restrict fz, unsigned begin,
                           unsigned count, double cut2,
                           double *outx, double *outy, double *outz)
{
    double sx = 0.0, sy = 0.0, sz = 0.0, ene = 0.0;
    unsigned v = begin;
#if defined(__AVX512F__)
    /* Eight distinct partners per vector. Masked arithmetic and stores
       leave rejected pairs untouched. */
    const __m512d vx = _mm512_set1_pd(xi), vy = _mm512_set1_pd(yi);
    const __m512d vz = _mm512_set1_pd(zi), vc = _mm512_set1_pd(cut2);
    const __m512d one = _mm512_set1_pd(1.0);
    __m512d ax = _mm512_setzero_pd(), ay = ax, az = ax, ae = ax;
    for (; count - v >= 8; v += 8) {
        __m512d rx = _mm512_sub_pd(vx, _mm512_loadu_pd(x + v));
        __m512d ry = _mm512_sub_pd(vy, _mm512_loadu_pd(y + v));
        __m512d rz = _mm512_sub_pd(vz, _mm512_loadu_pd(z + v));
        __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(rx,rx),
                            _mm512_mul_pd(ry,ry)), _mm512_mul_pd(rz,rz));
        __mmask8 valid = _mm512_cmp_pd_mask(d2, vc, _CMP_LE_OQ);
        if (!valid) continue;
        __m512d d = _mm512_maskz_sqrt_pd(valid, d2);
        __m512d inv = _mm512_maskz_div_pd(valid, one, d);
        __m512d inv3 = _mm512_mul_pd(_mm512_mul_pd(inv, inv), inv);
        /* Positive displacement times 1/r^3; the reference body receives
           the negative contribution and each partner the positive one. */
        __m512d tx = _mm512_maskz_mul_pd(valid, rx, inv3);
        __m512d ty = _mm512_maskz_mul_pd(valid, ry, inv3);
        __m512d tz = _mm512_maskz_mul_pd(valid, rz, inv3);
        ax = _mm512_sub_pd(ax, tx); ay = _mm512_sub_pd(ay, ty);
        az = _mm512_sub_pd(az, tz); ae = _mm512_sub_pd(ae, inv);
        _mm512_mask_storeu_pd(fx+v, valid, _mm512_add_pd(_mm512_maskz_loadu_pd(valid, fx+v), tx));
        _mm512_mask_storeu_pd(fy+v, valid, _mm512_add_pd(_mm512_maskz_loadu_pd(valid, fy+v), ty));
        _mm512_mask_storeu_pd(fz+v, valid, _mm512_add_pd(_mm512_maskz_loadu_pd(valid, fz+v), tz));
    }
    sx = _mm512_reduce_add_pd(ax); sy = _mm512_reduce_add_pd(ay);
    sz = _mm512_reduce_add_pd(az); ene = _mm512_reduce_add_pd(ae);
#endif
    /* Scalar remainder and portable fallback. */
    for (; v < count; ++v) {
        double rx = xi - x[v], ry = yi - y[v], rz = zi - z[v];
        double d2 = rx*rx + ry*ry + rz*rz;
        if (d2 <= cut2) {
            double d = sqrt(d2), inv = 1.0 / d;
            double inv3 = inv * inv * inv;
            double tx = rx * inv3, ty = ry * inv3, tz = rz * inv3;
            sx -= tx; sy -= ty; sz -= tz;
            fx[v] += tx; fy[v] += ty; fz[v] += tz;
            ene -= inv;
        }
    }
    /* Return the three partial sums to the caller. */
    *outx = sx;
    *outy = sy;
    *outz = sz;
    return ene;
}

/* Same cell-pair traversal and weighted ranges as V2. */
static double process_range(HashTable *table, WorkRange range,
                            double cut2, double *fx, double *fy, double *fz)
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
                        /* Cells are filled in increasing original index order.
                           In the same cell, v > u counts each pair once. */
                        unsigned begin = a == b ? u + 1 : 0;
                        unsigned i = a->offset + u;
                        double sx, sy, sz;
                        ene += interact_row(a->x[u], a->y[u], a->z[u],
                                            b->x, b->y, b->z,
                                            fx + b->offset, fy + b->offset,
                                            fz + b->offset, begin, b->count,
                                            cut2, &sx, &sy, &sz);
                        fx[i] += sx;
                        fy[i] += sy;
                        fz[i] += sz;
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

    /* 2. Exclusive prefix sum of cell populations. Four backing arrays
       provide contiguous per-cell slices without many small allocations. */
    double *positions = checked_calloc((size_t)nbodies * 3, sizeof(double));
    double *x = positions, *y = x + nbodies, *z = y + nbodies;
    unsigned *indices = checked_calloc(nbodies, sizeof(*indices));
    unsigned offset = 0;
    for (size_t s = 0; s < table.capacity; ++s) {
        Cell *cell = &table.slots[s];
        if (!cell->count) continue;
        cell->offset = offset;
        cell->x = x + offset;
        cell->y = y + offset;
        cell->z = z + offset;
        cell->indices = indices + offset;
        offset += cell->count;
    }

    /* 3. Fill coordinates and original indices in spatial order. */
    for (unsigned i = 0; i < nbodies; ++i) {
        Coord c = body_coord(pos[i], L);
        Cell *cell = find_slot(&table, c);
        unsigned u = cell->inserted++;
        cell->x[u] = pos[i][0];
        cell->y[u] = pos[i][1];
        cell->z[u] = pos[i][2];
        cell->indices[u] = i;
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
    double **private_forces = NULL;

    /* 5. Partition using the actual team size, then execute in parallel. */
    #pragma omp parallel num_threads(requested) if(requested > 1) reduction(+:ene)
    {
        int actual = omp_get_num_threads();
        int tid = omp_get_thread_num();
        #pragma omp single
        {
            build_ranges(&table, nbodies, total, actual, ranges);
            private_forces = checked_calloc((size_t)actual,
                                            sizeof(*private_forces));
#ifdef NBODY_DIAGNOSTICS
            fprintf(stderr, "Candidates: %" PRIu64 "; threads: %d\n", total, actual);
            for (int t = 0; t < actual; ++t)
                fprintf(stderr, "Thread %d: %" PRIu64 " candidate pairs\n",
                        t, ranges[t].weight);
#endif
        } /* implicit barrier publishes all ranges */
        /* Even one thread needs spatially ordered SoA force storage. */
        double *local = checked_calloc((size_t)nbodies * 3, sizeof(*local));
        double *fx = local, *fy = fx + nbodies, *fz = fy + nbodies;
        private_forces[tid] = local;
        ene += process_range(&table, ranges[tid], cut2, fx, fy, fz);

        #pragma omp barrier

        /* One owner per packed body; restore the original output order. */
        #pragma omp for schedule(static)
        for (unsigned i = 0; i < nbodies; ++i) {
            double sx = private_forces[0][i];
            double sy = private_forces[0][(size_t)nbodies + i];
            double sz = private_forces[0][(size_t)nbodies * 2 + i];
            for (int t = 1; t < actual; ++t) {
                sx += private_forces[t][i];
                sy += private_forces[t][(size_t)nbodies + i];
                sz += private_forces[t][(size_t)nbodies * 2 + i];
            }
            unsigned original = indices[i];
            forces[original][0] += sx;
            forces[original][1] += sy;
            forces[original][2] += sz;
        } /* implicit barrier protects the private arrays until all reads finish */
        free(local);
    }
    free(private_forces);
    free(ranges);

    /* 6. Release auxiliary data; forces retain their original ordering. */
    free(indices);
    free(positions);
    free(table.slots);
    return ene;
}
