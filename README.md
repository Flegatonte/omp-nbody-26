**OpenMP N-body Interaction Kernel**

*Spatial partitioning, thread-level parallelism and SIMD vectorization for cutoff-based pairwise interactions.*

A C/OpenMP implementation of the force and potential-energy calculation for a fixed three-dimensional configuration of particles. The project combines algorithmic pruning, memory-layout optimization and parallel execution rather than relying solely on parallelizing the original all-pairs loop.

**C · OpenMP · Spatial hashing · SIMD · AVX-512 · Performance optimization**

---

**Problem formulation**

Given fixed positions for 20,000 or 55,000 bodies, compute the total force on each body and the system's potential energy. A pair contributes only when its squared distance is at most the prescribed cutoff (the supplied driver uses 1,000).

For each accepted pair, the force contributions are equal and opposite, and the potential energy is accumulated once. Each distinct pair must therefore be evaluated at most once.

This is an interaction kernel for one configuration, not a time-stepping N-body simulation.

**Parallel implementation**

The implementation in [student.c](student.c) avoids testing distant pairs by building a sparse spatial grid. Cell sides are equal to the interaction cutoff radius, so only pairs within the same cell or neighboring cells are candidates.

```text
3D body coordinates
        |
        v
Spatial hash table of occupied cells
        |
        v
Pack coordinates in structure-of-arrays layout
        |
        v
Estimate candidate work + partition into ranges
        |
        v
OpenMP threads
  scalar kernel or AVX-512 kernel
  thread-private force accumulation
        |
        v
Reduce energy + merge forces
        |
        v
Restore original body order
```

| Technique | Implementation |
| :--- | :--- |
| Spatial hashing | Occupied 3D cells stored in a hash table with linear probing; only neighboring cells are searched. |
| Unique pair traversal | Lexicographic cell ordering and triangular traversal within a cell prevent double counting. |
| Memory layout | Coordinates and force components stored as separate contiguous arrays (SoA), packed by spatial cell. |
| Load balancing | Candidate pair counts estimate work; greedy weighted ranges divide work across the actual OpenMP team. |
| Thread granularity | A configurable minimum-work threshold limits team size for smaller workloads. |
| SIMD | An optional masked AVX-512 kernel evaluates eight double-precision partners per vector, with scalar fallback and remainder handling. |
| Race avoidance | Each thread accumulates forces privately; a final parallel merge assigns one owner per packed body. |
| Reduction | OpenMP reduces potential energy, while final forces are restored to the original input order. |

**Performance considerations**

The serial reference examines all pairs (quadratic candidate count). Spatial partitioning avoids interactions between non-neighboring cells, although the worst case remains quadratic for densely clustered bodies.

Thread-private force arrays remove fine-grained synchronization from the interaction kernel at the cost of memory proportional to the number of bodies times the active thread count. The weighted partition balances estimated candidate pairs, not measured execution time; actual load may still vary.

Vectorization is enabled at compile time when AVX-512F is available. The submitted [student.mk](student.mk) uses `-O3 -ffp-contract=off -fno-math-errno` and selects `-march=sapphirerapids` on x86-64. This is target-specific, not a portable runtime CPU dispatch mechanism.

**Build and run**

Requirements: a C compiler with OpenMP support, Make and Python 3 for regression tests.

```bash
make all
make test
make test FULL=1
OMP_NUM_THREADS=2 make test
```

Run the parallel kernel and serial reference on the same input:

```bash
OMP_NUM_THREADS=4 ./nbody_omp.out 20000
./nbody.out 20000
```

The supported problem sizes are 20,000 and 55,000 bodies. Run from the repository root with the supplied positions files present. Each executable writes a file named `results`; a subsequent direct run overwrites it.

On a CPU without Sapphire Rapids instruction support, use a portable build with an OpenMP-capable compiler:

```bash
make clean
make CFLAGS="-Wall -O3 -ffp-contract=off -fno-math-errno"
```

A compiler that does not enable AVX-512F will use the scalar interaction kernel. On systems where GCC is installed under a different executable name, set `CC` accordingly.

**Validation and benchmarking**

The supplied tests compare computed forces and potential energy with reference outputs using numerical tolerances. The driver also reports computation time.

For reproducible evaluation, compare the serial reference and parallel implementation for both input sizes, with identical compiler settings and multiple thread counts. Record the processor, compiler, active thread count, runtime, speedup and efficiency. The configured thread cap may select fewer threads than requested because the implementation estimates whether sufficient work exists.

The repository documents the optimization strategy and test procedure; no unverified throughput, speedup or passing test result is asserted here.

**Academic context and attribution**

Student implementation: **Gloria Fiammengo** · MSc Computer Science, Sapienza University of Rome · 2026.

Original assignment: **OpenMP N-body interactions exercise**. The serial reference, parallel driver, headers, Makefile, test harness and fixtures were supplied as course material. The student's permitted implementation files are `student.c` and `student.mk`.

The supplied educational material is not claimed as original student work. Its copyright remains with its respective rights holders. No separate license file was found in the repository; this README does not grant a license to redistribute the course framework.
