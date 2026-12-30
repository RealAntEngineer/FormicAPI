package com.rae.exemple.operators_backend;

import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuPaddedCSRMatrixD;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuPaddedCSRMatrixF;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdPaddedCSRMatrixF;
import com.rae.formicapi.foundation.math.operators.linear.Matrix;
import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import com.rae.formicapi.foundation.math.operators.vectors.WorkingBuffer;
import com.rae.formicapi.foundation.math.solvers.BiCGStab;
import com.rae.formicapi.foundation.math.solvers.ConjugateGradient;

import javax.annotation.Nullable;
import java.util.ArrayList;
import java.util.List;
import java.util.function.IntFunction;

/**
 * Real-world use of the solvers: steady 3D diffusion / convection-diffusion on an
 * {@code n x n x n} grid (7-point stencil, Dirichlet boundary), solved with
 * {@link ConjugateGradient} and {@link BiCGStab} on three backends:
 * double (scalar), float (scalar) and float (SIMD).
 *
 * <p>Two problems:
 * <ul>
 *     <li><b>Poisson</b> ({@code -Laplace(u) = f}): symmetric positive definite, so both
 *     CG and BiCGStab apply.</li>
 *     <li><b>Convection-diffusion</b>: adds a convection term along x, which makes the
 *     matrix non-symmetric. CG is not valid there, so only BiCGStab runs.</li>
 * </ul>
 *
 * <p>The right-hand side is {@code b = A * xTrue} for a known smooth {@code xTrue}, so every
 * solve reports the true error and not just the residual.
 *
 * <p>Working buffers are allocated once per backend and reused by the timed solves, as the
 * solvers' pre-allocated overloads intend. Each case runs one untimed solve first so the JIT
 * settles, then {@code repeats} timed solves from a zero initial guess; the best time is reported.
 *
 * <p>Usage: {@code SolverExample [n] [threads] [relTol] [maxIter] [repeats] [backend]}
 * <ul>
 *     <li>{@code n}        grid edge, rows = n^3 (default 64)</li>
 *     <li>{@code threads}  CpuExecutor workers; 1 = serial (default 4)</li>
 *     <li>{@code relTol}   stop when {@code ||r|| < relTol * ||b||} (default 1e-4; float
 *     backends cannot go much below ~1e-6)</li>
 *     <li>{@code maxIter}  iteration cap (default 2000)</li>
 *     <li>{@code repeats}  timed solves per case (default 3)</li>
 *     <li>{@code backend}  all | double | float | simd (default all). Running one backend per
 *     JVM gives cleaner numbers: the solvers' vector calls are shared by all backends, so
 *     running several in one JVM makes those call sites megamorphic.</li>
 * </ul>
 *
 * <p>Run with {@code --add-modules jdk.incubator.vector} (the SIMD classes need it).
 */
public final class SolverExample {

    private static final int ENTRIES_PER_ROW = 7;

    private record Backend(String name, MutableMatrix matrix, IntFunction<RealVector> newVector) {
    }

    /** One solver call; buffers are captured by the implementation, so only the system is passed. */
    private interface Solve {
        int run(Matrix A, RealVector x, RealVector b, double tol);
    }

    private record Outcome(String backend, int iterations, double millis, double relResidual, double maxError) {
        double millisPerIteration() {
            return iterations == 0 ? 0 : millis / iterations;
        }
    }

    private SolverExample() {
    }

    public static void main(String[] args) {
        int    n        = args.length > 0 ? Integer.parseInt(args[0]) : 64;
        int    threads  = args.length > 1 ? Integer.parseInt(args[1]) : 1;
        double relTol   = args.length > 2 ? Double.parseDouble(args[2]) : 1e-4;
        int    maxIter  = args.length > 3 ? Integer.parseInt(args[3]) : 2000;
        int    repeats  = args.length > 4 ? Integer.parseInt(args[4]) : 30;
        String filter   = args.length > 5 ? args[5] : "all";

        int rows = n * n * n;
        System.out.printf("grid=%d^3 rows=%d threads=%d relTol=%.1e maxIter=%d repeats=%d backend=%s%n",
                          n, rows, threads, relTol, maxIter, repeats, filter);

        // threads == 1: an executor whose threshold is never reached, so every operation runs
        // serially on the calling thread (the scalar float classes need an executor to be set).
        try (CpuExecutor executor = threads > 1 ? new CpuExecutor(threads) : null) {

            runProblem("Poisson (symmetric positive definite)", n, 0.0, executor, filter, relTol, maxIter, repeats, true);
            runProblem("Convection-diffusion (non-symmetric)", n, 0.4, executor, filter, relTol, maxIter, repeats, false);
        }
    }

    private static void runProblem(String title, int n, double convection, @Nullable CpuExecutor executor, String filter,
                                   double relTol, int maxIter, int repeats, boolean symmetric) {
        System.out.println();
        System.out.println("=== " + title + " ===");

        int rows = n * n * n;

        List<Backend> backends = createBackends(rows, executor, filter);
        for (Backend backend : backends)
            assemble(backend.matrix(), n, convection);

        List<Outcome> cg    = new ArrayList<>();
        List<Outcome> bicg  = new ArrayList<>();

        for (Backend backend : backends) {
            // Buffers live as long as the backend: no allocation inside the solves.
            WorkingBuffer<RealVector> cgBuffer = new WorkingBuffer<>(3, () -> backend.newVector().apply(rows));
            WorkingBuffer<RealVector> nBuffer  = new WorkingBuffer<>(4, () -> backend.newVector().apply(rows));
            WorkingBuffer<RealVector> mBuffer  = new WorkingBuffer<>(2, () -> backend.newVector().apply(rows));

            if (symmetric) {
                cg.add(measure(backend, n, relTol, repeats,
                        (A, x, b, tol) -> ConjugateGradient.solve(A, x, b, maxIter, tol, cgBuffer)));
            }
            bicg.add(measure(backend, n, relTol, repeats,
                    (A, x, b, tol) -> BiCGStab.solve(A, x, b, maxIter, tol, null, null, nBuffer, mBuffer)));
        }

        if (symmetric) print("ConjugateGradient", cg);
        print("BiCGStab", bicg);
    }

    private static List<Backend> createBackends(int rows, @Nullable CpuExecutor executor, String filter) {
        List<Backend> list = new ArrayList<>();

        if (filter.equals("all") || filter.equals("double")) {
            CpuPaddedCSRMatrixD matrix = new CpuPaddedCSRMatrixD(rows, rows, ENTRIES_PER_ROW);
            matrix.setExecutor(executor);
            list.add(new Backend("double scalar", matrix, size -> {
                CpuDoubleVector v = new CpuDoubleVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (filter.equals("all") || filter.equals("float")) {
            CpuPaddedCSRMatrixF matrix = new CpuPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);
            matrix.setExecutor(executor);
            list.add(new Backend("float scalar", matrix, size -> {
                CpuFloatVector v = new CpuFloatVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (filter.equals("all") || filter.equals("simd")) {
            CpuSimdPaddedCSRMatrixF matrix = new CpuSimdPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);
            matrix.setExecutor(executor);
            list.add(new Backend("float SIMD", matrix, size -> {
                CpuSimdFloatVector v = new CpuSimdFloatVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (list.isEmpty())
            throw new IllegalArgumentException("backend must be all, double, float or simd");
        return list;
    }

    /**
     * 7-point stencil: center 6, off-diagonals -1 (Dirichlet: a neighbor outside the grid is simply
     * absent). {@code convection} skews the x coefficients ({@code -1 - c} / {@code -1 + c}), which
     * makes the matrix non-symmetric while keeping it (weakly) diagonally dominant for |c| <= 1.
     */
    private static void assemble(MutableMatrix matrix, int n, double convection) {
        double[] values = new double[ENTRIES_PER_ROW];
        int[]    cols   = new int[ENTRIES_PER_ROW];

        for (int z = 0; z < n; z++) {
            for (int y = 0; y < n; y++) {
                for (int x = 0; x < n; x++) {
                    int row   = x + n * (y + n * z);
                    int count = 0;

                    cols[count] = row;
                    values[count++] = 6.0;

                    if (x > 0) {
                        cols[count] = row - 1;
                        values[count++] = -1.0 - convection;
                    }
                    if (x < n - 1) {
                        cols[count] = row + 1;
                        values[count++] = -1.0 + convection;
                    }
                    if (y > 0) {
                        cols[count] = row - n;
                        values[count++] = -1.0;
                    }
                    if (y < n - 1) {
                        cols[count] = row + n;
                        values[count++] = -1.0;
                    }
                    if (z > 0) {
                        cols[count] = row - n * n;
                        values[count++] = -1.0;
                    }
                    if (z < n - 1) {
                        cols[count] = row + n * n;
                        values[count++] = -1.0;
                    }

                    // Only the first `count` entries are real; setRow pads the rest.
                    matrix.setRow(row, values, cols, count);
                }
            }
        }
    }

    private static Outcome measure(Backend backend, int n, double relTol, int repeats, Solve solver) {
        int    rows = n * n * n;
        Matrix A    = backend.matrix();

        // Known smooth solution; b = A * xTrue.
        RealVector xTrue = backend.newVector().apply(rows);
        for (int z = 0; z < n; z++)
            for (int y = 0; y < n; y++)
                for (int x = 0; x < n; x++)
                    xTrue.set(Math.sin(0.15 * x) + 0.5 * Math.cos(0.10 * y) + 0.02 * z, x + n * (y + n * z));

        RealVector b = backend.newVector().apply(rows);
        A.apply(xTrue, b);

        RealVector x   = backend.newVector().apply(rows);
        RealVector tmp = backend.newVector().apply(rows);

        double bNorm = Math.sqrt(b.dot(b));
        double tol   = relTol * bNorm;

        // Untimed warmup solve: lets the JIT compile the kernels before measuring.
        x.clear();
        solver.run(A, x, b, tol);

        double best       = Double.MAX_VALUE;
        int    iterations = 0;
        for (int i = 0; i < repeats; i++) {
            x.clear();
            long start = System.nanoTime();
            iterations = solver.run(A, x, b, tol);
            best = Math.min(best, (System.nanoTime() - start) / 1_000_000.0);
        }

        // True residual and true error, computed from scratch (not the solver's recurrence).
        A.apply(x, tmp);
        tmp.subtract(b);
        double relResidual = Math.sqrt(tmp.dot(tmp)) / bNorm;

        double maxError = 0;
        for (int i = 0; i < rows; i++)
            maxError = Math.max(maxError, Math.abs(x.get(i) - xTrue.get(i)));

        return new Outcome(backend.name(), iterations, best, relResidual, maxError);
    }

    private static void print(String solver, List<Outcome> outcomes) {
        System.out.println();
        System.out.println(solver);
        System.out.printf("  %-14s %6s %10s %11s %14s %12s %9s%n",
                          "backend", "iters", "best ms", "ms/iter", "|b-Ax|/|b|", "max|x-x*|", "vs float");

        // Per-iteration speedup against the scalar float backend (iteration counts differ a little
        // between precisions, so total time alone would be misleading).
        double reference = 0;
        for (Outcome o : outcomes)
            if (o.backend().equals("float scalar")) reference = o.millisPerIteration();

        for (Outcome o : outcomes) {
            String speedup = reference > 0 && o.millisPerIteration() > 0
                    ? String.format("%.2fx", reference / o.millisPerIteration()) : "-";
            System.out.printf("  %-14s %6d %10.2f %11.4f %14.2e %12.2e %9s%n",
                              o.backend(), o.iterations(), o.millis(), o.millisPerIteration(),
                              o.relResidual(), o.maxError(), speedup);
        }
    }
}