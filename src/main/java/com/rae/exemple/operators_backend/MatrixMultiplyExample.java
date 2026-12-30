package com.rae.exemple.operators_backend;

import com.rae.formicapi.foundation.math.operators.backend.cpu.*;
import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.linear.PaddedCSRMatrixD;
import com.rae.formicapi.foundation.math.operators.linear.PaddedCSRMatrixF;

import java.io.IOException;
import java.util.Random;

/**
 * Serial vs parallel vs SIMD sparse matrix-vector multiply on a 7-point stencil
 * (nx*ny*nz rows), meant to be run from a {@code main} and attached to a profiler.
 *
 * <p>Usage: {@code MatrixMultiplyExample [mode] [threads] [n] [iterations] [rounds] [warmup]}
 * <ul>
 *     <li>{@code mode}       serial | parallel | both (default both). Use a single mode when profiling,
 *                            so the other path doesn't pollute the flame graph.</li>
 *     <li>{@code threads}    CpuExecutor worker count (default 8)</li>
 *     <li>{@code n}          grid edge: rows = n^3 (default 128)</li>
 *     <li>{@code iterations} applies per timed round (default 100)</li>
 *     <li>{@code rounds}     timed rounds, each printed separately (default 5)</li>
 *     <li>{@code warmup}     untimed applies before measuring, lets the JIT settle (default 20)</li>
 * </ul>
 *
 * <p>Cases per mode:
 * <ul>
 *     <li>serial:   serialD, serialF, simdSerialF (SIMD on one thread, no executor parallelism)</li>
 *     <li>parallel: parallelD, parallelF, simdParallelF (SIMD inside each worker)</li>
 * </ul>
 *
 * <p>The SIMD cases need {@code --add-modules jdk.incubator.vector} on the java command line.
 *
 * <p>Add {@code -Dprofile.wait=true} to pause before the timed section so a
 * profiler (async-profiler, JFR, VisualVM) can be attached after warmup.
 * Example: {@code java --add-modules jdk.incubator.vector -Dprofile.wait=true ... MatrixMultiplyExample parallel 4 64 5000 10}
 *
 * <p>Extra imports needed for the SIMD cases (same package as the other Cpu* classes):
 * {@code CpuSimdFloatVector}, {@code CpuSimdPaddedCSRMatrixF}.
 */
public final class MatrixMultiplyExample {

    private static final int ENTRIES_PER_ROW = 7;

    private MatrixMultiplyExample() {
    }

    public static void main(String[] args) throws IOException {
        String mode       = args.length > 0 ? args[0] : "both";
        int    threads    = args.length > 1 ? Integer.parseInt(args[1]) : 4;
        int    n          = args.length > 2 ? Integer.parseInt(args[2]) : 150;
        int    iterations = args.length > 3 ? Integer.parseInt(args[3]) : 10;
        int    rounds     = args.length > 4 ? Integer.parseInt(args[4]) : 5;
        int    warmup     = args.length > 5 ? Integer.parseInt(args[5]) : 20;

        boolean runSerial   = mode.equals("serial") || mode.equals("both");
        boolean runParallel = mode.equals("parallel") || mode.equals("both");
        if (!runSerial && !runParallel)
            throw new IllegalArgumentException("mode must be serial, parallel or both");

        int rows = n * n * n;
        System.out.printf("mode=%s threads=%d rows=%d iterations=%d rounds=%d warmup=%d%n",
                mode, threads, rows, iterations, rounds, warmup);

        // ---- setup (not part of the measured/profiled section) ----
        CpuPaddedCSRMatrixD     matrix     = new CpuPaddedCSRMatrixD(rows, rows, ENTRIES_PER_ROW);
        CpuPaddedCSRMatrixF     matrixF    = new CpuPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);
        CpuSimdPaddedCSRMatrixF matrixSimd = new CpuSimdPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);

        PaddedCSRMatrixD matrixSerial  = new PaddedCSRMatrixD(rows, rows, ENTRIES_PER_ROW);
        PaddedCSRMatrixF matrixSerialF = new PaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);

        Random   random  = new Random(42);
        double[] values  = new double[ENTRIES_PER_ROW];
        int[]    indices = new int[ENTRIES_PER_ROW];

        generateMatrix(n, n, n, indices, values, random, matrix, matrixSerial);
        // The float matrices share one random stream so they hold identical values
        // (lets us check the SIMD result against the scalar float result below).
        generateMatrix(n, n, n, indices, values, random, matrixF, matrixSerialF, matrixSimd);

        CpuDoubleVector x = new CpuDoubleVector(rows);
        for (int i = 0; i < rows; i++)
            x.array()[i] = random.nextDouble();

        // FIX: this loop used to write into x.array() again, leaving xF all zeros.
        CpuFloatVector xF = new CpuFloatVector(rows);
        for (int i = 0; i < rows; i++)
            xF.array()[i] = random.nextFloat();

        CpuSimdFloatVector xSimd = new CpuSimdFloatVector(rows);
        System.arraycopy(xF.array(), 0, xSimd.array(), 0, rows);

        CpuDoubleVector    serial        = new CpuDoubleVector(rows);
        CpuFloatVector     serialF       = new CpuFloatVector(rows);
        CpuDoubleVector    parallel      = new CpuDoubleVector(rows);
        CpuFloatVector     parallelF     = new CpuFloatVector(rows);
        CpuSimdFloatVector simdSerialF   = new CpuSimdFloatVector(rows);
        CpuSimdFloatVector simdParallelF = new CpuSimdFloatVector(rows);


        // ---- serial ----
        if (runSerial) {
            run("serialD", rows, iterations, rounds, warmup, () -> matrixSerial.apply(x, serial));
            run("serialF", rows, iterations, rounds, warmup, () -> matrixSerialF.apply(xF, serialF));
            matrixSimd.setExecutor(null);
            run("simdSerialF", rows, iterations, rounds, warmup, () -> matrixSimd.apply(xSimd, simdSerialF));

        }

        // ---- parallel ----
        if (runParallel) {
            try (CpuExecutor executor = new CpuExecutor(threads)) {
                matrix.setExecutor(executor);
                matrixF.setExecutor(executor);
                matrixSimd.setExecutor(executor);

                run("parallelD", rows, iterations, rounds, warmup, () -> matrix.apply(x, parallel));
                run("parallelF", rows, iterations, rounds, warmup, () -> matrixF.apply(xF, parallelF));
                run("simdParallelF", rows, iterations, rounds, warmup, () -> matrixSimd.apply(xSimd, simdParallelF));


            }
        }
    }

    /**
     * Fills every matrix in {@code targets} with the same 7-point stencil row, so all of
     * them hold identical data.
     */
    private static void generateMatrix(int nz, int ny, int nx, int[] indices, double[] values, Random random, MutableMatrix... targets) {
        for (int z = 0; z < nz; z++) {
            for (int y = 0; y < ny; y++) {
                for (int x = 0; x < nx; x++) {

                    int row = x + nx * (y + ny * z);

                    int count = 0;

                    // center
                    indices[count] = row;
                    values[count++] = random.nextDouble();


                    // x-
                    if (x > 0) {
                        indices[count] = row - 1;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    // x+
                    if (x < nx - 1) {
                        indices[count] = row + 1;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    // y-
                    if (y > 0) {
                        indices[count] = row - nx;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    // y+
                    if (y < ny - 1) {
                        indices[count] = row + nx;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    // z-
                    if (z > 0) {
                        indices[count] = row - nx * ny;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    // z+
                    if (z < nz - 1) {
                        indices[count] = row + nx * ny;
                        values[count++] = random.nextDouble();
                    } else {
                        indices[count] = row;
                        values[count++] = 0.0;
                    }


                    for (MutableMatrix target : targets)
                        target.setRow(row, values, indices, MatrixMultiplyExample.ENTRIES_PER_ROW);
                }
            }
        }
    }

    /**
     * Warmup, optional profiler pause, then {@code rounds} timed rounds.
     * Per-round output makes JIT/steady-state drift and run-to-run variance visible.
     */
    private static void run(String label, int rows, int iterations, int rounds, int warmup, Runnable apply)
            throws IOException {
        for (int i = 0; i < warmup; i++)
            apply.run();

        if (Boolean.getBoolean("profile.wait")) {
            System.out.println("[" + label + "] warmup done. Attach profiler, then press Enter...");
            System.in.read();
        }

        double best = Double.MAX_VALUE;
        for (int r = 0; r < rounds; r++) {
            long elapsed = 0;
            for (int i = 0; i < iterations; i++) {
                long start = System.nanoTime();
                apply.run();
                elapsed += System.nanoTime() - start;
            }

            double usPerApply = elapsed / 1_000.0 / iterations;
            double nsPerRow   = (double) elapsed / iterations / rows;
            best = Math.min(best, usPerApply);

            System.out.printf("[%s] round %d: total %.2f ms | %.2f us/apply | %.3f ns/row%n",
                    label, r, elapsed / 1_000_000.0, usPerApply, nsPerRow);
        }
        System.out.printf("[%s] best: %.2f us/apply%n", label, best);
    }
}