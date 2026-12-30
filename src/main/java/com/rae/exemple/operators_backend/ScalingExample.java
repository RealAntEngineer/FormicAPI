package com.rae.exemple.operators_backend;

import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuExecutor;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuIntegerVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuPaddedCSRMatrixD;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuPaddedCSRMatrixF;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdDoubleVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdFloatVector;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdPaddedCSRMatrixD;
import com.rae.formicapi.foundation.math.operators.backend.cpu.CpuSimdPaddedCSRMatrixF;
import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;

import java.io.IOException;
import java.io.PrintWriter;
import java.util.ArrayList;
import java.util.EnumMap;
import java.util.List;
import java.util.Map;
import java.util.function.IntFunction;

/**
 * How the cost per row / per element changes with problem size, to show the steps that appear when
 * the working set stops fitting in a cache level (L1 -> L2 -> L3 -> RAM).
 *
 * <p>For every grid edge {@code n} (rows = n^3, 7-point stencil) it measures, per backend
 * (double scalar, float scalar, float SIMD, double SIMD):
 * <ul>
 *     <li>{@code matvec}  {@code y = A*x}                 (ns per row)</li>
 *     <li>{@code dot}     {@code x . y}                   (ns per element)</li>
 *     <li>{@code norm}    {@code ||x||}                   (ns per element)</li>
 *     <li>{@code axpy}    {@code y += a*x}                (ns per element)</li>
 *     <li>{@code skippedDot / skippedAxpy / skippedScale / skippedDivide / skippedAdd / skippedSubtract}
 *     the same operations restricted to an index list (ns per index)</li>
 * </ul>
 *
 * <p><b>Skipped operations.</b> The index list holds the interior points of the grid, ascending and pairwise
 * distinct ({@code (n-2)^3} entries, i.e. the unknowns of a Dirichlet problem), so the scatter variants are valid.
 * Which side goes through the index list is chosen with {@code -Dscaling.skip=both|this|other}:
 * <ul>
 *     <li>{@code both}  (default) {@code thisSkip = true,  otherSkip = true}   : {@code y[id[i]] op x[id[i]]}</li>
 *     <li>{@code this}            {@code thisSkip = true,  otherSkip = false}  : {@code y[id[i]] op x[i]}  (scatter)</li>
 *     <li>{@code other}           {@code thisSkip = false, otherSkip = true}   : {@code y[i] op x[id[i]]}  (gather)</li>
 * </ul>
 * For these operations the "rows" column shows the number of indices and the work set counts the index
 * (4 bytes) plus the value traffic per index. Scale, divide, add and subtract use a constant operand
 * (1.0 for scale/divide, 1e-9 for add/subtract) so repeated calls neither overflow nor go denormal.
 *
 * <p><b>How to read it.</b> While the working set fits in a cache level, the cost per element is flat.
 * It steps up each time the working set crosses a level, because data now comes from a slower level.
 * Expect the steps at different row counts for different operations: {@code dot} touches 8 bytes per
 * element (float), {@code matvec} about 64, so matvec falls out of cache at ~8x fewer rows. A
 * {@code <--} marker flags a rise of 25% or more over the previous size, on the SIMD-f column (else SIMD-d, else
 * the first available backend). SIMD helps while data is close to the core; once an operation is limited by
 * memory bandwidth, all backends converge to the same ns/element, which is the plateau on the right.
 *
 * <p>The "working set" column and the level label are for the <b>float</b> backends (what the SIMD-f
 * and float scalar columns touch); the double and SIMD-d columns use roughly 1.6x (matvec) / 2x (vector ops) more.
 * The extra columns {@code SIMD/float} and {@code SIMD/double} give the speedup of each SIMD backend over its scalar twin.
 * The level label depends on the cache sizes you pass in, so set them for your CPU.
 *
 * <p>Usage: {@code ScalingExample [threads] [maxN] [backend] [l1KB,l2KB,l3KB] [targetMs]}
 * <ul>
 *     <li>{@code threads}   CpuExecutor workers; 1 = serial (default 1; serial gives the cleanest
 *     cache picture, with threads the L1/L2 of every core add up)</li>
 *     <li>{@code maxN}      largest grid edge (default 128 = 2.1M rows; 160 = 4.1M rows needs ~-Xmx3g)</li>
 *     <li>{@code backend}   all | double | float | simd | simdf | simdd (default all; simd = both SIMD backends,
 *     simdf = float SIMD only, simdd = double SIMD only)</li>
 *     <li>{@code caches}    cache sizes in KB used only to label rows (default 32,1024,32768)</li>
 *     <li>{@code targetMs}  time per measurement round (default 30)</li>
 * </ul>
 * Set {@code -Dscaling.csv=scaling.csv} to also write every measurement to a CSV file for plotting.
 * Run with {@code --add-modules jdk.incubator.vector}, and prefer {@code -Xmx3g} for the big sizes.
 */
public final class ScalingExample {

    private static final int   ENTRIES_PER_ROW = 7;
    private static final int[] GRID_EDGES      = {5, 6, 8, 10, 13, 16, 20, 26, 32, 40, 50, 64, 80};
    private static final int   ROUNDS          = 7;
    private static final long  WARMUP_NANOS    = 80_000_000L;
    private static final int   MIN_WARMUP_CALLS = 3000;

    /** {thisSkip, otherSkip} for the skipped operations, from {@code -Dscaling.skip}. */
    private static final boolean[] SKIP = parseSkip(System.getProperty("scaling.skip", "both"));

    private enum Op {
        MATVEC("matvec  y = A*x", "ns/row"),
        DOT("dot     x . y", "ns/elem"),
        NORM("norm    ||x||", "ns/elem"),
        AXPY("axpy    y += a*x", "ns/elem"),
        SKIP_DOT("skippedDot       x . y", "ns/idx"),
        SKIP_AXPY("skippedAxpy      y += a*x", "ns/idx"),
        SKIP_SCALE("skippedScale     y *= x", "ns/idx"),
        SKIP_DIVIDE("skippedDivide    y /= x", "ns/idx"),
        SKIP_ADD("skippedAdd       y += x", "ns/idx"),
        SKIP_SUB("skippedSubtract  y -= x", "ns/idx");

        final String title;
        final String unit;

        Op(String title, String unit) {
            this.title = title;
            this.unit = unit;
        }

        /** True for the operations that run over the index list instead of the whole vector. */
        boolean skipped() {
            return switch (this) {
                case MATVEC, DOT, NORM, AXPY -> false;
                case SKIP_DOT, SKIP_AXPY, SKIP_SCALE, SKIP_DIVIDE, SKIP_ADD, SKIP_SUB -> true;
            };
        }

        /** Number of rows / elements / indices one call processes at grid edge {@code n}. */
        long units(int n) {
            if (skipped()) {
                long interior = Math.max(0, n - 2);
                return interior * interior * interior;
            }
            return (long) n * n * n;
        }

        /** Bytes of memory touched per row/element for a backend whose values take {@code valueBytes}. */
        long bytesPerRow(int valueBytes) {
            return switch (this) {
                case MATVEC -> (long) ENTRIES_PER_ROW * (valueBytes + 4) + 2L * valueBytes; // matrix + x + y
                case DOT, AXPY -> 2L * valueBytes;
                case NORM -> valueBytes;
                case SKIP_DOT -> 4L + 2L * valueBytes;                                       // index + two values
                case SKIP_AXPY, SKIP_SCALE, SKIP_DIVIDE, SKIP_ADD, SKIP_SUB -> 4L + 3L * valueBytes; // index + read/write y + read x
            };
        }
    }

    private record Backend(String name, int valueBytes, IntFunction<MutableMatrix> newMatrix,
                           IntFunction<RealVector> newVector) {
    }

    private ScalingExample() {
    }

    private static boolean[] parseSkip(String mode) {
        return switch (mode) {
            case "both" -> new boolean[]{true, true};
            case "this" -> new boolean[]{true, false};
            case "other" -> new boolean[]{false, true};
            default -> throw new IllegalArgumentException("scaling.skip must be both, this or other");
        };
    }

    public static void main(String[] args) throws IOException {
        int    threads   = args.length > 0 ? Integer.parseInt(args[0]) : 1;
        int    maxN      = args.length > 1 ? Integer.parseInt(args[1]) : 128;
        String filter    = args.length > 2 ? args[2] : "all";
        String[] caches  = (args.length > 3 ? args[3] : "256,1000,6000").split(",");
        double targetMs  = args.length > 4 ? Double.parseDouble(args[4]) : 30;

        long[] cacheBytes = new long[3];
        for (int i = 0; i < 3; i++)
            cacheBytes[i] = Long.parseLong(caches[i].trim()) * 1024L;

        System.out.printf("threads=%d maxN=%d backend=%s caches(L1,L2,L3)=%s KB targetMs=%.0f skip(this,other)=%b,%b%n",
                threads, maxN, filter, String.join(",", caches), targetMs, SKIP[0], SKIP[1]);

        List<Integer> edges = new ArrayList<>();
        for (int n : GRID_EDGES)
            if (n <= maxN) edges.add(n);

        // results.get(op).get(backendName)[sizeIndex] = ns per row/element/index
        Map<Op, Map<String, double[]>> results = new EnumMap<>(Op.class);
        List<String> backendNames = new ArrayList<>();

        try (CpuExecutor executor = threads > 1 ? new CpuExecutor(threads) : new CpuExecutor(1, Integer.MAX_VALUE)) {
            warmUpKernels(executor, filter);

            for (int s = 0; s < edges.size(); s++) {
                int n    = edges.get(s);
                int rows = n * n * n;
                System.err.printf("measuring n=%d (%d rows) ...%n", n, rows);

                for (Backend backend : createBackends(executor, filter)) {
                    if (!backendNames.contains(backend.name())) backendNames.add(backend.name());

                    double[]        sink  = new double[1]; // keeps the reductions from being optimized away
                    Map<Op, Runnable> tasks = prepare(backend, n, sink);

                    for (Op op : Op.values()) {
                        double nsPerCall = timeNsPerCall(tasks.get(op), targetMs);

                        results.computeIfAbsent(op, k -> new java.util.LinkedHashMap<>())
                                .computeIfAbsent(backend.name(), k -> new double[edges.size()])[s] = nsPerCall / op.units(n);
                    }
                    if (sink[0] == 42.4242) System.out.println(); // never true; defeats dead-code elimination
                }
            }
        }

        for (Op op : Op.values())
            printTable(op, edges, backendNames, results.get(op), cacheBytes);

        String csv = System.getProperty("scaling.csv");
        if (csv != null) writeCsv(csv, edges, results);
    }

    // ------------------------------------------------------------------------------------------

    /** Builds the matrix and vectors for one backend at grid edge {@code n} and returns one task per operation. */
    private static Map<Op, Runnable> prepare(Backend backend, int n, double[] sink) {
        int rows = n * n * n;

        MutableMatrix matrix = backend.newMatrix().apply(rows);
        assemble(matrix, n);
        RealVector x = backend.newVector().apply(rows * 7);
        RealVector y = backend.newVector().apply(rows * 7);
        for (int i = 0; i < rows; i++) {
            x.set(1.0 + (i % 17) * 0.01, i);
            y.set(0.5 + (i % 13) * 0.01, i);
        }

        // Constant operands for the skipped scale/divide (identity) and add/subtract (negligible step), so that
        // thousands of repeated calls neither overflow nor underflow into denormals. Only `rows` long: they are
        // read at the same positions as the index list, or densely over its length, both below `rows`.
        RealVector one  = backend.newVector().apply(rows);
        RealVector tiny = backend.newVector().apply(rows);
        for (int i = 0; i < rows; i++) {
            one.set(1.0, i);
            tiny.set(1e-9, i);
        }

        IntegerVector idx = new CpuIntegerVector(interiorIndices(n));
        final boolean thisSkip  = SKIP[0];
        final boolean otherSkip = SKIP[1];

        Map<Op, Runnable> tasks = new EnumMap<>(Op.class);
        tasks.put(Op.MATVEC, () -> matrix.apply(x, y));
        tasks.put(Op.DOT, () -> sink[0] += x.dot(y));
        tasks.put(Op.NORM, () -> sink[0] += x.norm());
        tasks.put(Op.AXPY, () -> y.axpy(1e-9, x));
        tasks.put(Op.SKIP_DOT, () -> sink[0] += x.skippedDot(y, idx, thisSkip, otherSkip));
        tasks.put(Op.SKIP_AXPY, () -> y.skippedAxpy(1e-9, x, idx, thisSkip, otherSkip));
        tasks.put(Op.SKIP_SCALE, () -> y.skippedScale(one, idx, thisSkip, otherSkip));
        tasks.put(Op.SKIP_DIVIDE, () -> y.skippedDivide(one, idx, thisSkip, otherSkip));
        tasks.put(Op.SKIP_ADD, () -> y.skippedAdd(tiny, idx, thisSkip, otherSkip));
        tasks.put(Op.SKIP_SUB, () -> y.skippedSubtract(tiny, idx, thisSkip, otherSkip));
        return tasks;
    }

    /** Row numbers of the interior grid points (the unknowns), ascending and pairwise distinct. */
    private static int[] interiorIndices(int n) {
        int   m   = Math.max(0, n - 2);
        int[] ids = new int[m * m * m];
        int   k   = 0;
        for (int z = 1; z < n - 1; z++)
            for (int y = 1; y < n - 1; y++)
                for (int x = 1; x < n - 1; x++)
                    ids[k++] = x + n * (y + n * z);
        return ids;
    }

    /**
     * Runs every operation of every backend until the JIT has compiled it, at several sizes.
     * Without this, the first (tiny) sizes are measured while the Vector API kernels are still in the
     * interpreter, which is hundreds of times slower and has nothing to do with caches.
     *
     * <p>The sizes matter: 125 and 343 rows are not multiples of any vector width, so they execute the
     * masked tail of every kernel. If the JIT only ever saw sizes that divide evenly (8000 rows does),
     * it compiles the tail as "never taken", and the first call that does take it throws the compiled
     * code away and recompiles, which would land inside a measurement. The index lists of the skipped
     * operations ((n-2)^3 = 27, 125, 5832 entries) are not multiples of a vector width either.
     */
    private static void warmUpKernels(CpuExecutor executor, String filter) {
        System.err.println("warming up kernels ...");
        for (int n : new int[]{5, 7, 20}) {
            for (Backend backend : createBackends(executor, filter)) {
                double[] sink = new double[1];
                for (Runnable task : prepare(backend, n, sink).values()) {
                    long end = System.nanoTime() + 2_000_000_000L;
                    while (System.nanoTime() < end)
                        task.run();
                }
            }
        }
    }

    private static List<Backend> createBackends(CpuExecutor executor, String filter) {
        List<Backend> list = new ArrayList<>();
        if (filter.equals("all") || filter.equals("double")) {
            list.add(new Backend("double", 8, rows -> {
                CpuPaddedCSRMatrixD m = new CpuPaddedCSRMatrixD(rows, rows, ENTRIES_PER_ROW);
                m.setExecutor(executor);
                return m;
            }, size -> {
                CpuDoubleVector v = new CpuDoubleVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (filter.equals("all") || filter.equals("float")) {
            list.add(new Backend("float", 4, rows -> {
                CpuPaddedCSRMatrixF m = new CpuPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);
                m.setExecutor(executor);
                return m;
            }, size -> {
                CpuFloatVector v = new CpuFloatVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (filter.equals("all") || filter.equals("simd") || filter.equals("simdf")) {
            list.add(new Backend("SIMD-f", 4, rows -> {
                CpuSimdPaddedCSRMatrixF m = new CpuSimdPaddedCSRMatrixF(rows, rows, ENTRIES_PER_ROW);
                m.setExecutor(executor);
                return m;
            }, size -> {
                CpuSimdFloatVector v = new CpuSimdFloatVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (filter.equals("all") || filter.equals("simd") || filter.equals("simdd")) {
            list.add(new Backend("SIMD-d", 8, rows -> {
                CpuSimdPaddedCSRMatrixD m = new CpuSimdPaddedCSRMatrixD(rows, rows, ENTRIES_PER_ROW);
                m.setExecutor(executor);
                return m;
            }, size -> {
                CpuSimdDoubleVector v = new CpuSimdDoubleVector(size);
                v.setExecutor(executor);
                return v;
            }));
        }
        if (list.isEmpty())
            throw new IllegalArgumentException("backend must be all, double, float, simd, simdf or simdd");
        return list;
    }

    /** 7-point Laplacian (center 6, neighbors -1, Dirichlet boundary). */
    private static void assemble(MutableMatrix matrix, int n) {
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
                        values[count++] = -1.0;
                    }
                    if (x < n - 1) {
                        cols[count] = row + 1;
                        values[count++] = -1.0;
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
                    matrix.setRow(row, values, cols, count);
                }
            }
        }
    }

    /**
     * Warm up for a fixed time (so the JIT has compiled the kernel even for tiny sizes where one call
     * takes ~100 ns), pick an iteration count that makes one round last about {@code targetMs}, then
     * return the best of {@link #ROUNDS} rounds in ns per call.
     */
    private static double timeNsPerCall(Runnable task, double targetMs) {
        // Warm up for at least WARMUP_NANOS AND at least MIN_WARMUP_CALLS calls (capped in time): a call on
        // a tiny problem takes ~100 ns, so a pure time budget would still be only a few thousand calls.
        long start  = System.nanoTime();
        long minEnd = start + WARMUP_NANOS;
        long capEnd = start + 1_000_000_000L;
        int  calls  = 0;
        do {
            task.run();
            calls++;
            long now = System.nanoTime();
            if (now >= minEnd && (calls >= MIN_WARMUP_CALLS || now >= capEnd)) break;
        } while (true);

        long t0     = System.nanoTime();
        task.run();
        long single = Math.max(1, System.nanoTime() - t0);
        int  iters  = 100;//Math.clamp((long) (targetMs * 1e6 / single), 1, 2_000_000);

        double best = Double.MAX_VALUE;
        for (int r = 0; r < ROUNDS; r++) {
            long begin = System.nanoTime();
            for (int i = 0; i < iters; i++)
                task.run();
            best = Math.min(best, (System.nanoTime() - begin) / (double) iters);
        }
        return best;
    }

    // ------------------------------------------------------------------------------------------

    private static void printTable(Op op, List<Integer> edges, List<String> backendNames,
                                   Map<String, double[]> byBackend, long[] cacheBytes) {
        System.out.println();
        System.out.println("=== " + op.title + "  (" + op.unit + ", lower is better) ===");

        StringBuilder header = new StringBuilder(String.format("%4s %9s %10s %-4s", "n", op.skipped() ? "idx" : "rows", "work set", "lvl"));
        for (String name : backendNames)
            header.append(String.format(" %9s", name));
        if (backendNames.contains("SIMD-f") && backendNames.contains("float"))
            header.append(String.format(" %12s", "SIMD/float"));
        if (backendNames.contains("SIMD-d") && backendNames.contains("double"))
            header.append(String.format(" %12s", "SIMD/double"));
        header.append("  jump");
        System.out.println(header);

        // The jump marker follows the SIMD-f column when present, else SIMD-d, else the first backend.
        String jumpBackend = backendNames.contains("SIMD-f") ? "SIMD-f"
                : backendNames.contains("SIMD-d") ? "SIMD-d" : backendNames.get(0);

        for (int s = 0; s < edges.size(); s++) {
            int  n     = edges.get(s);
            long units = op.units(n);
            long ws    = units * op.bytesPerRow(4);

            StringBuilder line = new StringBuilder(String.format("%4d %9d %10s %-4s", n, units, human(ws), level(ws, cacheBytes)));
            for (String name : backendNames)
                line.append(String.format(" %9.3f", byBackend.get(name)[s]));

            if (backendNames.contains("SIMD-f") && backendNames.contains("float"))
                line.append(String.format(" %11.2fx", byBackend.get("float")[s] / byBackend.get("SIMD-f")[s]));
            if (backendNames.contains("SIMD-d") && backendNames.contains("double"))
                line.append(String.format(" %11.2fx", byBackend.get("double")[s] / byBackend.get("SIMD-d")[s]));

            if (s > 0) {
                double ratio = byBackend.get(jumpBackend)[s] / byBackend.get(jumpBackend)[s - 1];
                if (ratio >= 1.25) line.append(String.format("  <-- x%.2f", ratio));
            }
            System.out.println(line);
        }
    }

    private static String level(long bytes, long[] cacheBytes) {
        if (bytes <= cacheBytes[0]) return "L1";
        if (bytes <= cacheBytes[1]) return "L2";
        if (bytes <= cacheBytes[2]) return "L3";
        return "RAM";
    }

    private static String human(long bytes) {
        if (bytes < 1024 * 1024) return String.format("%.0f KB", bytes / 1024.0);
        return String.format("%.1f MB", bytes / (1024.0 * 1024.0));
    }

    /** Columns up to {@code ns_per_unit} are unchanged; {@code units} (rows, elements or indices) is appended. */
    private static void writeCsv(String path, List<Integer> edges, Map<Op, Map<String, double[]>> results) throws IOException {
        try (PrintWriter out = new PrintWriter(path)) {
            out.println("op,backend,n,rows,work_set_bytes_float,ns_per_unit,units");
            for (Op op : Op.values())
                for (Map.Entry<String, double[]> e : results.get(op).entrySet())
                    for (int s = 0; s < edges.size(); s++) {
                        int  n     = edges.get(s);
                        long rows  = (long) n * n * n;
                        long units = op.units(n);
                        out.printf("%s,%s,%d,%d,%d,%.4f,%d%n", op.name(), e.getKey(), n, rows,
                                units * op.bytesPerRow(4), e.getValue()[s], units);
                    }
        }
        System.out.println();
        System.out.println("wrote " + path);
    }
}