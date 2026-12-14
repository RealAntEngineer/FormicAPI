package com.rae.formicapi.foundation.math.operators.backend.cpu;

import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import com.rae.formicapi.foundation.math.operators.vectors.Vector;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import javax.annotation.Nullable;
import java.util.Arrays;

/**
 * SIMD (Vector API) twin of {@link CpuDoubleVector}. Each operation runs one kernel over
 * {@code [0, n)} serially, or split across the {@link CpuExecutor} above the parallel threshold.
 *
 * <p>Other-vector arguments must be {@code CpuSimdDoubleVector}; index vectors must be {@link CpuIntegerVector}.
 * For {@code skipped*} ops that write through the index list ({@code thisSkip == true}) the indices MUST be
 * pairwise distinct: a SIMD scatter has no ordering between lanes, so repeats silently lose updates.
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector}. Element-wise ops use separate mul/add (no FMA),
 * so they match {@link CpuDoubleVector} bit for bit; dot/norm use FMA and a different summation order.
 *
 * <p>Design notes: all kernels take optional index arrays ({@code null} = dense). Index-map loads/stores
 * bounds-check a full vector in JDK 21 even when masked, so every tail is a scalar loop (&lt; LANES iterations).
 * The operator is an int code, not a VectorOperators.Binary, so each switch branch is a constant intrinsic
 * (a non-constant op in a standalone OSR-compiled loop falls back to a slow boxed path).
 */
public final class CpuSimdDoubleVector extends CpuExecutable implements RealVector {

    private static final VectorSpecies<Double> S = DoubleVector.SPECIES_PREFERRED;
    private static final int LANES = S.length();
    private static final int ADD = 0, SUB = 1, MUL = 2, DIV = 3;

    private double[] data;
    private int size;

    public CpuSimdDoubleVector(int size) { this(new double[size]); }

    public CpuSimdDoubleVector(double[] data) { this.data = data; this.size = data.length; }

    // ---------------------------------------------------------------- helpers

    private static CpuSimdDoubleVector cpu(RealVector x) {
        if (!(x instanceof CpuSimdDoubleVector v))
            throw new UnsupportedOperationException("Unable to execute operation with a vector of class " + x.getClass());
        return v;
    }

    private static int[] idx(IntegerVector v) {
        if (!(v instanceof CpuIntegerVector c))
            throw new UnsupportedOperationException("Unable to execute operation with an index vector of class " + v.getClass());
        return c.array();
    }

    private boolean parallel() { return executor != null && executor.shouldUseParallel(size); }

    private void run(int n, CpuExecutor.IntRangeTask task) {
        if (parallel()) executor.parallelFor(n, task);
        else task.run(0, n);
    }

    private double reduce(int n, CpuExecutor.DoubleRangeTask task) {
        return parallel() ? executor.parallelReduceDouble(n, task) : task.run(0, n);
    }

    private static void requireSkip(boolean thisSkip, boolean otherSkip) {
        if (!thisSkip && !otherSkip)
            throw new IllegalArgumentException("When calling a skipping method at least one skip should be true");
    }

    /** d[i] = d[i] OP (alpha * x[i]), dense. */
    private RealVector dense(int op, double alpha, RealVector x) {
        final double[] d = data, xd = cpu(x).data;
        run(size, (s, e) -> binary(op, alpha, d, null, xd, null, s, e));
        return this;
    }

    /** Same, with d and/or x read through the index list (d[id[i]] / x[id[i]]). */
    private RealVector skipped(int op, double alpha, RealVector x, IntegerVector u, boolean thisSkip, boolean otherSkip) {
        requireSkip(thisSkip, otherSkip);
        final double[] d = data, xd = cpu(x).data;
        final int[] id = idx(u), di = thisSkip ? id : null, xi = otherSkip ? id : null;
        run(u.size(), (s, e) -> binary(op, alpha, d, di, xd, xi, s, e));
        return this;
    }

    // -------------------------------------------------------------- reductions

    @Override
    public double dot(RealVector other) {
        final double[] a = data, b = cpu(other).data;
        return reduce(size, (s, e) -> dotK(a, null, b, null, s, e));
    }

    /** Euclidean norm; accumulates in double lanes, so squares beyond ~1e308 overflow. */
    @Override
    public double norm() {
        final double[] d = data;
        return Math.sqrt(reduce(size, (s, e) -> dotK(d, null, d, null, s, e)));
    }

    @Override
    public double skippedDot(RealVector other, IntegerVector u, boolean thisSkip, boolean otherSkip) {
        requireSkip(thisSkip, otherSkip);
        final double[] a = data, b = cpu(other).data;
        final int[] id = idx(u), ai = thisSkip ? id : null, bi = otherSkip ? id : null;
        return reduce(u.size(), (s, e) -> dotK(a, ai, b, bi, s, e));
    }

    // ------------------------------------------------------- element-wise ops

    @Override public RealVector axpy(double a, RealVector x) { return dense(ADD, a, x); }
    @Override public RealVector divide(RealVector x)         { return dense(DIV, 1.0, x); }
    @Override public RealVector add(RealVector x)            { return dense(ADD, 1.0, x); }
    @Override public RealVector subtract(RealVector x)       { return dense(SUB, 1.0, x); }

    @Override
    public RealVector scale(RealVector x) {
        if (x.size() < size)
            throw new UnsupportedOperationException("can't multiply by a vector smaller than us : " + x.size() + " < " + size);
        return dense(MUL, 1.0, x);
    }

    @Override
    public RealVector scale(double a) {
        final double[] d = data;
        run(size, (s, e) -> {
            int i = s;
            for (; i + LANES <= e; i += LANES) DoubleVector.fromArray(S, d, i).mul(a).intoArray(d, i);
            for (; i < e; i++) d[i] *= a;
        });
        return this;
    }

    @Override
    public RealVector add(double a) {
        final double[] d = data;
        run(size, (s, e) -> {
            int i = s;
            for (; i + LANES <= e; i += LANES) DoubleVector.fromArray(S, d, i).add(a).intoArray(d, i);
            for (; i < e; i++) d[i] += a;
        });
        return this;
    }

    @Override
    public RealVector skippedAxpy(double a, RealVector o, IntegerVector u, boolean ts, boolean os) {
        return skipped(ADD, a, o, u, ts, os);
    }

    @Override
    public RealVector skippedScale(RealVector o, IntegerVector u, boolean ts, boolean os)  {
        return skipped(MUL, 1.0, o, u, ts, os);
    }

    @Override
    public RealVector skippedDivide(RealVector o, IntegerVector u, boolean ts, boolean os) {
        return skipped(DIV, 1.0, o, u, ts, os);
    }

    @Override
    public RealVector skippedAdd(RealVector o, IntegerVector u, boolean ts, boolean os)  {
        return skipped(ADD, 1.0, o, u, ts, os);
    }

    @Override
    public RealVector skippedSubtract(RealVector o, IntegerVector u, boolean ts, boolean os) {
        return skipped(SUB, 1.0, o, u, ts, os);
    }

    // ------------------------------------------------------------------ gather

    @Override
    public RealVector gather(RealVector source, IntegerVector indices) {
        final double[] xd = cpu(source).data, d = data;
        final int[] id = idx(indices);
        final int n = indices.size();
        if (size < n)
            throw new IllegalArgumentException("gather target must have >= indices.size() (" + n + ") elements, has " + size);

        if (xd != d) {
            run(n, (s, e) -> {
                int i = s;
                for (; i + LANES <= e; i += LANES) DoubleVector.fromArray(S, xd, 0, id, i).intoArray(d, i);
                for (; i < e; i++) d[i] = xd[id[i]];
            });
            return this;
        }

        // Aliased: in place is only correct for a monotone permutation (id[i] >= i for all i, or <= i for all i).
        boolean fwd = true, bwd = true;
        for (int i = 0; i < n && (fwd || bwd); i++) {
            if (id[i] < i) fwd = false;
            if (id[i] > i) bwd = false;
        }
        if (!fwd && !bwd)
            throw new IllegalArgumentException(
                    "gather: source and this share the same backing array, and this permutation is not safe to apply " +
                            "in place (neither id[i] >= i nor id[i] <= i holds for all i). This method never allocates to " +
                            "work around that. Use a WorkingBuffer instead: gather source into a scratch DoubleVector, " +
                            "then copy() the scratch into this.");

        // Deliberately scalar and sequential: a SIMD gather loads a whole block before storing it, which differs
        // from scalar order when a store feeds a later load in the same block (e.g. id[i] = i + 1).
        if (fwd) for (int i = 0; i < n; i++) d[i] = xd[id[i]];
        else     for (int i = n - 1; i >= 0; i--) d[i] = xd[id[i]];
        return this;
    }

    // -------------------------------------------------------- storage/bookkeeping

    @Override
    public int size() {
        return size;
    }

    public double[] array() {
        return data;
    }

    @Override
    public double get(int i) {
        return data[i];
    }

    @Override
    public RealVector set(double v, int i) {
        data[i] = v;
        return this;

    }

    @Override
    public RealVector setAdd(double v, int i) {
        data[i] += v;
        return this;
    }

    @Override
    public RealVector clear() {
        Arrays.fill(data, 0.0);
        return this;
    }

    @Override
    public RealVector resize(int size) {
        if (size > data.length) data = Arrays.copyOf(data, size);
        this.size = size;
        return this;
    }

    @Override
    public RealVector copy(Vector x) {
        if (!(x instanceof CpuSimdDoubleVector vec))
            throw new UnsupportedOperationException("Unable to execute operation with a vector of class " + x.getClass());
        resize(vec.size);
        System.arraycopy(vec.data, 0, data, 0, vec.size);
        return this;
    }

    @Override
    public Vector copy() {
        Vector v = new CpuSimdDoubleVector(Arrays.copyOf(data, data.length));
        v.resize(size);
        return v;
    }

    @Override
    public Vector internalCopy(int srcStart, int dstStart, int count) {
        System.arraycopy(data, srcStart, data, dstStart, count);
        return this;
    }

    // ----------------------------------------------------------------- kernels

    /** Dense load, or gather through {@code ix[i..i+LANES)} when {@code ix != null}. */
    private static DoubleVector ld(double[] a, @Nullable int[] ix, int i) {
        return ix == null ? DoubleVector.fromArray(S, a, i) : DoubleVector.fromArray(S, a, 0, ix, i);
    }

    private static DoubleVector combine(int op, DoubleVector d, DoubleVector x) {
        return switch (op) {
            case ADD -> d.add(x);
            case SUB -> d.sub(x);
            case MUL -> d.mul(x);
            case DIV -> d.div(x);
            default -> throw new UnsupportedOperationException("unsupported op " + op);
        };
    }

    private static double sc(int op, double a, double b) {
        return switch (op) {
            case ADD -> a + b;
            case SUB -> a - b;
            case MUL -> a * b;
            case DIV -> a / b;
            default -> throw new UnsupportedOperationException("unsupported op " + op);
        };
    }

    /** {@code d[di?[i]] = d[di?[i]] OP (alpha * x[xi?[i]])} over [start, end); a null index array means dense. */
    private static void binary(int op, double alpha, double[] d, @Nullable int[] di, double[] x, @Nullable int[] xi, int start, int end) {
        final boolean scaled = alpha != 1.0;
        int i = start;
        for (; i + LANES <= end; i += LANES) {
            DoubleVector xv = ld(x, xi, i);
            if (scaled) xv = xv.mul(alpha);
            DoubleVector r = combine(op, ld(d, di, i), xv);
            if (di == null) r.intoArray(d, i);
            else r.intoArray(d, 0, di, i);
        }
        for (; i < end; i++) {
            final int k = di == null ? i : di[i];
            d[k] = sc(op, d[k], x[xi == null ? i : xi[i]] * alpha);
        }
    }

    /** {@code sum(a[ai?[i]] * b[bi?[i]])}: four independent FMA accumulators hide latency; null index = dense. */
    private static double dotK(double[] a, @Nullable int[] ai, double[] b, @Nullable int[] bi, int start, int end) {
        DoubleVector c0 = DoubleVector.zero(S), c1 = c0, c2 = c0, c3 = c0;
        int i = start;
        final int step = LANES * 4;
        for (; i + step <= end; i += step) {
            c0 = ld(a, ai, i).fma(ld(b, bi, i), c0);
            c1 = ld(a, ai, i + LANES).fma(ld(b, bi, i + LANES), c1);
            c2 = ld(a, ai, i + 2 * LANES).fma(ld(b, bi, i + 2 * LANES), c2);
            c3 = ld(a, ai, i + 3 * LANES).fma(ld(b, bi, i + 3 * LANES), c3);
        }
        for (; i + LANES <= end; i += LANES) c0 = ld(a, ai, i).fma(ld(b, bi, i), c0);
        double sum = c0.add(c1).add(c2.add(c3)).reduceLanes(VectorOperators.ADD);
        for (; i < end; i++) sum += a[ai == null ? i : ai[i]] * b[bi == null ? i : bi[i]];
        return sum;
    }
}