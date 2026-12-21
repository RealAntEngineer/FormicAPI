package com.rae.formicapi.foundation.math.operators.backend.cpu;

import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import com.rae.formicapi.foundation.math.operators.vectors.Vector;
import jdk.incubator.vector.DoubleVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import javax.annotation.Nullable;
import java.util.Arrays;

/**
 * SIMD (Vector API) twin of {@link CpuDoubleVector}. Same threading model:
 * each operation runs one kernel over {@code [0, n)} serially, or splits that
 * range across the {@link CpuExecutor} above the parallel threshold, so SIMD
 * and multithreading compose (each worker runs SIMD on its own slice).
 *
 * <p>Interop: operations that take another vector require a
 * {@code CpuSimdDoubleVector}. Indices must be a {@link CpuIntegerVector}.
 *
 * <p>For the {@code skipped*} operations that write through the index list
 * ({@code thisSkip == true}), the indices MUST be pairwise distinct: a SIMD
 * scatter has no read-modify-write ordering between lanes, so a repeated index
 * silently loses updates (the scalar loop would apply all of them).
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector} at compile and run time.
 *
 * <p>Numerical notes: element-wise ops use separate multiply and add (no FMA),
 * so they are bit-identical to {@link CpuDoubleVector}. {@code dot} and
 * {@code skippedDot} use FMA and a different summation order, so they can
 * differ in the last bits.
 */
public final class CpuSimdDoubleVector extends CpuExecutable implements RealVector {

    private static final VectorSpecies<Double> S     = DoubleVector.SPECIES_PREFERRED;
    private static final int                  LANES = S.length();

    // Element-wise operator codes. The operator is deliberately NOT a VectorOperators.Binary
    // parameter: lanewise(op, ...) only compiles to real SIMD when op is a compile-time constant,
    // and a loop kernel that is JIT-compiled on its own (first call runs a whole loop, so it gets
    // OSR-compiled standalone) sees a non-constant op and falls back to a boxed, allocating,
    // ~10x slower path. The switch in combine() calls the typed add/sub/mul/div methods instead,
    // which are always intrinsified.
    private static final int ADD = 0;
    private static final int SUB = 1;
    private static final int MUL = 2;
    private static final int DIV = 3;

    private double[] data;
    private int     size;

    public CpuSimdDoubleVector(int size) {
        this.data = new double[size];
        this.size = size;
    }

    public CpuSimdDoubleVector(double[] data) {
        this.data = data;
        this.size = data.length;
    }

    // ------------------------------------------------------------------
    // helpers
    // ------------------------------------------------------------------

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

    private boolean parallel(int n) {
        return executor != null && executor.shouldUseParallel(n);
    }

    /**
     * Runs {@code task} over [0, n), in parallel when worthwhile.
     */
    private void run(int n, CpuExecutor.IntRangeTask task) {
        if (parallel(size())) executor.parallelFor(n, task);
        else task.run(0, n);
    }

    /**
     * d[i] = d[i] OP (alpha * x[i]) in dense / scattered / gathered / both-skipped form.
     */
    private RealVector skippedBinary(int op, double alpha, CpuSimdDoubleVector other,
                                     IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        if (!otherSkip && !thisSkip)
            throw new IllegalArgumentException("When calling a skipping method at least one skip should be true");

        final double[] d  = data;
        final double[] xd = other.data;
        final int[]   id = idx(unknowIdx);
        final int     n  = unknowIdx.size();

        if (!otherSkip)
            run(n, (s, e) -> binaryScatter(op, alpha, d, id, xd, s, e));
        else if (!thisSkip)
            run(n, (s, e) -> binaryGather(op, alpha, d, xd, id, s, e));
        else
            run(n, (s, e) -> binaryBoth(op, alpha, d, xd, id, s, e));
        return this;
    }

    // ------------------------------------------------------------------
    // reductions
    // ------------------------------------------------------------------

    @Override
    public double dot(RealVector other) {
        final double[] a = data;
        final double[] b = cpu(other).data;

        if (parallel(size))
            return executor.parallelReduceDouble(size, (s, e) -> dotRange(a, b, s, e));
        return dotRange(a, b, 0, size);
    }

    /**
     * Euclidean norm. Dedicated sum-of-squares kernel: each element is loaded once and squared with
     * an FMA, instead of {@code dot(this, this)} which loads every element twice. Accumulates in
     * {@code double} lanes (like {@link #dot}), so an overflow is possible if the squares exceed ~3e38.
     */
    @Override
    public double norm() {
        final double[] d = data;

        if (parallel(size))
            return Math.sqrt(executor.parallelReduceDouble(size, (s, e) -> sumSquaresRange(d, s, e)));
        return Math.sqrt(sumSquaresRange(d, 0, size));
    }

    @Override
    public double skippedDot(RealVector other, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        if (!otherSkip && !thisSkip)
            throw new IllegalArgumentException("When calling a skipping method at least one skip should be true");

        final double[] a  = data;
        final double[] b  = cpu(other).data;
        final int[]   id = idx(unknowIdx);
        final int     n  = unknowIdx.size();

        final CpuExecutor.DoubleRangeTask task;
        if (!otherSkip)
            task = (s, e) -> dotGatherA(a, id, b, s, e);
        else if (!thisSkip)
            task = (s, e) -> dotGatherB(a, b, id, s, e);
        else
            task = (s, e) -> dotGatherBoth(a, b, id, s, e);

        if (parallel(size()))
            return executor.parallelReduceDouble(n, task);
        return task.run(0, n);
    }

    // ------------------------------------------------------------------
    // dense element-wise
    // ------------------------------------------------------------------

    @Override
    public RealVector axpy(double a, RealVector x) {
        final double[] d  = data;
        final double[] xd = cpu(x).data;
        final double   fa = (double) a;
        run(size, (s, e) -> axpyRange(fa, d, xd, s, e));
        return this;
    }

    @Override
    public RealVector scale(double a) {
        final double[] d  = data;
        final double   fa = a;
        run(size, (s, e) -> scaleRange(fa, d, s, e));
        return this;
    }

    @Override
    public RealVector scale(RealVector x) {
        CpuSimdDoubleVector vec = cpu(x);
        if (x.size() < size)
            throw new UnsupportedOperationException("can't multiply by a vector smaller than us : " + x.size() + " < " + size);

        final double[] d  = data;
        final double[] xd = vec.data;
        run(size, (s, e) -> binaryRange(MUL, d, xd, s, e));
        return this;
    }

    @Override
    public RealVector divide(RealVector x) {
        final double[] d  = data;
        final double[] xd = cpu(x).data;
        run(size, (s, e) -> binaryRange(DIV, d, xd, s, e));
        return this;
    }

    @Override
    public RealVector add(double a) {
        final double[] d  = data;
        final double   fa = (double) a;
        run(size, (s, e) -> addScalarRange(fa, d, s, e));
        return this;
    }

    @Override
    public RealVector add(RealVector x) {
        final double[] d  = data;
        final double[] xd = cpu(x).data;
        run(size, (s, e) -> binaryRange(ADD, d, xd, s, e));
        return this;
    }

    @Override
    public RealVector subtract(RealVector x) {
        final double[] d  = data;
        final double[] xd = cpu(x).data;
        run(size, (s, e) -> binaryRange(SUB, d, xd, s, e));
        return this;
    }

    // ------------------------------------------------------------------
    // skipped element-wise
    // ------------------------------------------------------------------

    @Override
    public RealVector skippedAxpy(double alpha, RealVector other, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        return skippedBinary(ADD, (double) alpha, cpu(other), unknowIdx, thisSkip, otherSkip);
    }

    @Override
    public RealVector skippedScale(RealVector other, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        return skippedBinary(MUL, 1.0f, cpu(other), unknowIdx, thisSkip, otherSkip);
    }

    @Override
    public RealVector skippedDivide(RealVector other, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        return skippedBinary(DIV, 1.0f, cpu(other), unknowIdx, thisSkip, otherSkip);
    }

    @Override
    public RealVector skippedAdd(RealVector x, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        return skippedBinary(ADD, 1.0f, cpu(x), unknowIdx, thisSkip, otherSkip);
    }

    @Override
    public RealVector skippedSubtract(RealVector x, IntegerVector unknowIdx, boolean thisSkip, boolean otherSkip) {
        return skippedBinary(SUB, 1.0f, cpu(x), unknowIdx, thisSkip, otherSkip);
    }

    // ------------------------------------------------------------------
    // gather
    // ------------------------------------------------------------------

    @Override
    public RealVector gather(RealVector source, IntegerVector indices) {
        final CpuSimdDoubleVector vec = cpu(source);
        final int[]               id  = idx(indices);

        final int n = indices.size();
        if (this.size() < n)
            throw new IllegalArgumentException(
                    "gather target must have >= indices.size() (" + n + ") elements, has " + this.size());

        final double[] xd      = vec.data;
        final double[] d       = this.data;
        final boolean aliased = (xd == d);

        if (!aliased) {
            if (parallel(n)) executor.parallelFor(n, (s, e) -> gatherRange(d, xd, id, s, e));
            else gatherRange(d, xd, id, 0, n);
            return this;
        }

        // Aliased: in-place is only correct when the permutation is monotone
        // (id[i] >= i for all i, or id[i] <= i for all i); see CpuDoubleVector.gather.
        boolean forwardSafe = true, backwardSafe = true;
        for (int i = 0; i < n && (forwardSafe || backwardSafe); i++) {
            if (id[i] < i) forwardSafe = false;
            if (id[i] > i) backwardSafe = false;
        }

        if (!forwardSafe && !backwardSafe)
            throw new IllegalArgumentException(
                    "gather: source and this share the same backing array, and this permutation " +
                            "is not safe to apply in place (neither id[i] >= i nor id[i] <= i holds for " +
                            "all i). This method never allocates to work around that. Use a WorkingBuffer " +
                            "instead: gather source into a scratch DoubleVector, then copy() the scratch " +
                            "into this.");

        // Deliberately scalar and sequential. The SIMD gather loads a whole
        // vector of sources BEFORE storing it, which is only equivalent to the
        // scalar order when no store in the block feeds a later load in the
        // same block. That does not hold for an arbitrary monotone permutation
        // (e.g. id[i] = i + 1 within one block), and a parallel split would
        // break the ordering argument as well.
        if (forwardSafe) {
            for (int i = 0; i < n; i++) d[i] = xd[id[i]];
        } else {
            for (int i = n - 1; i >= 0; i--) d[i] = xd[id[i]];
        }
        return this;
    }

    // ------------------------------------------------------------------
    // storage / bookkeeping (identical to CpuDoubleVector: memcpy / fill are
    // already intrinsics and bandwidth bound, SIMD adds nothing)
    // ------------------------------------------------------------------

    @Override
    public int size() {
        return size;
    }

    @Override
    public RealVector resize(int size) {
        if (size > data.length)
            data = Arrays.copyOf(data, size);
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
        Vector vector = new CpuSimdDoubleVector(Arrays.copyOf(data, data.length));
        vector.resize(size);
        return vector;
    }

    @Override
    public RealVector clear() {
        Arrays.fill(data, 0.0f);
        return this;
    }

    @Override
    public RealVector set(double value, int idx) {
        data[idx] = (double) value;
        return this;
    }

    @Override
    public RealVector setAdd(double value, int idx) {
        data[idx] += (double) value;
        return this;
    }

    @Override
    public double get(int idx) {
        return data[idx];
    }

    public double[] array() {
        return data;
    }

    @Override
    public Vector internalCopy(int srcStart, int dstStart, int count) {
        System.arraycopy(data, srcStart, data, dstStart, count);
        return this;
    }

    /*
     * NOTE ON INDEXED (gather/scatter) TAILS
     * In JDK 21 a *masked* fromArray/intoArray that takes an int[] index map
     * still bounds-checks the index map for a FULL vector starting at mapOffset,
     * regardless of the mask. A masked tail would therefore throw
     * IndexOutOfBounds whenever fewer than LANES index slots remain in the
     * array. So every kernel that uses an index map finishes with a short
     * scalar loop (< LANES iterations) instead of a masked vector step.
     * Masks are still used for plain (non-indexed) loads/stores, which only
     * check the active lanes.
     */

    /** Scalar twin of {@link #combine}, for the scalar tails. */
    private static double sc(int op, double a, double b) {
        return switch (op) {
            case ADD -> a + b;
            case SUB -> a - b;
            case MUL -> a * b;
            case DIV -> a / b;
            default -> throw new UnsupportedOperationException("unsupported op " + op);
        };
    }

    /** {@code d OP x} lane-wise; every branch is a typed (constant-operator) intrinsic. */
    private static DoubleVector combine(int op, DoubleVector d, DoubleVector x) {
        return switch (op) {
            case ADD -> d.add(x);
            case SUB -> d.sub(x);
            case MUL -> d.mul(x);
            case DIV -> d.div(x);
            default -> throw new UnsupportedOperationException("unsupported op " + op);
        };
    }

    // ------------------------------------------------------------------
    // Dense kernels
    // ------------------------------------------------------------------

    /**
     * {@code sum(a[i] * a[i])} over the range. Same shape as {@link #dotRange} (four independent
     * accumulators, masked tail) but a single load per vector.
     */
    private static double sumSquaresRange(double[] a, int start, int end) {
        DoubleVector acc0 = DoubleVector.zero(S), acc1 = acc0, acc2 = acc0, acc3 = acc0;

        int i = start;
        final int step = LANES * 4;
        for (; i + step <= end; i += step) {
            DoubleVector v0 = DoubleVector.fromArray(S, a, i);
            DoubleVector v1 = DoubleVector.fromArray(S, a, i + LANES);
            DoubleVector v2 = DoubleVector.fromArray(S, a, i + 2 * LANES);
            DoubleVector v3 = DoubleVector.fromArray(S, a, i + 3 * LANES);
            acc0 = v0.fma(v0, acc0);
            acc1 = v1.fma(v1, acc1);
            acc2 = v2.fma(v2, acc2);
            acc3 = v3.fma(v3, acc3);
        }
        for (; i + LANES <= end; i += LANES) {
            DoubleVector v = DoubleVector.fromArray(S, a, i);
            acc0 = v.fma(v, acc0);
        }

        if (i < end) {
            DoubleVector v = DoubleVector.fromArray(S, a, i, S.indexInRange(i, end));
            acc1 = v.fma(v, acc1);
        }

        return acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
    }

    /**
     * {@code sum(a[i] * b[i])} over the range. Four independent accumulators
     * hide the FMA latency chain; the tail is one masked iteration.
     */
    private static double dotRange(double[] a, double[] b, int start, int end) {
        DoubleVector acc0 = DoubleVector.zero(S), acc1 = acc0, acc2 = acc0, acc3 = acc0;

        int i = start;
        final int step = LANES * 4;
        for (; i + step <= end; i += step) {
            acc0 = DoubleVector.fromArray(S, a, i).fma(DoubleVector.fromArray(S, b, i), acc0);
            acc1 = DoubleVector.fromArray(S, a, i + LANES).fma(DoubleVector.fromArray(S, b, i + LANES), acc1);
            acc2 = DoubleVector.fromArray(S, a, i + 2 * LANES).fma(DoubleVector.fromArray(S, b, i + 2 * LANES), acc2);
            acc3 = DoubleVector.fromArray(S, a, i + 3 * LANES).fma(DoubleVector.fromArray(S, b, i + 3 * LANES), acc3);
        }
        for (; i + LANES <= end; i += LANES)
            acc0 = DoubleVector.fromArray(S, a, i).fma(DoubleVector.fromArray(S, b, i), acc0);

        if (i < end) {
            VectorMask<Double> m = S.indexInRange(i, end);
            acc1 = DoubleVector.fromArray(S, a, i, m).fma(DoubleVector.fromArray(S, b, i, m), acc1);
        }

        return acc0.add(acc1).add(acc2.add(acc3)).reduceLanes(VectorOperators.ADD);
    }

    /**
     * {@code d[i] += a * x[i]} over the range. Its own kernel, apart from {@link #binaryRange}: always multiplies
     * (a is never 1 in practice) and has no operator switch, so the other element-wise ops don't pay for a
     * multiply they don't need and axpy's compiled code is never shared with, or polluted by, them.
     * Separate mul and add (no FMA), so it matches the scalar loop bit for bit.
     */
    private static void axpyRange(double a, double[] d, double[] x, int start, int end) {
        int i = start;
        for (; i + LANES <= end; i += LANES)
            DoubleVector.fromArray(S, d, i).add(DoubleVector.fromArray(S, x, i).mul(a)).intoArray(d, i);
        if (i < end) {
            VectorMask<Double> m = S.indexInRange(i, end);
            DoubleVector.fromArray(S, d, i, m).add(DoubleVector.fromArray(S, x, i, m).mul(a)).intoArray(d, i, m);
        }
    }

    /**
     * {@code d[i] = d[i] OP x[i]} over the range.
     * Covers add (ADD), subtract (SUB), element-wise multiply (MUL) and divide (DIV).
     * (axpy has its own kernel, {@link #axpyRange}.)
     */
    private static void binaryRange(int op, double[] d, double[] x, int start, int end) {
        int i = start;
        for (; i + LANES <= end; i += LANES)
            combine(op, DoubleVector.fromArray(S, d, i), DoubleVector.fromArray(S, x, i)).intoArray(d, i);
        if (i < end) {
            VectorMask<Double> m = S.indexInRange(i, end);
            combine(op, DoubleVector.fromArray(S, d, i, m), DoubleVector.fromArray(S, x, i, m)).intoArray(d, i, m);
        }
    }

    /**
     * {@code d[i] = d[i] * s} over the range.
     */
    private static void scaleRange(double s, double[] d, int start, int end) {
        int i = start;
        for (; i + LANES <= end; i += LANES)
            DoubleVector.fromArray(S, d, i).mul(s).intoArray(d, i);
        if (i < end) {
            VectorMask<Double> m = S.indexInRange(i, end);
            DoubleVector.fromArray(S, d, i, m).mul(s).intoArray(d, i, m);
        }
    }

    /**
     * {@code d[i] = d[i] + s} over the range.
     */
    private static void addScalarRange(double s, double[] d, int start, int end) {
        int i = start;
        for (; i + LANES <= end; i += LANES)
            DoubleVector.fromArray(S, d, i).add(s).intoArray(d, i);
        if (i < end) {
            VectorMask<Double> m = S.indexInRange(i, end);
            DoubleVector.fromArray(S, d, i, m).add(s).intoArray(d, i, m);
        }
    }

    /**
     * {@code d[i] = x[id[i]]} (hardware gather where available).
     */
    private static void gatherRange(double[] d, double[] x, int[] id, int start, int end) {
        int i = start;
        for (; i + LANES <= end; i += LANES)
            DoubleVector.fromArray(S, x, 0, id, i).intoArray(d, i);
        for (; i < end; i++)
            d[i] = x[id[i]];
    }

    // ------------------------------------------------------------------
    // "Skipped" kernels. {@code id} holds the indices of the unknowns.
    //
    // PRECONDITION for the scatter variants: the indices in id[start..end)
    // are pairwise distinct. A SIMD scatter has no read-modify-write
    // ordering between lanes, so a repeated index silently loses updates
    // (the scalar loop would have applied all of them).
    // ------------------------------------------------------------------

    /**
     * {@code sum(a[id[i]] * b[i])}
     */
    private static double dotGatherA(double[] a, int[] id, double[] b, int start, int end) {
        DoubleVector acc = DoubleVector.zero(S);
        int         i   = start;
        for (; i + LANES <= end; i += LANES)
            acc = DoubleVector.fromArray(S, a, 0, id, i).fma(DoubleVector.fromArray(S, b, i), acc);
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < end; i++)
            sum += a[id[i]] * b[i];
        return sum;
    }

    /**
     * {@code sum(a[i] * b[id[i]])}
     */
    private static double dotGatherB(double[] a, double[] b, int[] id, int start, int end) {
        return dotGatherA(b, id, a, start, end); // multiplication commutes
    }

    /**
     * {@code sum(a[id[i]] * b[id[i]])}
     */
    private static double dotGatherBoth(double[] a, double[] b, int[] id, int start, int end) {
        DoubleVector acc = DoubleVector.zero(S);
        int         i   = start;
        for (; i + LANES <= end; i += LANES)
            acc = DoubleVector.fromArray(S, a, 0, id, i).fma(DoubleVector.fromArray(S, b, 0, id, i), acc);
        double sum = acc.reduceLanes(VectorOperators.ADD);
        for (; i < end; i++)
            sum += a[id[i]] * b[id[i]];
        return sum;
    }

    /**
     * {@code d[id[i]] = d[id[i]] OP (alpha * x[i])}   (this skipped, other dense)
     */
    private static void binaryScatter(int op, double alpha, double[] d, int[] id, double[] x, int start, int end) {
        final boolean scaled = alpha != 1.0f;
        int           i      = start;
        for (; i + LANES <= end; i += LANES) {
            DoubleVector xv = DoubleVector.fromArray(S, x, i);
            if (scaled) xv = xv.mul(alpha);
            combine(op, DoubleVector.fromArray(S, d, 0, id, i), xv).intoArray(d, 0, id, i);
        }
        for (; i < end; i++) {
            final double xv = scaled ? x[i] * alpha : x[i];
            d[id[i]] = sc(op, d[id[i]], xv);
        }
    }

    /**
     * {@code d[i] = d[i] OP (alpha * x[id[i]])}   (this dense, other skipped)
     */
    private static void binaryGather(int op, double alpha, double[] d, double[] x, int[] id, int start, int end) {
        final boolean scaled = alpha != 1.0f;
        int           i      = start;
        for (; i + LANES <= end; i += LANES) {
            DoubleVector xv = DoubleVector.fromArray(S, x, 0, id, i);
            if (scaled) xv = xv.mul(alpha);
            combine(op, DoubleVector.fromArray(S, d, i), xv).intoArray(d, i);
        }
        for (; i < end; i++) {
            final double xv = scaled ? x[id[i]] * alpha : x[id[i]];
            d[i] = sc(op, d[i], xv);
        }
    }

    /**
     * {@code d[id[i]] = d[id[i]] OP (alpha * x[id[i]])}   (both skipped)
     */
    private static void binaryBoth(int op, double alpha, double[] d, double[] x, int[] id, int start, int end) {
        final boolean scaled = alpha != 1.0f;
        int           i      = start;
        for (; i + LANES <= end; i += LANES) {
            DoubleVector xv = DoubleVector.fromArray(S, x, 0, id, i);
            if (scaled) xv = xv.mul(alpha);
            combine(op, DoubleVector.fromArray(S, d, 0, id, i), xv).intoArray(d, 0, id, i);
        }
        for (; i < end; i++) {
            final double xv = scaled ? x[id[i]] * alpha : x[id[i]];
            d[id[i]] = sc(op, d[id[i]], xv);
        }
    }
}