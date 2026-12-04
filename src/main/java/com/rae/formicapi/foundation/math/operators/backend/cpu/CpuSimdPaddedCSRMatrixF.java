package com.rae.formicapi.foundation.math.operators.backend.cpu;

import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

import java.util.Arrays;

/**
 * SIMD (Vector API) twin of {@link CpuPaddedCSRMatrixF}.
 *
 * <p><b>Storage:</b> the per-row stride is {@code nnzPerRow} rounded UP to a
 * multiple of the SIMD width. Every row is therefore a whole number of full
 * vectors, and {@link #apply} needs no masks and no scalar tails: one load of
 * the values plus one hardware gather of {@code x[colIndex]} per vector, then a
 * single lane reduction per row. A masked vector costs the same as a full one,
 * so the extra slots are free in compute; they only cost memory (e.g. 7 nnz
 * becomes 8 lanes on AVX2, 16 on AVX-512). Rows are still split across the
 * {@link CpuExecutor}, so each worker runs SIMD on its own row range.
 *
 * <p>{@code nnzPerRow} stays the <i>logical</i> capacity: {@code setRow},
 * {@code findIndex}, {@code getRowValues} and {@code getRowCols} only expose
 * the first {@code nnzPerRow} slots of each row. The slots beyond it are
 * always value 0 / column = row.
 *
 * <p>Differences from the scalar class:
 * <ul>
 *     <li>{@code apply} accumulates in {@code float} lanes (the scalar version
 *     accumulated in {@code double}), so results can differ in the last bits.</li>
 *     <li>{@code transposeApply} is unchanged and scalar, see the comment there.</li>
 *     <li>{@code resize} now sets {@code cols = newCols} (the original assigned
 *     {@code newRows}, which only works for square matrices).</li>
 * </ul>
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector} at compile and run time.
 *
 * <p>Vectors passed to {@code apply}/{@code transposeApply} must be {@link CpuSimdFloatVector}.
 */
public class CpuSimdPaddedCSRMatrixF extends CpuExecutable implements MutableMatrix {

    private static final VectorSpecies<Float> S     = FloatVector.SPECIES_PREFERRED;
    private static final int                  LANES = S.length();

    /** Logical entries per row, as requested by the caller. */
    private final int     nnzPerRow;
    /** Physical row stride: nnzPerRow rounded up to a multiple of the SIMD width. */
    private final int     stride;
    private       int     rows;
    private       int     cols;
    private       float[] values;
    private       int[]   colIndex;

    public CpuSimdPaddedCSRMatrixF(int rows, int cols, int nnzPerRow) {
        this.rows = rows;
        this.cols = cols;
        this.nnzPerRow = nnzPerRow;
        this.stride = paddedStride(nnzPerRow);

        // Zero-initialised: value 0, column 0 (always a valid gather index).
        this.values = new float[rows * stride];
        this.colIndex = new int[rows * stride];
    }

    @Override
    public void resize(int newRows, int newCols) {
        int requiredLength = newRows * stride;

        if (requiredLength > values.length) {
            values = Arrays.copyOf(values, requiredLength);
            colIndex = Arrays.copyOf(colIndex, requiredLength);
        }

        rows = newRows;
        cols = newCols;
    }

    @Override
    public void add(int row, int col, double value) {
        if (value == 0.0) return;

        int idx = findIndex(row, col);
        values[idx] += value;
    }

    @Override
    public void set(int row, int col, double value) {
        int idx = findIndex(row, col);
        values[idx] = (float) value;
    }

    private int findIndex(int row, int col) {
        int base = row * stride;

        for (int i = 0; i < nnzPerRow; i++) {
            if (colIndex[base + i] == col) {
                return base + i;
            }
        }

        throw new IllegalStateException(
                "CSR entry does not exist: (" + row + "," + col + ")"
        );
    }

    @Override
    public void setRow(int row, double[] newValues, int[] newCols, int count) {

        if (newValues.length > nnzPerRow || newCols.length != newValues.length) {
            throw new IllegalArgumentException(
                    "Expected arrays of size " + nnzPerRow +
                            " but got values=" + newValues.length +
                            " cols=" + newCols.length
            );
        }

        int base = row * stride;
        for (int i = 0; i < count; i++) {
            colIndex[base + i] = newCols[i];
            values[base + i] = (float) newValues[i];
        }
        // Every slot up to the physical stride is gathered by apply(), so all of
        // them must hold value 0 and a valid column (the diagonal).
        for (int i = count; i < stride; i++) {
            colIndex[base + i] = row;
            values[base + i] = 0.0f;
        }
    }

    @Override
    public void apply(RealVector x, RealVector result) {
        if (executor == null) throw new RuntimeException("Executor wasn't setup");
        if (x instanceof CpuSimdFloatVector xCpu && result instanceof CpuSimdFloatVector resCpu) {
            final float[] xArr      = xCpu.array();
            final float[] resultArr = resCpu.array();
            final float[] vals      = values;
            final int[]   cIdx      = colIndex;
            final int     str       = stride;

            if (rows < executor.getParallelThreshold()) {
                csrApply(vals, cIdx, str, xArr, resultArr, 0, rows);
                return;
            }

            executor.parallelFor(rows, (start, end) ->
                    csrApply(vals, cIdx, str, xArr, resultArr, start, end));
        } else {
            throw new IllegalArgumentException("For a cpu backend matrix, you need cpu simd backend vectors");
        }
    }

    @Override
    public void multiply(double[] x, double[] result) {
        throw new RuntimeException("Unsuported, use vector version instead");
    }

    /**
     * Scalar on purpose. This is a scatter-add, and a SIMD scatter cannot
     * express it: within one row the padding slots point at the diagonal, which
     * can also hold a real entry, so one vector would contain duplicate target
     * columns and a SIMD scatter would silently drop contributions. The
     * multiplies could be vectorized, but the scatter that follows dominates.
     */
    @Override
    public void transposeApply(RealVector x, RealVector result) {
        if (executor == null) throw new RuntimeException("Executor wasn't setup");
        if (x instanceof CpuSimdFloatVector xCpu && result instanceof CpuSimdFloatVector resCpu) {
            float[] xArr      = xCpu.array();
            float[] resultArr = resCpu.array();

            Arrays.fill(resultArr, 0.0f);

            if (rows < executor.getParallelThreshold()) {
                transposeApplyRange(0, rows, xArr, resultArr);
                return;
            }

            final float[] vals = values;
            final int[]   cols = colIndex;
            final int     nnz  = nnzPerRow;
            final int     str  = stride;

            // Each worker accumulates into a private buffer, summed into resultArr at the end.
            executor.parallelForAccumulate(rows, resultArr, (start, end, local) -> {
                for (int r = start; r < end; r++) {
                    int    base = r * str;
                    double xr   = xArr[r];
                    for (int i = 0; i < nnz; i++)
                        local[cols[base + i]] += vals[base + i] * xr;
                }
            });
        } else {
            throw new IllegalArgumentException("For a cpu backend matrix, you need cpu simd backend vectors");
        }
    }

    private void transposeApplyRange(int start, int end, float[] xArr, float[] resultArr) {
        for (int r = start; r < end; r++) {
            int    base = r * stride;
            double xr   = xArr[r];
            for (int i = 0; i < nnzPerRow; i++) {
                resultArr[colIndex[base + i]] += (float) (values[base + i] * xr);
            }
        }
    }

    @Override
    public int rows() {
        return rows;
    }

    @Override
    public int cols() {
        return cols;
    }

    @Override
    public double get(int r, int c) {
        int base = r * stride;

        for (int i = 0; i < nnzPerRow; i++) {
            if (colIndex[base + i] == c) {
                return values[base + i];
            }
        }

        return 0.0;
    }

    @Override
    public RealVector getValues(IntegerVector r, IntegerVector c) {
        return null;
    }

    @Override
    public double[] getRowValues(int r) {
        int base = r * stride;

        double[] out = new double[nnzPerRow];
        for (int i = 0; i < nnzPerRow; i++) {
            out[i] = values[base + i];
        }
        return out;
    }

    @Override
    public int[] getRowCols(int r) {
        int base = r * stride;

        int[] out = new int[nnzPerRow];
        System.arraycopy(colIndex, base, out, 0, nnzPerRow);

        return out;
    }

    // ------------------------------------------------------------------
    // Padded CSR (ELL-like) SpMV: out[r] = sum_k vals[r*stride+k] * x[cols[r*stride+k]]
    // ------------------------------------------------------------------

    /** Smallest multiple of {@link #LANES} that is >= {@code nnz} (and at least one vector). */
    private static int paddedStride(int nnz) {
        return Math.max(1, (nnz + LANES - 1) / LANES) * LANES;
    }

    /**
     * Row-wise SpMV over rows {@code [startRow, endRow)}.
     *
     * <p>PRECONDITION: {@code stride % LANES == 0} (use {@link #paddedStride}) and
     * {@code vals.length, cols.length >= endRow * stride}. Every row is then a
     * whole number of full vectors, so there are no masks and no scalar tails,
     * and the gather's full-width index load is always in bounds.
     *
     * <p>Padding slots must hold value 0 and a valid column (the diagonal);
     * they are gathered like any other slot and contribute exactly 0.
     */
    private static void csrApply(float[] vals, int[] cols, int stride, float[] x, float[] out, int startRow, int endRow) {
        if (stride == LANES) {
            // Common case (e.g. 7 or 8 nnz on AVX2): one vector per row.
            for (int r = startRow; r < endRow; r++) {
                final int base = r * LANES;
                out[r] = FloatVector.fromArray(S, vals, base)
                                    .mul(FloatVector.fromArray(S, x, 0, cols, base))
                                    .reduceLanes(VectorOperators.ADD);
            }
            return;
        }

        for (int r = startRow; r < endRow; r++) {
            final int   base = r * stride;
            FloatVector acc  = FloatVector.zero(S);
            for (int k = 0; k < stride; k += LANES)
                acc = FloatVector.fromArray(S, vals, base + k)
                                 .fma(FloatVector.fromArray(S, x, 0, cols, base + k), acc);
            out[r] = acc.reduceLanes(VectorOperators.ADD);
        }
    }
}