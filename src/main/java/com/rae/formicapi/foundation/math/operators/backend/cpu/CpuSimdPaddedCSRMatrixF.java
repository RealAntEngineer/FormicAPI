package com.rae.formicapi.foundation.math.operators.backend.cpu;

import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorMask;
import jdk.incubator.vector.VectorSpecies;

import java.util.Arrays;

/**
 * SIMD (Vector API) twin of {@link CpuPaddedCSRMatrixF}.
 *
 * <p><b>Storage (SELL-C with C = SIMD width):</b> rows are grouped into blocks
 * of {@code LANES} consecutive rows, and inside a block the data is stored
 * slot-major: all {@code LANES} rows' slot 0, then all rows' slot 1, and so on.
 * <pre>
 *   index(row, slot) = (row / LANES) * (nnzPerRow * LANES) + slot * LANES + (row % LANES)
 * </pre>
 * One vector therefore holds slot {@code k} of {@code LANES} different rows.
 * {@link #apply} runs {@code nnzPerRow} gather+FMA steps per block and writes
 * {@code LANES} results with a single store: no per-row lane reduction, no
 * padding along the row (only the last block can have unused rows), and every
 * gathered lane is useful. Memory is {@code ~rows * nnzPerRow}, with no rounding
 * of {@code nnzPerRow} up to the vector width.
 *
 * <p>Blocks (not rows) are what get split across the {@link CpuExecutor}, so
 * each worker runs whole blocks.
 *
 * <p>Padding: slots {@code count..nnzPerRow-1} of a row hold value 0 and column
 * = row; rows past {@code rows()} in the last block hold value 0 and column 0.
 * Both are gathered like real entries (the gather needs a valid index) and
 * contribute exactly 0.
 *
 * <p>Differences from the scalar class:
 * <ul>
 *     <li>{@code apply} accumulates in {@code float} with FMA (the scalar
 *     version accumulated in {@code double}), so results can differ in the last bits.</li>
 *     <li>{@code transposeApply} is unchanged and scalar, see the comment there.</li>
 *     <li>{@code resize} now sets {@code cols = newCols} (the original assigned
 *     {@code newRows}, which only works for square matrices).</li>
 * </ul>
 *
 * <p>The executor is optional: without one (or below its parallel threshold)
 * {@code apply} and {@code transposeApply} run serially on the calling thread.
 *
 * <p>Requires {@code --add-modules jdk.incubator.vector} at compile and run time.
 *
 * <p>Vectors passed to {@code apply}/{@code transposeApply} must be {@link CpuSimdFloatVector}.
 */
public class CpuSimdPaddedCSRMatrixF extends CpuExecutable implements MutableMatrix {

    private static final VectorSpecies<Float> S     = FloatVector.SPECIES_PREFERRED;
    private static final int                  LANES = S.length();
    // LANES is a power of two on every platform HotSpot supports.
    private static final int                  SHIFT = Integer.numberOfTrailingZeros(LANES);
    private static final int                  MASK  = LANES - 1;

    /** Entries per row. */
    private final int     nnzPerRow;
    /** Floats per block of LANES rows: nnzPerRow * LANES. */
    private final int     blockElems;
    private       int     rows;
    private       int     cols;
    private       float[] values;
    private       int[]   colIndex;

    public CpuSimdPaddedCSRMatrixF(int rows, int cols, int nnzPerRow) {
        if (nnzPerRow <= 0) throw new IllegalArgumentException("nnzPerRow must be > 0");
        this.rows = rows;
        this.cols = cols;
        this.nnzPerRow = nnzPerRow;
        this.blockElems = nnzPerRow * LANES;

        // Zero-initialised: value 0, column 0 (always a valid gather index).
        this.values = new float[blockCount(rows) * blockElems];
        this.colIndex = new int[blockCount(rows) * blockElems];
    }

    private static int blockCount(int rows) {
        return (rows + LANES - 1) >> SHIFT;
    }

    /** Index of slot 0 of {@code row}; slot k is at {@code rowBase(row) + k * LANES}. */
    private int rowBase(int row) {
        return (row >> SHIFT) * blockElems + (row & MASK);
    }

    @Override
    public void resize(int newRows, int newCols) {
        int requiredLength = blockCount(newRows) * blockElems;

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
        int base = rowBase(row);

        for (int i = 0; i < nnzPerRow; i++) {
            if (colIndex[base + i * LANES] == col) {
                return base + i * LANES;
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

        int base = rowBase(row);
        for (int i = 0; i < count; i++) {
            colIndex[base + i * LANES] = newCols[i];
            values[base + i * LANES] = (float) newValues[i];
        }
        // Unused slots: value 0 and column = diagonal. apply() gathers every slot,
        // so they must stay valid indices.
        for (int i = count; i < nnzPerRow; i++) {
            colIndex[base + i * LANES] = row;
            values[base + i * LANES] = 0.0f;
        }
    }

    @Override
    public void apply(RealVector x, RealVector result) {
        if (x instanceof CpuSimdFloatVector xCpu && result instanceof CpuSimdFloatVector resCpu) {
            final float[] xArr      = xCpu.array();
            final float[] resultArr = resCpu.array();
            final int     blocks    = blockCount(rows);

            if (executor == null || rows < executor.getParallelThreshold()) {
                csrApply(xArr, resultArr, 0, blocks);
                return;
            }

            // Split by block: a block is LANES rows and the unit one vector step produces.
            executor.parallelFor(blocks, (startBlock, endBlock) -> csrApply(xArr, resultArr, startBlock, endBlock));
        } else {
            throw new IllegalArgumentException("For a cpu simd backend matrix, you need cpu simd backend vectors");
        }
    }

    /**
     * SpMV over blocks {@code [startBlock, endBlock)}. One block = {@code LANES}
     * consecutive rows: per slot, one value load, one gather of x, one FMA; then a
     * single store of {@code LANES} results.
     *
     * <p>Every load is a full vector at {@code block * blockElems + slot * LANES},
     * which is always inside the arrays (they hold whole blocks), so the gather's
     * full-width index load is in bounds. Only the final store can be partial
     * (when {@code rows % LANES != 0}); that one uses a mask, which is safe for
     * plain (non-indexed) stores.
     */
    private void csrApply(float[] x, float[] out, int startBlock, int endBlock) {
        for (int b = startBlock; b < endBlock; b++) {
            final int base = b * blockElems;

            // First slot initializes the accumulator (no zero vector, no wasted FMA).
            FloatVector acc = FloatVector.fromArray(S, values, base)
                    .mul(FloatVector.fromArray(S, x, 0, colIndex, base));
            for (int k = LANES; k < blockElems; k += LANES)
                acc = FloatVector.fromArray(S, values, base + k)
                        .fma(FloatVector.fromArray(S, x, 0, colIndex, base + k), acc);

            final int r = b << SHIFT;
            if (r + LANES <= rows) {
                acc.intoArray(out, r);
            } else {
                acc.intoArray(out, r, S.indexInRange(r, rows));
            }
        }
    }

    @Override
    public void multiply(double[] x, double[] result) {
        throw new RuntimeException("Unsuported, use vector version instead");
    }

    /**
     * Scalar on purpose. This is a scatter-add, and a SIMD scatter cannot
     * express it: a row's unused slots point at the diagonal, which can also
     * hold a real entry, so one vector could contain duplicate target columns
     * and a SIMD scatter would silently drop contributions.
     */
    @Override
    public void transposeApply(RealVector x, RealVector result) {
        if (x instanceof CpuSimdFloatVector xCpu && result instanceof CpuSimdFloatVector resCpu) {
            final float[] xArr      = xCpu.array();
            final float[] resultArr = resCpu.array();

            Arrays.fill(resultArr, 0.0f);

            if (executor == null || rows < executor.getParallelThreshold()) {
                transposeApplyRange(0, rows, xArr, resultArr);
                return;
            }

            // Each worker accumulates ITS OWN [start, end) into a private buffer, summed into resultArr at the end.
            executor.parallelForAccumulate(rows, resultArr, (start, end, local) ->
                    transposeApplyRange(start, end, xArr, local));
        } else {
            throw new IllegalArgumentException("For a cpu simd backend matrix, you need cpu simd backend vectors");
        }
    }

    private void transposeApplyRange(int start, int end, float[] xArr, float[] resultArr) {
        for (int r = start; r < end; r++) {
            int    base = rowBase(r);
            double xr   = xArr[r];
            for (int i = 0; i < nnzPerRow; i++) {
                resultArr[colIndex[base + i * LANES]] += (float) (values[base + i * LANES] * xr);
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
        int base = rowBase(r);

        for (int i = 0; i < nnzPerRow; i++) {
            if (colIndex[base + i * LANES] == c) {
                return values[base + i * LANES];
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
        int base = rowBase(r);

        double[] out = new double[nnzPerRow];
        for (int i = 0; i < nnzPerRow; i++) {
            out[i] = values[base + i * LANES];
        }
        return out;
    }

    @Override
    public int[] getRowCols(int r) {
        int base = rowBase(r);

        int[] out = new int[nnzPerRow];
        for (int i = 0; i < nnzPerRow; i++) {
            out[i] = colIndex[base + i * LANES];
        }
        return out;
    }
}