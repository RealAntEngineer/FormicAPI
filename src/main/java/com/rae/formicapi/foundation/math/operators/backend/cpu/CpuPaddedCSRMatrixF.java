package com.rae.formicapi.foundation.math.operators.backend.cpu;

import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.math.operators.vectors.IntegerVector;
import com.rae.formicapi.foundation.math.operators.vectors.RealVector;

import java.util.Arrays;

public class CpuPaddedCSRMatrixF extends CpuExecutable implements MutableMatrix {

    private final int      nnzPerRow;
    private       int      rows;
    private       int      cols;
    /**
     * CSR values (mutable)
     */
    private       float[] values;

    /**
     * CSR column indices
     */
    private int[] colIndex;

    /**
     * Constructs a fully defined CSR matrix.
     *
     * <p>The structure MUST already be consistent:
     * <ul>
     *     <li>{@code values.length == colIndex.length == nnz}</li>
     *     <li>{@code rowPtr.length == rows + 1}</li>
     *     <li>{@code rowPtr[rows] == nnz}</li>
     * </ul>
     *
     * <p>This constructor builds the fast lookup table used for updates.
     *
     * @param rows number of rows
     * @param cols number of columns
     *
     */
    public CpuPaddedCSRMatrixF(int rows, int cols, int nnzPerRow) {

        this.rows = rows;
        this.cols = cols;
        this.nnzPerRow = nnzPerRow;

        this.values = new float[rows * nnzPerRow];
        this.colIndex = new int[rows * nnzPerRow];
    }

    private CpuPaddedCSRMatrixF(int rows, int cols, int nnzPerRow, float[] values, int[] colIndex) {
        this.rows = rows;
        this.cols = cols;
        this.nnzPerRow = nnzPerRow;
        this.values = values;
        this.colIndex = colIndex;
    }

    @Override
    public void resize(int newRows, int newCols) {
        int requiredLength = newRows * nnzPerRow;

        if (requiredLength > values.length) {
            values = Arrays.copyOf(values, requiredLength);
            colIndex = Arrays.copyOf(colIndex, requiredLength);
        }

        rows = newRows;
        cols = newRows;
    }

    /**
     * Adds a value to an existing entry in the CSR structure.
     *
     * <p>This method only works if the (row, col) entry already exists.
     * If it does not exist, an {@link IllegalStateException} is thrown.
     *
     * <p>Complexity: O(nnz_per_row) worst case (typically ~7).
     *
     * @param row   row index
     * @param col   column index
     * @param value value to add
     */
    @Override
    public void add(int row, int col, double value) {
        if (value == 0.0) return;

        int idx = findIndex(row, col);
        values[idx] += value;
    }

    /**
     * Sets a value in an existing CSR entry.
     *
     * <p>If the value is 0, the method simply writes 0 but does not remove
     * the entry (structure is fixed).
     *
     * <p>If the (row, col) entry does not exist, an exception is thrown.
     *
     * @param row   row index
     * @param col   column index
     * @param value new value
     */
    @Override
    public void set(int row, int col, double value) {
        int idx = findIndex(row, col);
        values[idx] = (float) value;
    }

    /**
     * Finds CSR index for a (row, col) pair.
     *
     * @throws IllegalStateException if entry does not exist
     */
    private int findIndex(int row, int col) {
        int base = row * nnzPerRow;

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

        int base = row * nnzPerRow;
        for (int i = 0; i < count; i++) {
            colIndex[base + i] = newCols[i];
            values[base + i] = (float) newValues[i];
        }
        // zero out trailing slots — both value AND colIndex set to safe default (diagonal)
        for (int i = count; i < nnzPerRow; i++) {
            colIndex[base + i] = row; // points to diagonal — safe for both multiply paths
            values[base + i] = 0.0f;
        }
    }


    @Override
    public void apply(RealVector x, RealVector result) {
        if (executor == null) throw new RuntimeException("Executor wasn't setup");//TODO maybe default to serial ?
        if (x instanceof CpuFloatVector xCpu && result instanceof CpuFloatVector resCpu) {
            float[] xArr      = xCpu.array();
            float[] resultArr = resCpu.array();

            if (rows < executor.getParallelThreshold()) {
                applyRange(0, rows, xArr, resultArr);
                return;
            }

            executor.parallelFor(rows, (start, end) -> applyRange(start, end, xArr, resultArr));
        } else {
            throw new IllegalArgumentException("For a cpu backend matrix, you need to cpu backend vectors");
        }
    }

    private void applyRange(int start, int end, float[] xArr, float[] resultArr) {
        for (int row = start; row < end; row++) {
            int    base = row * nnzPerRow;
            double sum  = 0.0;

            for (int i = 0; i < nnzPerRow; i++) {
                sum += values[base + i] * xArr[colIndex[base + i]];
            }

            resultArr[row] = (float) sum;
        }
    }

    @Override
    public void multiply(double[] x, double[] result) {
        throw new RuntimeException("Unsuported, use vector version instead");
        /*for (int r = 0; r < rows; r++) {

            int    base = r * nnzPerRow;
            double sum  = 0.0;

            for (int i = 0; i < nnzPerRow; i++) {
                sum += values[base + i] * x[colIndex[base + i]];
            }

            result[r] = sum;
        }*/
    }

    @Override
    public void transposeApply(RealVector x, RealVector result) {
        if (executor == null) throw new RuntimeException("Executor wasn't setup");
        if (x instanceof CpuFloatVector xCpu && result instanceof CpuFloatVector resCpu) {
            float[] xArr      = xCpu.array();
            float[] resultArr = resCpu.array();

            Arrays.fill(resultArr, 0.0f);

            if (rows < executor.getParallelThreshold()) {
                transposeApplyRange(0, rows, xArr, resultArr);
                return;
            }

            final float[] vals = values;
            final int[]    cols = colIndex;
            final int      nnz  = nnzPerRow;

            // Scatter-add: two different row ranges can write the same
            // output column, so a plain parallelFor would race on
            // `resultArr`. Each worker accumulates into its own private
            // buffer instead, and the buffers get summed into resultArr
            // once every row is done.
            executor.parallelForAccumulate(rows, resultArr, (start, end, local) -> {
                for (int r = start; r < end; r++) {
                    int    base = r * nnz;
                    double xr   = xArr[r];
                    for (int i = 0; i < nnz; i++)
                        local[cols[base + i]] += vals[base + i] * xr;
                }
            });
        } else {
            throw new IllegalArgumentException("For a cpu backend matrix, you need to cpu backend vectors");
        }
    }

    private void transposeApplyRange(int start, int end, float[] xArr, float[] resultArr) {
        for (int r = start; r < end; r++) {
            int    base = r * nnzPerRow;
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
        int base = r * nnzPerRow;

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
        int base = r * nnzPerRow;

        double[] out = new double[nnzPerRow];
        for (int i = 0; i < nnzPerRow ; i++){
            out[i] = values[base + i];
        }
        //System.arraycopy(values, base, out, 0, nnzPerRow);

        return out;
    }

    @Override
    public int[] getRowCols(int r) {
        int base = r * nnzPerRow;

        int[] out = new int[nnzPerRow];
        System.arraycopy(colIndex, base, out, 0, nnzPerRow);

        return out;
    }
}