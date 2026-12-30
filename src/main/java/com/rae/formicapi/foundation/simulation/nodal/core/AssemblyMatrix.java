package com.rae.formicapi.foundation.simulation.nodal.core;

import com.rae.formicapi.foundation.math.operators.backend.BackendCreator;
import com.rae.formicapi.foundation.math.operators.linear.MutableMatrix;
import com.rae.formicapi.foundation.simulation.nodal.SimulationBackendConfig;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Square matrix being stamped. Its sparsity pattern is only known once every
 * component has contributed, so the fixed-pattern backend matrix is built
 * afterwards by {@link #toBackendMatrix()}.
 */
public final class AssemblyMatrix {
    //TODO this require a tone of allocations, it would be better to note compute who requires the highest.

    private final List<Map<Integer, Double>> rows;

    AssemblyMatrix(int size) {
        rows = new ArrayList<>(size);
        for (int i = 0; i < size; i++) rows.add(new TreeMap<>());
    }

    public void add(int row, int col, double value) {
        rows.get(row).merge(col, value, Double::sum);
    }

    public void set(int row, int col, double value) {
        rows.get(row).put(col, value);
    }

    public MutableMatrix toBackendMatrix() {
        int size  = rows.size();
        int width = Math.max(1, rows.stream().mapToInt(Map::size).max().orElse(0));

        MutableMatrix matrix = BackendCreator.createMatrix(size, size, width,
                SimulationBackendConfig.DOUBLE_PRECISION,
                SimulationBackendConfig.BACKEND,
                SimulationBackendConfig.executor());

        for (int r = 0; r < size; r++) {
            Map<Integer, Double> row    = rows.get(r);
            double[]             values = new double[row.size()];
            int[]                cols   = new int[row.size()];
            int                  i      = 0;
            for (Map.Entry<Integer, Double> entry : row.entrySet()) {
                cols[i] = entry.getKey();
                values[i] = entry.getValue();
                i++;
            }
            matrix.setRow(r, values, cols, i);
        }
        return matrix;
    }
}
