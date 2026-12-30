package com.rae.formicapi.foundation.simulation.nodal.core;

public class SimulationContext {

    public final AssemblyMatrix matrix; // the assembly matrix
    public final double[]       rhs;    // right-hand side

    public SimulationContext(int numNodes) {
        matrix = new AssemblyMatrix(numNodes);
        rhs = new double[numNodes];
    }
}