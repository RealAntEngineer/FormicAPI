package com.rae.formicapi.foundation.units;

public enum Pressure implements IUnit {
    PASCALS(1),
    BAR(1f / 100000),
    ATMOSPHERES(1f / 101300),
    PSI(1f / 6895);

    private final double a;

    Pressure(double a) {
        this.a = a;
    }

    public double convert(double pascal) {
        return pascal * a;
    }

}
