package com.rae.formicapi.foundation.units;

public enum Power implements IUnit {
    // Base unit: watts
    WATTS(1),
    HORSEPOWER(1 / 745.69987),
    BTU_PER_HOUR(3.412142);

    private final double a;

    Power(double a) {
        this.a = a;
    }

    public double convert(double watts) {
        return watts * a;
    }

}