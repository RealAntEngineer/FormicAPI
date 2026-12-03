package com.rae.formicapi.foundation.units;

public enum Speed implements IUnit {
    // Base unit: meters per second
    METERS_PER_SECOND(1),
    METERS_PER_HOUR(3.6e-3),
    MILES_PER_HOUR(2.2369362921),
    KNOTS(1 / 0.514444),
    FEET_PER_SECOND(1 / 0.3048);

    private final double a;

    Speed(double a) {
        this.a = a;
    }

    public double convert(double metersPerSecond) {
        return metersPerSecond * a;
    }

}