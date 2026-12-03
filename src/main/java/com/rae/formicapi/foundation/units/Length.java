
package com.rae.formicapi.foundation.units;

public enum Length implements IUnit {
    // Base unit: meters (prefixes like km/cm/mm come from IUnit)
    METERS(1),
    INCHES(1 / 0.0254),
    FEET(1 / 0.3048),
    YARDS(1 / 0.9144),
    MILES(1 / 1609.344);

    private final double a;

    Length(double a) {
        this.a = a;
    }

    public double convert(double meters) {
        return meters * a;
    }

}