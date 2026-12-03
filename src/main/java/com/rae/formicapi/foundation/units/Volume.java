
package com.rae.formicapi.foundation.units;

public enum Volume implements IUnit {
    // Base unit: kilograms; GRAMS is converted from it so the prefix handler yields kg, mg, ...
    BUCKET(1000),
    LITERS(1),
    CUBIC_METER(1000);

    private final double a;

    Volume(double a) {
        this.a = a;
    }

    public double convert(double kilograms) {
        return kilograms * a;
    }

}