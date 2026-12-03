package com.rae.formicapi.foundation.simulation.new_material;

import java.util.Optional;
import java.util.OptionalDouble;

public interface Material {
    String getName();

    MaterialType getType();

    /** Returns the raw function, or null if this material doesn't define the property. No allocation. */
    TemperatureFunction getFunction(MaterialProperty property);

    /** Fast path: returns NaN if the property is undefined. No boxing, no Optional. */
    default double getValue(MaterialProperty property, double temperature) {
        TemperatureFunction f = getFunction(property);
        return f == null ? Double.NaN : f.evaluate(temperature);
    }

    default Optional<TemperatureFunction> getProperty(MaterialProperty property) {
        return Optional.ofNullable(getFunction(property));
    }

    default OptionalDouble getPropertyValue(MaterialProperty property, double temperature) {
        TemperatureFunction f = getFunction(property);
        return f == null ? OptionalDouble.empty() : OptionalDouble.of(f.evaluate(temperature));
    }

    @FunctionalInterface
    interface TemperatureFunction {
        double evaluate(double temperature);
    }
}