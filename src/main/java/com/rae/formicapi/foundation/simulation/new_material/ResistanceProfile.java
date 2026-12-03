package com.rae.formicapi.foundation.simulation.new_material;

import java.util.ArrayList;
import java.util.List;

/**
 * Resistance rating as a step function of temperature (K).
 * <pre>
 * ResistanceProfile.upTo(450, EXCELLENT).upTo(800, GOOD).above(NOT_RECOMMENDED)
 * ResistanceProfile.constant(EXCELLENT)
 * </pre>
 * Temperatures above the last limit give UNKNOWN unless above(...) was used.
 */
public final class ResistanceProfile {
    private final double[] limits;               // ascending upper bounds (inclusive)
    private final ChemicalResistance[] ratings;  // same length as limits
    private final ChemicalResistance beyond;

    private ResistanceProfile(double[] limits, ChemicalResistance[] ratings, ChemicalResistance beyond) {
        this.limits = limits;
        this.ratings = ratings;
        this.beyond = beyond;
    }

    public static ResistanceProfile constant(ChemicalResistance rating) {
        return new ResistanceProfile(new double[0], new ChemicalResistance[0], rating);
    }

    public static Builder upTo(double maxTemperature, ChemicalResistance rating) {
        return new Builder().upTo(maxTemperature, rating);
    }

    /** Allocation-free lookup. */
    public ChemicalResistance at(double temperature) {
        for (int i = 0; i < limits.length; i++) {
            if (temperature <= limits[i]) return ratings[i];
        }
        return beyond;
    }

    public static final class Builder {
        private final List<Double> limits = new ArrayList<>();
        private final List<ChemicalResistance> ratings = new ArrayList<>();

        public Builder upTo(double maxTemperature, ChemicalResistance rating) {
            if (!limits.isEmpty() && maxTemperature <= limits.get(limits.size() - 1)) {
                throw new IllegalArgumentException("Temperature limits must be strictly increasing");
            }
            limits.add(maxTemperature);
            ratings.add(rating);
            return this;
        }

        public ResistanceProfile above(ChemicalResistance rating) {
            return finish(rating);
        }

        public ResistanceProfile build() {
            return finish(ChemicalResistance.UNKNOWN);
        }

        private ResistanceProfile finish(ChemicalResistance beyond) {
            double[] l = new double[limits.size()];
            for (int i = 0; i < l.length; i++) l[i] = limits.get(i);
            return new ResistanceProfile(l, ratings.toArray(new ChemicalResistance[0]), beyond);
        }
    }
}