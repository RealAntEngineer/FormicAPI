package com.rae.formicapi.foundation.simulation.new_material;

/** Qualitative chemical resistance rating, ordered from best to worst. */
public enum ChemicalResistance {

    //Don't use it yet it's incubating
    EXCELLENT(3, "No effect"),
    GOOD(2, "Minor effect"),
    FAIR(1, "Moderate effect, limited use"),
    POOR(0, "Severe effect, short-term use only"),
    NOT_RECOMMENDED(-1, "Do not use"),
    UNKNOWN(Integer.MIN_VALUE, "Not rated");

    private final int score;
    private final String description;

    ChemicalResistance(int score, String description) {
        this.score = score;
        this.description = description;
    }

    public int getScore() { return score; }
    public String getDescription() { return description; }

    public boolean isAtLeast(ChemicalResistance required) {
        return this != UNKNOWN && score >= required.score;
    }
}