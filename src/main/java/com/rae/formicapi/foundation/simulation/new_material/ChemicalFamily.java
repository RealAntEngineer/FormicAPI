package com.rae.formicapi.foundation.simulation.new_material;

/** Broad classes of chemical environment a material can be exposed to. */
public enum ChemicalFamily {
    WATER("Liquid water"),
    STEAM("Steam / water vapor"),
    SALT_SOLUTION("Salt solutions, brines"),
    NON_OXIDIZING_ACID("Non-oxidizing acids (HCl, dilute H2SO4, acetic...)"),
    OXIDIZING_ACID("Oxidizing acids (HNO3, conc. H2SO4...)"),
    BASE("Alkalis (NaOH, KOH, ammonia...)"),
    ORGANIC_SOLVENT("Organic solvents (alcohols, ketones...)"),
    HYDROCARBON("Fuels and oils"),
    HALOGEN("Halogens and halogenated gases (Cl2, F2, HF...)"),
    OXIDIZING_GAS("Oxidizing gases (O2, air, CO2, NOx) - oxidation at high temperature"),
    REDUCING_GAS("Reducing gases (H2, CO)"),
    SULFUR_GAS("Sulfur-bearing gases (H2S, SO2)"),
    INERT_GAS("Inert gases (N2, Ar, He)");

    private final String description;

    ChemicalFamily(String description) { this.description = description; }

    public String getDescription() { return description; }
}