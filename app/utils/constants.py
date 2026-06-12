"""
Clinical constants: target labs, reference ranges, unit conversions, DKA thresholds.
"""

# Target analytes for DKA risk model
TARGET_LABS = [
    "Glucose",
    "Potassium",
    "Sodium",
    "Carbon Dioxide",
    "Creatinine",
]

# Canonical names mapping from Synthea descriptions
LAB_NAME_MAP = {
    "Glucose": "glucose",
    "Potassium": "potassium",
    "Sodium": "sodium",
    "Carbon Dioxide": "bicarbonate",   # CO2 used as bicarbonate proxy
    "Creatinine": "creatinine",
    "Hemoglobin A1c/Hemoglobin.total in Blood": "hba1c",
    "Urea Nitrogen": "bun",
    "Chloride": "chloride",
}

# Reference ranges (low, high) in standard units
REFERENCE_RANGES = {
    "glucose":      (70.0,  100.0),   # mg/dL fasting
    "potassium":    (3.5,   5.0),     # mmol/L
    "sodium":       (136.0, 145.0),   # mmol/L
    "bicarbonate":  (22.0,  29.0),    # mmol/L
    "creatinine":   (0.6,   1.2),     # mg/dL
    "hba1c":        (4.0,   5.6),     # %
    "bun":          (7.0,   20.0),    # mg/dL
    "chloride":     (98.0,  106.0),   # mmol/L
}

# Absolute impossible value bounds (physiologically impossible)
IMPOSSIBLE_BOUNDS = {
    "glucose":      (0.0,   2000.0),
    "potassium":    (0.5,   12.0),
    "sodium":       (100.0, 180.0),
    "bicarbonate":  (1.0,   50.0),
    "creatinine":   (0.1,   30.0),
    "hba1c":        (2.0,   20.0),
    "bun":          (1.0,   200.0),
    "chloride":     (70.0,  140.0),
}

# Delta check thresholds: max allowable change per hour
DELTA_THRESHOLDS_PER_HOUR = {
    "glucose":      300.0,    # mg/dL/hr
    "potassium":    2.0,      # mmol/L/hr
    "sodium":       10.0,     # mmol/L/hr
    "bicarbonate":  10.0,     # mmol/L/hr
    "creatinine":   2.0,      # mg/dL/hr
    "hba1c":        0.5,      # %/hr (basically no change expected short-term)
}

# DKA biochemical thresholds (for label creation and risk scoring)
DKA_THRESHOLDS = {
    "glucose_high":        250.0,    # mg/dL — hyperglycaemia
    "bicarbonate_low":     18.0,     # mmol/L — metabolic acidosis
    "potassium_low":       3.5,      # mmol/L
    "potassium_high":      5.5,      # mmol/L (DKA can cause hyperK)
    "anion_gap_high":      12.0,     # mmol/L (if computable)
}

# DKA-related condition codes (SNOMED) in Synthea
DKA_CONDITION_CODES = [
    "73211009",   # Diabetes mellitus
    "44054006",   # Diabetes mellitus type 2
    "15777000",   # Prediabetes
]

DKA_CONDITION_KEYWORDS = ["diabetes", "ketoacid", "DKA", "hyperglycemi"]

# Interfering medications (affect lab values)
INTERFERING_MEDICATIONS = {
    "glucose_elevating": ["steroid", "prednisone", "dexamethasone", "methylprednisolone",
                          "cortisone", "hydrocortisone"],
    "potassium_depleting": ["furosemide", "hydrochlorothiazide", "thiazide", "loop diuretic",
                             "bumetanide"],
    "potassium_elevating": ["spironolactone", "ACE inhibitor", "lisinopril", "enalapril",
                             "potassium chloride"],
}

# Unit conversion factors to standard units
UNIT_CONVERSIONS = {
    "glucose": {
        "mmol/L": 18.0,    # multiply by 18 to get mg/dL
        "mg/dL":   1.0,
    },
    "creatinine": {
        "umol/L":  0.01131,  # multiply to get mg/dL
        "mg/dL":   1.0,
    },
}
