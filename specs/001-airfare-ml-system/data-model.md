# Data Model: Airfare Prediction System

**Phase**: 1 — Design & Contracts
**Date**: 2026-06-09

## Source Dataset

**File**: `data/df_2025_clean.parquet`
**Records**: ~451,000
**Format**: Parquet (columnar)

## Entities

### FlightRecord

The core observation — a single ticket coupon from the BTS/DB1B survey.

| Field | Type | Description | Role |
|-------|------|-------------|------|
| RpYear | int | Report year | Feature (numeric) |
| RpMonth | int | Report month | Feature (numeric) |
| SchFlYr_1 | int | Scheduled flight year | Feature (numeric) |
| SchFlMo_1 | int | Scheduled flight month | Feature (numeric) |
| Apt_1 | str | Origin airport code (IATA) | Feature (categorical) |
| Apt_2 | str | Destination airport code (IATA) | Feature (categorical) |
| CityMktID_1 | int | Origin city market ID | Feature (categorical) |
| CityMktID_2 | int | Destination city market ID | Feature (categorical) |
| CouponSeg | int | Number of flight segments | Feature (numeric) |
| MktCarrier_1 | str | Marketing carrier code | Feature (categorical) |
| PurWinGrp | int | Purchase window group (days before departure) | Feature (numeric, recommendation target) |
| TotalAmt | float | Total ticket price paid | **Target** |

### Relationships

```
FlightRecord
├── Airport (Apt_1) ────────────────── Origin of travel
├── Airport (Apt_2) ────────────────── Destination of travel
├── CityMarket (CityMktID_1) ───────── Origin market
├── CityMarket (CityMktID_2) ───────── Destination market
├── Carrier (MktCarrier_1) ────────── Marketing airline
└── PurchaseWindow (PurWinGrp) ────── Days before departure
```

No foreign-key relationships are enforced in the dataset; all fields are
denormalized into a single flat table.

### PurchaseWindow (PurWinGrp) Semantics

| Value | Meaning |
|-------|---------|
| 1 | 0–7 days before departure |
| 2 | 8–14 days |
| 3 | 15–21 days |
| 4 | 22–30 days |
| 5 | 31–60 days |
| 6 | 61–90 days |
| 7 | 91–120 days |
| 8 | 121–180 days |
| 9 | 181–365 days |
| 10 | 366+ days |

These are ordinal — higher values mean earlier purchase. The recommendation
engine uses this ordering to suggest the optimal window.

## Feature Groups

### Numeric Features (passed through without encoding)
- RpYear, RpMonth
- SchFlYr_1, SchFlMo_1
- CouponSeg
- PurWinGrp

### Categorical Features (one-hot encoded)
- Apt_1, Apt_2
- CityMktID_1, CityMktID_2
- MktCarrier_1

### Target
- TotalAmt (float, continuous)

## Preprocessing Pipeline

```text
ColumnTransformer(
    ("cat", OneHotEncoder(
        categories="auto",
        handle_unknown="infrequent_if_exist",
        min_frequency=0.01,
        sparse_output=False
    ), ["Apt_1", "Apt_2", "CityMktID_1", "CityMktID_2", "MktCarrier_1"]),
    ("num", "passthrough", ["RpYear", "RpMonth", "SchFlYr_1", "SchFlMo_1",
                            "CouponSeg", "PurWinGrp"])
)
```

For Linear Regression only, a `StandardScaler` is applied to all columns
within a separate pipeline branch.

## Validation Rules

- TotalAmt MUST be positive (> 0)
- CouponSeg MUST be >= 1
- PurWinGrp MUST be in range 1–10
- Apt_1 and Apt_2 MUST NOT be identical (origin != destination)
- All records with null TotalAmt or null in any feature column are dropped
- Unknown categories at inference receive the "infrequent" fallback
