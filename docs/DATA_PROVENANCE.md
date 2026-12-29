# Data Provenance: `creditscore-rs`

## Real Empirical Calibration Source

| Field | Value |
|---|---|
| Local fleet file | `$REAL_DATA_DIR/sba_status_real.csv` (718 bytes, 11 aggregated data rows + header) |
| Agency / upstream source | US Small Business Administration (SBA) 7(a) & 504 Loan Program status summary (`b1/finobservatory/data/parquet/sba_status.parquet`) |
| Notice on local artifact | The fleet file `sba_status_real.csv` contains **program-by-status aggregate totals** (not loan-level microdata). Individual loan-level rows are therefore generated deterministically in `benchmarks/generate_data.py` (fixed seed = 42) calibrated to the exact SBA 7(a) aggregate moments below. |

### Exact SBA 7(a) Aggregate Moments Read from `sba_status_real.csv`

| Status | `n_loans` | `gross_approval_usd` | `sba_guaranteed_usd` | `gross_charge_off_usd` | Derived Mean Loan (USD) | Guarantee Ratio |
|---|---:|---:|---:|---:|---:|---:|
| `P I F` | 1,179,360 | 312,271,576,772.64 | 230,815,031,825.8817 | 0.00 | 264,780.54 | 0.7391 |
| `CHGOFF` | 220,688 | 38,298,463,055.55 | 27,811,591,516.15315 | 23,875,313,169.429905 | 173,541.21 | 0.7262 |
| Resolved (`PIF + CHGOFF`) | 1,400,048 | 350,570,039,828.19 | 258,626,623,342.03485 | 23,875,313,169.429905 | 250,398.59 | 0.7377 |

Derived calibration targets:
- Resolved default rate (`CHGOFF / (PIF + CHGOFF)`): `220,688 / 1,400,048 = 0.15762888` (15.76%)
- Charge-off gross loss rate (`gross_charge_off_usd / gross_approval_usd` on `CHGOFF`): `0.62340134` (62.34%)

## Generated Benchmark & Parity Datasets (Gitignored)

Generated deterministically by `benchmarks/generate_data.py` into `benchmarks/data/` (excluded via `.gitignore`; never committed to git):

- `benchmarks/data/parity.csv`: `N = 10,000` loans, `p = 15` numeric credit features + binary `default` (seed `42`)
- `benchmarks/data/scale.csv`: `N = 250,000` loans, `p = 15` numeric credit features + binary `default` (seed `1042`)
- `benchmarks/data/dataset_meta.json`: exact calibration parameters and realized dataset summary statistics
