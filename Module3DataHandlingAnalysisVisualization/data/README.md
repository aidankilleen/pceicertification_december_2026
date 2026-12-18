# Data files for Module 3

All five files are **small, synthetic teaching datasets** written for this course. They are not real
records about real people, so they can be edited, broken and rebuilt freely during exercises.

| File | Shape | Used by |
|---|---|---|
| `students.csv` | 20 rows: `name, year_group, subject, score, attendance_pct` | 3.1, 3.2, 3.4, 3.5 |
| `students_dirty.csv` | the same data with deliberate faults | 3.1, 3.6 |
| `fruit.csv` | 14 rows: `weight_g, width_mm, sweetness, label` | 3.3, 3.4 |
| `weather_galway.csv` | 12 rows, one per month: `rainfall_mm, mean_temp_c, sunshine_hours` | 3.2, 3.5 |
| `reviews.json` | nested JSON: a shop, its reviews, each with a customer object and a list of tags | 3.1, 3.2 |

## Faults planted in `students_dirty.csv`

Delegates should find these in objective 3.1 and again in the 3.6 audit:

| Row | Fault | Type of problem |
|---|---|---|
| `cian murphy` | lower-case name, `maths` not `Maths`, score written as `" 72 "` | inconsistent formatting, whitespace |
| `Niamh Kelly` | the whole row appears twice | duplicate |
| `Darragh O'Neill` | `score` is empty | missing value |
| `Saoirse Walsh` | `year_group` is `five`, not `5` | type mismatch |
| `Oisin Doyle` | `attendance_pct` is `93%` | formatting error |
| `Caoimhe Ryan` | `score` is `910` | out-of-range value (a typo for 91) |
| `Fionn Gallagher` | subject is `MATHS` | inconsistent casing |
| `Roisin Brennan` | `score` is `eighty-three` | type mismatch |
| `Eoin Lynch` | `attendance_pct` is empty | missing value |
| last row | the name is a single space | missing identifier |

`weather_galway.csv` uses figures of the right order of magnitude for the west of Ireland, but they
are rounded teaching values, not official Met Éireann records. Don't quote them as real climate data.
