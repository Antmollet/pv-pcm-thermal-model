# Thermal modeling of PV modules with phase change materials (PCM)

Georgia Tech, ME 8933 Special Problem, Fall 2026. Antoine Mollet and Alexis Leluin.

A 1D transient thermal model of PV modules with a PCM layer on the rear side, statistically validated on one year of measured time-series data in Metz (France). It is used to optimise the PCM melting temperature and to compare the annual energy gain in Metz and Atlanta (USA).

The method, the assumptions and the results are explained in the article: `article.pdf`.

## Contents

| File | Description |
|---|---|
| `article.pdf` | Research article |
| `pcm_mono_si.py` | Monocrystalline silicon module |
| `pcm_cigs.py` | CIGS thin-film module (glass-glass) |
| `archive/v0_explicit_euler.py` | First version (explicit Euler), replaced by an implicit scheme for stability and computation time |

## Notes

- The Metz measurement data (one year of time series at a 10 s step: irradiance, ambient temperature, wind speed and module temperatures) are not included in this repository.
- The Atlanta weather data are downloaded from NASA POWER (internet connection required).
- Computation time: about 45 minutes per script, due to the size of the dataset (one year at a 10 s time step).
