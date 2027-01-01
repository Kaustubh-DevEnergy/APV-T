# APV-T: Simulation of Vertical Bifacial Solar Thermal Collectors on Farmland

How much heat can vertical, double-sided solar thermal collectors deliver when crops grow between the rows? This Python model combines sunlight on both collector sides, collector efficiency, crop shading, land use and cost.

**Author:** Kaustubh Jagtap
**Developed at:** Institute of new Energy Systems (InES), Technische Hochschule Ingolstadt
**Project and funding:** see [CREDITS.md](CREDITS.md)

## What it calculates

| Part | Method |
| --- | --- |
| Sunlight on front and rear | View factors for parallel rows, row-to-row shading, Perez sky model (pvlib) |
| Heat output | Steady-state collector model (ISO 9806 form) |
| Crop yield | AquaCrop with barley as a stand-in for strawberry, or a simple shade rule |
| Land use | Land Equivalent Ratio (LER) per land area |
| Cost | LCOE and NPV |

It also runs a sensitivity study with 55 cases and compares three European sites.

## Quick start

```bash
git clone https://github.com/Kaustubh-DevEnergy/APV-T.git
cd APV-T
pip install -r requirements.txt
# Download the weather files as described in FIRST_RUN.md, then:
python src/main.py
```

Results are saved in `results/`.

## How it was checked

`pytest tests` compares the row geometry with an independent ray simulation. It also checks that no direct sunlight is lost or created between the rows.

The model has not been validated against measurements.

## Limits

- Rows are treated as endless. Light reflected from one row to the next is not included.
- The collector model uses one mean fluid temperature and no incidence angle correction.
- Rainfall is synthetic. AquaCrop often predicts higher yields in the shade with it. In that case the model uses a simple rule: 0.9 % less yield per 1 % shade.
- The collector coefficients, costs and the land use of the reference field (`reference_gcr`) are inputs and should be replaced with project data.

## More

- [INSTALLATION.md](INSTALLATION.md): setup
- [FIRST_RUN.md](FIRST_RUN.md): weather data
- [USAGE.md](USAGE.md): custom runs
- [CREDITS.md](CREDITS.md): people and references
