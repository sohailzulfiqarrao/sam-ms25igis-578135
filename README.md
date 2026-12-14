# Spatial Analysis & Modelling, Fall 2026

Coursework for Spatial Analysis and Modelling, MS Remote Sensing and GIS, Institute of Geographical Information
Systems (IGIS), NUST, Islamabad. Instructor: Dr. Javed Iqbal. One repository for the semester, published as a
GitHub Pages site. The term project is here now; labs and assignments will follow.

**Site:** https://sohailzulfiqarrao.github.io/sam-ms25igis-578135/

**Main page:** https://sohailzulfiqarrao.github.io/

## Term project: urban heat in Islamabad and Rawalpindi

Drivers and spatial patterns of land surface temperature in the twin cities (Landsat 8/9, 500 m grid): OLS, spatial
lag and error models, geographically weighted regression, random forest with spatial-block validation, hot spot and
cluster analysis, 18 seasonal and yearly composites and a MODIS check.

Group project: Sohail Zulfiqar, Muhammad Amjad, Nimrah Ehsan, Sawera Khan, Fatima Zaheer.

| | |
|---|---|
| Results page | [open](https://sohailzulfiqarrao.github.io/sam-ms25igis-578135/Term%20Project/) |
| Report | [PDF](Term%20Project/UHI_Islamabad_Rawalpindi_Term_Project_Report.pdf) |
| Poster | [PDF](Term%20Project/UHI_Islamabad_Rawalpindi_HD_Poster.pdf) |
| Analysis scripts | [`Term Project/scripts/`](Term%20Project/scripts/) |
| Earth Engine script | [`Term Project/GEE/`](Term%20Project/GEE/) (not yet run on Earth Engine) |
| 500 m grid | [`Term Project/data/`](Term%20Project/data/) (CSV and GeoPackage) |
| Tables and figures | [`Term Project/outputs/`](Term%20Project/outputs/) |

### Main results

- Surface temperature falls by 2.59 °C per +0.1 NDVI; OLS explains 82% of the variance.
- OLS residuals stay clustered (Moran's I 0.66); the spatial error model removes it (−0.02).
- GWR predicts held-out 3 km blocks best (R² 0.90), ahead of random forest (0.83) and OLS (0.81).
- A cool core over central Islamabad persists; hot spots move between years (mean Jaccard index 0.28).
- MODIS agrees on the pattern (r = 0.91) but is 7.5 °C cooler than Landsat.

### Running the scripts

Python 3 with `numpy pandas scipy statsmodels scikit-learn libpysal esda spreg mgwr geopandas rasterio matplotlib
planetary-computer pystac-client`. Run from `Term Project/scripts` in number order: `01` lists scenes, `02` builds the
30 m stack, `03` the 500 m grid, `04`–`06` the models, GWR and hot spots, `07` and `09` the figures, `13`–`15` the
seasons and MODIS check, `18`–`21` further tests. Data are read from the Microsoft Planetary Computer (no login).

## Layout

```
index.html           course page
assets/              stylesheet and images of the pages
Term Project/        report, poster, results page, scripts, data, tables and figures
```

---
**Author:** Sohail Zulfiqar, MS GIS & Remote Sensing, NUST IGIS
