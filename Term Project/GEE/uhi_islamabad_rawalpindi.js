/**
 * SAM Term Project - Urban heat island drivers, Islamabad-Rawalpindi
 * Google Earth Engine Code Editor script: https://code.earthengine.google.com
 *
 * What it does
 *   1. Builds a cloud-masked, multi-date mean land surface temperature (deg C)
 *      from Landsat 8/9 Collection 2 Level-2 for the pre-monsoon window.
 *   2. Adds the model predictors: NDVI, NDBI, MNDWI, built-up and water
 *      fraction (ESA WorldCover), elevation and slope (SRTM), population (WorldPop).
 *   3. Exports ONE 30 m GeoTIFF in EPSG:32643 to Google Drive.
 *
 * Run it in two passes
 *   Pass 1: leave USE_DATES empty, press Run, read the Console scene table.
 *   Pass 2: copy the 2-4 clearest dates into USE_DATES, press Run again,
 *           check the map and Console statistics, then start the export
 *           from the Tasks tab.
 *
 * Exported band order (a GeoTIFF does not keep band names):
 *   1 LST_C   2 NDVI   3 NDBI   4 MNDWI   5 N_OBS
 *   6 BUILT_FRAC   7 WATER_FRAC   8 ELEV   9 SLOPE   10 POP
 * NoData value: -9999
 */

// ---------------------------------------------------------------------------
// 1. Parameters - edit these
// ---------------------------------------------------------------------------
var AOI = ee.Geometry.Rectangle([72.90, 33.45, 73.25, 33.80]);  // W, S, E, N (about 1,250 km2)
var CRS = 'EPSG:32643';          // UTM zone 43N
var SCALE = 30;                  // metres
var YEARS = [2026];              // add 2025 if 2026 gives too few clear scenes
var START_DATE = '05-01';        // month-day, inclusive
var END_DATE = '07-01';          // month-day, EXCLUSIVE (so 30 June is included)
var START_YEAR_SHIFT = 0;        // -1 makes the window start in the PREVIOUS year (winter: Dec to Feb)
// Season windows used in the paper (set YEARS = [2024] or [2025], then):
//   winter        START_DATE '12-01', END_DATE '03-01', START_YEAR_SHIFT -1
//   spring        '03-01' to '05-01'
//   pre-monsoon   '05-01' to '07-01'
//   monsoon       '07-01' to '10-01'
//   post-monsoon  '10-01' to '12-01'
var MIN_CLEAR_FRACTION = 0.85;   // keep a scene only if >= 85% of the AOI is clear
var MAX_ST_UNCERTAINTY_K = 5;    // mask pixels with LST uncertainty above this (99 disables it)
var USE_DATES = [];              // e.g. ['2026-05-14', '2026-06-01']; empty = every scene that passes
var EXPORT_FOLDER = 'SAM_UHI';   // Google Drive folder
var NODATA = -9999;

// ---------------------------------------------------------------------------
// 2. Landsat preprocessing
// ---------------------------------------------------------------------------
var dateFilter = ee.Filter.or.apply(null, YEARS.map(function (y) {
  return ee.Filter.date((y + START_YEAR_SHIFT) + '-' + START_DATE, y + '-' + END_DATE);
}));

function prep(img) {
  // QA_PIXEL bits 0-4: fill, dilated cloud, cirrus, cloud, cloud shadow
  var clear = img.select('QA_PIXEL').bitwiseAnd(31).eq(0)
      .and(img.select('QA_RADSAT').eq(0))
      .and(img.select('ST_QA').multiply(0.01).lte(MAX_ST_UNCERTAINTY_K))
      .rename('clear');

  // Share of the AOI that is usable; area outside the scene footprint counts as unusable
  var validFrac = clear.unmask(0).reduceRegion({
    reducer: ee.Reducer.mean(),
    geometry: AOI,
    scale: 90,
    bestEffort: true,
    maxPixels: 1e9
  }).get('clear');

  // Collection 2 scale factors (USGS)
  var sr = img.select('SR_B.').multiply(0.0000275).add(-0.2);
  sr = sr.updateMask(sr.gte(0).and(sr.lte(1)));   // USGS valid range for surface reflectance is 0-1
  var lst = img.select('ST_B10').multiply(0.00341802).add(149.0).subtract(273.15).rename('LST_C');
  var ndvi = sr.normalizedDifference(['SR_B5', 'SR_B4']).rename('NDVI');
  var ndbi = sr.normalizedDifference(['SR_B6', 'SR_B5']).rename('NDBI');
  var mndwi = sr.normalizedDifference(['SR_B3', 'SR_B6']).rename('MNDWI');

  return lst.addBands([ndvi, ndbi, mndwi])
      .updateMask(clear)
      .copyProperties(img, ['system:time_start', 'SPACECRAFT_ID', 'CLOUD_COVER'])
      .set({
        date: ee.Date(img.get('system:time_start')).format('YYYY-MM-dd'),
        valid_frac: validFrac
      });
}

var candidates = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .merge(ee.ImageCollection('LANDSAT/LC09/C02/T1_L2'))
    .filterBounds(AOI)
    .filter(dateFilter)
    .map(prep);

var usable = candidates.filter(ee.Filter.gte('valid_frac', MIN_CLEAR_FRACTION));
var scenes = USE_DATES.length > 0 ? usable.filter(ee.Filter.inList('date', USE_DATES)) : usable;

print('Scenes in the date window:', candidates.size());
print('Scenes passing the clear-fraction filter:', usable.size());
print('Scenes used in the composite:', scenes.size());
print('Candidate scenes (pick USE_DATES from this table):',
    ee.FeatureCollection(candidates.sort('system:time_start').map(function (im) {
      return ee.Feature(null, {
        date: im.get('date'),
        satellite: im.get('SPACECRAFT_ID'),
        clear_fraction: im.get('valid_frac')
      });
    })));

var comp = scenes.mean();                                    // LST_C, NDVI, NDBI, MNDWI
var nObs = scenes.select('LST_C').count().rename('N_OBS');   // valid observations per pixel

// ---------------------------------------------------------------------------
// 3. Predictors
// ---------------------------------------------------------------------------
var dem = ee.Image('USGS/SRTMGL1_003').select('elevation').rename('ELEV');
var slope = ee.Terrain.slope(dem).rename('SLOPE');

// ESA WorldCover 10 m: 50 = built-up, 80 = permanent water. Averaged to 30 m this gives a 0-1 fraction.
var worldCover = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');

function toFraction30(binary, name) {
  return binary
      .setDefaultProjection(worldCover.projection())
      .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
      .reproject({crs: CRS, scale: SCALE})
      .rename(name);
}

var builtFrac = toFraction30(worldCover.eq(50), 'BUILT_FRAC');
var waterFrac = toFraction30(worldCover.eq(80), 'WATER_FRAC');

// WorldPop 2020, people per 100 m pixel (= per hectare). Use the zonal MEAN, not the sum.
var pop = ee.ImageCollection('WorldPop/GP/100m/pop')
    .filter(ee.Filter.eq('country', 'PAK'))
    .filter(ee.Filter.eq('year', 2020))
    .first()
    .select('population')
    .rename('POP');

// ---------------------------------------------------------------------------
// 4. Stack, inspect, export
// ---------------------------------------------------------------------------
var BANDS = ['LST_C', 'NDVI', 'NDBI', 'MNDWI', 'N_OBS',
             'BUILT_FRAC', 'WATER_FRAC', 'ELEV', 'SLOPE', 'POP'];

var stack = comp.addBands(nObs)
    .addBands(builtFrac)
    .addBands(waterFrac)
    .addBands(dem.resample('bilinear'))
    .addBands(slope.resample('bilinear'))
    .addBands(pop.resample('bilinear'))
    .select(BANDS)
    .toFloat()
    .clip(AOI);

Map.centerObject(AOI, 11);
Map.addLayer(comp.select('LST_C'),
    {min: 30, max: 55, palette: ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']}, 'LST (deg C)');
Map.addLayer(comp.select('NDVI'),
    {min: 0, max: 0.8, palette: ['#d73027', '#fee08b', '#1a9850']}, 'NDVI', false);
Map.addLayer(builtFrac, {min: 0, max: 1, palette: ['white', 'black']}, 'Built-up fraction', false);
Map.addLayer(ee.FeatureCollection([ee.Feature(AOI)]).style({color: 'black', fillColor: '00000000'}), {}, 'AOI');

// Sanity checks: LST should be roughly 30-55 deg C in May-June, and most of the AOI should have N_OBS >= 2
print('LST_C 1st/50th/99th percentile and mean (deg C):',
    comp.select('LST_C').reduceRegion({
      reducer: ee.Reducer.percentile([1, 50, 99]).combine({reducer2: ee.Reducer.mean(), sharedInputs: true}),
      geometry: AOI, scale: 90, bestEffort: true, maxPixels: 1e9
    }));
print('N_OBS min/max:',
    nObs.reduceRegion({
      reducer: ee.Reducer.minMax(),
      geometry: AOI, scale: 90, bestEffort: true, maxPixels: 1e9
    }));

var tag = 'uhi_stack_' + YEARS.join('_');
Export.image.toDrive({
  image: stack.unmask(NODATA),
  description: tag,
  folder: EXPORT_FOLDER,
  fileNamePrefix: tag,
  region: AOI,
  crs: CRS,
  scale: SCALE,
  maxPixels: 1e9,
  fileFormat: 'GeoTIFF'
});

// ---------------------------------------------------------------------------
// 5. PART 2 (optional): 500 m cells, OLS, random forest with spatial blocks, Gi* hot spots
//    Set RUN_PART2 = true once Part 1 looks right (USE_DATES set, statistics plausible).
//    Earth Engine has no GWR or spatial lag/error regression: export the CSV at the end and
//    run those in Python (mgwr, spreg) or ArcGIS Pro.
// ---------------------------------------------------------------------------
var RUN_PART2 = false;
var CELL = 500;                  // analysis cell size, metres
var MAX_SLOPE = 10;              // primary domain: cells with mean slope <= 10 degrees
var BLOCK = 3000;                // spatial block size for cross-validation, metres
var PREDICTORS = ['NDVI', 'BUILT_FRAC', 'MNDWI', 'ELEV', 'SLOPE'];
var STEP = {NDVI: 0.1, BUILT_FRAC: 0.1, MNDWI: 0.1, ELEV: 100, SLOPE: 1};   // coefficients are per this step

if (RUN_PART2) {
  // 5.1 Keep pixels valid on every selected date, then average to 500 m cells
  var fullDates = stack.select('N_OBS').eq(ee.Image.constant(scenes.size()));
  var layers = stack.select(['LST_C', 'NDVI', 'NDBI', 'MNDWI']).updateMask(fullDates)
      .addBands(stack.select(['BUILT_FRAC', 'WATER_FRAC', 'ELEV', 'SLOPE']))
      .reproject({crs: CRS, scale: SCALE});

  function toCells(img) {
    return img.reproject({crs: CRS, scale: SCALE})
        .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
        .reproject({crs: CRS, scale: CELL});
  }
  var cellMeans = toCells(layers);
  var validShare = toCells(fullDates.unmask(0));                         // share of each cell with a full six-date LST
  var insideShare = toCells(ee.Image.constant(1).clip(AOI).unmask(0));  // share of each cell inside the study area

  // 5.2 Cell filters used in the paper: >= 80% inside, >= 60% valid LST, <= 50% water, slope <= 10 degrees
  var keep = insideShare.gte(0.8)
      .and(validShare.divide(insideShare).gte(0.6))
      .and(cellMeans.select('WATER_FRAC').lte(0.5))
      .and(cellMeans.select('SLOPE').lte(MAX_SLOPE));
  var cells = cellMeans.updateMask(keep);
  Map.addLayer(cells.select('LST_C'),
      {min: 30, max: 48, palette: ['#2c7bb6', '#abd9e9', '#ffffbf', '#fdae61', '#d7191c']}, 'LST, 500 m cells', false);

  // 5.3 Table of cell centres (UTM metres) with predictors rescaled by STEP, 3 km block and fold ids
  var table = cells.select(['LST_C'].concat(PREDICTORS)).sample({
    region: AOI, scale: CELL, projection: ee.Projection(CRS), geometries: true, dropNulls: true
  }).map(function (f) {
    var xy = ee.List(f.geometry().transform(CRS, 1).coordinates());
    var x = ee.Number(xy.get(0)), y = ee.Number(xy.get(1));
    var props = {x_c: x, y_c: y, const: 1,
                 fold: x.divide(BLOCK).floor().multiply(7).add(y.divide(BLOCK).floor()).mod(5)};
    PREDICTORS.forEach(function (p) { props[p + '_s'] = ee.Number(f.get(p)).divide(STEP[p]); });
    return f.set(props);
  });
  print('Cells in the primary domain (about 3,700 expected):', table.size());

  // 5.4 OLS: coefficients are degC per STEP (compare with the OLS table in the paper)
  var xNames = ['const'].concat(PREDICTORS.map(function (p) { return p + '_s'; }));
  var ols = table.reduceColumns({
    reducer: ee.Reducer.linearRegression({numX: xNames.length, numY: 1}),
    selectors: xNames.concat(['LST_C'])
  });
  print('OLS coefficients: intercept, ' + PREDICTORS.join(', '), ee.Array(ols.get('coefficients')).project([0]));

  // 5.5 Random forest with spatial block cross-validation (5 folds of whole 3 km blocks)
  var rf = ee.Classifier.smileRandomForest({numberOfTrees: 300, minLeafPopulation: 5, seed: 0})
      .setOutputMode('REGRESSION');
  var oof = ee.FeatureCollection(ee.List.sequence(0, 4).map(function (k) {
    var model = rf.train({features: table.filter(ee.Filter.neq('fold', k)),
                          classProperty: 'LST_C', inputProperties: PREDICTORS});
    return table.filter(ee.Filter.eq('fold', k)).classify(model, 'pred_rf');
  })).flatten();
  var meanY = ee.Number(oof.aggregate_mean('LST_C'));
  var sse = ee.Number(oof.map(function (f) {
    return f.set('e2', ee.Number(f.get('LST_C')).subtract(ee.Number(f.get('pred_rf'))).pow(2));
  }).aggregate_sum('e2'));
  var sst = ee.Number(oof.map(function (f) {
    return f.set('t2', ee.Number(f.get('LST_C')).subtract(meanY).pow(2));
  }).aggregate_sum('t2'));
  print('Random forest, spatial-block CV: R2', ee.Number(1).subtract(sse.divide(sst)),
        'RMSE (degC)', sse.divide(oof.size()).sqrt());

  // 5.6 Getis-Ord Gi* with binary weights: the 3 x 3 window is the cell plus its eight neighbours.
  //     z-scores are not FDR-corrected here (|z| >= 1.96 about 95%, >= 2.58 about 99%).
  var lstCell = cells.select('LST_C');
  var win = ee.Kernel.square({radius: 1, units: 'pixels', normalize: false});
  var winSum = lstCell.reduceNeighborhood({reducer: ee.Reducer.sum(), kernel: win});
  var winN = lstCell.mask().reduceNeighborhood({reducer: ee.Reducer.sum(), kernel: win});   // W_i
  var st = lstCell.reduceRegion({
    reducer: ee.Reducer.mean().combine({reducer2: ee.Reducer.stdDev(), sharedInputs: true})
        .combine({reducer2: ee.Reducer.count(), sharedInputs: true}),
    geometry: AOI, scale: CELL, maxPixels: 1e9
  });
  var mu = ee.Number(st.get('LST_C_mean')), sd = ee.Number(st.get('LST_C_stdDev')), nn = ee.Number(st.get('LST_C_count'));
  var giZ = winSum.subtract(winN.multiply(mu))
      .divide(winN.multiply(nn).subtract(winN.pow(2)).divide(nn.subtract(1)).sqrt().multiply(sd))
      .rename('GiZ');
  Map.addLayer(giZ, {min: -4, max: 4, palette: ['#2166ac', '#67a9cf', '#f7f7f7', '#ef8a62', '#b2182b']}, 'Gi* z-score');
  print('Hot-spot cells, z >= 1.96:', giZ.gte(1.96).reduceRegion({reducer: ee.Reducer.sum(), geometry: AOI, scale: CELL, maxPixels: 1e9}),
        'Cold-spot cells, z <= -1.96:', giZ.lte(-1.96).reduceRegion({reducer: ee.Reducer.sum(), geometry: AOI, scale: CELL, maxPixels: 1e9}));

  // 5.7 Export the cell table for GWR, spatial lag/error models, FDR and bootstrap steps outside Earth Engine
  Export.table.toDrive({
    collection: table,
    description: 'uhi_cells_500m',
    folder: EXPORT_FOLDER,
    fileFormat: 'CSV',
    selectors: ['x_c', 'y_c', 'fold', 'LST_C'].concat(PREDICTORS)
  });
}
