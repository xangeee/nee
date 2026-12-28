# Earth Engine point sampling (daily means, Sentinel-1/2 windows, elevation).

import pandas as pd
import numpy as np
import calendar
import ee



def generate_month_days(coordinates,year,month):
  # Get the number of days in the specified month
  num_days = calendar.monthrange(year, month)[1]

  # Create a list of dates for the specified month
  dates = pd.date_range(start=f'{year}-{month}-01', periods=num_days)

  # Create the DataFrame
  data = {
      'year': dates.year,
      'month': dates.month,
      'day': dates.day,
      'longitude': [coordinates[0]] * num_days,
      'latitude': [coordinates[1]] * num_days,
  }

  df_daily = pd.DataFrame(data)

  return df_daily



def dataframe2Collection(df):
  features = []
  for _, row in df.iterrows():
      # Ensure year, month, and day are integers, handling potential NaNs
      year = int(row['year']) if pd.notna(row['year']) else None
      month = int(row['month']) if pd.notna(row['month']) else None
      day = int(row['day']) if pd.notna(row['day']) else None

      # Skip this row if any of the date components are missing
      if year is None or month is None or day is None:
          continue

      geom = ee.Geometry.Point([row['longitude'], row['latitude']])
      props = {
          'id': row['id'],
          'year':    year,
          'month':   month,
          'day':     day,
          'longitude': row['longitude'],
          'latitude': row['latitude'],
          # 'nee': row['NEE_VUT_REF']
      }
      features.append(ee.Feature(geom, props))
  points = ee.FeatureCollection(features)
  return points

def apply_resample(img, scale=1000):
    return img.resample('bilinear').reproject(ee.Projection('EPSG:4326').atScale(scale))


def sampleElevation(feature):
    elevation=ee.Image("CGIAR/SRTM90_V4").select(['elevation'])
    # Reduce (sample) only at this feature’s geometry
    sampled = elevation.reduceRegion(
            reducer = ee.Reducer.mean(),   # or .first(), .sum(), etc.
            geometry = feature.geometry(),
            scale=90,
            bestEffort = True
        )
    # Set all of those band values onto the feature
    return feature.set(sampled)

def sampleDaily(feature, bands, imageId, scale, days_window=-1, time_unit='day', fill_value=-9999,
                sum_bands=None):
    """Aggregate an image collection over one day (or a window) at the feature's point.

    bands      bands averaged over the period (mean of the images), as in the training data.
    sum_bands  optional {source_band: output_name}: bands summed over the period instead,
               written under output_name. Example: {'total_precipitation_hourly':
               'total_precipitation_sum'} gives the daily precipitation total (m) from the
               ERA5-Land hourly values. The accumulated 'total_precipitation' band must not
               be summed: it already accumulates from 00 UTC within each day.
    """
    sum_bands = sum_bands or {}
    sum_src, sum_out = list(sum_bands.keys()), list(sum_bands.values())
    # Extract year, month, and day from the feature's properties
    year  = ee.Number(feature.get('year')).int()
    month = ee.Number(feature.get('month')).int()
    day   = ee.Number(feature.get('day')).int()

    center = ee.Date.fromYMD(year, month, day)
    if days_window != -1:
      # Build start & end dates for that day with a specified window and time unit
      start  = center.advance(-days_window//2, time_unit)
      end    = center.advance(days_window//2, time_unit)
    else:
      start  = center
      end    = center.advance(1, time_unit) # Advance by one unit to include the whole day/hour

    collection = ee.ImageCollection(imageId).filterDate(start, end)

    # daily aggregate: mean of the images
    image = (collection
                    .select(bands)
                    .map(lambda img: apply_resample(img, scale))
                    # .map(maskL4578sr) # Apply cloud mask - only for Landsat
                    .mean())\
                 .rename(bands)
    images = [image]

    # daily aggregate: sum of the images (e.g. daily precipitation total)
    if sum_src:
        images.append(collection
                      .select(sum_src)
                      .map(lambda img: apply_resample(img, scale))
                      .sum()
                      .rename(sum_out))

    # Merge into one image
    composite = ee.Image.cat(images)

    # Reduce (sample) only at this feature’s geometry
    sampled = composite.reduceRegion(
        reducer = ee.Reducer.mean(),   # or .first(), .sum(), etc.
        geometry = feature.geometry(),
        scale    = scale,
        bestEffort = True
    )

    # Set all of those band values onto the feature
    # Ensure every band is present; fill missing keys with sentinel
    out_bands = bands + sum_out
    defaults = ee.Dictionary.fromLists(out_bands, ee.List.repeat(fill_value, len(out_bands)))
    sampled  = defaults.combine(sampled, True)   # observed values override defaults

    return feature.set(sampled)


def get_daily_dataset_values(df, collection_id, band_names, scale=1000, sum_bands=None):
    points = dataframe2Collection(df)
    daily_samples = points.map(
        lambda feature: sampleDaily(feature, band_names, collection_id, scale=scale,
                                    sum_bands=sum_bands)
    )
    return daily_samples.getInfo()


def maskS2sr(image):
    # Select the Scene Classification Layer (SCL)
    scl = image.select('SCL')

    # Keep only "good" land/water pixels
    good = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))  # vegetation, bare soil, water

    # Scale reflectance (Sentinel-2 SR values are 0–10000)
    scaled = image.select('B.*').multiply(0.0001)

    # Return scaled image with mask applied
    return image.addBands(scaled, None, True).updateMask(good)


def sampleDaily_sentinel2(feature, bands, imageId, scale, days_window=16, fill_value=-9999):
    year  = ee.Number(feature.get('year')).int()
    month = ee.Number(feature.get('month')).int()
    day   = ee.Number(feature.get('day')).int()

    center = ee.Date.fromYMD(year, month, day)
    start  = center.advance(-days_window//2, 'day')
    end    = center.advance(days_window//2, 'day')

    ic = (ee.ImageCollection(imageId)
            .filterBounds(feature.geometry())
            .filterDate(start, end)
            .map(maskS2sr)
            .select(bands))

    # Build image; avoid NaN and ensure pixels exist with unmask(fill_value)
    image = ee.Image(ee.Algorithms.If(
        ic.size().gt(0),
        ic.mosaic().select(bands),
        ee.Image.constant(ee.List.repeat(fill_value, len(bands))).rename(bands)
    )).unmask(fill_value).rename(bands)

    sampled = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        scale=scale,
        bestEffort=True
    )

    # Ensure every band is present; fill missing keys with sentinel
    defaults = ee.Dictionary.fromLists(bands, ee.List.repeat(fill_value, len(bands)))
    sampled  = defaults.combine(sampled, True)   # observed values override defaults

    return feature.set(sampled)

# Sentinel-1 helpers (preprocess + features)
def s1_preprocess(img):
    """
    Keep IW GRD at 10 m with VV & VH. (S1 in GEE is already sigma0 in linear units.)
    """
    # Keep original VV and VH and incidence angle
    return (img
            .select(['VV','VH','angle'])
            .rename(['VV','VH','inc']))  # keep incidence if you later want angle-normalization

def add_s1_features(img):
    """
    Add common S1 variables for vegetation/management:
      - VV_dB, VH_dB
      - VV_VH_ratio_lin (linear-space ratio)
      - VV_minus_VH_dB (dB difference)
      - RVI_proxy = 4*VH/(VV+VH)
    Retain original VV and VH bands.
    """
    vv = img.select('VV')
    vh = img.select('VH')
    eps = ee.Image.constant(1e-6)

    ratio_lin = vv.add(eps).divide(vh.add(eps)).rename('VV_VH_ratio_lin')
    diff_db = vv.subtract(vh).rename('VV_minus_VH')
    rvi = vh.multiply(4.0).divide(vv.add(vh).add(eps)).rename('RVI_proxy')

    # Return the original image with the new bands added
    return img.addBands([vv, vh, ratio_lin, diff_db, rvi])

def s1_collection_for(feature, start, end):
    """
    Build a filtered S1 collection for a geometry & date window.
    (Merges both passes; if you prefer, filter to ASCENDING or DESCENDING.)
    """
    geom = feature.geometry()
    return (ee.ImageCollection('COPERNICUS/S1_GRD')
            .filterBounds(geom)
            .filterDate(start, end)
            .filter(ee.Filter.eq('instrumentMode', 'IW'))
            .filter(ee.Filter.eq('resolution_meters', 10))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
            .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
            .map(s1_preprocess)
            .map(add_s1_features)
            # (optional) quick speckle smoothing:
            # .map(lambda i: i.focal_mean(radius=30, units='meters'))
            )


def sampleDailyS1(feature, bands, scale, days_window=5, fill_value=-9999):
    """
    Samples a small time window of Sentinel-1, mosaics it, and sets band means on the feature.
    Expects the feature to carry 'year','month','day' properties and a geometry.
    """
    year  = ee.Number(feature.get('year')).int()
    month = ee.Number(feature.get('month')).int()
    day   = ee.Number(feature.get('day')).int()

    center = ee.Date.fromYMD(year, month, day)
    start  = center.advance(-days_window // 2, 'day')
    end    = center.advance( days_window // 2, 'day')

    ic = s1_collection_for(feature, start, end).select(bands)

    # Build a small composite; if empty, emit fill values
    image = ee.Image(ee.Algorithms.If(
        ic.size().gt(0),
        ic.mosaic().select(bands),
        ee.Image.constant(ee.List.repeat(fill_value, len(bands))).rename(bands)
    )).unmask(fill_value).rename(bands)

    # Reduce over the point/polygon
    sampled = image.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=feature.geometry(),
        scale=scale,
        bestEffort=True,
        maxPixels=1e9
    )

    # Ensure all keys present
    defaults = ee.Dictionary.fromLists(bands, ee.List.repeat(fill_value, len(bands)))
    sampled  = defaults.combine(sampled, True)

    return feature.set(sampled)

