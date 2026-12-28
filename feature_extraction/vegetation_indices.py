# Sentinel-2 vegetation indices (calculate_indices).
# Copied verbatim from the inference API (app/utils/vegetation_indices.py) so that
# the training features are extracted exactly as the API extracts them in production.


import numpy as np

eps = 1e-6
def calculate_ndvi(nir, red):
    """
    Normalized Difference Vegetation Index
    """
    ndvi = (nir - red) / (nir + red)+eps
    
    return ndvi

def calculate_evi(nir, red, blue):
    """
    Enhanced Vegetation Index
    """
    # Coeficientes estándar para EVI
    G = 2.5  # Factor de ganancia
    L = 1.0  # Factor de corrección del suelo
    C1, C2 = 6.0, 7.5  # Coeficientes de aerosol
    
    # Evitar división por cero
    denominator = nir + C1 * red - C2 * blue + L
    evi = G * (nir - red) / denominator+eps
    
    return evi

def SAVI(NIR, red):
    return np.where((NIR + red + 0.5) != 0,
                    ((NIR - red) / (NIR + red + 0.5)) * 1.5,
                    0)

def red_edge_indices1(nir,re1,re2,re3,nir_narrow,red):
    
    # Red-edge / chlorophyll indices
    ndre1 = (nir - re1) / (nir + re1 + eps)
    ndre2 = (nir - re2) / (nir + re2 + eps)
    ndre3 = (nir_narrow - re3) / (nir_narrow + re3 + eps)
    mtci  = (re2 - re1) / (re1 - red + eps)

    return ndre1,ndre2,ndre3,mtci

def red_edge_indices2(nir,re1,re2,re3,green):
    # Red-edge / chlorophyll indices
    ci_green=nir/(green+eps)
    ci_re1=nir/(re1+eps)
    ci_re2=nir/(re2+eps)
    ci_re3=nir/(re3+eps)

    return ci_green,ci_re1,ci_re2,ci_re3

def TCG(blue, green, red, NIR, SWIR, SWIR2):
    return (-0.1603 * blue +
            0.2819 * green -
            0.4934 * red +
            0.7940 * NIR -
            0.0002 * SWIR -
            0.1446 * SWIR2)

def TCW(blue, green, red, NIR, SWIR, SWIR2):
    return (0.0315 * blue +
            0.2021 * green +
            0.3102 * red +
            0.1594 * NIR -
            0.6806 * SWIR -
            0.6109 * SWIR2)

def NDMI(NIR, SWIR):
    return np.where((NIR + SWIR) != 0,
                    (NIR - SWIR) / (NIR + SWIR),
                    0)


def NBR(nir,swir2):
    return (nir - swir2)/(nir + swir2)

def MSAVI2(NIR, RED):
    """Modified Soil Adjusted Vegetation Index 2"""
    return (2 * NIR + 1 - np.sqrt((2 * NIR + 1)**2 - 8 * (NIR - RED))) / 2

def NDWI(nir,swir):
    return (nir-swir) / (nir+swir+eps)

def calculate_evi2(nir, red):
    """
    Enhanced Vegetation Index
    """
    # Coeficientes estándar para EVI
    G = 2.5  # Factor de ganancia
    L = 1.0  # Factor de corrección del suelo
    C1 = 2.4  # Coeficientes de aerosol
    
    # Evitar división por cero
    denominator = nir + C1 * red + L
    evi = G * (nir - red) / denominator
    
    # evi = np.where(np.isnan(evi), 0, evi)
    
    return evi

def MCARI2(N, R, G):
    numerator = 1.5 * (2.5 * (N - R) - 1.3 * (N - G))
    denominator = np.sqrt(((2.0 * N + 1)**2) - (6.0 * N - 5 * np.sqrt(R)) - 0.5)
    return numerator / denominator

def NDYI(G, B):
    return (G - B) / (G + B)

def GARI(N, G, B, R):
    return (N - (G - (B - R))) / (N + (G - (B - R)))

def LSWI(N, S1):
    """Land Surface Water Index"""
    return (N - S1) / (N + S1)

def DVI(N, R):
    """Difference Vegetation Index"""
    return N - R

def FCVI(N, R, G, B):
    """Fluorescence Correction Vegetation Index"""
    return N - ((R + G + B) / 3.0)

# Sentinel2 variables are expected to be passed in 
# as columns in the dataframe
def calculate_indices(df):
 
    df_copy = df.copy()
    
    blue = df_copy['b2'].values  # blue
    green = df_copy['b3'].values  # green
    red = df_copy['b4'].values    # red
    nir = df_copy['b8'].values    # nir
    swir=df_copy['b11'].values
    swir2=df_copy['b12'].values
        
    re1=df_copy['b5'].values
    re2=df_copy['b6'].values
    re3=df_copy['b7'].values
    nir_narrow=df_copy['b8a'].values

    df_copy['ndvi'] = calculate_ndvi(nir, red)
    
    df_copy['evi'] = calculate_evi(nir, red, blue)
    
    df_copy['evi2'] = calculate_evi2(nir, red)

    df_copy['tcg']=TCG(blue, green, red, nir, swir, swir2)

    df_copy['tcw']=TCW(blue, green, red, nir, swir, swir2)
    
    df_copy['ndmi']=NDMI(nir, swir)
    df_copy['savi']=SAVI(nir, red)

    df_copy['mcari2']=MCARI2(nir, red,green)
    df_copy['ndyi']=NDYI(green, blue)
    df_copy['gari']=GARI(nir, green, blue, red)
    df_copy['lswi']=LSWI(nir, swir)
    df_copy['dvi']=DVI(nir, red)
    df_copy['fcvi']=FCVI(nir, red, green, blue)

    df_copy['nbr']=NBR(nir,swir2) #(harvest/burn/residue sensitivity)
    df_copy['ndre1'],df_copy['ndre2'],df_copy['ndre3'],df_copy['mtci']=red_edge_indices1(nir,re1,re2,re3,nir_narrow,red)
    
    df_copy['msavi2']=MSAVI2(nir,red)

    df_copy['ndwi']=NDWI(nir,swir)

    df_copy['ci_green'],df_copy['ci_re1'],df_copy['ci_re2'],df_copy['ci_re3']=red_edge_indices2(nir,re1,re2,re3,green)

    df_copy['green_nir']=green/(nir+eps)
    df_copy['nir_swir2']=nir/(swir+eps)

    df_copy['blue_green']=blue/(green+eps)
    df_copy['swir2_nir']=swir2/(nir+eps)
    df_copy['gndvi']=(nir-green)/(df_copy['ndvi']+green+eps)
  
    return df_copy