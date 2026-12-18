# SPDX-FileCopyrightText: 2026 CNR-IBE e ARSIAL
# SPDX-License-Identifier: GPL-3.0-or-later
"""Da griglia regolare lat/lon a poligoni (province, comuni, bacini...).

    pesi = pesi_poligoni(lat, lon, poligoni, maschera=np.isfinite(campo[0]))
    serie = media_su_poligoni(campo, pesi)        # (T, lat, lon) -> (T, P)

Il peso di una cella per un poligono e' l'AREA dell'intersezione cella-poligono,
calcolata in proiezione equivalente (ETRS89-LAEA, EPSG:3035): le celle di bordo
contano per la parte che cade dentro, e la diversa area delle celle con la
latitudine e' gia' considerata.
"""
import numpy as np

CRS_AREE = "EPSG:3035"     # proiezione equivalente per l'Europa


def celle_griglia(lat, lon, maschera=None):
    """GeoDataFrame con un poligono per cella (colonne i_lat, i_lon), in EPSG:4326.
    lat, lon: centri cella (1D, passo regolare) ; maschera (lat, lon): True = cella da usare."""
    import geopandas as gpd
    from shapely import box

    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    if maschera is None:
        maschera = np.ones((lat.size, lon.size), bool)
    i_lat, i_lon = np.nonzero(maschera)
    geometrie = box(lon[i_lon] - dlon / 2, lat[i_lat] - dlat / 2, lon[i_lon] + dlon / 2, lat[i_lat] + dlat / 2)
    return gpd.GeoDataFrame({"i_lat": i_lat, "i_lon": i_lon}, geometry=geometrie, crs="EPSG:4326")


def pesi_poligoni(lat, lon, poligoni, maschera=None):
    """Matrice dei pesi (P, n_lat, n_lon): area (km2) di ogni cella dentro ogni poligono.

    poligoni: GeoDataFrame (qualsiasi CRS), l'ordine delle righe e' l'ordine dei P poligoni.
    maschera: (n_lat, n_lon) True dove la griglia ha dati (es. np.isfinite(campo[0]));
              le celle senza dati non entrano nei pesi.
    """
    import geopandas as gpd

    celle = celle_griglia(lat, lon, maschera).to_crs(CRS_AREE)
    pol = gpd.GeoDataFrame({"i_pol": np.arange(len(poligoni))},
                           geometry=poligoni.geometry.to_crs(CRS_AREE).make_valid().values, crs=CRS_AREE)
    inter = gpd.overlay(celle, pol, how="intersection", keep_geom_type=True)
    pesi = np.zeros((len(poligoni), len(lat), len(lon)))
    np.add.at(pesi, (inter["i_pol"].to_numpy(), inter["i_lat"].to_numpy(), inter["i_lon"].to_numpy()),
              inter.geometry.area.to_numpy() / 1e6)
    return pesi


def media_su_poligoni(campo, pesi):
    """Media pesata del campo in ogni poligono.

    campo: (T, n_lat, n_lon) oppure (n_lat, n_lon) ; pesi: (P, n_lat, n_lon) da pesi_poligoni.
    Le celle NaN in un passo di tempo sono escluse e i pesi rinormalizzati su quelle valide.
    Ritorna (T, P) oppure (P,) ; NaN dove il poligono non ha celle valide.
    """
    x = np.asarray(campo, dtype=float)
    uno = x.ndim == 2
    x = x[None] if uno else x
    w = pesi.reshape(len(pesi), -1).T                     # (celle, P)
    v = x.reshape(len(x), -1)                             # (T, celle)
    ok = np.isfinite(v)
    somma = np.where(ok, v, 0.0) @ w
    peso = ok.astype(float) @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(peso > 0, somma / peso, np.nan)
    return out[0] if uno else out


# ====================================================================================
# da punti a mappa di isolinee
# ====================================================================================
def superficie(lat, lon, valori, regione, passo_km=2.0, distanza_max=25.0, lisciature=(0.01, 0.1, 1, 10, 100)):
    """Superficie liscia (thin-plate spline) per i punti, da disegnare a isolinee dentro `regione` (GeoDataFrame).
    La lisciatura e' quella con l'errore piu' basso togliendo un punto alla volta (leave-one-out).
    Ritorna (lon2d, lat2d, z, errore): z NaN fuori dalla regione e a piu' di distanza_max km dal punto piu' vicino; errore =
    RMSE leave-one-out, cioe' quanto si sbaglia in media dove non c'e' una stazione."""
    import geopandas as gpd
    from pyproj import Transformer
    from scipy.interpolate import RBFInterpolator
    from scipy.spatial import cKDTree
    from shapely import contains_xy

    va, vieni = (Transformer.from_crs(a, b, always_xy=True) for a, b in (("EPSG:4326", CRS_AREE), (CRS_AREE, "EPSG:4326")))
    xy = np.column_stack(va.transform(np.asarray(lon), np.asarray(lat))) / 1000          # km
    v = np.asarray(valori, float)
    base = dict(kernel="thin_plate_spline", degree=1)
    errori = []
    for s in lisciature:
        via = [RBFInterpolator(np.delete(xy, i, 0), np.delete(v, i), smoothing=s * 1000, **base)(xy[i:i + 1])[0] for i in range(len(v))]
        errori.append(np.sqrt(np.mean((np.array(via) - v) ** 2)))
    k = int(np.argmin(errori))

    forma = gpd.GeoSeries(regione.geometry.to_crs(CRS_AREE).make_valid().values, crs=CRS_AREE).union_all()
    x0, y0, x1, y1 = np.array(forma.bounds) / 1000
    gx, gy = np.meshgrid(np.arange(x0, x1 + passo_km, passo_km), np.arange(y0, y1 + passo_km, passo_km))
    punti = np.column_stack([gx.ravel(), gy.ravel()])
    z = RBFInterpolator(xy, v, smoothing=lisciature[k] * 1000, **base)(punti).reshape(gx.shape)
    fuori = ~contains_xy(forma.buffer(passo_km * 1500), gx * 1000, gy * 1000)              # un po' oltre il bordo, poi si ritaglia
    z[fuori | (cKDTree(xy).query(punti)[0].reshape(gx.shape) > distanza_max)] = np.nan
    lon2d, lat2d = vieni.transform(gx * 1000, gy * 1000)
    return lon2d, lat2d, z, errori[k]
