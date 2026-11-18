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
