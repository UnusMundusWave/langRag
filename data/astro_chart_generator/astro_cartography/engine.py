import swisseph as swe
import numpy as np
import math
from typing import Dict, List, Any

class InMundoCalculator:
    def __init__(self, ephe_path=None):
        if ephe_path:
            swe.set_ephe_path(ephe_path)
        # Drapeaux critiques : Équatorial (RA/Dec) et Vitesse (pour précision)
        self.flags = swe.FLG_EQUATORIAL | swe.FLG_SWIEPH | swe.FLG_SPEED

    def _to_rad(self, deg):
        return np.radians(deg)

    def _to_deg(self, rad):
        return np.degrees(rad)

    def _normalize_lon(self, lon_deg):
        """Normalise la longitude entre -180 et 180 pour GeoJSON."""
        return (lon_deg + 180) % 360 - 180

    def calculate_planet_lines(self, jd_ut: float, planet_id: int) -> Dict[str, List[List[float]]]:
        """
        Calcule les 4 lignes In Mundo pour une planète donnée.
        Utilise numpy pour calculer tous les points de latitude simultanément.
        """
        # 1. Récupération des données astronomiques (RA, Dec)
        # xx[0] is RA, xx[1] is Dec
        xx, ret_flag = swe.calc_ut(jd_ut, planet_id, self.flags)
        ra_deg = xx[0]
        dec_deg = xx[1]

        # 2. Temps Sidéral de Greenwich (GAST)
        gast_hours = swe.sidtime(jd_ut) 
        gast_deg = gast_hours * 15.0

        # 3. Préparation des vecteurs de latitude
        # Résolution de 0.5 degré pour un bon compromis performance/précision
        lat_range = np.arange(-89.5, 90.0, 0.5) 
        lat_rads = self._to_rad(lat_range)
        
        dec_rad = self._to_rad(dec_deg)
        ra_rad = self._to_rad(ra_deg)
        gast_rad = self._to_rad(gast_deg)

        results = {}

        # --- CALCUL MC / IC ---
        # MC : Lon = RA - GAST
        mc_lon_deg = ra_deg - gast_deg
        mc_lon_norm = self._normalize_lon(mc_lon_deg)
        results['MC'] = [[mc_lon_norm, float(lat)] for lat in lat_range]
        
        # IC : Lon = RA - GAST + 180
        ic_lon_norm = self._normalize_lon(mc_lon_deg + 180)
        results['IC'] = [[ic_lon_norm, float(lat)] for lat in lat_range]

        # --- CALCUL ASC / DSC ---
        # Terme critique : -tan(lat) * tan(dec)
        tan_term = -np.tan(lat_rads) * np.tan(dec_rad)
        
        # Filtrage des zones circumpolaires (valeurs hors [-1, 1])
        valid_mask = np.abs(tan_term) <= 1
        
        if np.any(valid_mask):
            valid_lats = lat_range[valid_mask]
            valid_tan = tan_term[valid_mask]
            h_rad = np.arccos(valid_tan)
            
            # ASC : Lon = RA - GAST - H
            asc_lons_deg = ra_deg - gast_deg - self._to_deg(h_rad)
            asc_lons_norm = self._normalize_lon(asc_lons_deg)
            results['ASC'] = [list(coord) for coord in zip(asc_lons_norm, valid_lats)]
            
            # DSC : Lon = RA - GAST + H
            dsc_lons_deg = ra_deg - gast_deg + self._to_deg(h_rad)
            dsc_lons_norm = self._normalize_lon(dsc_lons_deg)
            results['DSC'] = [list(coord) for coord in zip(dsc_lons_norm, valid_lats)]
        else:
            results['ASC'] = []
            results['DSC'] = []

        return results
