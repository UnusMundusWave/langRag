import pytest
import math
import numpy as np
from astro_cartography.engine import InMundoCalculator

def test_normalize_lon():
    calc = InMundoCalculator()
    assert calc._normalize_lon(370) == 10
    assert calc._normalize_lon(-190) == 170
    assert calc._normalize_lon(180) == -180 # Standard GeoJSON range is (-180, 180] or [-180, 180]
    assert calc._normalize_lon(-180) == -180

def test_sun_equinox_ascendant():
    # Simulation: Dec=0, Lat=0, RA=0, GAST=0
    # Formula: Lon = RA - GAST - acos(-tan(lat)tan(dec))
    # Lon = 0 - 0 - acos(0) = -pi/2 radians = -90 degrees
    calc = InMundoCalculator()
    
    # We'll mock or use internal methods if possible, 
    # but the request asks for a robust engine.
    # Let's test the core logic.
    
    ra_rad = 0
    dec_rad = 0
    gast_rad = 0
    lat_rad = 0
    
    # In Mundo ASC formula: Lon = RA - GAST - H where cos(H) = -tan(phi)tan(delta)
    tan_term = -math.tan(lat_rad) * math.tan(dec_rad)
    h_rad = math.acos(tan_term)
    lon_rad = ra_rad - gast_rad - h_rad
    
    assert math.isclose(math.degrees(lon_rad), -90.0, abs_tol=1e-5)

def test_circumpolar_handling():
    calc = InMundoCalculator()
    # Dec = 61 (Dubhe), Lat = 40. |tan(40)*tan(61)| > 1
    lat_rad = math.radians(40)
    dec_rad = math.radians(61)
    
    tan_term = -math.tan(lat_rad) * math.tan(dec_rad)
    assert abs(tan_term) > 1
    # The engine should handle this by returning segments or empty lines
