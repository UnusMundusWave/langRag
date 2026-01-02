import geojson
from astro_cartography.engine import InMundoCalculator
from typing import List, Dict, Any
import swisseph as swe

class AstroGeoJSONGenerator:
    PLANET_COLORS = {
        swe.SUN: "#FFD700",    # Gold
        swe.MOON: "#C0C0C0",   # Silver
        swe.MERCURY: "#808080",# Gray
        swe.VENUS: "#FF69B4",  # HotPink
        swe.MARS: "#FF4500",   # OrangeRed
        swe.JUPITER: "#DA70D6",# Orchid
        swe.SATURN: "#A0522D", # Sienna
        swe.URANUS: "#00FFFF", # Cyan
        swe.NEPTUNE: "#0000FF",# Blue
        swe.PLUTO: "#8B0000",  # DarkRed
    }

    PLANET_NAMES = {
        swe.SUN: "Sun",
        swe.MOON: "Moon",
        swe.MERCURY: "Mercury",
        swe.VENUS: "Venus",
        swe.MARS: "Mars",
        swe.JUPITER: "Jupiter",
        swe.SATURN: "Saturn",
        swe.URANUS: "Uranus",
        swe.NEPTUNE: "Neptune",
        swe.PLUTO: "Pluto",
    }

    PLANET_HIERARCHY = {
        swe.SUN: 1, swe.MOON: 1,
        swe.MERCURY: 2, swe.VENUS: 2, swe.MARS: 2,
        swe.JUPITER: 3, swe.SATURN: 3, swe.URANUS: 3, swe.NEPTUNE: 3, swe.PLUTO: 3
    }

    ELEMENTS = {
        "Aries": "Fire", "Leo": "Fire", "Sagittarius": "Fire",
        "Taurus": "Earth", "Virgo": "Earth", "Capricorn": "Earth",
        "Gemini": "Air", "Balance": "Air", "Aquarius": "Air",
        "Cancer": "Water", "Scorpio": "Water", "Pisces": "Water"
    }

    SIGNS = ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Balance", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"]

    def __init__(self, ephe_path=None):
        self.calculator = InMundoCalculator(ephe_path)

    def _get_zodiac_info(self, jd_ut, planet_id):
        # long, lat, dist, speed_long...
        res, ret = swe.calc_ut(jd_ut, planet_id, swe.FLG_SWIEPH)
        lon = res[0]
        sign_idx = int(lon / 30)
        sign_name = self.SIGNS[sign_idx]
        element = self.ELEMENTS.get(sign_name, "Unknown")
        return sign_name, element

    def generate(self, jd_ut: float, planets: List[int] = None, ruler_id: int = None) -> Dict[str, Any]:
        if planets is None:
            planets = [swe.SUN, swe.MOON, swe.MERCURY, swe.VENUS, swe.MARS, 
                       swe.JUPITER, swe.SATURN, swe.URANUS, swe.NEPTUNE, swe.PLUTO]

        features = []
        for planet_id in planets:
            lines = self.calculator.calculate_planet_lines(jd_ut, planet_id)
            planet_name = self.PLANET_NAMES.get(planet_id, f"Planet_{planet_id}")
            color = self.PLANET_COLORS.get(planet_id, "#FFFFFF")
            
            # Use provided ruler_id or default hierarchy
            if ruler_id is not None and planet_id == ruler_id:
                hierarchy = 1
            else:
                hierarchy = self.PLANET_HIERARCHY.get(planet_id, 3)
                
            sign, element = self._get_zodiac_info(jd_ut, planet_id)

            # Extra data for Local Space (RA, Dec)
            xx, ret_flag = swe.calc_ut(jd_ut, planet_id, swe.FLG_EQUATORIAL | swe.FLG_SWIEPH)
            ra, dec = xx[0], xx[1]

            for line_type in ['MC', 'IC', 'ASC', 'DSC']:
                coords = lines.get(line_type, [])
                if not coords:
                    continue
                
                # Split segments if longitude jump > 180
                segments = []
                current_segment = [coords[0]]
                for i in range(1, len(coords)):
                    if abs(coords[i][0] - coords[i-1][0]) > 180:
                        segments.append(current_segment)
                        current_segment = []
                    current_segment.append(coords[i])
                segments.append(current_segment)

                geometry = geojson.MultiLineString(segments) if len(segments) > 1 else geojson.LineString(coords)

                feature = geojson.Feature(
                    id=f"{planet_name}_{line_type}",
                    geometry=geometry,
                    properties={
                        "planet": planet_name,
                        "planet_id": int(planet_id),
                        "line": line_type,
                        "stroke": color,
                        "hierarchy_level": hierarchy,
                        "element": element,
                        "zodiac_sign": sign,
                        "ra": float(ra),
                        "dec": float(dec),
                        "description": f"Ligne de {planet_name} ({line_type}) - Signe: {sign} ({element})"
                    }
                )
                features.append(feature)

        # Calculate GAST for Local Space on frontend
        gast_hours = swe.sidtime(jd_ut)

        return geojson.FeatureCollection(
            features,
            metadata={
                "calculation_method": "IN_MUNDO_V1",
                "jd_ut": jd_ut,
                "gast_deg": gast_hours * 15.0
            }
        )
