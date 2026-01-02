import swisseph as swe
import kerykeion
import datetime
import math
import json
import jyotishyamitra
from pathlib import Path

class VedicChart:
    """
    Vedic Chart Generator Class.
    Implements sidereal calculations using Swiss Ephemeris.
    """
    
    # Sidereal Year for more precise Dasha calculations
    SIDEREAL_YEAR = 365.256363
    
    def __init__(self, name, year, month, day, hour, minute, lat, lon, altitude=0, tz_offset=0, node_type='mean', house_system='W', lang='en'):
        """
        Initialize Vedic Chart with birth data and calculation settings.
        :param node_type: 'mean' or 'true'
        :param house_system: 'W' (Whole Sign), 'P' (Placidus), 'S' (Sripati), etc.
        :param lang: 'en' or 'fr'
        """
        self.name = name
        self.year = year
        self.month = month
        self.day = day
        self.hour = hour
        self.minute = minute
        self.lat = lat
        self.lon = lon
        self.altitude = altitude
        self.tz_offset = tz_offset
        self.node_type = node_type
        self.house_system = house_system
        self.lang = lang
        
        # Setup Swiss Ephemeris
        ephe_path = str(Path(kerykeion.__file__).parent / 'sweph')
        swe.set_ephe_path(ephe_path)
        swe.set_sid_mode(swe.SIDM_LAHIRI)
        
        # Calculate Julian Day in UTC
        utc_hour = hour - tz_offset
        self.jd_utc = swe.julday(year, month, day, utc_hour + minute/60.0)
        
        # Node Type Handling
        node_id = swe.MEAN_NODE if node_type == 'mean' else swe.TRUE_NODE
        
        self.PLANETS = {
            "Sun": swe.SUN,
            "Moon": swe.MOON,
            "Mars": swe.MARS,
            "Mercury": swe.MERCURY,
            "Jupiter": swe.JUPITER,
            "Venus": swe.VENUS,
            "Saturn": swe.SATURN,
            "Rahu": node_id,
        }
        
        # Translations
        self.TRANSLATIONS = {
            'en': {
                'signs': ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"],
                'planets': {"Sun": "Sun", "Moon": "Moon", "Mars": "Mars", "Mercury": "Mercury", "Jupiter": "Jupiter", "Venus": "Venus", "Saturn": "Saturn", "Rahu": "Rahu", "Ketu": "Ketu", "Lagna": "Ascendant"}
            },
            'fr': {
                'signs': ["Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge", "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"],
                'planets': {"Sun": "Soleil", "Moon": "Lune", "Mars": "Mars", "Mercury": "Mercure", "Jupiter": "Jupiter", "Venus": "Vénus", "Saturn": "Saturne", "Rahu": "Rahu", "Ketu": "Ketu", "Lagna": "Ascendant"}
            }
        }
        
        self.SIGN_NAMES = self.TRANSLATIONS[lang]['signs']
        
        self.NAKSHATRAS = [
            "Ashwini", "Bharani", "Krittika", "Rohini", "Mrigashira", "Ardra",
            "Punarvasu", "Pushya", "Ashlesha", "Magha", "Purva Phalguni", "Uttara Phalguni",
            "Hasta", "Chitra", "Swati", "Vishakha", "Anuradha", "Jyeshtha",
            "Mula", "Purva Ashadha", "Uttara Ashadha", "Shravana", "Dhanishta", "Shatabhisha",
            "Purva Bhadrapada", "Uttara Bhadrapada", "Revati"
        ]

    def get_planet_data(self, planet_id):
        """Calculate sidereal position, sign, nakshatra, and pada."""
        res, flag = swe.calc_ut(self.jd_utc, planet_id, swe.FLG_SIDEREAL | swe.FLG_SPEED)
        long = res[0]
        speed = res[3]
        
        sign_idx = int(long / 30)
        sign_name = self.SIGN_NAMES[sign_idx]
        degree_in_sign = long % 30
        
        is_retrograde = speed < 0
        
        # Nakshatra (360 / 27 = 13.333... deg per nakshatra)
        nak_idx = int(long / (360.0/27.0))
        nak_name = self.NAKSHATRAS[nak_idx]
        
        # Pada (Each nakshatra has 4 padas. 13.33 / 4 = 3.333... deg per pada)
        pada = int((long % (360.0/27.0)) / (360.0/108.0)) + 1
        
        return {
            "longitude": long,
            "degree": degree_in_sign,
            "sign": sign_name,
            "sign_index": sign_idx + 1,
            "nakshatra": nak_name,
            "pada": pada,
            "retrograde": is_retrograde
        }

    def get_houses(self):
        """Calculate house cusps according to the selected system."""
        try:
            res = swe.houses_ex(self.jd_utc, self.lat, self.lon, ord(self.house_system))
            cusps = res[0]
            ascendant_long = res[1][0]
        except:
            res = swe.houses_ex(self.jd_utc, self.lat, self.lon, b'P') 
            ascendant_long = res[1][0]
            if self.house_system == 'W':
                asc_sign_idx = int(ascendant_long / 30)
                cusps = [(asc_sign_idx + i) % 12 * 30 for i in range(12)]
        
        houses = {}
        for i in range(1, 13):
            sign_idx = int(cusps[i-1] / 30)
            houses[str(i)] = {
                "sign": self.SIGN_NAMES[sign_idx],
                "sign_index": sign_idx + 1,
                "cusp": cusps[i-1]
            }
            
        return houses, ascendant_long

    def get_vargas(self, planet_long, division):
        """Generic varga calculator."""
        v_long = (planet_long * division) % 360
        sign_idx = int(v_long / 30)
        return {
            "sign": self.SIGN_NAMES[sign_idx],
            "degree": v_long % 30
        }

    def calculate_vimshottari(self, moon_long):
        """Calculate Mahadashas using the precise sidereal year."""
        dasha_info = [
            ("Ketu", 7), ("Venus", 20), ("Sun", 6), ("Moon", 10),
            ("Mars", 7), ("Rahu", 18), ("Jupiter", 16), ("Saturn", 19), ("Mercury", 17)
        ]
        
        nak_total_minutes = moon_long * 60
        nak_idx = int(nak_total_minutes / 800)
        minutes_in_nak = nak_total_minutes % 800
        
        start_dasha_idx = nak_idx % 9
        
        total_years = dasha_info[start_dasha_idx][1]
        elapsed_fraction = minutes_in_nak / 800.0
        remaining_years = total_years * (1.0 - elapsed_fraction)
        
        current_date = datetime.datetime(self.year, self.month, self.day, self.hour, self.minute)
        
        dashas = []
        
        # First (partial) dasha
        end_date = current_date + datetime.timedelta(days=remaining_years * self.SIDEREAL_YEAR)
        dashas.append({
            "planet": dasha_info[start_dasha_idx][0],
            "start": current_date.strftime("%Y-%m-%d"),
            "end": end_date.strftime("%Y-%m-%d"),
            "duration_years": round(remaining_years, 4)
        })
        
        current_idx = (start_dasha_idx + 1) % 9
        last_end_date = end_date
        
        for _ in range(9):
            d_name, d_years = dasha_info[current_idx]
            d_end_date = last_end_date + datetime.timedelta(days=d_years * self.SIDEREAL_YEAR)
            dashas.append({
                "planet": d_name,
                "start": last_end_date.strftime("%Y-%m-%d"),
                "end": d_end_date.strftime("%Y-%m-%d"),
                "duration_years": d_years
            })
            last_end_date = d_end_date
            current_idx = (current_idx + 1) % 9
            
        return dashas

    def get_aspects(self, planets_data):
        """
        Calculate Vedic aspects (Drishti).
        """
        aspects = []
        p_names = list(planets_data.keys())
        for i in range(len(p_names)):
            p1_name = p_names[i]
            p1_house = planets_data[p1_name]["sign_index"]
            
            target_house = (p1_house + 6) % 12
            if target_house == 0: target_house = 12
            aspects.append({"from": p1_name, "to_house": target_house, "type": "Full (7th)"})
            
            if p1_name == "Mars":
                for h in [4, 8]:
                    th = (p1_house + h - 1) % 12
                    if th == 0: th = 12
                    aspects.append({"from": p1_name, "to_house": th, "type": f"Special ({h}th)"})
            elif p1_name == "Jupiter":
                for h in [5, 9]:
                    th = (p1_house + h - 1) % 12
                    if th == 0: th = 12
                    aspects.append({"from": p1_name, "to_house": th, "type": f"Special ({h}th)"})
            elif p1_name == "Saturn":
                for h in [3, 10]:
                    th = (p1_house + h - 1) % 12
                    if th == 0: th = 12
                    aspects.append({"from": p1_name, "to_house": th, "type": f"Special ({h}th)"})
        return aspects

    def calculate_yogas(self, planets_data, lagna_data):
        """Basic Vedic Yoga checker."""
        yogas = []
        j_house = planets_data["Jupiter"]["sign_index"]
        m_house = planets_data["Moon"]["sign_index"]
        diff = (j_house - m_house + 12) % 12 + 1
        if diff in [1, 4, 7, 10]:
            yogas.append({"name": "Gaja Kesari Yoga", "description": "Good for intelligence, wealth and fame."})
            
        v_house = planets_data["Venus"]["sign_index"]
        l_house = lagna_data["sign_index"]
        diff_l = (v_house - l_house + 12) % 12 + 1
        v_sign = planets_data["Venus"]["sign"]
        if diff_l in [1, 4, 7, 10] and v_sign in ["Taurus", "Libra", "Pisces"]:
            yogas.append({"name": "Malavya Yoga", "description": "Good for luxury, arts, and beauty."})
            
        return yogas

    def generate_json(self):
        """Generate full chart data in JSON format."""
        planets_data = {}
        for name, p_id in self.PLANETS.items():
            planets_data[name] = self.get_planet_data(p_id)
            
        rahu_long = planets_data["Rahu"]["longitude"]
        ketu_long = (rahu_long + 180) % 360
        planets_data["Ketu"] = {
            "longitude": ketu_long,
            "degree": ketu_long % 30,
            "sign": self.SIGN_NAMES[int(ketu_long / 30)],
            "sign_index": int(ketu_long / 30) + 1,
            "nakshatra": self.NAKSHATRAS[int(ketu_long / (360.0/27.0))],
            "pada": int((ketu_long % (360.0/27.0)) / (360.0/108.0)) + 1,
            "retrograde": planets_data["Rahu"]["retrograde"]
        }
        
        houses, asc_long = self.get_houses()
        
        lagna_data = {
            "longitude": asc_long,
            "degree": asc_long % 30,
            "sign": self.SIGN_NAMES[int(asc_long / 30)],
            "sign_index": int(asc_long / 30) + 1,
            "nakshatra": self.NAKSHATRAS[int(asc_long / (360.0/27.0))],
            "pada": int((asc_long % (360.0/27.0)) / (360.0/108.0)) + 1
        }
        
        aspects = self.get_aspects(planets_data)
        yogas = self.calculate_yogas(planets_data, lagna_data)
        
        varga_divisions = {"D1": 1, "D2": 2, "D3": 3, "D4": 4, "D7": 7, "D9": 9, "D10": 10, "D12": 12, "D16": 16, "D60": 60}
        vargas_data = {}
        for v_name, v_div in varga_divisions.items():
            vargas_data[v_name] = {}
            for p_name, p_val in planets_data.items():
                vargas_data[v_name][p_name] = self.get_vargas(p_val["longitude"], v_div)
            vargas_data[v_name]["Lagna"] = self.get_vargas(asc_long, v_div)
        
        dashas = self.calculate_vimshottari(planets_data["Moon"]["longitude"])
        
        # Jyotishyamitra Integration
        try:
            jyotishyamitra.input_birthdata(
                name=self.name,
                gender="male" if self.name != "Dalila" else "female",
                year=str(self.year),
                month=str(self.month),
                day=str(self.day),
                hour=f"{self.hour:02d}",
                min=f"{self.minute:02d}",
                place="Location",
                lattitude=str(self.lat),
                longitude=str(self.lon),
                timezone=str(float(self.tz_offset))
            )
            if jyotishyamitra.validate_birthdata() == "SUCCESS":
                bdata = jyotishyamitra.get_birthdata()
                jyotish_data = jyotishyamitra.generate_astrologicalData(bdata, returnval="ASTRODATA_DICTIONARY")
            else:
                jyotish_data = {"error": "Jyotishyamitra validation failed"}
        except Exception as e:
            jyotish_data = {"error": f"Jyotishyamitra error: {str(e)}"}

        output = {
            "birth_info": {
                "name": self.name,
                "date": f"{self.year}-{self.month:02d}-{self.day:02d}",
                "time": f"{self.hour:02d}:{self.minute:02d}",
                "lat": self.lat,
                "lon": self.lon,
                "altitude": self.altitude,
                "ayanamsa": "Lahiri",
                "settings": {
                    "node_type": self.node_type,
                    "house_system": self.house_system,
                    "lang": self.lang
                }
            },
            "grahas": planets_data,
            "lagna": lagna_data,
            "houses": houses,
            "vargas": vargas_data,
            "dashas": dashas,
            "aspects": aspects,
            "yogas": yogas,
            "jyotish_detailed": jyotish_data
        }
        return output

def generate_vedic_chart(name, year, month, day, hour, minute, lat, lon, altitude=0, tz_offset=0, output_dir="generated_charts", **kwargs):
    chart = VedicChart(name, year, month, day, hour, minute, lat, lon, altitude, tz_offset, **kwargs)
    data = chart.generate_json()
    
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    filename = f"{name}_{year}-{month:02d}-{day:02d}_vedic.json"
    with open(output_path / filename, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        
    return output_path / filename

if __name__ == "__main__":
    generate_vedic_chart("Dalila", 1957, 10, 15, 5, 5, 48.8667, 2.3333, 35, 1, 
                         node_type='true', house_system='W', lang='fr')
