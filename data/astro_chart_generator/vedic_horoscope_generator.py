
import swisseph as swe
import kerykeion
import datetime
import json
from pathlib import Path
import pytz

class VedicHoroscopeGenerator:
    """
    Vedic Horoscope Generator Class.
    Implements life-long analysis based on Moon Sign (Chandra Lagna),
    Vimshottari Dashas, and planetary transits (Gochar).
    """
    
    # Sidereal Year for more precise Dasha calculations
    SIDEREAL_YEAR = 365.256363
    
    def __init__(self, name, year, month, day, hour, minute, lat, lon, altitude=0, tz_offset=0, node_type='mean', lang='fr'):
        """
        Initialize the generator.
        :param node_type: 'mean' or 'true'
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
        self.lang = lang
        
        # Setup Swiss Ephemeris
        ephe_path = str(Path(kerykeion.__file__).parent / 'sweph')
        swe.set_ephe_path(ephe_path)
        swe.set_sid_mode(swe.SIDM_LAHIRI)
        
        utc_hour = hour - tz_offset
        self.jd_birth = swe.julday(year, month, day, utc_hour + minute/60.0)
        
        # Node Type Handling
        node_id = swe.MEAN_NODE if node_type == 'mean' else swe.TRUE_NODE
        
        # Translations
        self.TRANSLATIONS = {
            'en': {
                'signs': ["Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo", "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"],
                'status': ["Favorable", "Challenging", "Neutral"],
                'phases': ["Initial", "Peak", "Final"]
            },
            'fr': {
                'signs': ["Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge", "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"],
                'status': ["Favorable", "Défi", "Neutre"],
                'phases': ["Initiale", "Pic", "Finale"]
            }
        }
        
        self.SIGN_NAMES = self.TRANSLATIONS[lang]['signs']
        
        self.PLANET_INFO = {
            "Jupiter": {"id": swe.JUPITER, "good": [2, 5, 7, 9, 11]},
            "Saturn": {"id": swe.SATURN, "good": [3, 6, 11]},
            "Rahu": {"id": node_id, "good": [3, 6, 11]},
            "Sun": {"id": swe.SUN, "good": [3, 6, 10, 11]},
            "Mars": {"id": swe.MARS, "good": [3, 6, 11]}
        }
        
        self.DASHA_NAMES = ["Ketu", "Vénus", "Soleil", "Lune", "Mars", "Rahu", "Jupiter", "Saturne", "Mercure"]
        self.DASHA_DURATIONS = [7, 20, 6, 10, 7, 18, 16, 19, 17]

    def get_natal_moon_sign(self):
        """Get the sidereal sign of the natal moon."""
        res, flag = swe.calc_ut(self.jd_birth, swe.MOON, swe.FLG_SIDEREAL)
        long = res[0]
        return int(long / 30)

    def calculate_dashas_120y(self):
        """Calculate Mahadashas and Antardashas for a 120-year span."""
        res, flag = swe.calc_ut(self.jd_birth, swe.MOON, swe.FLG_SIDEREAL)
        moon_long = res[0]
        
        nak_total_minutes = moon_long * 60
        nak_idx = int(nak_total_minutes / 800)
        minutes_in_nak = nak_total_minutes % 800
        
        start_dasha_idx = nak_idx % 9
        total_years = self.DASHA_DURATIONS[start_dasha_idx]
        elapsed_fraction = minutes_in_nak / 800.0
        remaining_years = total_years * (1.0 - elapsed_fraction)
        
        birth_dt = datetime.datetime(self.year, self.month, self.day, self.hour, self.minute)
        
        dashas = []
        current_start = birth_dt
        
        def add_dashas(start_idx, remains, start_dt):
            local_current = start_dt
            idx = start_idx
            first = True
            for _ in range(10): # Covers more than 120 years
                dur = remains if first else self.DASHA_DURATIONS[idx]
                end_dt = local_current + datetime.timedelta(days=dur * self.SIDEREAL_YEAR)
                
                # Antardashas
                antardashas = []
                antar_start = local_current
                for a_offset in range(9):
                    a_idx = (idx + a_offset) % 9
                    # Antardasha duration = (MahaDur * AntarDur) / 120
                    # If it's the first partial mahadasha, the antardashas are trickier, 
                    # but we'll use the full mahadasha duration for the ratio.
                    a_dur = (self.DASHA_DURATIONS[idx] * self.DASHA_DURATIONS[a_idx]) / 120.0
                    a_end = antar_start + datetime.timedelta(days=a_dur * self.SIDEREAL_YEAR)
                    
                    # Only add if it overlaps with the mahadasha period
                    actual_a_start = max(antar_start, local_current)
                    actual_a_end = min(a_end, end_dt)
                    
                    if actual_a_start < actual_a_end:
                        antardashas.append({
                            "planet": self.DASHA_NAMES[a_idx],
                            "start": actual_a_start.strftime("%Y-%m-%d"),
                            "end": actual_a_end.strftime("%Y-%m-%d")
                        })
                    antar_start = a_end
                
                dashas.append({
                    "planet": self.DASHA_NAMES[idx],
                    "start": local_current,
                    "end": end_dt,
                    "antardashas": antardashas
                })
                local_current = end_dt
                idx = (idx + 1) % 9
                first = False
                if (local_current - birth_dt).days / self.SIDEREAL_YEAR > 125:
                    break
        
        add_dashas(start_dasha_idx, remaining_years, current_start)
        return dashas

    def get_planet_sign_at(self, jd, planet_id):
        """Get the sidereal sign of a planet at a specific Julian Day."""
        res, flag = swe.calc_ut(jd, planet_id, swe.FLG_SIDEREAL)
        return int(res[0] / 30)

    def generate_horoscope(self):
        """Generate the full life timeline with transits and dashas."""
        moon_sign_idx = self.get_natal_moon_sign()
        dashas = self.calculate_dashas_120y()
        
        timeline = []
        birth_dt = datetime.datetime(self.year, self.month, self.day, self.hour, self.minute)
        
        for age in range(0, 121):
            check_date = birth_dt + datetime.timedelta(days=age * self.SIDEREAL_YEAR)
            jd_check = swe.julday(check_date.year, check_date.month, check_date.day, 12.0)
            
            # Find current Dasha and Antardasha
            current_md = "Inconnu"
            current_ad = "Inconnu"
            for d in dashas:
                if d["start"] <= check_date <= d["end"]:
                    current_md = d["planet"]
                    for ad in d["antardashas"]:
                        ad_start = datetime.datetime.strptime(ad["start"], "%Y-%m-%d")
                        ad_end = datetime.datetime.strptime(ad["end"], "%Y-%m-%d")
                        if ad_start <= check_date <= ad_end:
                            current_ad = ad["planet"]
                            break
                    break
            
            major_transits = []
            for p_name, p_cfg in self.PLANET_INFO.items():
                sign_idx = self.get_planet_sign_at(jd_check, p_cfg["id"])
                house = (sign_idx - moon_sign_idx + 12) % 12 + 1
                is_good = house in p_cfg["good"]
                
                status_idx = 0 if is_good else 1
                
                transit_data = {
                    "planet": p_name,
                    "house_from_moon": house,
                    "sign": self.SIGN_NAMES[sign_idx],
                    "status": self.TRANSLATIONS[self.lang]['status'][status_idx]
                }
                
                if p_name == "Saturn" and house in [12, 1, 2]:
                    transit_data["special"] = "Sade Sati"
                    phase_idx = 0 if house == 12 else 1 if house == 1 else 2
                    transit_data["phase"] = self.TRANSLATIONS[self.lang]['phases'][phase_idx]
                
                major_transits.append(transit_data)
            
            # Summary Construction
            sum_prefix = "Période" if self.lang == 'fr' else "Period"
            summary = f"{sum_prefix} {current_md}-{current_ad}. "
            
            for t in major_transits:
                if t["planet"] == "Saturn" and "special" in t:
                    if self.lang == 'fr':
                        summary += f"Transit de Saturne crucial ({t['special']} {t['phase']}). "
                    else:
                        summary += f"Crucial Saturn transit ({t['special']} {t['phase']}). "
                elif t["planet"] == "Jupiter" and t["status"] in ["Favorable", "Favorable"]:
                    if self.lang == 'fr':
                        summary += f"Jupiter apporte une influence bénéfique depuis le signe de {t['sign']}. "
                    else:
                        summary += f"Jupiter brings beneficial influence from {t['sign']}. "

            timeline.append({
                "age": age,
                "date": check_date.strftime("%Y-%m-%d"),
                "mahadasha": current_md,
                "antardasha": current_ad,
                "transits": major_transits,
                "summary": summary
            })
            
        # Serialize dashas for JSON (convert datetime to string)
        serialized_dashas = []
        for d in dashas:
            serialized_dashas.append({
                "planet": d["planet"],
                "start": d["start"].strftime("%Y-%m-%d"),
                "end": d["end"].strftime("%Y-%m-%d"),
                "antardashas": d["antardashas"]
            })

        return {
            "name": self.name,
            "moon_sign": self.SIGN_NAMES[moon_sign_idx],
            "dashas_full": serialized_dashas,
            "timeline": timeline
        }

def generate_bulk_horoscopes(user_files):
    """Utility to update existing user files with horoscopes."""
    for file_path in user_files:
        print(f"Generating horoscope for {file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        birth_data = data['birth_data']
        name = Path(file_path).stem.split('_')[0]
        date_str = birth_data['date']
        time_str = birth_data['time']
        loc_str = birth_data['location']
        
        import re
        match = re.search(r'\(([-+]?\d*\.\d+|\d+),\s*([-+]?\d*\.\d+|\d+)\)', loc_str)
        lng, lat = float(match.group(1)), float(match.group(2))
        
        year, month, day = map(int, date_str.split('-'))
        hour, minute = map(int, time_str.split(':'))
        
        from timezonefinder import TimezoneFinder
        tf = TimezoneFinder()
        tz_str = tf.timezone_at(lng=lng, lat=lat)
        
        import pytz
        timezone = pytz.timezone(tz_str)
        dt = datetime.datetime(year, month, day, hour, minute)
        tz_offset = timezone.utcoffset(dt).total_seconds() / 3600.0
        
        gen = VedicHoroscopeGenerator(name, year, month, day, hour, minute, lat, lng, 0, tz_offset)
        horoscope = gen.generate_horoscope()
        
        out_name = f"{name}_{date_str}_vedic_horoscope.json"
        out_path = Path("f:/AI-GPU-DEV/DEV/astro/generated_charts") / out_name
        
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(horoscope, f, indent=2, ensure_ascii=False)
        print(f"Saved to {out_path}")

if __name__ == "__main__":
    users = [
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Adrianna_1997-01-15.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Ambroise_1995-09-11.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Christophe_1971-10-20.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Dalila_1957-10-15.json"
    ]
    generate_bulk_horoscopes(users)
