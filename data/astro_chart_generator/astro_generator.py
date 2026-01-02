
import json
from pathlib import Path
from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory
from kerykeion.charts.chart_drawer import ChartDrawer
import datetime
import os
from predictive_calculator import PredictiveCalculator
from vedic_generator import generate_vedic_chart

def generate_astro_files(name, year, month, day, hour, minute, lat, lng, city, nation, tz_str, output_dir, altitude=0):
    """
    Generates SVG and JSON astrology files (Western and Vedic).
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    # 1. Create Subject
    subject = AstrologicalSubjectFactory.from_birth_data(
        name, year, month, day, hour, minute,
        lng=lng, lat=lat, tz_str=tz_str,
        city=city, nation=nation,
        online=False
    )
    
    # Get UTC Offset for Vedic
    import pytz
    timezone = pytz.timezone(tz_str)
    dt = datetime.datetime(year, month, day, hour, minute)
    tz_offset = timezone.utcoffset(dt).total_seconds() / 3600.0
    
    # 2. Generate Chart Data (Western)
    chart_data = ChartDataFactory.create_natal_chart_data(subject)
    
    # 3. Filename Base
    # prenom_YYYY-MM-DD
    date_str = f"{year}-{month:02d}-{day:02d}"
    filename_base = f"{name}_{date_str}"
    
    # 4. Generate SVG (Western)
    drawer = ChartDrawer(chart_data=chart_data)
    drawer.save_svg(output_path=output_path, filename=filename_base)
    svg_file = output_path / f"{filename_base}.svg"
    
    # 5. Generate Optimized JSON (Western)
    
    # Maps
    planet_attr_map = {
        "Sun": "sun", "Moon": "moon", "Mercury": "mercury", 
        "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter", 
        "Saturn": "saturn", "Uranus": "uranus", "Neptune": "neptune", 
        "Pluto": "pluto", "North Node": "true_north_lunar_node", "Chiron": "chiron"
    }
    
    fr_name_map = {
        "Sun": "Soleil", "Moon": "Lune", "Mercury": "Mercure", 
        "Venus": "Vénus", "Mars": "Mars", "Jupiter": "Jupiter", 
        "Saturn": "Saturne", "Uranus": "Uranus", "Neptune": "Neptune", 
        "Pluto": "Pluton", "North Node": "Noeud_Nord", "Chiron": "Chiron"
    }

    sign_map = {
        "Ari": "Bélier", "Tau": "Taureau", "Gem": "Gémeaux",
        "Can": "Cancer", "Leo": "Lion", "Vir": "Vierge",
        "Lib": "Balance", "Sco": "Scorpion", "Sag": "Sagittaire",
        "Cap": "Capricorne", "Aqu": "Verseau", "Pis": "Poissons"
    }
    
    house_map = {
        "First_House": 1, "Second_House": 2, "Third_House": 3, 
        "Fourth_House": 4, "Fifth_House": 5, "Sixth_House": 6, 
        "Seventh_House": 7, "Eighth_House": 8, "Ninth_House": 9, 
        "Tenth_House": 10, "Eleventh_House": 11, "Twelfth_House": 12
    }
    
    # Extract Planets
    planets_dict = {}
    for eng_name, attr_name in planet_attr_map.items():
        if hasattr(chart_data.subject, attr_name):
            p_obj = getattr(chart_data.subject, attr_name)
            fr_name = fr_name_map.get(eng_name, eng_name)
            fr_sign = sign_map.get(p_obj.sign, p_obj.sign)
            house_num = house_map.get(p_obj.house, p_obj.house)
            
            planets_dict[fr_name] = {
                "sign": fr_sign,
                "house": house_num,
                "degree": p_obj.position, 
                "retrograde": p_obj.retrograde,
                "ruler_of": [] 
            }

    # Extract Houses
    houses_dict = {}
    house_attrs = [
        "first_house", "second_house", "third_house", "fourth_house", 
        "fifth_house", "sixth_house", "seventh_house", "eighth_house", 
        "ninth_house", "tenth_house", "eleventh_house", "twelfth_house"
    ]
    for i, attr in enumerate(house_attrs):
        if hasattr(chart_data.subject, attr):
            h_obj = getattr(chart_data.subject, attr)
            fr_sign = sign_map.get(h_obj.sign, h_obj.sign)
            houses_dict[str(i+1)] = {
                "sign": fr_sign,
                "cusp_degree": h_obj.position,
                "intercepted": False
            }

    # Extract Aspects
    aspects_list = []
    aspect_trans = {
        "conjunction": "conjonction",
        "opposition": "opposition",
        "trine": "trigone",
        "square": "carré",
        "sextile": "sextile"
    }

    if chart_data.aspects:
        for aspect in chart_data.aspects:
            p1_raw = getattr(aspect, 'p1_name', '')
            p2_raw = getattr(aspect, 'p2_name', '')
            asp_raw = getattr(aspect, 'aspect', '')
            orb = getattr(aspect, 'orbit', 0)
            movement = getattr(aspect, 'aspect_movement', '')
            
            p1 = fr_name_map.get(p1_raw, p1_raw)
            p2 = fr_name_map.get(p2_raw, p2_raw)
            
            if p1 not in fr_name_map.values() or p2 not in fr_name_map.values():
                continue
                
            asp_type = aspect_trans.get(asp_raw, asp_raw)
            priority = "exact" if orb < 1.0 else "normal"
            is_applying = True if "Applying" in movement else False if "Separating" in movement else None

            aspects_list.append({
                "planet1": p1,
                "planet2": p2,
                "aspect_type": asp_type,
                "orb": round(orb, 2),
                "priority": priority,
                "applying": is_applying
            })
        aspects_list.sort(key=lambda x: x['orb'])

    # Construct JSON
    current_year = datetime.datetime.now().year
    
    final_json = {
        "birth_data": {
            "date": date_str,
            "time": f"{hour:02d}:{minute:02d}",
            "location": f"{city}, {nation} ({lng}, {lat})",
            "altitude": altitude,
            "context": {
                "age_actuel": current_year - year,
                "phase_vie": "adulte", # Simplified
                "transits_actuels": [] 
            }
        },
        "chart_elements": {
            "planets": planets_dict,
            "aspects": aspects_list,
            "houses": houses_dict,
            "dominants": {
                "stelliums": [],
                "conjunctions_importantes": [],
                "notes": []
            }
        },
        "question": {
            "main": "Analyse complète",
            "focus_areas": [],
            "priorities": [],
            "depth": "standard"
        }
    }

    json_file = output_path / f"{filename_base}.json"
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2, ensure_ascii=False)

    # 6. Generate Vedic JSON
    vedic_json_file = generate_vedic_chart(
        name, year, month, day, hour, minute,
        lat, lng, altitude, tz_offset, output_dir
    )

    # 7. Generate Vedic Horoscope JSON
    from vedic_horoscope_generator import VedicHoroscopeGenerator
    horo_gen = VedicHoroscopeGenerator(name, year, month, day, hour, minute, lat, lng, altitude, tz_offset)
    horoscope_data = horo_gen.generate_horoscope()
    
    horoscope_filename = f"{name}_{date_str}_vedic_horoscope.json"
    horoscope_file = output_path / horoscope_filename
    with open(horoscope_file, "w", encoding="utf-8") as f:
        json.dump(horoscope_data, f, indent=2, ensure_ascii=False)

    # 8. Generate Predictive JSON (Western)
    calc = PredictiveCalculator(
        name=name,
        year=year, month=month, day=day,
        hour=hour, minute=minute,
        lat=lat, lng=lng
    )
    timeline = calc.generate_timeline()
    
    predictive_filename = f"{name}_{date_str}_predictive.json"
    predictive_file = output_path / predictive_filename
    
    with open(predictive_file, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
        
    return svg_file, json_file, vedic_json_file, horoscope_file, predictive_file
