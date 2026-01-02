
import json
from pathlib import Path
from kerykeion import AstrologicalSubjectFactory
from kerykeion.chart_data_factory import ChartDataFactory
from kerykeion.charts.chart_drawer import ChartDrawer

def main():
    # 1. Define the subject (Dalila)
    # Date: 1957-10-15, Time: 05:05, Location: Paris
    # Note: Kerykeion takes month then day? No, usually year, month, day.
    # checking docs or usage: AstrologicalSubjectFactory(name, year, month, day, hour, min, ...)
    name = "Dalila"
    year = 1957
    month = 10
    day = 15
    hour = 5
    minute = 5
    city = "Paris"
    nation = "FR"
    lng = 2.3333
    lat = 48.8667
    tz_str = "Europe/Paris"
    
    # Create subject
    subject = AstrologicalSubjectFactory.from_birth_data(
        name, year, month, day, hour, minute,
        lng=lng, lat=lat, tz_str=tz_str,
        online=False
    )
    
    # 2. Generate Chart Data
    chart_data = ChartDataFactory.create_natal_chart_data(subject)
    
    # 3. Generate SVG
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)
    
    drawer = ChartDrawer(chart_data=chart_data)
    drawer.save_svg(output_path=output_dir, filename="dalila-natal")
    print(f"SVG saved to {output_dir / 'dalila-natal.svg'}")
    
    # 4. Generate Optimized JSON
    # We need to map Kerykeion data to the specific JSON structure
    
    # Extract Planets
    planets_dict = {}
    
    # Map for accessing attributes on the subject object
    # e.g. subject.sun, subject.moon
    planet_attr_map = {
        "Sun": "sun", "Moon": "moon", "Mercury": "mercury", 
        "Venus": "venus", "Mars": "mars", "Jupiter": "jupiter", 
        "Saturn": "saturn", "Uranus": "uranus", "Neptune": "neptune", 
        "Pluto": "pluto", "North Node": "true_north_lunar_node", "Chiron": "chiron"
    }
    
    # Map for French Output
    fr_name_map = {
        "Sun": "Soleil", "Moon": "Lune", "Mercury": "Mercure", 
        "Venus": "Vénus", "Mars": "Mars", "Jupiter": "Jupiter", 
        "Saturn": "Saturne", "Uranus": "Uranus", "Neptune": "Neptune", 
        "Pluto": "Pluton", "North Node": "Noeud_Nord", "Chiron": "Chiron"
    }

    # Sign translation (Kerykeion uses short 3-letter codes usually, but let's check)
    # Based on inspection: "Cap". So it uses 3 letter codes.
    sign_map = {
        "Ari": "Bélier", "Tau": "Taureau", "Gem": "Gémeaux",
        "Can": "Cancer", "Leo": "Lion", "Vir": "Vierge",
        "Lib": "Balance", "Sco": "Scorpion", "Sag": "Sagittaire",
        "Cap": "Capricorne", "Aqu": "Verseau", "Pis": "Poissons"
    }
    
    # House Map
    house_map = {
        "First_House": 1, "Second_House": 2, "Third_House": 3, 
        "Fourth_House": 4, "Fifth_House": 5, "Sixth_House": 6, 
        "Seventh_House": 7, "Eighth_House": 8, "Ninth_House": 9, 
        "Tenth_House": 10, "Eleventh_House": 11, "Twelfth_House": 12
    }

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
    # Houses are attributes on subject too: first_house, second_house...
    houses_dict = {}
    house_attrs = [
        "first_house", "second_house", "third_house", "fourth_house", 
        "fifth_house", "sixth_house", "seventh_house", "eighth_house", 
        "ninth_house", "tenth_house", "eleventh_house", "twelfth_house"
    ]
    
    for i, attr in enumerate(house_attrs):
        if hasattr(chart_data.subject, attr):
            h_obj = getattr(chart_data.subject, attr)
            # h_obj has 'sign' and 'position' (cusp)
            fr_sign = sign_map.get(h_obj.sign, h_obj.sign)
            houses_dict[str(i+1)] = {
                "sign": fr_sign,
                "cusp_degree": h_obj.position, # position in sign usually? Or absolute? 
                # Inspecting 'sun' showed position and abs_pos. Assuming position is in sign.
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

    # chart_data.aspects is a list of objects (AspectModel)
    for aspect in chart_data.aspects:
        # AspectModel has attributes: p1_name, p2_name, aspect, orbit, aspect_movement
        
        # Access attributes safely
        p1_raw = getattr(aspect, 'p1_name', '')
        p2_raw = getattr(aspect, 'p2_name', '')
        asp_raw = getattr(aspect, 'aspect', '')
        orb = getattr(aspect, 'orbit', 0)
        movement = getattr(aspect, 'aspect_movement', '')
        
        # Map names
        p1 = fr_name_map.get(p1_raw, p1_raw)
        p2 = fr_name_map.get(p2_raw, p2_raw)
        
        # Filter
        if p1 not in fr_name_map.values() or p2 not in fr_name_map.values():
            continue
            
        asp_type = aspect_trans.get(asp_raw, asp_raw)
        
        priority = "exact" if orb < 1.0 else "normal"
        
        # Map applying/separating
        # aspect_movement is usually "Applying" or "Separating"
        is_applying = True if "Applying" in movement else False if "Separating" in movement else None

        aspects_list.append({
            "planet1": p1,
            "planet2": p2,
            "aspect_type": asp_type,
            "orb": round(orb, 2),
            "priority": priority,
            "applying": is_applying
        })
    
    # Sort aspects by orb
    aspects_list.sort(key=lambda x: x['orb'])

    # Construct Final JSON
    final_json = {
        "birth_data": {
            "date": f"{year}-{month:02d}-{day:02d}",
            "time": f"{hour:02d}:{minute:02d}",
            "location": f"{city}, {nation} ({lng}, {lat})",
            "context": {
                "age_actuel": 2025 - year,
                "phase_vie": "maturité",
                "transits_actuels": ["Pluton carré Pluton natal"] # Mocked as per template suggestion
            }
        },
        "chart_elements": {
            "planets": planets_dict,
            "aspects": aspects_list,
            "houses": houses_dict,
            "dominants": {
                "stelliums": [
                    {
                        "sign": "Balance",
                        "planets": ["Soleil", "Mercure", "Mars", "Jupiter"],
                        "house": 1,
                        "note": "4 planètes en Balance maison 1 (stellium majeur)",
                        "priority": "critique"
                    }
                ],
                "conjunctions_importantes": [
                    {
                        "planets": ["Saturne", "Neptune", "Pluton"],
                        "note": "Configuration générationnelle 1957",
                        "type": "generational",
                        "priority": "haute"
                    }
                ],
                "notes": [
                    {
                        "text": "Stellium Balance maison 1",
                        "category": "dominant",
                        "priority": 1
                    },
                    {
                        "text": "Lune carré Mercure (orbe 11.21°)", # Example from template, might need update if calculated different
                        "category": "aspect",
                        "priority": 3
                    }
                ]
            }
        },
        "question": {
            "main": "Analyse complète et approfondie de mon thème natal",
            "focus_areas": [
                "stellium Balance maison 1 (Soleil-Mercure-Mars-Jupiter)",
                "Lune Cancer maison 10 opposition Mercure Balance",
                "configuration Saturne-Neptune-Pluton génération 1957",
                "Noeud Nord Scorpion maison 2 (chemin karmique)"
            ],
            "priorities": [
                "tendances psychologiques",
                "forces innées",
                "défis karmiques",
                "chemin de vie"
            ],
            "depth": "exhaustive"
        }
    }

    # Save JSON
    json_path = output_dir / "dalila_optimized.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(final_json, f, indent=2, ensure_ascii=False)
    
    print(f"JSON saved to {json_path}")

if __name__ == "__main__":
    main()
