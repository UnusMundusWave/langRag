import os
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from astro_cartography.geojson_generator import AstroGeoJSONGenerator
import swisseph as swe
from datetime import datetime
import glob
import json
import re
import pytz
from timezonefinder import TimezoneFinder

tf = TimezoneFinder()

from pathlib import Path

# Base directories
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent.parent # f:\AI-GPU-DEV\DEV\astro
STATIC_DIR = BASE_DIR / "visualizer"
CHARTS_DIR = PROJECT_ROOT / "generated_charts"

app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path='')
CORS(app)

generator = AstroGeoJSONGenerator()

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/api/subjects', methods=['GET'])
def list_subjects():
    files = glob.glob(os.path.join(CHARTS_DIR, "*.json"))
    subjects = []
    for f in files:
        base = os.path.basename(f)
        # Filter out predictive, vedic, and horoscope sub-files
        if not any(x in base for x in ["_predictive", "_vedic", "_horoscope", "_carto"]):
            subjects.append(base)
    return jsonify(sorted(subjects))

@app.route('/api/subject/<filename>', methods=['GET'])
def get_subject_data(filename):
    path = os.path.join(CHARTS_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Extract coordinates from location string: "City, Nation (lng, lat)"
    location_str = data.get("birth_data", {}).get("location", "")
    coords = re.findall(r"[-+]?\d*\.\d+|\d+", location_str)
    
    lng, lat = 0, 0
    if len(coords) >= 2:
        # location usually formatted as (lng, lat) in kerykeion
        lng = float(coords[-2])
        lat = float(coords[-1])

    result = {
        "name": filename.split('_')[0],
        "date": data["birth_data"]["date"],
        "time": data["birth_data"]["time"],
        "lat": lat,
        "lng": lng
    }
    return jsonify(result)

@app.route('/api/subject-carto/<filename>', methods=['GET'])
def get_subject_carto(filename):
    # filename: Albert_Einstein_1879-03-14.json
    carto_file = filename.replace('.json', '_carto.json')
    path = os.path.join(CHARTS_DIR, carto_file)
    
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return jsonify(json.load(f))
    else:
        return jsonify({"locations": []})

@app.route('/api/astro-lines', methods=['GET'])
def get_astro_lines():
    # Individual identifiers
    date_str = request.args.get('date', datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S'))
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    name = request.args.get('name', 'Individu')

    try:
        if len(date_str) == 16:
            dt_local = datetime.strptime(date_str, '%Y-%m-%dT%H:%M')
        else:
            dt_local = datetime.strptime(date_str, '%Y-%m-%dT%H:%M:%S')
    except ValueError:
        return jsonify({"error": "Invalid date format. Use YYYY-MM-DDTHH:MM:SS"}), 400

    # Convert Local Time to UTC
    dt_utc = dt_local
    tz_name = "UTC"
    if lat is not None and lng is not None:
        tz_name = tf.timezone_at(lng=lng, lat=lat)
        if tz_name:
            local_tz = pytz.timezone(tz_name)
            # Localize the naive datetime
            dt_localized = local_tz.localize(dt_local)
            # Convert to UTC
            dt_utc = dt_localized.astimezone(pytz.UTC)
    
    # Calculate JD using UTC
    hour_utc = dt_utc.hour + dt_utc.minute/60.0 + dt_utc.second/3600.0
    jd_ut = swe.julday(dt_utc.year, dt_utc.month, dt_utc.day, hour_utc)
    
    # Identify Ruler if birth location is provided
    ruler_id = None
    if lat is not None and lng is not None:
        # Calculate Houses using Swiss Ephemeris (for Ascendant)
        # cusps[1] is the Ascendant (1st house cusp)
        cusps, ascmc = swe.houses_ex(jd_ut, lat, lng, b'P')
        asc_deg = ascmc[0]
        sign_idx = int(asc_deg / 30)
        
        # Ruler mapping (Traditional)
        sign_to_ruler = {
            0: swe.MARS, 1: swe.VENUS, 2: swe.MERCURY, 3: swe.MOON, 
            4: swe.SUN, 5: swe.MERCURY, 6: swe.VENUS, 7: swe.MARS, 
            8: swe.JUPITER, 9: swe.SATURN, 10: swe.SATURN, 11: swe.JUPITER
        }
        ruler_id = sign_to_ruler.get(sign_idx)

    geojson_data = generator.generate(jd_ut, ruler_id=ruler_id)
    
    # Add identity to metadata
    geojson_data['metadata']['subject'] = {
        "name": name,
        "birth_lat": lat,
        "birth_lng": lng,
        "timezone": tz_name,
        "utc_time": dt_utc.strftime('%Y-%m-%dT%H:%M:%S'),
        "ascendant_sign_idx": int(asc_deg / 30) if lat is not None else None,
        "ruler_id": int(ruler_id) if ruler_id is not None else None
    }
    
    return jsonify(geojson_data)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
