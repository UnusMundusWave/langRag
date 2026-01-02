import os
import datetime
from flask import Flask, render_template, request, send_from_directory, jsonify, redirect
from astro_generator import generate_astro_files
from timezonefinder import TimezoneFinder
from geopy.geocoders import Nominatim
import glob
import json
import re
import pytz
from astro_cartography.geojson_generator import AstroGeoJSONGenerator
import swisseph as swe
from pathlib import Path

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "generated_charts")
STATIC_DIR = os.path.join(BASE_DIR, "astro_cartography", "visualizer")

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

app = Flask(__name__)
generator = AstroGeoJSONGenerator()

# Initialize geocoders
tf = TimezoneFinder()
geolocator = Nominatim(user_agent="astro_chart_app")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/carto')
@app.route('/visualizer')
def carto_redirect():
    return redirect('/globe/')

@app.route('/globe/')
@app.route('/globe/<path:path>')
def globe_visualizer(path='index.html'):
    return send_from_directory(STATIC_DIR, path)

@app.route('/api/subjects', methods=['GET'])
def list_subjects():
    files = glob.glob(os.path.join(OUTPUT_DIR, "*.json"))
    subjects = []
    for f in files:
        base = os.path.basename(f)
        if not any(x in base for x in ["_predictive", "_vedic", "_horoscope", "_carto"]):
            subjects.append(base)
    return jsonify(sorted(subjects))

@app.route('/api/subject/<filename>', methods=['GET'])
def get_subject_data(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return jsonify({"error": "File not found"}), 404
    
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    location_str = data.get("birth_data", {}).get("location", "")
    coords = re.findall(r"[-+]?\d*\.\d+|\d+", location_str)
    
    lng, lat = 0, 0
    if len(coords) >= 2:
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
    carto_file = filename.replace('.json', '_carto.json')
    path = os.path.join(OUTPUT_DIR, carto_file)
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return jsonify(json.load(f))
    return jsonify({"locations": []})

@app.route('/api/astro-lines', methods=['GET'])
def get_astro_lines():
    date_str = request.args.get('date', datetime.datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%S'))
    lat = request.args.get('lat', type=float)
    lng = request.args.get('lng', type=float)
    name = request.args.get('name', 'Individu')

    try:
        if len(date_str) == 16:
            dt_local = datetime.datetime.strptime(date_str, '%Y-%m-%dT%H:%M')
        else:
            dt_local = datetime.datetime.strptime(date_str, '%Y-%m-%dT%H:%M:%S')
    except ValueError:
        return jsonify({"error": "Invalid date format"}), 400

    dt_utc = dt_local
    tz_name = "UTC"
    if lat is not None and lng is not None:
        tz_name = tf.timezone_at(lng=lng, lat=lat)
        if tz_name:
            local_tz = pytz.timezone(tz_name)
            dt_localized = local_tz.localize(dt_local)
            dt_utc = dt_localized.astimezone(pytz.UTC)
    
    hour_utc = dt_utc.hour + dt_utc.minute/60.0 + dt_utc.second/3600.0
    jd_ut = swe.julday(dt_utc.year, dt_utc.month, dt_utc.day, hour_utc)
    
    ruler_id = None
    if lat is not None and lng is not None:
        cusps, ascmc = swe.houses_ex(jd_ut, lat, lng, b'P')
        asc_deg = ascmc[0]
        sign_idx = int(asc_deg / 30)
        sign_to_ruler = {
            0: swe.MARS, 1: swe.VENUS, 2: swe.MERCURY, 3: swe.MOON, 
            4: swe.SUN, 5: swe.MERCURY, 6: swe.VENUS, 7: swe.MARS, 
            8: swe.JUPITER, 9: swe.SATURN, 10: swe.SATURN, 11: swe.JUPITER
        }
        ruler_id = sign_to_ruler.get(sign_idx)

    geojson_data = generator.generate(jd_ut, ruler_id=ruler_id)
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

@app.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.form
        name = data.get('name')
        date_str = data.get('date') # YYYY-MM-DD
        time_str = data.get('time') # HH:MM
        lat = float(data.get('lat'))
        lng = float(data.get('lng'))
        altitude = float(data.get('altitude', 0))
        
        # Parse Date/Time
        dob = datetime.datetime.strptime(date_str, "%Y-%m-%d")
        tob = datetime.datetime.strptime(time_str, "%H:%M")
        
        # Get Timezone
        tz_str = tf.timezone_at(lng=lng, lat=lat)
        if not tz_str:
            tz_str = "UTC" # Fallback
            
        # Get City/Nation (Optional but nice)
        location = geolocator.reverse((lat, lng), language='fr')
        city = "Unknown"
        nation = "Unknown"
        if location:
            address = location.raw.get('address', {})
            city = address.get('city', address.get('town', address.get('village', 'Unknown')))
            nation = address.get('country_code', 'Unknown').upper()
            
        # Generate Files
        svg_path, json_path, vedic_json_path, horoscope_path, predictive_path = generate_astro_files(
            name, dob.year, dob.month, dob.day, tob.hour, tob.minute,
            lat, lng, city, nation, tz_str, OUTPUT_DIR, altitude=altitude
        )
        
        return jsonify({
            "status": "success",
            "svg_url": f"/download/{svg_path.name}",
            "json_url": f"/download/{json_path.name}",
            "vedic_json_url": f"/download/{vedic_json_path.name}",
            "horoscope_url": f"/download/{horoscope_path.name}",
            "predictive_url": f"/download/{predictive_path.name}",
            "filename_base": svg_path.stem
        })

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

@app.route('/download/<filename>')
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
