
import json
import re
from pathlib import Path
from kerykeion import AstrologicalSubjectFactory
from vedic_generator import generate_vedic_chart

def parse_location(loc_str):
    # Format: City, FR (lng, lat)
    match = re.search(r'\(([-+]?\d*\.\d+|\d+),\s*([-+]?\d*\.\d+|\d+)\)', loc_str)
    if match:
        return float(match.group(2)), float(match.group(1)) # lat, lng
    return None, None

def process_file(file_path):
    print(f"Processing {file_path}...")
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    birth_data = data['birth_data']
    name = Path(file_path).stem.split('_')[0]
    date_str = birth_data['date'] # YYYY-MM-DD
    time_str = birth_data['time'] # HH:MM
    loc_str = birth_data['location']
    
    lat, lng = parse_location(loc_str)
    if lat is None:
        print(f"Could not parse location for {name}")
        return

    year, month, day = map(int, date_str.split('-'))
    hour, minute = map(int, time_str.split(':'))
    
    # Use Kerykeion to get the correct timezone offset and details
    # We need to find city and nation from the loc_str or just use coordinates
    parts = loc_str.split(',')
    city = parts[0].strip()
    nation = parts[1].split('(')[0].strip()
    
    # We use a dummy tz_str if we don't have it, but Kerykeion can find it if we provide coordinates
    # Actually, the original subject had it. 
    # For simplicity, let's just let Kerykeion find it via online=True or provide a common one
    # If we had the original app logic, we'd use TimezoneFinder.
    from timezonefinder import TimezoneFinder
    import pytz
    from datetime import datetime
    tf = TimezoneFinder()
    tz_str = tf.timezone_at(lng=lng, lat=lat)
    
    # Calculate UTC offset using pytz
    timezone = pytz.timezone(tz_str)
    dt = datetime(year, month, day, hour, minute)
    tz_offset = timezone.utcoffset(dt).total_seconds() / 3600.0
    
    # Altitude - not in JSON, but we can default or try to find it
    altitude = birth_data.get('altitude', 0)
    
    out_file = generate_vedic_chart(
        name, year, month, day, hour, minute,
        lat, lng, altitude, tz_offset, "generated_charts"
    )
    print(f"Generated {out_file}")

if __name__ == "__main__":
    files = [
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Adrianna_1997-01-15.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Ambroise_1995-09-11.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Christophe_1971-10-20.json",
        "f:/AI-GPU-DEV/DEV/astro/generated_charts/Dalila_1957-10-15.json"
    ]
    
    for f in files:
        process_file(f)
