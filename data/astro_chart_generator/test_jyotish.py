
import jyotishyamitra
import json

def test_jyotishyamitra():
    # Dalila 1957-10-15 05:05 Paris
    # Lat: 48.8302, Lon: 2.3206, TZ: +01:00
    
    jyotishyamitra.input_birthdata(
        name="Dalila",
        gender="female",
        year="1957",
        month="10",
        day="15",
        hour="05",
        min="05",
        place="Paris",
        lattitude="48.8302",
        longitude="2.3206",
        timezone="1.0"
    )
    
    val = jyotishyamitra.validate_birthdata()
    print(f"Validation: {val}")
    
    if val == "SUCCESS":
        bdata = jyotishyamitra.get_birthdata()
        astro_data = jyotishyamitra.generate_astrologicalData(bdata, returnval="ASTRODATA_DICTIONARY")
        
        with open("jyotish_test_output.json", "w", encoding="utf-8") as f:
            json.dump(astro_data, f, indent=2, ensure_ascii=False)
        print("Generated jyotish_test_output.json")
    else:
        print("Validation failed")

if __name__ == "__main__":
    test_jyotishyamitra()
