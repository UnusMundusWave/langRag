import swisseph as swe
import json
from pathlib import Path
import datetime
import os
import kerykeion

# Configure Ephemeris path dynamically from kerykeion package
ephe_path = os.path.join(os.path.dirname(kerykeion.__file__), 'sweph')
swe.set_ephe_path(ephe_path)

class PredictiveCalculator:
    def __init__(self, name, year, month, day, hour, minute, lat, lng):
        self.name = name
        self.birth_date = datetime.datetime(year, month, day, hour, minute)
        self.lat = lat
        self.lng = lng
        
        # Julian Day for Birth
        self.jd_birth = swe.julday(year, month, day, hour + minute/60.0)
        
        # Calculate Natal Positions
        self.natal_positions = self._calculate_natal_positions()

    def _calculate_natal_positions(self):
        """Calculates positions of key natal points."""
        bodies = {
            "Soleil": swe.SUN,
            "Lune": swe.MOON,
            "Mercure": swe.MERCURY,
            "Vénus": swe.VENUS,
            "Mars": swe.MARS,
            "Jupiter": swe.JUPITER,
            "Saturne": swe.SATURN,
            "Uranus": swe.URANUS,
            "Neptune": swe.NEPTUNE,
            "Pluton": swe.PLUTO,
            "Chiron": swe.CHIRON,
            "Noeud Nord": swe.TRUE_NODE, # Mean or True? True is standard modern.
            "Lilith": swe.MEAN_APOG # Black Moon Lilith
        }
        
        positions = {}
        for name, body_id in bodies.items():
            res = swe.calc_ut(self.jd_birth, body_id)
            positions[name] = {
                "lon": res[0][0],
                "id": body_id
            }
        
        # Invert Node for South Node
        positions["Noeud Sud"] = {
            "lon": (positions["Noeud Nord"]["lon"] + 180) % 360,
            "id": None
        }

        # Angles (Ascendant, MC)
        res_houses = swe.houses(self.jd_birth, self.lat, self.lng, b'P')
        asc = res_houses[1][0]
        mc = res_houses[1][1]
        
        positions["Ascendant"] = {"lon": asc, "id": None}
        positions["Descendant"] = {"lon": (asc + 180) % 360, "id": None}
        positions["Milieu du Ciel (MC)"] = {"lon": mc, "id": None}
        positions["Fond du Ciel (FC)"] = {"lon": (mc + 180) % 360, "id": None}
        
        return positions

    def _normalize_diff(self, d):
        """Normalize angle difference to -180 to 180 range."""
        while d <= -180: d += 360
        while d > 180: d -= 360
        return d

    def _jd_to_date(self, jd):
        y, m, d, h = swe.revjul(jd)
        hour = int(h)
        minute = int((h - hour) * 60)
        try:
            return datetime.datetime(y, m, d, hour, minute)
        except ValueError:
            return datetime.datetime(y, m, d)

    def _binary_search_transit(self, t1, t2, body_id, target_lon):
        """Finds exact time of crossing."""
        for _ in range(10):
            mid = (t1 + t2) / 2
            pos = swe.calc_ut(mid, body_id)[0][0]
            d = self._normalize_diff(pos - target_lon)
            
            # Local direction check
            pos_start = swe.calc_ut(t1, body_id)[0][0]
            d_start = self._normalize_diff(pos_start - target_lon)
            
            if d_start < 0:
                if d < 0: t1 = mid
                else: t2 = mid
            else:
                if d > 0: t1 = mid
                else: t2 = mid
        return (t1 + t2) / 2

    # ----------------------------------------------------------------
    # 1. TRANSITS CALCULATOR
    # ----------------------------------------------------------------
    def calculate_transits(self, end_age=120):
        events = []
        
        # --- DEFINITIONS ---
        definitions = []

        # A. Les Poids Lourds (Pluton, Neptune, Uranus)
        # Transits majeurs (0, 90, 180) sur Luminaires et Angles
        heavy_bodies = [("Pluton", swe.PLUTO), ("Neptune", swe.NEPTUNE), ("Uranus", swe.URANUS)]
        targets_primary = ["Soleil", "Lune", "Ascendant", "Milieu du Ciel (MC)", "Descendant", "Fond du Ciel (FC)"]
        
        for p_name, p_id in heavy_bodies:
            aspects = []
            for t_name in targets_primary:
                aspects.append((t_name, 0, f"Conjonction {p_name}-{t_name} (Majeur)"))
                aspects.append((t_name, 90, f"Carré {p_name}-{t_name} (Tension)"))
                aspects.append((t_name, 180, f"Opposition {p_name}-{t_name} (Confrontation)"))
                aspects.append((t_name, 270, f"Carré {p_name}-{t_name} (Tension)"))
            definitions.append((p_name, p_id, aspects))

        # B. Saturne & Jupiter (Constructeurs Sociaux)
        # Saturne: Tout aspect dur
        saturn_aspects = []
        for t_name in targets_primary:
            saturn_aspects.append((t_name, 0, f"Saturne sur {t_name} (Test de Réalité)"))
            saturn_aspects.append((t_name, 90, f"Carré de Saturne à {t_name} (Obstacle/Effort)"))
            saturn_aspects.append((t_name, 180, f"Opposition Saturne-{t_name} (Blocage/Responsabilité)"))
            saturn_aspects.append((t_name, 270, f"Carré de Saturne à {t_name} (Obstacle/Effort)"))
        definitions.append(("Saturne", swe.SATURN, saturn_aspects))

        # Jupiter: Chance (Conj, Trigone)
        jupiter_aspects = []
        for t_name in ["Soleil", "Ascendant", "Milieu du Ciel (MC)"]:
            jupiter_aspects.append((t_name, 0, f"Jupiter sur {t_name} (Expansion/Chance)"))
            jupiter_aspects.append((t_name, 120, f"Trigone Jupiter-{t_name} (Fluidité)"))
            jupiter_aspects.append((t_name, 240, f"Trigone Jupiter-{t_name} (Fluidité)"))
        definitions.append(("Jupiter", swe.JUPITER, jupiter_aspects))

        # C. Cycles de Vie (Retours)
        definitions.append(("Saturne", swe.SATURN, [("Saturne", 0, "Retour de Saturne (Maturité)")]))
        definitions.append(("Jupiter", swe.JUPITER, [("Jupiter", 0, "Retour de Jupiter")]))
        definitions.append(("Chiron", swe.CHIRON, [("Chiron", 0, "Retour de Chiron (Sagesse/Guérison)")]))
        definitions.append(("Uranus", swe.URANUS, [("Uranus", 180, "Crise de la Quarantaine (Opposition Uranus)"), ("Uranus", 0, "Retour d'Uranus (84 ans)")]))

        # D. Axe des Noeuds (Destinée)
        # Transit Noeud Nord sur Planètes Personnelles
        nodes_aspects = []
        for t_name in ["Soleil", "Lune", "Ascendant", "Vénus"]:
            nodes_aspects.append((t_name, 0, f"Noeud Nord sur {t_name} (Alignement Karmique)"))
        # Inversion des Noeuds (NN sur NS)
        nodes_aspects.append(("Noeud Sud", 0, "Inversion des Noeuds (Cycle Karmique)"))
        definitions.append(("Noeud Nord", swe.TRUE_NODE, nodes_aspects))

        # E. Lilith (Ombre/Désir)
        lilith_aspects = []
        for t_name in ["Soleil", "Vénus"]:
            lilith_aspects.append((t_name, 0, f"Lilith sur {t_name} (Ombre/Intensité)"))
        definitions.append(("Lilith", swe.MEAN_APOG, lilith_aspects))

        # F. Mars (Trigger)
        # On ajoute les conjonctions Mars sur Soleil/Ascendant comme "Déclencheurs"
        mars_aspects = []
        for t_name in ["Soleil", "Ascendant"]:
            mars_aspects.append((t_name, 0, f"Mars sur {t_name} (Regain d'énergie/Action)"))
        definitions.append(("Mars", swe.MARS, mars_aspects))

        # --- EXECUTION ---
        start_jd = self.jd_birth + 30 # Skip immediate post-birth
        end_jd = self.jd_birth + (end_age * 365.25)
        step_days = 5 
        current_jd = start_jd
        
        natal_map = {k: v['lon'] for k, v in self.natal_positions.items()}

        print("Scanning transits...")
        while current_jd < end_jd:
            next_jd = current_jd + step_days
            
            for p_name, p_id, targets_list in definitions:
                pos1 = swe.calc_ut(current_jd, p_id)[0][0]
                pos2 = swe.calc_ut(next_jd, p_id)[0][0]
                
                for t_name, aspect_deg, label in targets_list:
                    if t_name not in natal_map: continue

                    target_lon = natal_map[t_name]
                    exact_aspect_lon = (target_lon + aspect_deg) % 360
                    
                    d1 = self._normalize_diff(pos1 - exact_aspect_lon)
                    d2 = self._normalize_diff(pos2 - exact_aspect_lon)
                    
                    # Gate to ensure we are actually crossing the aspect point, not the back-side
                    if abs(d1) < 15 and abs(d2) < 15:
                        if (d1 < 0 and d2 >= 0) or (d1 > 0 and d2 <= 0): 
                            exact_jd = self._binary_search_transit(current_jd, next_jd, p_id, exact_aspect_lon)
                            event_date_utc = self._jd_to_date(exact_jd)
                            age = (event_date_utc - self.birth_date).days / 365.25
                            
                            events.append({
                                "category": "Transit",
                                "planet": p_name,
                                "event": label,
                                "date": event_date_utc.strftime("%Y-%m-%d"),
                                "age": round(age, 2),
                                "importance": "Haute" if p_name in ["Pluton", "Neptune", "Uranus", "Saturne"] else "Moyenne"
                            })
            
            # --- MARS RETROGRADE CHECK ---
            # Check speed of Mars
            m_res1 = swe.calc_ut(current_jd, swe.MARS)
            m_res2 = swe.calc_ut(next_jd, swe.MARS)
            speed1 = m_res1[0][3] # speed in longitude
            speed2 = m_res2[0][3]
            
            if (speed1 > 0 and speed2 < 0) or (speed1 < 0 and speed2 > 0):
                # Station detected
                state = "Rétrograde" if speed2 < 0 else "Direct"
                exact_jd_st = current_jd + (step_days/2) # Approximation sufficient for station
                event_date_st = self._jd_to_date(exact_jd_st)
                age_st = (event_date_st - self.birth_date).days / 365.25
                
                events.append({
                    "category": "Mars Retro",
                    "planet": "Mars",
                    "event": f"Mars devient {state}",
                    "date": event_date_st.strftime("%Y-%m-%d"),
                    "age": round(age_st, 2),
                    "importance": "Moyenne"
                })

            current_jd = next_jd
            
        return events

    # ----------------------------------------------------------------
    # 2. PROGRESSIONS CALCULATOR (Secondary)
    # ----------------------------------------------------------------
    def calculate_progressions(self, end_age=120):
        events = []
        
        # 1 Day = 1 Year
        # We scan year by year (age)
        
        # Track previous state for station detection
        prev_speeds = {}
        for p in ["Mercure", "Vénus", "Mars"]:
            pid = {"Mercure": swe.MERCURY, "Vénus": swe.VENUS, "Mars": swe.MARS}[p]
            prev_speeds[p] = swe.calc_ut(self.jd_birth, pid)[0][3]
            
        # Track previous signs for Sun, ASC, MC
        prev_signs = {
            "Soleil": int(self.natal_positions["Soleil"]["lon"] / 30),
            "Ascendant": int(self.natal_positions["Ascendant"]["lon"] / 30),
            "MC": int(self.natal_positions["Milieu du Ciel (MC)"]["lon"] / 30)
        }
        
        sign_names = ["Bélier", "Taureau", "Gémeaux", "Cancer", "Lion", "Vierge", 
                      "Balance", "Scorpion", "Sagittaire", "Capricorne", "Verseau", "Poissons"]

        for age in range(1, end_age + 1):
            prog_jd = self.jd_birth + age # 1 day per year
            event_year = self.birth_date.year + age
            
            # A. Station (Retrograde/Direct) for Personal Planets
            for p_name in ["Mercure", "Vénus", "Mars"]:
                pid = {"Mercure": swe.MERCURY, "Vénus": swe.VENUS, "Mars": swe.MARS}[p_name]
                curr_speed = swe.calc_ut(prog_jd, pid)[0][3]
                
                if (prev_speeds[p_name] > 0 and curr_speed < 0):
                    events.append({
                        "category": "Progression",
                        "planet": p_name,
                        "event": f"{p_name} Progressé devient Rétrograde (Changement Psychologique)",
                        "date": f"{event_year} (approx)",
                        "age": age,
                        "importance": "Haute"
                    })
                elif (prev_speeds[p_name] < 0 and curr_speed > 0):
                    events.append({
                        "category": "Progression",
                        "planet": p_name,
                        "event": f"{p_name} Progressé devient Direct (Libération)",
                        "date": f"{event_year} (approx)",
                        "age": age,
                        "importance": "Haute"
                    })
                prev_speeds[p_name] = curr_speed
                
            # B. Sign Changes (Sun, ASC, MC)
            # Need to calc Progressed Angles.
            # Secondary Progression for Angles:
            # Method 1: Solar Arc (MC moves same speed as Sun). 
            # Method 2: Quotidian (True daily motion). 
            # Standard prediction often uses Naibod/Solar Arc for angles, or simply calculates the chart for the progressed day.
            # We will calculate chart for prog_jd to get 'Day-for-Year' Angles.
            
            res_houses = swe.houses(prog_jd, self.lat, self.lng, b'P')
            prog_asc = res_houses[1][0]
            prog_mc = res_houses[1][1]
            prog_sun = swe.calc_ut(prog_jd, swe.SUN)[0][0]
            
            current_vals = {"Soleil": prog_sun, "Ascendant": prog_asc, "MC": prog_mc}
            
            for point in ["Soleil", "Ascendant", "MC"]:
                curr_sign = int(current_vals[point] / 30)
                if curr_sign != prev_signs[point]:
                    label = point if point == "Soleil" else ("Ascendant Progressé" if point == "Ascendant" else "MC Progressé")
                    events.append({
                        "category": "Progression",
                        "planet": point,
                        "event": f"{label} entre en {sign_names[curr_sign % 12]}",
                        "date": f"{event_year} (approx)",
                        "age": age,
                        "importance": "Moyenne"
                    })
                    prev_signs[point] = curr_sign
                    
            # C. Progressed Moon (New Moon)
            # Checked in previous version, adding simplified check here if needed
            # (Skipping to keep JSON clean unless requested, user asked for Angles & Retrogrades)

        return events

    # ----------------------------------------------------------------
    # 3. ECLIPSE CALCULATOR
    # ----------------------------------------------------------------
    def calculate_eclipses(self, end_age=120):
        events = []
        
        # We scan for global eclipses
        # swe.sol_eclipse_when_glob(tjd) -> finds next eclipse
        
        tjd = self.jd_birth
        end_jd = self.jd_birth + (end_age * 365.25)
        
        natal_points = ["Soleil", "Lune", "Ascendant", "Milieu du Ciel (MC)", "Vénus", "Mars"]
        natal_map = {k: self.natal_positions[k]['lon'] for k in natal_points}

        print("Scanning eclipses...")
        # Safety break to avoid infinite loops if something goes wrong
        count = 0
        while tjd < end_jd and count < 1000:
            count += 1
            
            # Find next Solar Eclipse
            # ret: [tret[0] (max eclipse time), ..., lon/lat]
            # flg = swe.FLG_SWIEPH
            # status, tret, attr = swe.sol_eclipse_when_glob(tjd)
            # This function finds the next eclipse AFTER tjd.
            
            res_sol = swe.sol_eclipse_when_glob(tjd)
            if res_sol[0] == -1: break
            tret_sol = res_sol[1]
            jd_sol = tret_sol[0] # Time of maximum
            
            # Find next Lunar Eclipse
            res_lun = swe.lun_eclipse_when(tjd)
            if res_lun[0] == -1: break
            tret_lun = res_lun[1]
            jd_lun = tret_lun[0]
            
            # Process the nearest one
            if jd_sol < jd_lun:
                current_eclipse_jd = jd_sol
                type_ecl = "Éclipse Solaire"
                pos_ecl = swe.calc_ut(jd_sol, swe.SUN)[0][0] # Eclipse position (Sun)
                next_search = jd_sol + 20 # Advance 20 days
            else:
                current_eclipse_jd = jd_lun
                type_ecl = "Éclipse Lunaire"
                pos_ecl = swe.calc_ut(jd_lun, swe.MOON)[0][0] # Eclipse position (Moon)
                next_search = jd_lun + 20
            
            if current_eclipse_jd > end_jd: break
            
            # Check Orb with Natal Points (Tight orb: 2.5 degrees)
            for p_name, p_lon in natal_map.items():
                diff = abs(self._normalize_diff(pos_ecl - p_lon))
                if diff < 2.5:
                    event_date_utc = self._jd_to_date(current_eclipse_jd)
                    age = (event_date_utc - self.birth_date).days / 365.25
                    
                    events.append({
                        "category": "Eclipse",
                        "planet": "Luminaires",
                        "event": f"{type_ecl} conjointe {p_name} Natal (Activateur de Destin)",
                        "date": event_date_utc.strftime("%Y-%m-%d"),
                        "age": round(age, 2),
                        "importance": "Haute"
                    })
            
            tjd = next_search

        return events

    def generate_timeline(self):
        transits = self.calculate_transits()
        progressions = self.calculate_progressions()
        eclipses = self.calculate_eclipses()
        
        all_events = transits + progressions + eclipses
        
        # Sort by Age
        all_events.sort(key=lambda x: x['age'])
        
        output = {
            "subject": self.name,
            "birth_date": self.birth_date.strftime("%Y-%m-%d"),
            "events": all_events
        }
        
        return output

if __name__ == "__main__":
    # Example Usage
    calc = PredictiveCalculator(
        name="Dalila",
        year=1957, month=10, day=15,
        hour=5, minute=5,
        lat=48.8667, lng=2.3333
    )
    
    timeline = calc.generate_timeline()
    output_path = Path("output/predictive_timeline.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(timeline, f, indent=2, ensure_ascii=False)
        
    print(f"Timeline generated with {len(timeline['events'])} events.")