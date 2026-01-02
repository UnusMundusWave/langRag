let allAstroData = [];
let localSpaceData = [];
let serverMetadata = {};
let enabledPlanets = new Set([
    "Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"
]);

const planetInfo = [
    { id: "Sun", name: "Soleil", color: "#FFD700", hierarchy: 1 },
    { id: "Moon", name: "Lune", color: "#C0C0C0", hierarchy: 1 },
    { id: "Mercury", name: "Mercure", color: "#808080", hierarchy: 2 },
    { id: "Venus", name: "Vénus", color: "#FF69B4", hierarchy: 2 },
    { id: "Mars", name: "Mars", color: "#FF4500", hierarchy: 2 },
    { id: "Jupiter", name: "Jupiter", color: "#DA70D6", hierarchy: 3 },
    { id: "Saturn", name: "Saturne", color: "#A0522D", hierarchy: 3 },
    { id: "Uranus", name: "Uranus", color: "#00FFFF", hierarchy: 3 },
    { id: "Neptune", name: "Neptune", color: "#0000FF", hierarchy: 3 },
    { id: "Pluto", name: "Pluton", color: "#8B0000", hierarchy: 3 }
];

const ELEMENT_COLORS = {
    "Fire": "#FF4500",
    "Earth": "#228B22",
    "Air": "#FFD700",
    "Water": "#1E90FF"
};

const globe = Globe()
    (document.getElementById('globeViz'))
    .globeImageUrl('//unpkg.com/three-globe/example/img/earth-blue-marble.jpg')
    .bumpImageUrl('//unpkg.com/three-globe/example/img/earth-topology.png')
    .backgroundImageUrl('//unpkg.com/three-globe/example/img/night-sky.png')
    .pathPoints('coords')
    .pathPointLat(d => d[0])
    .pathPointLng(d => d[1])
    .pathColor(d => getPathStyle(d).color)
    .pathStroke(d => getPathStyle(d).width)
    .pathDashLength(0.01)
    .pathDashGap(0.004)
    .pathDashAnimateTime(1000)
    .pathLabel(d => `<div style="background: rgba(0,0,0,0.8); padding: 8px; border-radius: 4px; border: 1px solid ${getPathStyle(d).color}">
                        <strong style="color:${getPathStyle(d).color}">${d.properties.planet}</strong> (${d.properties.line})<br/>
                        <small>${d.properties.zodiac_sign} (${d.properties.element})</small>
                     </div>`);


// Configure 3D location markers using hexBinPointsData
globe.hexBinPointsData([])
    .hexBinPointLat(d => d.lat)
    .hexBinPointLng(d => d.lng)
    .hexAltitude(d => d.type === 'birth' ? 0.3 : 0.15)
    .hexTopColor(d => d.type === 'birth' ? 'rgba(255, 255, 255, 1)' : 'rgba(255, 215, 0, 0.9)')
    .hexSideColor(d => d.type === 'birth' ? 'rgba(255, 255, 255, 0.7)' : 'rgba(255, 215, 0, 0.6)')
    .hexBinResolution(4)
    .hexLabel(d => `
        <div class="carto-label">
            <strong>${d.points[0].name}</strong>
            ${d.points[0].category ? `<span class="category">[${d.points[0].category}]</span>` : ''}
            <small>${d.points[0].description || (d.points[0].type === 'birth' ? 'Lieu de Naissance' : '')}</small>
        </div>
    `);

// Add ambient light
const controls = globe.controls();
controls.autoRotate = false;
globe.pointOfView({ lat: 20, lng: 0, altitude: 2 });

// Zoom Listener for Local Space Switch
globe.onZoom(z => {
    const altitude = z.altitude;
    if (altitude < 0.2) {
        updateLocalSpaceLines();
    } else {
        globe.polygonsData(countriesData);
    }
});

let countriesData = [];
fetch('https://raw.githubusercontent.com/resilience-data/world-geojson/master/countries.geojson')
    .then(res => res.json())
    .then(countries => {
        countriesData = countries.features;
        globe.polygonsData(countriesData)
            .polygonCapColor(() => 'rgba(0, 0, 0, 0)')
            .polygonSideColor(() => 'rgba(0, 100, 0, 0.05)')
            .polygonStrokeColor(() => 'rgba(255, 255, 255, 0.2)');
    });

// --- Dynamic Styling Logic ---
function getPathStyle(d) {
    const mode = document.getElementById('display-mode').value;
    const props = d.properties;

    let color = props.stroke;
    let width = 2;
    let opacity = 0.8;

    if (mode === 'hierarchy') {
        if (props.hierarchy_level === 1) width = 4;
        else if (props.hierarchy_level === 3) width = 1;
    } else if (mode === 'elementary') {
        color = ELEMENT_COLORS[props.element] || '#888';
    }

    const alt = globe.pointOfView().altitude;
    if (alt < 0.2) opacity = 0.2;

    return { color, width, opacity };
}

// --- Local Space Calculation ---
function calculateAzimuth(ra, dec, lat, lon, gast_deg) {
    const raRad = ra * Math.PI / 180;
    const decRad = dec * Math.PI / 180;
    const latRad = lat * Math.PI / 180;
    const lonRad = lon * Math.PI / 180;
    const gastRad = gast_deg * Math.PI / 180;
    const LST = gastRad + lonRad;
    const H = LST - raRad;
    const y = Math.sin(H);
    const x = Math.cos(H) * Math.sin(latRad) - Math.tan(decRad) * Math.cos(latRad);
    let az = Math.atan2(y, x) * 180 / Math.PI;
    return (az + 360) % 360;
}

function updateLocalSpaceLines() {
    const pov = globe.pointOfView();
    if (pov.altitude > 0.2) {
        globe.pathsData(filterDataByMode(allAstroData));
        return;
    }

    const centerLat = pov.lat;
    const centerLng = pov.lng;
    const gast = serverMetadata.gast_deg;

    const localPaths = [];
    const planetDataMap = {};
    allAstroData.forEach(d => {
        planetDataMap[d.properties.planet] = d.properties;
    });

    Object.keys(planetDataMap).forEach(pName => {
        if (!enabledPlanets.has(pName)) return;
        const props = planetDataMap[pName];
        const az = calculateAzimuth(props.ra, props.dec, centerLat, centerLng, gast);
        const dist = 0.05;
        const endLat = centerLat + dist * Math.cos(az * Math.PI / 180);
        const endLng = centerLng + dist * Math.sin(az * Math.PI / 180) / Math.cos(centerLat * Math.PI / 180);

        localPaths.push({
            coords: [[centerLat, centerLng], [endLat, endLng]],
            properties: { ...props, line: 'Local Space', isLocal: true }
        });
    });

    globe.pathsData([...filterDataByMode(allAstroData), ...localPaths]);
}

function filterDataByMode(data) {
    const mode = document.getElementById('display-mode').value;
    const planetFiltered = data.filter(path => enabledPlanets.has(path.properties.planet));
    if (mode === 'functional_mc') return planetFiltered.filter(p => p.properties.line === 'MC' || p.properties.line === 'IC');
    if (mode === 'functional_horiz') return planetFiltered.filter(p => p.properties.line === 'ASC' || p.properties.line === 'DSC');
    return planetFiltered;
}

function initPlanetToggles() {
    const list = document.getElementById('planet-list');
    list.innerHTML = '';
    planetInfo.forEach(p => {
        const label = document.createElement('label');
        label.className = 'planet-checkbox';
        label.innerHTML = `
            <input type="checkbox" data-planet="${p.id}" checked>
            <span style="border-bottom: 2px solid ${p.color}">${p.name}</span>
        `;
        label.querySelector('input').addEventListener('change', (e) => {
            if (e.target.checked) enabledPlanets.add(p.id);
            else enabledPlanets.delete(p.id);
            updateVisuals();
        });
        list.appendChild(label);
    });
}

function updateVisuals() {
    updateLocalSpaceLines();
}

document.getElementById('display-mode').addEventListener('change', updateVisuals);

let currentBirthLoc = null;
let currentCartoLocations = [];

function updateGlobeMarkers() {
    const allMarkers = [];
    if (currentBirthLoc) allMarkers.push({ ...currentBirthLoc, type: 'birth' });
    currentCartoLocations.forEach(loc => allMarkers.push({ ...loc, type: 'carto' }));
    globe.hexBinPointsData(allMarkers);
}

async function fetchAstroLines() {
    const name = document.getElementById('subject-name').value;
    const date = document.getElementById('birth-date').value;
    const lat = document.getElementById('birth-lat').value;
    const lng = document.getElementById('birth-lng').value;

    if (!date || !lat || !lng) return;

    try {
        const url = `/api/astro-lines?date=${date}:00&name=${encodeURIComponent(name)}&lat=${lat}&lng=${lng}`;
        const response = await fetch(url);
        const data = await response.json();

        serverMetadata = data.metadata;
        document.querySelector('.subtitle').innerText = `Thème de ${data.metadata.subject.name}`;

        // Set current birth location
        currentBirthLoc = {
            lat: parseFloat(lat),
            lng: parseFloat(lng),
            name: `Naissance de ${name}`,
            description: `Point d'origine cosmique: ${lat}, ${lng}`
        };
        updateGlobeMarkers();

        const paths = [];
        data.features.forEach(feature => {
            const geom = feature.geometry;
            if (geom.type === 'LineString') {
                paths.push({ coords: geom.coordinates.map(c => [c[1], c[0]]), properties: feature.properties });
            } else if (geom.type === 'MultiLineString') {
                geom.coordinates.forEach(coords => {
                    paths.push({ coords: coords.map(c => [c[1], c[0]]), properties: feature.properties });
                });
            }
        });

        allAstroData = paths;
        updateVisuals();
    } catch (err) {
        console.error('Failed to load astro lines:', err);
    }
}

async function fetchSubjectCarto(file) {
    try {
        const res = await fetch(`/api/subject-carto/${file}`);
        const data = await res.json();
        currentCartoLocations = data.locations || [];
        updateGlobeMarkers();
    } catch (err) {
        console.error("Failed to load carto data:", err);
        currentCartoLocations = [];
        updateGlobeMarkers();
    }
}

async function initSubjectSelect() {
    console.log("Initializing Subject Selector...");
    const select = document.getElementById('subject-select');
    if (!select) return;

    // Clear existing dynamic options to prevent duplicates
    while (select.options.length > 1) {
        select.remove(1);
    }

    try {
        const res = await fetch('/api/subjects');
        const subjects = await res.json();
        console.log("Fetched subjects:", subjects);

        if (subjects && subjects.length > 0) {
            subjects.forEach(s => {
                const opt = document.createElement('option');
                opt.value = s;
                opt.innerText = s.replace('.json', '').replace(/_/g, ' ');
                select.appendChild(opt);
            });
        }
    } catch (err) {
        console.error("Failed to load subjects:", err);
    }

    // Add event listener for selection
    select.addEventListener('change', async (e) => {
        const file = e.target.value;
        if (!file) return;

        console.log("Loading profile:", file);
        try {
            const res = await fetch(`/api/subject/${file}`);
            const data = await res.json();

            document.getElementById('subject-name').value = data.name;
            document.getElementById('birth-date').value = `${data.date}T${data.time}`;
            document.getElementById('birth-lat').value = data.lat;
            document.getElementById('birth-lng').value = data.lng;

            fetchAstroLines();
            fetchSubjectCarto(file);
        } catch (err) {
            console.error("Error loading subject data:", err);
        }
    });
}

// Initialize as soon as DOM is ready or if already ready
if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', () => {
        initPlanetToggles();
        initSubjectSelect();
    });
} else {
    initPlanetToggles();
    initSubjectSelect();
}
