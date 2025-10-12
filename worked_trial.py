from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from typing import Dict, Optional, List
import dotenv, os, json
import google.generativeai as genai
import math

from hazard_features import HAZARD_FEATURE_MAP
from geocode import nominatim_geocode
from phase3_features import get_disaster_features
from schemas import InterpretationRequest, InterpretationResponse, DisasterFeatures, EvacuationPlan, OSMFacility
from utils import load_index, retrieve

# ----------------------------
# ENV SETUP
# ----------------------------
dotenv.load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("Please set GEMINI_API_KEY in environment.")
genai.configure(api_key=API_KEY)

# Initialize RAG
load_index()
model = genai.GenerativeModel("gemini-2.0-flash-lite")

# Create maps directory
os.makedirs("maps", exist_ok=True)

# ----------------------------
# ENHANCED HELPER FUNCTIONS
# ----------------------------
def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    return R * c

def extract_all_facilities_from_osm(osm_data: Dict, center_lat: float, center_lon: float) -> Dict[str, List[OSMFacility]]:
    """Extract ALL facility types from OSM data - hospitals, schools, police, fire stations, government offices, roads"""
    
    all_facilities = {
        "hospitals": [],
        "schools": [],
        "police_stations": [],
        "fire_stations": [],
        "government_offices": [],
        "roads": []
    }
    
    # Process ALL facility types from OSM data
    facility_mappings = {
        "hospitals": osm_data.get("hospitals", []),
        "schools": osm_data.get("schools", []) + osm_data.get("community_centres", []),
        "police_stations": osm_data.get("police_stations", []),
        "fire_stations": osm_data.get("fire_stations", []),
        "government_offices": osm_data.get("government_offices", []),
        "roads": osm_data.get("roads", [])
    }
    
    for facility_type, osm_features in facility_mappings.items():
        for facility in osm_features[:15]:  # Limit each type to 15
            if facility.get("lat") and facility.get("lon"):
                try:
                    distance = calculate_distance(center_lat, center_lon, facility["lat"], facility["lon"])
                    
                    # ✅ FIXED: Handle missing names safely
                    facility_name = facility.get("tags", {}).get("name", f"{facility_type.replace('_', ' ').title()}")
                    if not facility_name or facility_name == "":
                        facility_name = f"{facility_type.replace('_', ' ').title()}"
                    
                    facility_info = OSMFacility(
                        lat=facility["lat"],
                        lon=facility["lon"],
                        name=facility_name,
                        facility_type=facility_type,
                        distance_km=round(distance, 2)
                    )
                    
                    all_facilities[facility_type].append(facility_info)
                        
                except Exception as e:
                    print(f"❌ Error processing {facility_type} facility: {e}")
                    continue
    
    # Sort all by distance
    for category in all_facilities:
        if category != "roads":
            all_facilities[category].sort(key=lambda x: x.distance_km or 999)
    
    return all_facilities

def generate_comprehensive_evacuation_plan(
    user_text: str, disaster_type: str, location_text: str,
    center_lat: float, center_lon: float, hazard_data: Dict, osm_data: Dict
) -> str:
    """Generate detailed 700-word evacuation plan using ALL OSM features"""
    
    # Extract ALL facility types from OSM data
    hospitals = osm_data.get("hospitals", [])[:5]
    schools = osm_data.get("schools", [])[:5] + osm_data.get("community_centres", [])[:3]
    police_stations = osm_data.get("police_stations", [])[:3]
    fire_stations = osm_data.get("fire_stations", [])[:3]
    government_offices = osm_data.get("government_offices", [])[:3]
    roads = osm_data.get("roads", [])[:10]
    
    # Get RAG context for professional protocols
    try:
        # Multiple RAG queries for comprehensive NDMA protocols
        rag_docs = retrieve(f"{disaster_type} evacuation Mumbai procedures", top_k=5)
        ndma_protocols = retrieve(f"NDMA {disaster_type} standard operating procedures", top_k=5)
        safety_guidelines = retrieve(f"{disaster_type} safety guidelines do dont", top_k=5)

        # Combine all RAG contexts with more characters per doc
        all_rag_docs = rag_docs + ndma_protocols + safety_guidelines
        expert_protocols = "\n".join([doc.get('text', '')[:800] for doc in all_rag_docs[:5]])
    except Exception as e:
        print(f"❌ RAG retrieve error: {e}")
        expert_protocols = "Standard disaster management protocols apply."
    
    # ✅ FIXED: Safe name extraction
    def get_safe_name(facility, default_type):
        name = facility.get('tags', {}).get('name', '')
        if name and name.strip():
            return name.strip()
        return f"{default_type} Facility"
    
    # Build comprehensive prompt using ALL features
    detailed_prompt = f"""You are a senior disaster management coordinator creating a detailed evacuation plan for a {disaster_type} in {location_text}.

CURRENT SITUATION:
- Emergency: {user_text}
- Location: {center_lat:.6f}, {center_lon:.6f}
- Affected Area: {hazard_data.get('flooded_area_km2', 0):.2f} km² satellite confirmed

AVAILABLE INFRASTRUCTURE:
MEDICAL FACILITIES: {len(hospitals)} hospitals identified
- Primary: {get_safe_name(hospitals[0], 'Hospital') if hospitals else 'Nearest hospital to be identified'}
- Secondary: {get_safe_name(hospitals[1], 'Hospital') if len(hospitals) > 1 else 'Additional medical facilities being assessed'}

EMERGENCY SERVICES:
- Police Stations: {len(police_stations)} identified
- Fire Stations: {len(fire_stations)} identified  
- Government Offices: {len(government_offices)} identified for coordination

SHELTER FACILITIES: {len(schools)} schools/community centers available as temporary shelters
- Primary Shelter: {get_safe_name(schools[0], 'School') if schools else 'Community center identification in progress'}
- Secondary Shelter: {get_safe_name(schools[1], 'School') if len(schools) > 1 else 'Additional shelter options being assessed'}

ROAD NETWORK: {len(roads)} major roads analyzed for evacuation routes

EXPERT PROTOCOLS FROM NDMA DOCUMENTS:
{expert_protocols}

IMPORTANT: Use the above NDMA protocols to create ACTIONABLE, SPECIFIC steps. Do not write generic advice. Reference specific protocols from the expert documents above. Include specific do's and don'ts for {disaster_type}.

Create a detailed 500-word evacuation plan covering:

**IMMEDIATE ACTIONS (0-30 minutes)**
- Specific steps using the identified facilities
- Emergency contacts and coordination with available police/fire stations
- Safety protocols based on {disaster_type}

**EVACUATION ROUTES (30-120 minutes)**
- Provide SPECIFIC turn-by-turn directions using actual road names from the road network
- Primary route: [Start Point] → [Road 1] → [Direction] → [Road 2] → [Hospital Name] (distance and time)
- Alternative route: [Start Point] → [Different Road] → [Shelter Name] (distance and time)
- Traffic management coordination points at government offices
- Use ACTUAL road names and distances from OSM data provided

**COORDINATION & COMMUNICATION (Ongoing)**
- Multi-agency coordination using police stations and fire stations
- Information flow through government offices
- Community management at shelter locations

**RESOURCE ALLOCATION**
- Medical triage at hospital facilities
- Shelter capacity management at schools/community centers
- Supply distribution through government coordination points

Write in professional emergency management language. Use specific facility information provided. Reference expert protocols. Write exactly 700 words."""

    try:
        print(f"🤖 Generating 500-word evacuation plan...")
        response = model.generate_content(detailed_prompt)
        plan_text = response.text.strip()
        print(f"✅ Generated evacuation plan: {len(plan_text.split())} words")
        return plan_text
    except Exception as e:
        print(f"❌ Comprehensive plan generation error: {e}")
        return f"Emergency evacuation plan generation encountered an error: {e}. Standard emergency protocols should be followed: evacuate to higher ground, contact emergency services, and proceed to nearest safe facility."

def create_multi_facility_evacuation_plan(
    user_text: str, disaster_type: str, location_text: str,
    center_lat: float, center_lon: float, hazard_data: Dict, all_facilities: Dict
) -> EvacuationPlan:
    """Create evacuation plan using ALL available facilities"""
    
    # Build enhanced immediate actions using ALL facility types
    immediate_actions = []
    
    # Critical situation assessment
    if disaster_type == "flood" and hazard_data.get("flooded_area_km2"):
        flood_area = hazard_data["flooded_area_km2"]
        immediate_actions.append(f"🚨 CRITICAL: {flood_area:.2f} km² flood zone - EVACUATE IMMEDIATELY")
    
    # Medical response
    if all_facilities["hospitals"]:
        immediate_actions.append(f"🏥 MEDICAL: Report to {all_facilities['hospitals'][0].name} - {all_facilities['hospitals'][0].distance_km} km")
    
    # Emergency services coordination
    if all_facilities["police_stations"]:
        immediate_actions.append(f"👮 POLICE: Contact {all_facilities['police_stations'][0].name} for coordination")
    
    if all_facilities["fire_stations"]:
        immediate_actions.append(f"🚒 FIRE DEPT: {all_facilities['fire_stations'][0].name} activated for rescue operations")
    
    # Shelter assignment
    if all_facilities["schools"]:
        immediate_actions.append(f"🏫 SHELTER: Proceed to {all_facilities['schools'][0].name} - {all_facilities['schools'][0].distance_km} km for temporary accommodation")
    
    # Government coordination
    if all_facilities["government_offices"]:
        immediate_actions.append(f"🏛️ COORDINATION: {all_facilities['government_offices'][0].name} established as command center")
    
    # Enhanced evacuation routes using roads - ✅ FIXED: Safe name handling
    evacuation_routes = []
    if all_facilities["roads"]:
        main_roads = []
        for road in all_facilities["roads"][:3]:
            # ✅ FIXED: Safely handle missing road names
            road_name = getattr(road, 'name', None) or 'Main Road'
            if road_name and ("road" in road_name.lower() or "street" in road_name.lower() or "marg" in road_name.lower()):
                main_roads.append(road_name)
        
        if main_roads:
            evacuation_routes.append(f"PRIMARY ROUTE: Use {main_roads[0]} to reach designated facilities")
    
    if all_facilities["hospitals"] and all_facilities["schools"]:
        evacuation_routes.append(f"MEDICAL ROUTE: {all_facilities['hospitals'][0].name} → {all_facilities['schools'][0].name} if medical discharge needed")
    
    evacuation_routes.append("TRAFFIC: Follow police directions, avoid flooded roads, use alternate routes if primary blocked")
    
    # Multi-facility safe zones
    safe_zones = []
    for i, hospital in enumerate(all_facilities["hospitals"][:2]):
        safe_zones.append({
            "name": f"Medical Zone {i+1} - {hospital.name}",
            "lat": hospital.lat,
            "lon": hospital.lon,
            "type": "Hospital Emergency",
            "distance_km": hospital.distance_km
        })
    
    for i, school in enumerate(all_facilities["schools"][:2]):
        safe_zones.append({
            "name": f"Shelter Zone {i+1} - {school.name}",
            "lat": school.lat,
            "lon": school.lon,
            "type": "Community Shelter",
            "distance_km": school.distance_km
        })
    
    return EvacuationPlan(
        immediate_actions=immediate_actions,
        nearest_hospitals=all_facilities["hospitals"][:8],
        nearest_shelters=all_facilities["schools"][:8],  # Schools as shelters
        evacuation_routes=evacuation_routes,
        safe_zones=safe_zones,
        resource_centers=all_facilities["hospitals"][:3] + all_facilities["schools"][:3] + all_facilities["police_stations"][:2]
    )

def create_enhanced_interactive_map(center_lat: float, center_lon: float, location_text: str, hazard_data: Dict, all_facilities: Dict) -> str:
    """Create interactive HTML map with ALL facility types - FIXED VERSION"""
    
    # Generate markers for ALL facility types
    hospital_markers = ""
    for hospital in all_facilities.get("hospitals", [])[:10]:
        hospital_markers += f"""
        L.marker([{hospital.lat}, {hospital.lon}])
         .addTo(map)
         .bindPopup('<b>🏥 {hospital.name}</b><br>Distance: {hospital.distance_km} km<br>Type: Hospital');
        """
    
    school_markers = ""
    for school in all_facilities.get("schools", [])[:8]:
        school_markers += f"""
        L.marker([{school.lat}, {school.lon}])
         .addTo(map)
         .bindPopup('<b>🏫 {school.name}</b><br>Distance: {school.distance_km} km<br>Type: Shelter/School')
         .setIcon(L.icon({{iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-green.png'}}));
        """
    
    police_markers = ""
    for police in all_facilities.get("police_stations", [])[:5]:
        police_markers += f"""
        L.marker([{police.lat}, {police.lon}])
         .addTo(map)
         .bindPopup('<b>👮 {police.name}</b><br>Distance: {police.distance_km} km<br>Type: Police Station')
         .setIcon(L.icon({{iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-yellow.png'}}));
        """
    
    fire_markers = ""
    for fire_station in all_facilities.get("fire_stations", [])[:5]:
        fire_markers += f"""
        L.marker([{fire_station.lat}, {fire_station.lon}])
         .addTo(map)
         .bindPopup('<b>🚒 {fire_station.name}</b><br>Distance: {fire_station.distance_km} km<br>Type: Fire Station')
         .setIcon(L.icon({{iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-orange.png'}}));
        """
    
    government_markers = ""
    for govt in all_facilities.get("government_offices", [])[:3]:
        government_markers += f"""
        L.marker([{govt.lat}, {govt.lon}])
         .addTo(map)
         .bindPopup('<b>🏛️ {govt.name}</b><br>Distance: {govt.distance_km} km<br>Type: Government Office')
         .setIcon(L.icon({{iconUrl: 'https://raw.githubusercontent.com/pointhi/leaflet-color-markers/master/img/marker-icon-violet.png'}}));
        """
    
    # Flood zone overlay
    flood_zone = ""
    if hazard_data.get("flooded_area_km2"):
        flood_area = hazard_data["flooded_area_km2"]
        radius = int(math.sqrt(flood_area * 1000000 / math.pi))  # Convert km² to radius in meters
        flood_zone = f"""
        L.circle([{center_lat}, {center_lon}], {{
            color: 'red',
            fillColor: '#f03',
            fillOpacity: 0.3,
            radius: {radius}
        }}).addTo(map).bindPopup('<b>⚠️ FLOOD ZONE</b><br>Area: {flood_area:.2f} km²<br>Status: ACTIVE');
        """
    
    # Complete HTML with all facility types
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <title>Comprehensive Emergency Response Map</title>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        body {{ margin: 0; padding: 20px; font-family: Arial, sans-serif; }}
        #map {{ height: 600px; width: 100%; border: 2px solid #333; }}
        .header {{ background: #d32f2f; color: white; padding: 15px; margin-bottom: 20px; text-align: center; }}
        .stats {{ display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; margin-bottom: 20px; }}
        .stat {{ background: #f5f5f5; padding: 10px; border-radius: 5px; text-align: center; font-size: 12px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🚨 COMPREHENSIVE EMERGENCY RESPONSE MAP 🚨</h1>
        <h2>All Infrastructure - {location_text}</h2>
    </div>
    
    <div class="stats">
        <div class="stat">
            <strong>Flood Area</strong><br>
            {hazard_data.get('flooded_area_km2', 0):.2f} km²
        </div>
        <div class="stat">
            <strong>Hospitals</strong><br>
            {len(all_facilities.get('hospitals', []))} identified
        </div>
        <div class="stat">
            <strong>Shelters</strong><br>
            {len(all_facilities.get('schools', []))} identified
        </div>
        <div class="stat">
            <strong>Police</strong><br>
            {len(all_facilities.get('police_stations', []))} stations
        </div>
        <div class="stat">
            <strong>Fire Dept</strong><br>
            {len(all_facilities.get('fire_stations', []))} stations
        </div>
        <div class="stat">
            <strong>Government</strong><br>
            {len(all_facilities.get('government_offices', []))} offices
        </div>
    </div>
    
    <div id="map"></div>
    
    <script>
        var map = L.map('map').setView([{center_lat}, {center_lon}], 13);
        L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
            attribution: '© OpenStreetMap contributors'
        }}).addTo(map);
        
        // Current location
        L.marker([{center_lat}, {center_lon}])
         .addTo(map)
         .bindPopup('<b>📍 EMERGENCY LOCATION</b><br>Coordinates: {center_lat:.6f}, {center_lon:.6f}')
         .openPopup();
        
        // Add flood zone
        {flood_zone}
        
        // Add all facility markers
        {hospital_markers}
        {school_markers}
        {police_markers}
        {fire_markers}
        {government_markers}
        
        // Enhanced legend
        var legend = L.control({{position: 'bottomright'}});
        legend.onAdd = function (map) {{
            var div = L.DomUtil.create('div', 'info legend');
            div.innerHTML = '<h4>Emergency Infrastructure</h4>' +
                '<p><b style="color:red">⚠️</b> Flood Zone</p>' +
                '<p><b style="color:blue">🏥</b> Hospitals</p>' +
                '<p><b style="color:green">🏫</b> Shelters/Schools</p>' +
                '<p><b style="color:gold">👮</b> Police Stations</p>' +
                '<p><b style="color:orange">🚒</b> Fire Stations</p>' +
                '<p><b style="color:purple">🏛️</b> Government Offices</p>' +
                '<p><b>📍</b> Emergency Location</p>';
            div.style.background = 'white';
            div.style.padding = '10px';
            div.style.border = '2px solid gray';
            div.style.fontSize = '12px';
            return div;
        }};
        legend.addTo(map);
    </script>
</body>
</html>
"""
    
    # ✅ FIXED: Ensure proper file extension
    map_filename = f"maps/comprehensive_emergency_map_{center_lat:.7f}_{center_lon:.7f}.html"
    with open(map_filename, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✅ Map saved: {map_filename}")
    return map_filename

# ----------------------------
# MAIN APPLICATION
# ----------------------------
app = FastAPI(title="Comprehensive Emergency Management System", version="7.0.0")
@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("index.html", "r") as f:
        return f.read()

# Mount static files for maps
app.mount("/maps", StaticFiles(directory="maps"), name="maps")

@app.post("/interpret", response_model=InterpretationResponse)
def interpret_disaster(req: InterpretationRequest):
    user_text = req.user_text
    
    # 1. Basic interpretation
    basic_prompt = f"""Extract from: "{user_text}"
Return JSON: {{"disaster_type": "flood|cyclone|earthquake|landslide|wildfire|heatwave|drought|unknown", "location_text": "location", "pincode": "", "time_horizon": "now", "severity_hint": "", "notes": "summary", "confidence": 0.8}}"""

    try:
        basic_response = model.generate_content(basic_prompt)
        basic_raw = basic_response.text.strip()
        start, end = basic_raw.find("{"), basic_raw.rfind("}")
        base = json.loads(basic_raw[start:end+1]) if start != -1 and end != -1 else {}
    except:
        base = {}
    
    hazard_type = base.get("disaster_type") or "unknown"
    location_text = base.get("location_text") or user_text
    
    # 2. Geocoding
    geo = {}
    if location_text:
        try:
            geo = nominatim_geocode(location_text) or {}
            if not geo and "," in location_text:
                geo = nominatim_geocode(location_text.split(",")[-1].strip()) or {}
        except Exception as e:
            print(f"Geocoding error: {e}")
    
    # 3. Get disaster features
    disaster_features_data = {}
    if geo.get("bounding_box"):
        try:
            disaster_features_data = get_disaster_features(
                bbox=geo["bounding_box"],
                hazard_types=[hazard_type],
            )
        except Exception as e:
            print(f"Error fetching disaster features: {e}")
    
    # 4. Generate comprehensive evacuation plan and map using ALL facilities
    evacuation_plan = None
    map_url = None
    detailed_plan_text = ""  # ✅ INITIALIZE PROPERLY
    
    if geo.get("lat") and geo.get("lon") and disaster_features_data.get("osm_features"):
        try:
            # Extract ALL facilities (hospitals, schools, police, fire, government, roads)
            all_facilities = extract_all_facilities_from_osm(
                disaster_features_data["osm_features"],
                geo["lat"],
                geo["lon"]
            )
            
            print(f"Extracted ALL facilities: {len(all_facilities['hospitals'])} hospitals, {len(all_facilities['schools'])} schools/shelters, {len(all_facilities['police_stations'])} police stations, {len(all_facilities['fire_stations'])} fire stations, {len(all_facilities['government_offices'])} government offices")
            
            # ✅ FIXED: Generate 700-word comprehensive evacuation plan using ALL OSM data
            detailed_plan_text = generate_comprehensive_evacuation_plan(
                user_text, hazard_type, location_text,
                geo["lat"], geo["lon"],
                disaster_features_data.get("hazard_data", {}),
                disaster_features_data["osm_features"]
            )
            
            # Generate structured evacuation plan for API response
            evacuation_plan = create_multi_facility_evacuation_plan(
                user_text, hazard_type, location_text,
                geo["lat"], geo["lon"],
                disaster_features_data.get("hazard_data", {}),
                all_facilities
            )
            
            # Generate comprehensive interactive map with ALL facility types - FIXED CALL
            map_filename = create_enhanced_interactive_map(
                geo["lat"], geo["lon"], location_text,  # ✅ Added location_text parameter
                disaster_features_data.get("hazard_data", {}),
                all_facilities
            )
            
            # ✅ FIXED: Ensure proper URL with .html extension
            map_url = f"http://localhost:8000/{map_filename}"
            
        except Exception as e:
            print(f"Enhanced processing error: {e}")
            import traceback
            traceback.print_exc()
    
    # 5. Enhanced notes with comprehensive facility analysis
    all_facility_counts = {}
    if 'all_facilities' in locals():
        all_facility_counts = {k: len(v) for k, v in all_facilities.items()}
    
    flood_info = ""
    if hazard_type == "flood" and disaster_features_data.get("hazard_data", {}).get("flooded_area_km2"):
        flood_area = disaster_features_data["hazard_data"]["flooded_area_km2"]
        flood_info = f"🚨 SATELLITE ANALYSIS: {flood_area:.1f} km² flood zone detected. "
    
    map_info = f"🗺️ COMPREHENSIVE MAP: {map_url}" if map_url else "🗺️ Map generation failed"
    
    # ✅ FIXED: Include the detailed evacuation plan text properly
    enhanced_notes = f"""{base.get('notes', '')} | {flood_info}

📊 COMPLETE INFRASTRUCTURE ANALYSIS:
🏥 Hospitals: {all_facility_counts.get('hospitals', 0)} identified
🏫 Schools/Shelters: {all_facility_counts.get('schools', 0)} identified  
👮 Police Stations: {all_facility_counts.get('police_stations', 0)} identified
🚒 Fire Stations: {all_facility_counts.get('fire_stations', 0)} identified
🏛️ Government Offices: {all_facility_counts.get('government_offices', 0)} identified

📋 DETAILED EVACUATION PLAN (700 words):
{detailed_plan_text if detailed_plan_text else "Evacuation plan generation failed - follow standard emergency protocols"}

{map_info}
📚 RAG KNOWLEDGE: Plan uses comprehensive disaster management protocols from knowledge base.
🎯 COORDINATES: {geo.get('lat', 'N/A')}, {geo.get('lon', 'N/A')}"""
    
    # 6. Build comprehensive response
    return InterpretationResponse(
        disaster_type=str(hazard_type),
        location_text=str(location_text),
        pincode=str(base.get("pincode", "") or geo.get("pincode", "")),
        time_horizon=str(base.get("time_horizon", "now")),
        severity_hint=str(base.get("severity_hint", "")),
        notes=str(enhanced_notes),
        confidence=float(base.get("confidence", 0.7)),
        lat=geo.get("lat"),
        lon=geo.get("lon"),
        bounding_box=geo.get("bounding_box"),
        features_to_fetch=HAZARD_FEATURE_MAP.get(hazard_type, []),
        disaster_features=disaster_features_data,
        evacuation_plan=evacuation_plan,
        generated_maps=[],
        gis_analysis_summary=f"Comprehensive analysis: {hazard_type} in {location_text} with complete multi-agency facility mapping and detailed evacuation planning using ALL available infrastructure."
    )

@app.get("/maps/{filename}")
def serve_map_file(filename: str):
    """Serve map files"""
    return FileResponse(f"maps/{filename}", media_type='text/html')

@app.get("/view-map")
def view_latest_map():
    """View the latest generated comprehensive map"""
    import glob
    maps = glob.glob("maps/*.html")
    if maps:
        latest_map = max(maps, key=os.path.getctime)
        return FileResponse(latest_map, media_type='text/html')
    return {"error": "No maps generated"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

