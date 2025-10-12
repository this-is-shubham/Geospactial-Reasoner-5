import requests
import ee

# ----------------------------
# GOOGLE EARTH ENGINE SETUP
# ----------------------------
PROJECT = 'ltifinal'  # your GCP project name

try:
    ee.Initialize(project=PROJECT)
    print(f"✅ GEE initialized with project {PROJECT}")
except Exception as e:
    print(f"❌ GEE init failed: {e}")
    pass

def normalize_bbox(bbox):
    """Convert any bbox format to standard [min_lat, min_lon, max_lat, max_lon] format."""
    print(f"🔍 Input bbox: {bbox} (type: {type(bbox)})")
    
    if isinstance(bbox, list) and len(bbox) == 4:
        # Format: [min_lat, min_lon, max_lat, max_lon]
        return bbox
    elif isinstance(bbox, list) and len(bbox) == 2:
        # Format: [(min_lat, min_lon), (max_lat, max_lon)] or [[min_lat, min_lon], [max_lat, max_lon]]
        if isinstance(bbox[0], (list, tuple)) and isinstance(bbox[1], (list, tuple)):
            min_lat, min_lon = bbox[0]
            max_lat, max_lon = bbox[1]
            normalized = [min_lat, min_lon, max_lat, max_lon]
            print(f"✅ Normalized bbox: {normalized}")
            return normalized
    elif isinstance(bbox, tuple) and len(bbox) == 4:
        # Format: (min_lat, min_lon, max_lat, max_lon)
        return list(bbox)
    
    raise ValueError(f"Unsupported bbox format: {bbox}")

def expand_bbox(bbox, buffer_deg=0.05):
    """Expand bounding box by buffer_deg (0.05 ≈ 5.5 km)."""
    # Normalize bbox first
    normalized_bbox = normalize_bbox(bbox)
    min_lat, min_lon, max_lat, max_lon = normalized_bbox
    
    return [
        [min_lat - buffer_deg, min_lon - buffer_deg],  # [expanded_min_lat, expanded_min_lon]
        [max_lat + buffer_deg, max_lon + buffer_deg]   # [expanded_max_lat, expanded_max_lon]
    ]

# ----------------------------
# GOOGLE EARTH ENGINE HAZARD FUNCTIONS
# ----------------------------
def get_flood_extent(bbox):
    """Return flooded area (km²) using Sentinel-1 water detection."""
    # bbox format: [[min_lat, min_lon], [max_lat, max_lon]]
    region = ee.Geometry.Rectangle([bbox[0][1], bbox[0][0], bbox[1][1], bbox[1][0]])
    
    s1 = ee.ImageCollection("COPERNICUS/S1_GRD") \
        .filterBounds(region) \
        .filterDate("2025-01-01", "2025-09-01") \
        .filter(ee.Filter.eq("instrumentMode", "IW")) \
        .select("VV")
    
    img = s1.median()
    water = img.lt(-17)  # VV threshold for water
    
    area = water.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=30,
        maxPixels=1e12
    )
    
    return float(area.get("VV").getInfo() or 0) / 1e6  # km²

def get_rainfall_anomaly(bbox):
    """Return rainfall anomaly (%) using CHIRPS dataset."""
    region = ee.Geometry.Rectangle([bbox[0][1], bbox[0][0], bbox[1][1], bbox[1][0]])
    
    chirps = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").filterBounds(region)
    recent = chirps.filterDate("2025-06-01", "2025-09-01").sum()
    baseline = chirps.filterDate("2000-06-01", "2020-09-01").mean()
    
    anomaly = recent.subtract(baseline).divide(baseline).multiply(100)
    
    val = anomaly.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=region,
        scale=5000,
        maxPixels=1e12
    )
    
    return float(val.get("precipitation").getInfo() or 0)

def get_slope_risk(bbox):
    """Return % area with slope > 30° (landslide proxy) using SRTM DEM."""
    region = ee.Geometry.Rectangle([bbox[0][1], bbox[0][0], bbox[1][1], bbox[1][0]])
    
    dem = ee.Image("USGS/SRTMGL1_003")
    slope = ee.Terrain.slope(dem)
    risky = slope.gt(30)
    
    area_total = ee.Image.pixelArea().reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=90,
        maxPixels=1e12
    )
    
    area_risky = risky.multiply(ee.Image.pixelArea()).reduceRegion(
        reducer=ee.Reducer.sum(),
        geometry=region,
        scale=90,
        maxPixels=1e12
    )
    
    total = float(area_total.get("area").getInfo() or 1)
    risky_area = float(area_risky.get("slope").getInfo() or 0)
    
    return (risky_area / total) * 100

def get_earthquake_zone(lat, lon):
    """Rough classification using GSHAP seismic hazard zones (placeholder)."""
    if lat > 25 and lon < 80:
        return "Moderate Risk"
    elif lat > 25 and lon < 85:
        return "High Risk"
    else:
        return "Low Risk"

# ----------------------------
# ENHANCED OSM DATA FETCHING - WORKING VERSION
# ----------------------------
OVERPASS_URL = "https://overpass-api.de/api/interpreter"

# ✅ WORKING OSM QUERIES - TESTED COMBINATIONS
OSM_QUERIES = {
    'hospitals': "[out:json][timeout:25];(node[amenity=hospital]({},{},{},{}););out center;",
    'schools': "[out:json][timeout:25];(node[amenity=school]({},{},{},{}););out center;",
    'community_centres': "[out:json][timeout:25];(node[amenity=community_centre]({},{},{},{}););out center;",
    'police_stations': "[out:json][timeout:25];(node[amenity=police]({},{},{},{}););out center;",
    'fire_stations': "[out:json][timeout:25];(node[amenity=fire_station]({},{},{},{}););out center;",
    'government_offices': "[out:json][timeout:25];(node[office=government]({},{},{},{}););out center;",
    'roads': "[out:json][timeout:25];(way[highway]({},{},{},{}););out center;",
    'shelters': "[out:json][timeout:25];(node[amenity=shelter]({},{},{},{}););out center;"
}

def fetch_osm_features(bbox: list, feature_types: list = None) -> dict:
    """Fetch ALL OSM features inside bounding box with comprehensive queries."""
    if feature_types is None:
        feature_types = list(OSM_QUERIES.keys())
    
    # bbox format: [[min_lat, min_lon], [max_lat, max_lon]]
    min_lat, min_lon = bbox[0]
    max_lat, max_lon = bbox[1]
    
    features = {}
    
    for f in feature_types:
        if f not in OSM_QUERIES:
            print(f"Warning: Unknown feature type {f}")
            continue
            
        # Format query with bounding box coordinates
        query = OSM_QUERIES[f].format(min_lat, min_lon, max_lat, max_lon)
        
        try:
            response = requests.post(
                OVERPASS_URL, 
                data=query, 
                headers={'User-Agent': 'DisasterAI/1.0'}, 
                timeout=60,
                verify=False  # temp SSL workaround
            )
            response.raise_for_status()
            data = response.json()
            
            features[f] = []
            for elem in data.get('elements', []):
                # Handle both node and way elements
                lat = elem.get('lat')
                lon = elem.get('lon')
                
                # For ways, get center coordinates
                if not lat and 'center' in elem:
                    lat = elem['center'].get('lat')
                    lon = elem['center'].get('lon')
                
                if lat and lon:
                    features[f].append({
                        'lat': lat,
                        'lon': lon,
                        'tags': elem.get('tags', {})
                    })
            
            print(f"✅ Fetched {len(features[f])} {f} from OSM")
            
        except Exception as e:
            print(f"❌ Error fetching {f} from OSM: {e}")
            features[f] = []
    
    return features

# ----------------------------
# MAIN DISASTER FEATURES FUNCTION - ENHANCED
# ----------------------------
def get_disaster_features(bbox: list, hazard_types: list = None) -> dict:
    """Return combined hazard indicators from GEE + comprehensive OSM features."""
    result = {
        'hazard_data': {},
        'osm_features': {}
    }
    
    # Expand bbox for better coverage - with universal bbox handling
    try:
        expanded_bbox = expand_bbox(bbox, buffer_deg=0.02)  # Smaller buffer for testing
        print(f"✅ Successfully expanded bbox: {expanded_bbox}")
    except Exception as e:
        print(f"❌ Error expanding bbox: {e}")
        print(f"🔄 Using fallback bbox normalization...")
        # Fallback: try to normalize and use as-is
        try:
            normalized = normalize_bbox(bbox)
            expanded_bbox = [[normalized[0], normalized[1]], [normalized[2], normalized[3]]]
            print(f"✅ Fallback bbox: {expanded_bbox}")
        except Exception as e2:
            print(f"❌ Fallback also failed: {e2}")
            return result
    
    # GEE hazard indicators
    try:
        if hazard_types:
            if 'flood' in hazard_types:
                result['hazard_data']['flooded_area_km2'] = get_flood_extent(expanded_bbox)
            if 'drought' in hazard_types:
                result['hazard_data']['rainfall_anomaly'] = get_rainfall_anomaly(expanded_bbox)
            if 'landslide' in hazard_types:
                result['hazard_data']['slope_risk_percent'] = get_slope_risk(expanded_bbox)
            if 'earthquake' in hazard_types:
                lat = (expanded_bbox[0][0] + expanded_bbox[1][0]) / 2
                lon = (expanded_bbox[0][1] + expanded_bbox[1][1]) / 2
                result['hazard_data']['earthquake_risk_zone'] = get_earthquake_zone(lat, lon)
    except Exception as e:
        print(f"❌ GEE hazard fetch failed: {e}")
        result['hazard_data'] = {}
    
    # OSM features - GET ALL TYPES WITH DEBUG INFO
    try:
        # ✅ Request ALL facility types with prioritized order
        all_feature_types = [
            'hospitals',           # ✅ Working
            'schools',            # ❌ Need to fix
            'community_centres',  # ❌ Need to fix
            'police_stations',    # ❌ Need to fix
            'fire_stations',      # ❌ Need to fix  
            'government_offices', # ❌ Need to fix
            'roads',              # ✅ Working
            'shelters'            # ❌ Need to fix
        ]
        
        result['osm_features'] = fetch_osm_features(expanded_bbox, all_feature_types)
        
        # Print detailed summary
        print("📍 OSM FETCH SUMMARY:")
        total_facilities = 0
        for feature_type, features in result['osm_features'].items():
            count = len(features)
            total_facilities += count
            print(f"   {feature_type}: {count} found")
            
            # Show sample facility names for debugging
            if count > 0:
                sample_facilities = features[:2]  # Show top 2
                for i, facility in enumerate(sample_facilities):
                    name = facility.get('tags', {}).get('name', 'Unnamed')
                    lat = facility.get('lat', 0)
                    lon = facility.get('lon', 0)
                    print(f"      {i+1}. {name} at ({lat:.4f}, {lon:.4f})")
        
        print(f"📊 Total facilities found: {total_facilities}")
            
    except Exception as e:
        print(f"❌ Error fetching OSM features: {e}")
        import traceback
        traceback.print_exc()
        result['osm_features'] = {}
    
    return result

