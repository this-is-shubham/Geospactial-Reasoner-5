# schemas.py - COMPLETE UPDATE
from pydantic import BaseModel
from typing import List, Optional, Tuple, Dict, Any

class InterpretationRequest(BaseModel):
    user_text: str

class OSMFacility(BaseModel):
    lat: float
    lon: float
    name: str
    facility_type: str
    distance_km: Optional[float] = None

class EvacuationPlan(BaseModel):
    immediate_actions: List[str]
    nearest_hospitals: List[OSMFacility]
    nearest_shelters: List[OSMFacility] 
    evacuation_routes: List[str]
    safe_zones: List[Dict[str, Any]]
    resource_centers: List[OSMFacility]

class MapLayer(BaseModel):
    layer_id: str
    layer_name: str
    layer_type: str
    data: Dict[str, Any]
    style: Dict[str, Any]

class GeneratedMap(BaseModel):
    map_id: str
    map_title: str
    description: str
    center_lat: float
    center_lon: float
    zoom_level: int
    layers: List[MapLayer]
    legend: Dict[str, Any]

class DisasterFeatures(BaseModel):
    hazard_data: Dict[str, Any] = {}
    osm_features: Dict[str, Any] = {}

class InterpretationResponse(BaseModel):
    # Basic info (same as before)
    disaster_type: str
    location_text: str
    pincode: str = ""
    time_horizon: str = "now"
    severity_hint: str = ""
    notes: str = ""
    confidence: float = 0.7
    
    # Geospatial data (same as before)
    lat: Optional[float] = None
    lon: Optional[float] = None
    bounding_box: Optional[List[Tuple[float, float]]] = None
    features_to_fetch: List[str] = []
    disaster_features: Optional[Dict[str, Any]] = None
    
    # NEW: Enhanced features
    evacuation_plan: Optional[EvacuationPlan] = None
    generated_maps: List[GeneratedMap] = []
    gis_analysis_summary: str = ""
