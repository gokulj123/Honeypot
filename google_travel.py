"""Live weather (Open-Meteo), OpenStreetMap routing/places, and optional Google Maps integration."""

from __future__ import annotations

from urllib.parse import quote, urlencode
import requests

WMO_WEATHER_LABELS = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}


class WeatherService:
    """Key-free live airport weather lookup using Open-Meteo."""

    BASE_URL = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, timeout: int = 8):
        self.timeout = timeout

    def get_current_weather(self, latitude: float, longitude: float) -> dict:
        try:
            resp = requests.get(
                self.BASE_URL,
                params={
                    "latitude": latitude,
                    "longitude": longitude,
                    "current": "temperature_2m,precipitation,rain,weather_code,wind_speed_10m,visibility",
                    "timezone": "Asia/Kolkata",
                },
                timeout=self.timeout,
            )
            resp.raise_for_status()
            cur = resp.json().get("current", {})
            code = int(cur.get("weather_code", 0))
            precip = float(cur.get("precipitation", 0.0) or 0.0)
            wind = float(cur.get("wind_speed_10m", 0.0) or 0.0)
            visibility = cur.get("visibility")
            vis_km = float(visibility) / 1000.0 if visibility is not None else 10.0

            # Map real weather conditions to ML weather_severity (0=Clear, 1=Mild, 2=Moderate, 3=Severe)
            if code in (95, 96, 99, 65, 75, 82) or wind >= 45 or precip >= 10 or vis_km < 1.0:
                severity = 3
            elif code in (45, 48, 63, 73, 81) or wind >= 30 or precip >= 3 or vis_km < 3.0:
                severity = 2
            elif code in (2, 3, 51, 53, 55, 61, 71, 80) or wind >= 18 or precip > 0.2 or vis_km < 6.0:
                severity = 1
            else:
                severity = 0

            return {
                "status": "OK",
                "condition": WMO_WEATHER_LABELS.get(code, f"Weather code {code}"),
                "temperature_c": cur.get("temperature_2m"),
                "wind_kmh": round(wind, 1),
                "precipitation_mm": round(precip, 2),
                "visibility_km": round(vis_km, 1),
                "weather_severity": severity,
            }
        except Exception as exc:
            return {"status": "ERROR", "message": str(exc), "weather_severity": 1}


class GoogleTravelService:
    """Optional Google Maps Platform API wrapper (Geocoding, Directions, Places)."""

    GEOCODE_URL = "https://maps.googleapis.com/maps/api/geocode/json"
    DIRECTIONS_URL = "https://maps.googleapis.com/maps/api/directions/json"
    PLACES_URL = "https://maps.googleapis.com/maps/api/place/textsearch/json"

    def __init__(self, api_key: str | None = None, timeout: int = 12):
        self.api_key = (api_key or "").strip()
        self.timeout = timeout

    def configured(self) -> bool:
        return bool(self.api_key)

    def geocode(self, address: str) -> dict:
        if not self.configured():
            return {"status": "NO_KEY", "message": "Google Maps API key not configured."}
        try:
            response = requests.get(self.GEOCODE_URL, params={"address": address, "key": self.api_key}, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "OK" or not data.get("results"):
                return {"status": data.get("status", "UNKNOWN"), "message": data.get("error_message", "Location could not be found.")}
            result = data["results"][0]
            location = result["geometry"]["location"]
            return {
                "status": "OK",
                "formatted_address": result["formatted_address"],
                "latitude": location["lat"],
                "longitude": location["lng"],
            }
        except Exception as exc:
            return {"status": "ERROR", "message": str(exc)}

    def directions(self, origin: str, destination: str, mode: str = "driving", alternatives: bool = True) -> dict:
        if not self.configured():
            return {"status": "NO_KEY", "routes": [], "message": "Google Maps API key not configured."}
        params = {
            "origin": origin,
            "destination": destination,
            "mode": mode,
            "alternatives": "true" if alternatives else "false",
            "key": self.api_key,
        }
        if mode == "transit":
            params["departure_time"] = "now"

        try:
            response = requests.get(self.DIRECTIONS_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if data.get("status") != "OK":
                return {"status": data.get("status", "UNKNOWN"), "routes": [], "message": data.get("error_message", "No route found.")}

            routes = []
            for route in data.get("routes", []):
                leg = route["legs"][0]
                steps = []
                for step in leg.get("steps", []):
                    steps.append({
                        "instruction": step.get("html_instructions", "Continue"),
                        "distance": step.get("distance", {}).get("text", ""),
                        "distance_meters": step.get("distance", {}).get("value", 0),
                        "duration": step.get("duration", {}).get("text", ""),
                        "duration_seconds": step.get("duration", {}).get("value", 0),
                        "travel_mode": step.get("travel_mode", ""),
                        "vehicle": step.get("transit_details", {}).get("line", {}).get("name", ""),
                        "vehicle_type": step.get("transit_details", {}).get("line", {}).get("vehicle", {}).get("type", ""),
                    })
                routes.append({
                    "summary": route.get("summary", "Recommended route"),
                    "distance": leg.get("distance", {}).get("text", ""),
                    "distance_meters": leg.get("distance", {}).get("value", 0),
                    "duration": leg.get("duration", {}).get("text", ""),
                    "duration_seconds": leg.get("duration", {}).get("value", 0),
                    "duration_in_traffic": leg.get("duration_in_traffic", {}).get("text", ""),
                    "start_address": leg.get("start_address", origin),
                    "end_address": leg.get("end_address", destination),
                    "steps": steps,
                })
            return {"status": "OK", "routes": routes}
        except Exception as exc:
            return {"status": "ERROR", "routes": [], "message": str(exc)}

    def search_places(self, query: str, location: dict | None = None, radius: int = 10000) -> dict:
        if not self.configured():
            return {"status": "NO_KEY", "places": [], "message": "Google Maps API key not configured."}
        params = {"query": query, "key": self.api_key}
        if location and location.get("latitude") is not None:
            params["location"] = f"{location['latitude']},{location['longitude']}"
            params["radius"] = radius
        try:
            response = requests.get(self.PLACES_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if data.get("status") not in ("OK", "ZERO_RESULTS"):
                return {"status": data.get("status", "UNKNOWN"), "places": [], "message": data.get("error_message", "Places search failed.")}

            places = []
            for item in data.get("results", [])[:8]:
                place_location = item.get("geometry", {}).get("location", {})
                places.append({
                    "name": item.get("name", "Place"),
                    "address": item.get("formatted_address", ""),
                    "rating": item.get("rating"),
                    "types": item.get("types", [])[:4],
                    "place_id": item.get("place_id", ""),
                    "latitude": place_location.get("lat"),
                    "longitude": place_location.get("lng"),
                })
            return {"status": "OK", "places": places}
        except Exception as exc:
            return {"status": "ERROR", "places": [], "message": str(exc)}


class OpenRouteService:
    """Key-free geocoding (Nominatim), routing (OSRM), and nearby POIs (Overpass API)."""

    NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
    OSRM_URL = "https://router.project-osrm.org/route/v1"
    OVERPASS_URL = "https://overpass-api.de/api/interpreter"

    def __init__(self, timeout: int = 12):
        self.timeout = timeout
        self.headers = {"User-Agent": "FlightSense/2.0 educational-travel-project"}

    def geocode(self, address: str) -> dict:
        try:
            response = requests.get(
                self.NOMINATIM_URL,
                params={"q": address, "format": "json", "limit": 1, "countrycodes": "in"},
                headers=self.headers,
                timeout=self.timeout,
            )
            response.raise_for_status()
            results = response.json()
            if not results:
                return {"status": "NOT_FOUND", "message": "Location could not be found."}
            return {
                "status": "OK",
                "formatted_address": results[0]["display_name"],
                "latitude": float(results[0]["lat"]),
                "longitude": float(results[0]["lon"]),
            }
        except Exception as exc:
            return {"status": "ERROR", "message": str(exc)}

    def route(self, start: dict, end: dict, mode: str = "driving") -> dict:
        profile = "walking" if mode == "walking" else ("bike" if mode == "bicycling" else "driving")
        try:
            url = f"{self.OSRM_URL}/{profile}/{start['longitude']},{start['latitude']};{end['longitude']},{end['latitude']}"
            response = requests.get(url, params={"overview": "false", "steps": "true"}, headers=self.headers, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            if data.get("code") != "Ok" or not data.get("routes"):
                return {"status": "NOT_FOUND", "routes": [], "message": "No route returned."}
            route = data["routes"][0]
            seconds = int(route.get("duration", 0))
            meters = int(route.get("distance", 0))
            steps = []
            for leg in route.get("legs", []):
                for stp in leg.get("steps", [])[:15]:
                    maneuver = stp.get("maneuver", {})
                    name = stp.get("name") or "road"
                    inst = f"{maneuver.get('type', 'Continue').capitalize()} {maneuver.get('modifier', '')} onto {name}".strip()
                    steps.append({
                        "instruction": inst,
                        "distance": self.format_distance(stp.get("distance", 0)),
                        "duration": self.format_duration(stp.get("duration", 0)),
                    })
            return {
                "status": "OK",
                "routes": [{
                    "summary": "OpenStreetMap road route",
                    "distance_text": self.format_distance(meters),
                    "distance_meters": meters,
                    "duration_text": self.format_duration(seconds),
                    "duration_seconds": seconds,
                    "steps": steps,
                }],
            }
        except Exception as exc:
            return {"status": "ERROR", "routes": [], "message": str(exc)}

    def nearby_places(self, latitude: float, longitude: float, category: str = "hotel", radius_m: int = 5000, limit: int = 6) -> dict:
        """Fetch real nearby hotels or tourist attractions from OpenStreetMap Overpass API."""
        tag = '["tourism"="hotel"]' if category == "hotel" else '["tourism"~"attraction|museum|monument|viewpoint"]'
        query = f"[out:json][timeout:10];node{tag}(around:{radius_m},{latitude},{longitude});out {limit * 2};"
        try:
            resp = requests.post(self.OVERPASS_URL, data={"data": query}, headers=self.headers, timeout=self.timeout)
            resp.raise_for_status()
            elements = resp.json().get("elements", [])
            places = []
            seen = set()
            for el in elements:
                tags = el.get("tags", {})
                name = tags.get("name")
                if not name or name in seen:
                    continue
                seen.add(name)
                addr = ", ".join(filter(None, [tags.get("addr:street"), tags.get("addr:city")]))
                places.append({
                    "name": name,
                    "address": addr or f"{el.get('lat', ''):.4f}, {el.get('lon', ''):.4f}",
                    "rating": None,
                    "url": f"https://www.openstreetmap.org/?mlat={el.get('lat')}&mlon={el.get('lon')}#map=16/{el.get('lat')}/{el.get('lon')}",
                })
                if len(places) >= limit:
                    break
            return {"status": "OK", "places": places}
        except Exception as exc:
            return {"status": "ERROR", "places": [], "message": str(exc)}

    @staticmethod
    def format_distance(meters: float) -> str:
        if meters >= 1000:
            return f"{meters / 1000:.1f} km"
        return f"{meters:.0f} m"

    @staticmethod
    def format_duration(seconds: float) -> str:
        minutes = max(1, round(seconds / 60))
        if minutes >= 60:
            hours, remainder = divmod(minutes, 60)
            return f"{hours} hr {remainder} min" if remainder else f"{hours} hr"
        return f"{minutes} min"


def google_maps_route_url(origin: str, destination: str, mode: str = "driving") -> str:
    params = {"api": "1", "origin": origin, "destination": destination, "travelmode": mode}
    return "https://www.google.com/maps/dir/?" + urlencode(params)


def google_maps_embed_url(origin: str, destination: str | None = None, mode: str = "driving") -> str:
    if destination:
        params = urlencode({
            "saddr": origin,
            "daddr": destination,
            "directionsmode": mode,
            "output": "embed",
        })
        return "https://maps.google.com/maps?" + params
    return "https://www.google.com/maps?q=" + quote(origin) + "&output=embed"
