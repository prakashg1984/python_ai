import os
import json
import requests
from openai import AzureOpenAI
from dotenv import load_dotenv

# Load credentials from your .env file
load_dotenv()

# Initialize Azure OpenAI Client
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),  
    api_version="2024-05-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")


# ==========================================
# 1. DEFINE ALL TOOL FUNCTIONS
# ==========================================

def get_live_weather(location: str) -> str:
    """Fetches real-time weather from Open-Meteo API using geolocation."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        geo_url = "https://open-meteo.com"
        geo_params = {"name": location, "count": 1, "language": "en", "format": "json"}
        geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10)
        
        if geo_response.status_code != 200:
            return f"Error: Geocoding server returned status code {geo_response.status_code}."

        geo_data = geo_response.json()
        if not geo_data.get("results"):
            return f"Error: Could not find coordinates for location '{location}'."
            
        loc_data = geo_data["results"][0]
        lat, lon = loc_data["latitude"], loc_data["longitude"]
        city_name, country = loc_data["name"], loc_data.get("country", "")

        weather_url = "https://open-meteo.com"
        weather_params = {"latitude": lat, "longitude": lon, "current": "temperature_2m,relative_humidity_2m"}
        weather_response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)
        
        weather_data = weather_response.json()
        current = weather_data["current"]
        return f"Current weather in {city_name}, {country}: Temperature is {current['temperature_2m']}°C, Humidity is {current['relative_humidity_2m']}%."
    except Exception as e:
        return f"Failed to fetch live weather data: {str(e)}"


def get_any_date_weather(location: str, date_str: str) -> str:
    """Fetches weather metrics for any specific date (YYYY-MM-DD) via historical or forecast endpoints."""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        geo_url = "https://open-meteo.com"
        geo_params = {"name": location, "count": 1, "language": "en", "format": "json"}
        geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10).json()
        
        if not geo_response.get("results"):
            return f"Error: Could not resolve coordinates for '{location}'."
        
        loc_data = geo_response["results"][0]
        lat, lon = loc_data["latitude"], loc_data["longitude"]
        city_name, country = loc_data["name"], loc_data.get("country", "")

        weather_url = "https://open-meteo.com"
        weather_params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": date_str,
            "end_date": date_str,
            "daily": "temperature_2m_max,temperature_2m_min"
        }
        
        response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)
        
        if response.status_code != 200 or "daily" not in response.json():
            weather_url = "https://open-meteo.com"
            weather_params = {
                "latitude": lat, "longitude": lon, 
                "start_date": date_str, "end_date": date_str,
                "daily": "temperature_2m_max,temperature_2m_min"
            }
            response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)

        data = response.json()
        if "daily" not in data:
            return f"Error: Date '{date_str}' is outside the valid range of weather records."

        daily = data["daily"]
        max_temp = daily["temperature_2m_max"][0]
        min_temp = daily["temperature_2m_min"][0]
        return f"Weather in {city_name}, {country} on {date_str}: Max Temperature: {max_temp}°C, Min Temperature: {min_temp}°C."
    except Exception as e:
        return f"Failed to fetch weather data for {date_str}: {str(e)}"


def google_search(query: str) -> str:
    """Executes a live query against Google Custom Search API."""
    api_key = os.getenv("GOOGLE_API_KEY")
    cse_id = os.getenv("GOOGLE_CSE_ID")
    
    if not api_key or not cse_id:
        return "Error: Google Search tool cannot run because GOOGLE_API_KEY or GOOGLE_CSE_ID is missing from .env."
        
    try:
        url = "https://googleapis.com"
        params = {"key": api_key, "cx": cse_id, "q": query, "num": 3}
        response = requests.get(url, params=params, timeout=10)
        
        if response.status_code != 200:
            return f"Google Search API returned error code {response.status_code}."
            
        data = response.json()
        search_items = data.get("items", [])
        
        if not search_items:
            return f"Google search for '{query}' returned zero matching results."
            
        summary_results = []
        for index, item in enumerate(search_items, 1):
            summary_results.append(f"[{index}] {item['title']}\nSnippet: {item['snippet']}\nLink: {item['link']}")
            
        return "\n\n".join(summary_results)
    except Exception as e:
        return f"Failed to perform Google Search due to an unexpected error: {str(e)}"


def calculate_expression(expression: str) -> str:
    """Safely parses and evaluates basic mathematical expressions."""
    try:
        allowed_chars = "0123456789+-*/(). "
        clean_expression = "".join([c for c in expression if c in allowed_chars])
        if not clean_expression:
            return "Error: Expression contains invalid syntax."
        result = eval(clean_expression, {"__builtins__": None}, {})
        return f"Calculation Result: {expression} = {result}"
    except Exception as e:
        return f"Error evaluating expression: {str(e)}"


# ==========================================
# 2. DECLARE ALL TOOLS TO THE LLM
# ==========================================
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_live_weather",
            "description": "Fetches the current live weather conditions for today.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The city or location name."}
                },
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_any_date_weather",
            "description": "Fetches weather information for a specific location on a specific date (past historical records or future forecasts). Use this when the user specifies a year, month, or exact day.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "The city or location name."},
                    "date_str": {"type": "string", "description": "The date formatted strictly as YYYY-MM-DD (e.g., '2023-08-15')."}
                },
                "required": ["location", "date_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "google_search",
            "description": "Searches Google for general web information, real-time news, facts, current events, or general knowledge questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "The clean Google search string."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_expression",
            "description": "Evaluates math expressions. Use this for math questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "The equation to evaluate."}
                },
                "required": ["expression"],
            },
        },
    }
]


# ==========================================
# 3. INTERACTIVE CHAT ENGINE WITH ROUTING
# ==========================================
def start_interactive_chat():
    print("==================================================")
    print("?? 4-Tool Advanced Agent Framework Initialized!")
    print("?? Tools: Live Weather, Any-Date Weather, Google Search, Calculator")
    print("?? Type 'exit', 'quit', or 'goodbye' to stop.")
    print("==================================================")
    
    messages = [
        {
            "role": "system", 
            "content": "You are a multi-tool autonomous agent. Explicitly select the single best tool for the user prompt. For weather with an explicit date, use get_any_date_weather. For general web searches or facts, use google_search."
        }
    ]

    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ["exit", "quit", "goodbye"]:
            print("?? Agent: Goodbye!")
            break
            
        if not user_input:
            continue
            
        messages.append({"role": "user", "content": user_input})

        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # Step 2: Handle Tool Invocations dynamically (Action)
        if tool_calls:
            messages.append(response_message)
            
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                print(f"?? Agent Reasoning: 'Selecting tool: {function_name}'")
                
                # Execution Router Matrix
                if function_name == "get_live_weather":
                    tool_output = get_live_weather(location=function_args.get("location"))
                elif function_name == "get_any_date_weather":
                    tool_output = get_any_date_weather(
                        location=function_args.get("location"), 
                        date_str=function_args.get("date_str")
                    )
                elif function_name == "google_search":
                    tool_output = google_search(query=function_args.get("query"))
                elif function_name == "calculate_expression":
                    tool_output = calculate_expression(expression=function_args.get("expression"))
                else:
                    tool_output = "Error: Invalid tool request path."
                
                print(f"??? Agent Action: Executing with parameters: {function_args}")
                print(f"??? Tool Observation: {tool_output}")
                
                # Append execution history back into short-term array
                messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_output,
                })
            
            # Step 3: Synthesis final context answer back to user
            final_response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=messages,
            )
            final_text = final_response.choices[0].message.content
            print(f"\n?? Agent: {final_text}")
            messages.append({"role": "assistant", "content": final_text})
            
        else:
            # Handle standard conversational knowledge directly
            final_text = response_message.content
            print(f"\n?? Agent: {final_text}")
            messages.append({"role": "assistant", "content": final_text})


# ==========================================
# 4. EXECUTION ENTRANCE
# ==========================================
if __name__ == "__main__":
    start_interactive_chat()
