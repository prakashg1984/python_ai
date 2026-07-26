import os
import requests
import json
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import AzureChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# Load credentials from .env
load_dotenv()

# Initialize the Azure OpenAI LLM wrapper natively
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_version="2024-05-01-preview",
    temperature=0.0
)

# ==========================================
# 1. DEFINE TOOLS USING THE @tool DECORATOR
# ==========================================

@tool
def get_live_weather(location: str) -> str:
    """Fetches the current live weather conditions for today for any city or location."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

        # Step A: Find the city coordinates using Nominatim
        geo_url = "https://openstreetmap.org"
        geo_params = {"q": location, "format": "json", "limit": 1}
        geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10)
        
        if geo_response.status_code != 200 or not geo_response.json():
            # Fallback to Open-Meteo Geocoding
            geo_url = "https://open-meteo.com"
            geo_params = {"name": location, "count": 1, "language": "en", "format": "json"}
            geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10)
            geo_data = geo_response.json()
            if not geo_data.get("results"):
                return f"Error: Could not find coordinates for location '{location}'."
            loc_data = geo_data["results"]
            lat, lon = loc_data["latitude"], loc_data["longitude"]
            city_name = loc_data["name"]
        else:
            loc_data = geo_response.json()[0]
            lat, lon = float(loc_data["lat"]), float(loc_data["lon"])
            city_name = loc_data.get("display_name", location).split(",")[0]

        # Step B: Get the live forecast data
        weather_url = "https://open-meteo.com"
        weather_params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,relative_humidity_2m",
            "wind_speed_unit": "ms"
        }
        weather_response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)
        
        if weather_response.status_code != 200:
            return f"Error: Weather service returned status code {weather_response.status_code}."

        weather_data = weather_response.json()
        current = weather_data["current"]
        return f"Current weather in {city_name}: Temperature is {current['temperature_2m']}°C, Humidity is {current['relative_humidity_2m']}%."
    except Exception as e:
        return f"Failed to fetch live weather data: {str(e)}"


@tool
def get_any_date_weather(location: str, date_str: str) -> str:
    """Fetches weather metrics for any specific date (formatted as YYYY-MM-DD) via historical archive or forecast endpoints."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
        
        # Step A: Resolve Coordinates using Geocoding API
        geo_url = "https://open-meteo.com"
        geo_params = {"name": location, "count": 1, "language": "en", "format": "json"}
        geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10).json()
        
        if not geo_response.get("results"):
            return f"Error: Could not resolve coordinates for '{location}'."
        
        loc_data = geo_response["results"][0]
        lat, lon = loc_data["latitude"], loc_data["longitude"]
        city_name, country = loc_data["name"], loc_data.get("country", "")

        # Step B: Query the Historical Archive Endpoint
        weather_url = "https://open-meteo.com"
        weather_params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": date_str,
            "end_date": date_str,
            "daily": "temperature_2m_max,temperature_2m_min"
        }
        response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)
        
        # Fallback to Forecast endpoint if date is in the future or not in the archive
        if response.status_code != 200 or "daily" not in response.json():
            weather_url = "https://open-meteo.com"
            weather_params = {
                "latitude": lat, "longitude": lon, 
                "start_date": date_str, "end_date": date_str,
                "daily": "temperature_2m_max,temperature_2m_min"
            }
            response = requests.get(weather_url, params=weather_params, headers=headers, timeout=10)

        data = response.json()
        if "daily" not in data or not data["daily"].get("temperature_2m_max"):
            return f"Error: Date '{date_str}' is outside the valid range of weather records."

        daily = data["daily"]
        max_temp = daily["temperature_2m_max"][0]
        min_temp = daily["temperature_2m_min"][0]
        return f"Weather in {city_name}, {country} on {date_str}: Max Temperature: {max_temp}°C, Min Temperature: {min_temp}°C."
    except Exception as e:
        return f"Failed to fetch weather data for {date_str}: {str(e)}"


@tool
def google_search(query: str) -> str:
    """Executes a live query against Google Custom Search API to find facts, news, and general web information."""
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


@tool
def calculate_expression(expression: str) -> str:
    """Evaluates basic mathematical expressions. Use this for math questions."""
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
# 2. CONSOLIDATED LANGCHAIN TOOL REGISTRY
# ==========================================
tools = [get_live_weather, get_any_date_weather, google_search, calculate_expression]


# ==========================================
# 3. CONSTRUCT THE PROMPT TEMPLATE
# ==========================================
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an advanced 4-tool autonomous agent. Autonomously choose the tool that fits perfectly. For weather requests specifying a precise date or year, use get_any_date_weather. For real-time updates, news, or broad facts, use google_search."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("user", "{input}"),
    MessagesPlaceholder(variable_name="agent_scratchpad"),
])


# ==========================================
# 4. BUILD THE AGENT RUNTIME EXECUTION LOOP
# ==========================================
agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(
    agent=agent, 
    tools=tools, 
    verbose=False,  
    handle_tool_errors=True
)


# ==========================================
# 5. INTERACTIVE CHAT INTERFACE
# ==========================================
def start_langchain_chat():
    print("==================================================")
    print("?? 4-Tool LangChain Agent Framework Initialized!")
    print("?? Type 'exit', 'quit', or 'goodbye' to stop.")
    print("==================================================")
    
    chat_history = []

    while True:
        user_input = input("\nYou: ").strip()
        
        if user_input.lower() in ["exit", "quit", "goodbye"]:
            print("?? Agent: Goodbye!")
            break
            
        if not user_input:
            continue
            
        try:
            # Fire execution using invoke()
            response = agent_executor.invoke({
                "input": user_input,
                "chat_history": chat_history
            })
            
            final_answer = response["output"]
            print(f"\n?? Agent: {final_answer}")
            
            # Save history safely to chat_history array
            chat_history.append(("user", user_input))
            chat_history.append(("assistant", final_answer))
            
        except Exception as e:
            print(f"\n? Error processing step: {str(e)}")



# ==========================================
# 5. EXECUTION ENTRANCE
# ==========================================
if __name__ == "__main__":
    start_langchain_chat()
