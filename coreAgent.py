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
# 1. DEFINE THE LIVE API TOOL FUNCTION
# ==========================================
def get_live_weather(location: str) -> str:
    """Fetches real-time weather from Open-Meteo API using geolocation."""
    try:
        # Step A: Convert location string to latitude/longitude coordinates
        geo_url = f"https://open-meteo.com{location}&count=1&language=en&format=json"
        geo_response = requests.get(geo_url, timeout=10).json()
        
        if not geo_response.get("results"):
            return f"Error: Could not find coordinates for location '{location}'."
            
        loc_data = geo_response["results"][0]
        lat = loc_data["latitude"]
        lon = loc_data["longitude"]
        city_name = loc_data["name"]
        country = loc_data.get("country", "")

        # Step B: Fetch weather using the coordinates
        weather_url = f"https://open-meteo.com{lat}&longitude={lon}&current=temperature_2m,relative_humidity_2m&wind_speed_unit=ms"
        weather_data = requests.get(weather_url, timeout=10).json()
        
        current = weather_data["current"]
        temp = current["temperature_2m"]
        humidity = current["relative_humidity_2m"]
        
        return f"Current weather in {city_name}, {country}: Temperature is {temp}°C, Humidity is {humidity}%."
    
    except Exception as e:
        return f"Failed to fetch live weather data due to network error: {str(e)}"


# ==========================================
# 2. DECLARE THE TOOL METADATA TO THE LLM
# ==========================================
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_live_weather",
            "description": "Fetches the current live weather conditions for any city or location globally.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city name, state, or country (e.g., 'Tokyo', 'Paris, France').",
                    }
                },
                "required": ["location"],
            },
        },
    }
]


# ==========================================
# 3. CORE AGENT LOOP
# ==========================================
def run_live_agent(user_prompt: str):
    print(f"\n?? User Prompt: '{user_prompt}'")
    
    messages = [
        {
            "role": "system", 
            "content": "You are an autonomous weather agent. Use the get_live_weather tool to look up real-time information when asked about weather or current conditions."
        },
        {"role": "user", "content": user_prompt}
    ]

    # Ask Azure OpenAI for the next step (Reasoning)
    response = client.chat.completions.create(
        model=DEPLOYMENT,
        messages=messages,
        tools=tools,
        tool_choice="auto"
    )
    
    response_message = response.choices.message
    tool_calls = response_message.tool_calls

    # Check if the agent requested tool execution (Action)
    if tool_calls:
        messages.append(response_message)
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            
            if function_name == "get_live_weather":
                print("?? Agent Reasoning: 'I need to check the live API data for this location.'")
                print(f"??? Agent Action: Calling API via function with args: {function_args}")
                
                # Execute the live API function (Observation)
                tool_output = get_live_weather(location=function_args.get("location"))
                print(f"??? API Tool Observation: {tool_output}")
                
                # Feed the real data back into short-term memory
                messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_output,
                })
        
        # Get final response synthesising the API data
        final_response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
        )
        print(f"? Final Answer:\n{final_response.choices.message.content}\n")
    else:
        print("?? Agent Reasoning: 'I can answer this directly without calling tools.'")
        print(f"? Final Answer:\n{response_message.content}\n")


# ==========================================
# 4. EXECUTION ENTRANCE
# ==========================================
if __name__ == "__main__":
    # Test case 1: This prompt forces the agent to dynamically use the weather API tool
    run_live_agent("Should I wear a jacket in Tokyo right now?")
    
    # Test case 2: This prompt answers directly without calling the weather tool
    run_live_agent("Why does hot air rise?")
