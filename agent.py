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
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

        # Step A: Find the city coordinates
        geo_url = "https://geocoding-api.open-meteo.com/v1/search"
        geo_params = {"name": location, "count": 1, "language": "en", "format": "json"}
        
        geo_response = requests.get(geo_url, params=geo_params, headers=headers, timeout=10)
        
        if geo_response.status_code != 200:
            return f"Error: Geocoding server returned status code {geo_response.status_code}."

        geo_data = geo_response.json()
        if not geo_data.get("results"):
            return f"Error: Could not find coordinates for location '{location}'."
            
        loc_data = geo_data["results"][0]
        lat = loc_data["latitude"]
        lon = loc_data["longitude"]
        city_name = loc_data["name"]
        country = loc_data.get("country", "")

        # Step B: Get the live forecast using retrieved coordinates
        weather_url = "https://api.open-meteo.com/v1/forecast"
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
        temp = current["temperature_2m"]
        humidity = current["relative_humidity_2m"]
        
        return f"Current weather in {city_name}, {country}: Temperature is {temp}°C, Humidity is {humidity}%."
    
    except requests.exceptions.JSONDecodeError:
        return "Failed to parse API data. The server sent an invalid format instead of JSON."
    except Exception as e:
        return f"Failed to fetch live weather data due to an unexpected error: {str(e)}"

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
# 3. INTERACTIVE CHAT ENGINE
# ==========================================
def start_interactive_chat():
    print("==================================================")
    print("?? Agent Chat Interface Initialized!")
    print("?? Type your question below.")
    print("?? Type 'exit', 'quit', or 'goodbye' to stop the chat.")
    print("==================================================")
    
    # Initialize the ongoing dialog structure (Short-term context preservation)
    messages = [
        {
            "role": "system", 
            "content": "You are an autonomous conversational weather agent. Use the get_live_weather tool to look up real-time information when asked. Maintain context of past messages."
        }
    ]

    while True:
        # Prompt the user for real-time text terminal input
        user_input = input("\nYou: ").strip()
        
        # Check termination triggers
        if user_input.lower() in ["exit", "quit", "goodbye"]:
            print("?? Agent: Goodbye! Have a wonderful day!")
            break
            
        if not user_input:
            continue
            
        # Record the user input inside short-term memory array
        messages.append({"role": "user", "content": user_input})

        # Process the reasoning pipeline with Azure OpenAI
        response = client.chat.completions.create(
            model=DEPLOYMENT,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        response_message = response.choices[0].message
        tool_calls = response_message.tool_calls

        # Handle Action Execution Loop
        if tool_calls:
            # Append agent tool intent into memory
            messages.append(response_message)
            
            for tool_call in tool_calls:
                function_name = tool_call.function.name
                function_args = json.loads(tool_call.function.arguments)
                
                if function_name == "get_live_weather":
                    print("?? Agent Reasoning: 'I need to check the live API data for this location.'")
                    print(f"??? Agent Action: Calling API via function with args: {function_args}")
                    
                    # Fire API request
                    tool_output = get_live_weather(location=function_args.get("location"))
                    print(f"??? API Tool Observation: {tool_output}")
                    
                    # Feed execution trace history back into short-term array
                    messages.append({
                        "tool_call_id": tool_call.id,
                        "role": "tool",
                        "name": function_name,
                        "content": tool_output,
                    })
            
            # Final output mapping synthesis
            final_response = client.chat.completions.create(
                model=DEPLOYMENT,
                messages=messages,
            )
            final_text = final_response.choices[0].message.content
            print(f"\n?? Agent: {final_text}")
            
            # Save final response context
            messages.append({"role": "assistant", "content": final_text})
        else:
            # Handle Direct conversational answer mapping
            final_text = response_message.content
            print(f"\n?? Agent: {final_text}")
            
            # Save context
            messages.append({"role": "assistant", "content": final_text})


# ==========================================
# 4. EXECUTION ENTRANCE
# ==========================================
if __name__ == "__main__":
    start_interactive_chat()