import sys
import os
from google import genai
from google.genai import types
from dotenv import load_dotenv
from config import GEMINI_API_KEY

from prompts import system_prompt
from call_function import available_functions, call_function


def main():
    load_dotenv()

    verbose = "--verbose" in sys.argv
    args = []
    for arg in sys.argv[1:]:
        if not arg.startswith("--"):
            args.append(arg)

    if not args:
        print("AI Code Assistant")
        print('\nUsage: python main.py "your prompt here" [--verbose]')
        print('Example: python main.py "How do I fix the calculator?"')
        sys.exit(1)

    

    client = genai.Client(api_key=GEMINI_API_KEY)

    user_prompt = " ".join(args)

    if verbose:
        print(f"User prompt: {user_prompt}\n")

    messages = [
        types.Content(role="user", parts=[types.Part(text=user_prompt)]),
    ]
    print("client", client)
    print("messages", messages)
    print("verbose", verbose)
   

    generate_content(client, messages, verbose)


def generate_content(client, messages, verbose):
    MAX_ITERATIONS = 5

    for i in range(MAX_ITERATIONS):
        if verbose:
            print(f"\n=== Iteration {i+1}/{MAX_ITERATIONS} ===")
            print(f"Sending {len(messages)} messages to model...")

        # 1️⃣ Call Gemini model with all messages so far
        response = client.models.generate_content(
            model="gemini-2.0-flash-001",
            contents=messages,
            config=types.GenerateContentConfig(
                tools=[available_functions],
                system_instruction=system_prompt
            ),
        )

        # 2️⃣ Debug info (token usage etc.)
        if verbose and hasattr(response, "usage_metadata"):
            print("Prompt tokens:", response.usage_metadata.prompt_token_count)
            print("Response tokens:", response.usage_metadata.candidates_token_count)

        # 3️⃣ Add model’s content to conversation history
        if hasattr(response, "candidates") and response.candidates:
            for c in response.candidates:
                if c.content:
                    messages.append(c.content)

        # 4️⃣ Check if the model wants to call a function/tool
        if not getattr(response, "function_calls", None):
            # No function call — final output
            if response.text:
                print("\n✅ Final Answer:\n")
                print(response.text)
                return response.text
            else:
                print("\n⚠️ No function call and no text response. Exiting.")
                return None

        # 5️⃣ Process each function call returned by the model
        for function_call_part in response.function_calls:
            if verbose:
                print(f"\nFunction call detected: {function_call_part.name}")

            try:
                # Call the appropriate function
                function_call_result = call_function(function_call_part, verbose)

                # Extract the function response
                if (
                    not function_call_result.parts
                    or not function_call_result.parts[0].function_response
                ):
                    raise Exception("Empty function call result")

                if verbose:
                    print(f"-> Function response: {function_call_result.parts[0].function_response.response}")

                # 6️⃣ Append the tool’s response to messages
                messages.append(
                    types.Content(
                        role="user",
                        parts=[function_call_result.parts[0]]
                    )
                )

            except Exception as e:
                print(f"⚠️ Error running function {function_call_part.name}: {e}")
                messages.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=f"Error executing {function_call_part.name}: {e}")]
                    )
                )

        # Loop continues to next iteration for follow-up LLM reasoning
        # (e.g., LLM sees the result and decides the next step)

    # 7️⃣ If max iterations reached
    print("⚠️ Max iterations reached without final response.")
    return None



if __name__ == "__main__":
    main()
