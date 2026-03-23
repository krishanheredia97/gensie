import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent
from gensie.task import Task


class SelfCorrectingAgent(GenSIEAgent):
    """
    Agent with self-correction capability that retries on invalid JSON.
    If the model returns invalid JSON, it feeds the error back and asks for a fix.
    """

    def __init__(self, max_retries: int = 3):
        self.client = OpenAI(
            base_url=os.getenv("OPENAI_BASE_URL"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-dummy"),
        )
        self.max_retries = max_retries

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Execute extraction with self-correction on JSON parse errors.
        """
        # Initial prompt
        messages = [
            {
                "role": "system",
                "content": "You are a precise information extraction agent. "
                "Extract structured data from the provided text according to the schema. "
                "Return only valid JSON that matches the schema exactly.",
            },
            {"role": "user", "content": task.get_input_prompt()},
        ]

        for attempt in range(self.max_retries):
            try:
                # Call the model with structured output
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": "extraction",
                            "schema": task.target_schema,
                            "strict": True,
                        },
                    },
                )

                content = response.choices[0].message.content

                # Try to parse the JSON
                result = json.loads(content)
                return result

            except json.JSONDecodeError as e:
                if attempt < self.max_retries - 1:
                    # Add the failed response to conversation history
                    messages.append({"role": "assistant", "content": content})
                    # Ask the model to fix the error
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your previous response was not valid JSON. "
                            f"Error: {str(e)}. "
                            f"Please provide a corrected response that is valid JSON.",
                        }
                    )
                else:
                    # All retries exhausted
                    return {
                        "error": f"Failed to parse JSON after {self.max_retries} attempts: {str(e)}"
                    }

            except Exception as e:
                # Handle other API errors
                if attempt < self.max_retries - 1:
                    continue
                return {
                    "error": f"API error after {self.max_retries} attempts: {str(e)}"
                }

        return {"error": "Unexpected error in retry loop"}
