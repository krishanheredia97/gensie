import os
import json
import re
from typing import Any, Dict, List
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
from gensie.agent import GenSIEAgent
from gensie.task import Task


class SelfCorrectingAgent(GenSIEAgent):
    """
    Agent with self-correction capability that retries on invalid JSON.
    Compatible with Ollama and other OpenAI-compatible endpoints that don't support json_schema.
    """

    def __init__(self, max_retries: int = 3):
        # Try to load from .env file if python-dotenv is available
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass

        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY", "ollama")

        print(f"[SelfCorrectingAgent] Using base_url: {base_url}")
        print(f"[SelfCorrectingAgent] Using api_key: {api_key[:10]}...")

        self.client = OpenAI(
            base_url=base_url,
            api_key=api_key,
        )
        self.max_retries = max_retries

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Execute extraction with self-correction on JSON parse errors.
        """
        # Build prompt with explicit schema instruction
        schema_json = json.dumps(task.target_schema, indent=2)
        prompt = (
            f"{task.instruction}\n\n"
            f"You must extract information from the text and return it as a JSON object "
            f"that strictly follows this schema:\n```json\n{schema_json}\n```\n\n"
            f"Text to analyze:\n{task.input_text}\n\n"
            f"Return ONLY the JSON object, nothing else. "
            f"If a field's information is not in the text, use null."
        )

        messages: List[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": "You are a precise information extraction agent. "
                "You extract structured data from text and return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ]

        content = ""

        for attempt in range(self.max_retries):
            try:
                # Call the model WITHOUT json_schema (for Ollama compatibility)
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.1,  # Low temperature for more deterministic output
                )

                content = response.choices[0].message.content or ""

                # Extract JSON from the response (handle markdown code blocks)
                json_str = self._extract_json(content)

                # Try to parse the JSON
                result = json.loads(json_str)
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
                            f"Please provide a corrected response that is valid JSON. "
                            f"Return ONLY the JSON object, with no additional text.",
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

    def _extract_json(self, text: str) -> str:
        """
        Extract JSON from text, handling markdown code blocks.
        """
        # Try to find JSON in markdown code blocks
        patterns = [
            r"```json\s*(.*?)\s*```",  # ```json ... ```
            r"```\s*(.*?)\s*```",  # ``` ... ```
            r"(\{.*\})",  # Raw JSON object
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            if matches:
                return matches[-1].strip()

        # If no pattern matched, return the original text
        return text.strip()
