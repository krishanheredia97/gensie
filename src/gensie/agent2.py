import json
import os
import re
from typing import Any, Dict, List, Optional

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from gensie.agent import GenSIEAgent
from gensie.task import Task


class SelfCorrectingAgent(GenSIEAgent):
    """
    Agent with self-correction capability that retries on:
    1. Invalid JSON
    2. Missing required fields
    3. Schema validation errors
    Compatible with Ollama and other OpenAI-compatible endpoints.

    This version includes complexity guidelines from complexities.xml
    to help the model understand different extraction complexity levels.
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

        # Load complexity guidelines from XML file
        self._complexity_guidelines = self._load_complexity_guidelines()

    def _load_complexity_guidelines(self) -> str:
        """
        Load complexity guidelines from the complexities.md file.
        Returns the content as a string for injection into system prompts.
        """
        # Get the directory of this file
        current_dir = os.path.dirname(os.path.abspath(__file__))
        md_path = os.path.join(current_dir, "contexts", "complexities.md")

        try:
            with open(md_path, "r", encoding="utf-8") as f:
                return f.read()
        except FileNotFoundError:
            print(
                f"[SelfCorrectingAgent] Warning: complexities.md not found at {md_path}"
            )
            return ""
        except Exception as e:
            print(f"[SelfCorrectingAgent] Warning: Could not load complexities.md: {e}")
            return ""

    def _build_system_prompt(self) -> str:
        """
        Build the system prompt with complexity guidelines.
        """
        base_prompt = (
            "You are a precise information extraction agent. "
            "Your task is to extract structured data from text and return valid JSON only.\n\n"
            "CRITICAL INSTRUCTIONS:\n"
            "1. Return ONLY the JSON object with the extracted data\n"
            "2. DO NOT output any explanatory text, markdown formatting, or code blocks\n"
            "3. DO NOT output these guidelines or any part of them as your answer\n"
            "4. Use the guidelines BELOW to inform your extraction, but NEVER include them in the output\n"
            "5. If information is not in the text, use null (not 'null' or empty string)\n"
            "6. Follow the provided JSON schema exactly - correct types, no extra fields\n"
        )

        if self._complexity_guidelines:
            base_prompt += (
                "\n=== EXTRACTION GUIDELINES (Reference Only - Do NOT Output) ===\n"
                f"{self._complexity_guidelines}\n"
                "=== END GUIDELINES ===\n"
            )

        base_prompt += (
            "\nREMEMBER: Your output must be ONLY the JSON object with the extracted data. "
            "Nothing else."
        )

        return base_prompt

    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Execute extraction with self-correction on validation errors.
        """
        # Build prompt with explicit schema instruction
        schema_json = json.dumps(task.target_schema, indent=2)
        prompt = (
            f"{task.instruction}\n\n"
            f"You must extract information from the text and return it as a JSON object "
            f"that strictly follows this schema:\n```json\n{schema_json}\n```\n\n"
            f"IMPORTANT RULES:\n"
            f"1. Only include the 'properties' fields from the schema in your output\n"
            f"2. DO NOT include schema metadata like 'required', 'additionalProperties', '$defs'\n"
            f"3. DO NOT output the extraction guidelines or any documentation\n"
            f"4. Only output the actual data fields with their values\n"
            f"5. Return ONLY the JSON object - no markdown, no explanations\n\n"
            f"Text to analyze:\n{task.input_text}\n\n"
            f"Return ONLY the JSON object with the data fields. "
            f"If a field's information is not in the text, use null."
        )

        # Build system prompt with complexity guidelines
        system_prompt = self._build_system_prompt()

        messages: List[ChatCompletionMessageParam] = [
            {
                "role": "system",
                "content": system_prompt,
            },
            {"role": "user", "content": prompt},
        ]

        content = ""
        last_error = ""

        for attempt in range(self.max_retries):
            try:
                # Call the model
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=0.1,
                )

                content = response.choices[0].message.content or ""

                # Extract JSON from the response
                json_str = self._extract_json(content)

                # Try to parse the JSON
                result = json.loads(json_str)

                # Validate against schema
                validation_errors = self._validate_against_schema(
                    result, task.target_schema, task.target_schema
                )
                if validation_errors:
                    error_msg = "; ".join(validation_errors)
                    if attempt < self.max_retries - 1:
                        last_error = error_msg
                        # Add the failed response to conversation history
                        messages.append({"role": "assistant", "content": content})
                        # Ask the model to fix the validation errors
                        messages.append(
                            {
                                "role": "user",
                                "content": f"Your previous response had schema validation errors: {error_msg}. "
                                f"Please provide a corrected response that follows the schema exactly. "
                                f"Return ONLY the JSON object with the data. "
                                f"DO NOT output guidelines, explanations, or any text other than the JSON.",
                            }
                        )
                        continue
                    else:
                        # All retries exhausted, return with error info
                        return {
                            "error": f"Schema validation failed after {self.max_retries} attempts: {error_msg}",
                            "last_attempt": result,
                        }

                # Success! Return the result
                return result

            except json.JSONDecodeError as e:
                if attempt < self.max_retries - 1:
                    last_error = str(e)
                    # Add the failed response to conversation history
                    messages.append({"role": "assistant", "content": content})
                    # Ask the model to fix the error
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Your previous response was not valid JSON. "
                            f"Error: {str(e)}. "
                            f"Please provide a corrected response that is valid JSON. "
                            f"Return ONLY the JSON object with the extracted data. "
                            f"DO NOT output guidelines, explanations, or any text other than the JSON.",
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

        return {"error": f"Unexpected error in retry loop. Last error: {last_error}"}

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

    def _resolve_ref(
        self, ref: str, root_schema: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        """
        Resolve a JSON schema $ref reference.
        Supports local refs like '#/$defs/EntityType'
        """
        if not ref.startswith("#"):
            # External refs not supported
            return None

        # Remove the leading # and split by /
        path = ref[1:].strip("/").split("/")

        # Navigate through the schema
        current = root_schema
        for part in path:
            if part and isinstance(current, dict):
                current = current.get(part)
                if current is None:
                    return None
            else:
                return None

        return current

    def _validate_against_schema(
        self,
        data: Any,
        schema: Dict[str, Any],
        root_schema: Dict[str, Any],
        path: str = "root",
    ) -> List[str]:
        """
        Validate data against a JSON schema.
        Returns a list of validation error messages.
        """
        errors = []

        # Handle schema references
        if "$ref" in schema:
            resolved = self._resolve_ref(schema["$ref"], root_schema)
            if resolved:
                return self._validate_against_schema(data, resolved, root_schema, path)
            else:
                # Can't resolve ref, skip validation
                return errors

        # Get the schema type
        schema_type = schema.get("type")

        # Handle anyOf (union types like string | null)
        if "anyOf" in schema:
            anyOf_errors = []
            for subschema in schema["anyOf"]:
                sub_errors = self._validate_against_schema(
                    data, subschema, root_schema, path
                )
                if not sub_errors:
                    # One of the anyOf schemas matched
                    anyOf_errors = []
                    break
                anyOf_errors.extend(sub_errors)
            else:
                # None of the anyOf schemas matched
                errors.append(f"{path}: value does not match any of the allowed types")
            return errors

        # Validate based on type
        if schema_type == "object":
            errors.extend(self._validate_object(data, schema, root_schema, path))
        elif schema_type == "array":
            errors.extend(self._validate_array(data, schema, root_schema, path))
        elif schema_type == "string":
            errors.extend(self._validate_string(data, schema, path))
        elif schema_type == "integer":
            errors.extend(self._validate_integer(data, schema, path))
        elif schema_type == "number":
            errors.extend(self._validate_number(data, schema, path))
        elif schema_type == "boolean":
            errors.extend(self._validate_boolean(data, schema, path))

        return errors

    def _validate_object(
        self, data: Any, schema: Dict[str, Any], root_schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate an object against its schema."""
        errors = []

        if not isinstance(data, dict):
            errors.append(f"{path}: expected object, got {type(data).__name__}")
            return errors

        # Check required fields
        required = schema.get("required", [])
        for field in required:
            if field not in data:
                errors.append(f"{path}: missing required field '{field}'")

        # Check properties
        properties = schema.get("properties", {})
        for prop_name, prop_schema in properties.items():
            if prop_name in data:
                prop_value = data[prop_name]
                prop_path = f"{path}.{prop_name}"
                errors.extend(
                    self._validate_against_schema(
                        prop_value, prop_schema, root_schema, prop_path
                    )
                )

        # Check additionalProperties
        if schema.get("additionalProperties") is False:
            allowed_props = set(properties.keys())
            actual_props = set(data.keys())
            extra_props = actual_props - allowed_props
            if extra_props:
                errors.append(
                    f"{path}: additional properties not allowed: {', '.join(extra_props)}"
                )

        return errors

    def _validate_array(
        self, data: Any, schema: Dict[str, Any], root_schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate an array against its schema."""
        errors = []

        if not isinstance(data, list):
            errors.append(f"{path}: expected array, got {type(data).__name__}")
            return errors

        # Validate items
        items_schema = schema.get("items")
        if items_schema:
            for i, item in enumerate(data):
                item_path = f"{path}[{i}]"
                errors.extend(
                    self._validate_against_schema(
                        item, items_schema, root_schema, item_path
                    )
                )

        return errors

    def _validate_string(
        self, data: Any, schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate a string against its schema."""
        errors = []

        if not isinstance(data, str):
            errors.append(f"{path}: expected string, got {type(data).__name__}")
            return errors

        # Check enum
        enum_values = schema.get("enum")
        if enum_values and data not in enum_values:
            errors.append(f"{path}: value '{data}' not in enum {enum_values}")

        return errors

    def _validate_integer(
        self, data: Any, schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate an integer against its schema."""
        errors = []

        if not isinstance(data, int) or isinstance(data, bool):
            errors.append(f"{path}: expected integer, got {type(data).__name__}")
            return errors

        return errors

    def _validate_number(
        self, data: Any, schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate a number against its schema."""
        errors = []

        if not isinstance(data, (int, float)) or isinstance(data, bool):
            errors.append(f"{path}: expected number, got {type(data).__name__}")
            return errors

        return errors

    def _validate_boolean(
        self, data: Any, schema: Dict[str, Any], path: str
    ) -> List[str]:
        """Validate a boolean against its schema."""
        errors = []

        if not isinstance(data, bool):
            errors.append(f"{path}: expected boolean, got {type(data).__name__}")
            return errors

        return errors
