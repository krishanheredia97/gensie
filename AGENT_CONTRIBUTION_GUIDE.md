# GenSIE Project: AI Agent Contribution Guide

## Executive Summary

This document provides a comprehensive guide for AI agents to contribute to the **GenSIE (General-purpose Schema-guided Information Extraction)** project. GenSIE is a shared task at IberLEF 2026 focused on extracting structured JSON data from Spanish text fragments according to arbitrary, zero-shot schemas using small language models (sub-14B parameters).

---

## 1. Project Overview

### 1.1 What is GenSIE?

GenSIE evaluates systems that extract structured knowledge from Spanish text according to dynamic JSON schemas provided at inference time. The challenge emphasizes:

- **Zero-shot schema adherence**: Schemas are provided at inference time, not during training
- **Small Language Models (SLMs)**: Focus on models under 14B parameters (Llama 3, Salamandra, Qwen)
- **Strict grounding**: Systems must return `null` for information not present in the text (hallucination check)
- **Structural validity**: Output must be valid JSON strictly adhering to the provided schema

### 1.2 Task Inputs

For each instance, the system receives:

1. **Context**: Spanish text fragment (Wikipedia, news, scientific abstracts, legal documents)
2. **Instruction**: Natural language description of extraction goal
3. **Target Schema**: JSON Schema (OpenAPI 3.0 subset) defining the expected output structure

### 1.3 Expected Output

A valid JSON object that:
- Strictly adheres to the `Target Schema`
- Contains information faithfully extracted from the `Context`
- Returns `null` for information not present in the text

---

## 2. Project Structure

```
gensie/
├── data/starter/                    # 40 example instances for development
│   ├── medical_*.json              # Medical domain examples
│   ├── legal_*.json                # Legal domain examples
│   ├── cultural_*.json             # Cultural domain examples
│   └── technical_*.json            # Technical domain examples
├── src/gensie/
│   ├── agent.py                    # Abstract base classes (GenSIEAgent, Participant)
│   ├── baseline.py                 # Reference implementations (BasicAgent, SelfCorrectingAgent)
│   ├── task.py                     # Task data model and input prompt generation
│   ├── eval.py                     # Official evaluation metrics
│   ├── server.py                   # FastAPI server for agent serving
│   ├── cli.py                      # Command-line interface for evaluation
│   ├── self_correcting_agent.py    # Example agent with retry logic
│   └── schemas/core.py             # Base schema class (GenSIESchema)
├── docs/                           # Documentation
├── Dockerfile                      # Container configuration
└── pyproject.toml                  # Python dependencies
```

---

## 3. Core Classes and Interfaces

### 3.1 GenSIEAgent (Abstract Base Class)

**Location**: `src/gensie/agent.py`

```python
class GenSIEAgent(ABC):
    @abstractmethod
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Processes a single Task and returns the extracted JSON data.
        The returned dictionary must adhere to task.target_schema.
        """
        pass
```

**Key Requirements**:
- Must implement the `run(task, model)` method
- Must return a dictionary that conforms to `task.target_schema`
- Must use the provided `model` parameter (model-agnostic requirement)

### 3.2 Participant (Abstract Base Class)

**Location**: `src/gensie/agent.py`

```python
class Participant(ABC):
    @abstractmethod
    def get_info(self) -> ParticipantInfo:
        """Returns metadata about the team and available pipelines."""
        pass

    @abstractmethod
    def get_agent(self, pipeline_name: str) -> GenSIEAgent:
        """Returns the agent instance corresponding to the pipeline name."""
        pass
```

**Key Requirements**:
- Can register up to **3 distinct pipelines**
- Must return `ParticipantInfo` with team name, institution, and pipeline descriptions
- Must return the appropriate agent based on `pipeline_name`

### 3.3 Task Data Model

**Location**: `src/gensie/task.py`

```python
class Task(BaseModel):
    id: str                           # Unique identifier
    input_text: str                   # Spanish context text
    instruction: str                  # Natural language extraction goal
    target_schema: Dict[str, Any]     # JSON Schema definition
    output: Optional[Dict[str, Any]]  # Gold standard (None for test set)
    metadata: Dict[str, Any]          # Domain, source, etc.
```

**Helper Method**:
- `task.get_input_prompt()`: Generates a formatted prompt combining instruction, schema, and text

---

## 4. Creating a New Agent

### 4.1 Step-by-Step Guide

1. **Create a new Python file** in `src/gensie/` (e.g., `my_agent.py`)

2. **Inherit from `GenSIEAgent`**:

```python
from gensie.agent import GenSIEAgent
from gensie.task import Task
from typing import Any, Dict

class MyAgent(GenSIEAgent):
    def __init__(self, **kwargs):
        # Initialize your agent (e.g., load RAG index, configure prompts)
        self.client = OpenAI(...)  # or any OpenAI-compatible client
        
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        # Your extraction logic here
        # Must return valid JSON adhering to task.target_schema
        pass
```

3. **Register in OfficialParticipant** (`src/gensie/baseline.py`):

```python
class OfficialParticipant(Participant):
    def __init__(self):
        self.pipelines = {
            "baseline": BasicAgent(),
            "self_correcting": SelfCorrectingAgent(max_retries=3),
            "my_agent": MyAgent(),  # Add your agent here
        }
    
    def get_info(self) -> ParticipantInfo:
        return ParticipantInfo(
            team_name="Your Team Name",
            institution="Your Institution",
            pipelines=[
                PipelineInfo(name="my_agent", description="Your agent description"),
            ],
        )
```

### 4.2 Reference Implementations

#### BasicAgent (`src/gensie/baseline.py`)

Uses OpenAI's structured outputs for schema compliance:

```python
class BasicAgent(GenSIEAgent):
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        prompt = task.get_input_prompt()
        response = self.client.chat.completions.create(
            model=model,  # MUST use the provided model parameter
            messages=[...],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "extraction",
                    "schema": task.target_schema,
                    "strict": True,
                },
            },
        )
        return json.loads(response.choices[0].message.content)
```

#### SelfCorrectingAgent (`src/gensie/self_correcting_agent.py`)

Implements retry logic for invalid JSON and schema validation errors:

```python
class SelfCorrectingAgent(GenSIEAgent):
    def __init__(self, max_retries: int = 3):
        self.max_retries = max_retries
        
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        # Implements retry loop with validation
        # Handles JSON parsing errors and schema validation
        # Returns error dict if all retries exhausted
```

---

## 5. Critical Constraints and Rules

### 5.1 What Agents CANNOT Do

| Constraint | Description |
|------------|-------------|
| **NO Fine-Tuning** | Cannot use LoRA, QLoRA, or full fine-tuning. Only prompt engineering, RAG, and inference-time techniques allowed. |
| **NO GPU for Agent** | Agent code runs on CPU-only environment. No PyTorch/TensorFlow for local inference. |
| **NO Internet Access** | Container is isolated. Only allowed network call is to the organizer's inference API. |
| **NO Hardcoded Models** | Must respect the `model` parameter passed to `run()`. Using a different model = evaluation error. |
| **NO Training Data** | Only the small Development Set (200 examples) can be used for calibration. No external training. |

### 5.2 Resource Limits

| Resource | Limit |
|----------|-------|
| **Token Budget** | 32K total tokens (input + output) per instance |
| **Timeout** | 60 seconds wall-clock per instance |
| **Pipelines** | Maximum 3 distinct pipelines per submission |

### 5.3 What Agents MUST Do

1. **Use the provided `model` parameter** in all API calls
2. **Return valid JSON** that strictly adheres to `task.target_schema`
3. **Return `null`** for information not present in the text (hallucination check)
4. **Handle errors gracefully** - crashes result in 0 score for that instance
5. **Be model-agnostic** - work with any model the evaluator provides

---

## 6. Evaluation Metrics

### 6.1 Flattened Schema Scoring

The official metric uses **Micro-F1** based on flattened JSON:

1. **Flattening**: Both gold and system output are flattened to dot-notation key-value pairs
   ```json
   {"event": {"city": "Madrid"}} → {"event.city": "Madrid"}
   ```

2. **Value Scoring**:
   - **Rigid Types** (numbers, dates, booleans, enums): **Exact Match** (0 or 1)
   - **Free Text** (descriptions, summaries): Hybrid semantic + lexical similarity
     - Semantic: Cosine similarity of embeddings
     - Lexical: Token overlap (Jaccard)
     - Formula: `0.7 * semantic + 0.3 * lexical`

3. **Aggregated Metrics**:
   - `TPS` (True Positive Score): Sum of similarities for matching keys
   - `Precision = TPS / |System Keys|`
   - `Recall = TPS / |Gold Keys|`
   - `F1 = 2 * Precision * Recall / (Precision + Recall)`

### 6.2 Secondary Leaderboard: Efficiency

- **Performance-to-Cost Ratio**: `Average F1 / Total Token Consumption`
- Rewards efficient prompting over token-heavy multi-step agents

---

## 7. Development Workflow

### 7.1 Local Development

1. **Install dependencies**:
   ```bash
   uv sync --group dev
   ```

2. **Configure environment** (`.env` file):
   ```bash
   OPENAI_API_KEY="your-api-key"
   OPENAI_BASE_URL="http://localhost:1234/v1"  # For local LLMs
   ```

3. **Start the server**:
   ```bash
   uv run gensie serve --port 8000
   ```

4. **Test single task**:
   ```bash
   uv run gensie test data/starter/medical_drug_001.json \
       --url http://localhost:8000 \
       --pipeline my_agent \
       --model llama3.2:3b
   ```

5. **Run full evaluation**:
   ```bash
   uv run gensie eval --data data/starter/ \
       --url http://localhost:8000 \
       --pipeline my_agent \
       --model llama3.2:3b \
       --output report.json \
       --verbose
   ```

### 7.2 Docker Testing

```bash
docker compose up --build
```

---

## 8. Schema Complexity Levels

The dataset includes instances of varying complexity (L1-L10):

| Level | Description | Example |
|-------|-------------|---------|
| **L1** | Literal Extraction | Direct text fragments |
| **L2-L3** | Simple Entity Extraction | Named entities, dates |
| **L4-L5** | Aggregation & Reasoning | Combining multiple facts |
| **L6-L7** | Nested Structures | Arrays of objects |
| **L8-L9** | Semantic Mapping | Mapping text to enums |
| **L10** | Adversarial Null Traps | Fields requiring `null` |

**Key Challenge**: Some schema fields ask for information **not present** in the text (even if widely known). The system must return `null` for these fields to pass the hallucination check.

---

## 9. Domain Coverage

The 40 starter examples cover:

- **Medical**: Drug descriptions, clinical trials, patient records
- **Legal**: Legislation, contracts, court decisions
- **Cultural**: Movie reviews, book descriptions, art critiques
- **Technical**: Software documentation, product specs, engineering docs

**Important**: The test set will contain **entirely new schemas** not seen in development (e.g., `LegalContract`, `MedicalProcedure`, `ProductSpec`).

---

## 10. Common Pitfalls to Avoid

### 10.1 Structural Errors

- ❌ Returning JSON with extra fields not in schema
- ❌ Missing required fields
- ❌ Wrong data types (string instead of integer)
- ❌ Not handling `anyOf` union types (e.g., `string | null`)

### 10.2 Semantic Errors

- ❌ Using parametric knowledge instead of text (hallucination)
- ❌ Case-sensitive enum mismatches (e.g., `"positive"` vs `"POSITIVE"`)
- ❌ Not mapping text to required enum values

### 10.3 Implementation Errors

- ❌ Hardcoding model names
- ❌ Not respecting the 60-second timeout
- ❌ Exceeding 32K token budget
- ❌ Making external network calls

---

## 11. Testing Your Agent

### 11.1 Unit Testing

Test your agent against individual task files:

```python
from gensie.task import Task
from my_agent import MyAgent

task = Task.load("data/starter/medical_drug_001.json")
agent = MyAgent()
result = agent.run(task, model="llama3.2:3b")

# Verify structure
print(result)
```

### 11.2 Evaluation Testing

Use the built-in evaluator to check your score:

```python
from gensie.eval import Evaluator, flatten_json

evaluator = Evaluator()
tps = evaluator.score_instance(task.output, result, task.target_schema)
print(f"TPS: {tps}")
```

---

## 12. Submission Checklist

Before submitting your agent:

- [ ] Agent inherits from `GenSIEAgent`
- [ ] Implements `run(task, model)` correctly
- [ ] Uses the provided `model` parameter in all API calls
- [ ] Registered in `OfficialParticipant` with up to 3 pipelines
- [ ] Returns valid JSON adhering to target schema
- [ ] Handles missing information with `null` values
- [ ] Works within 32K token budget
- [ ] Completes within 60 seconds per instance
- [ ] No external network calls (except to inference API)
- [ ] No GPU-dependent code
- [ ] Dockerfile builds successfully
- [ ] README documents all pipelines

---

## 13. Example: Minimal Agent Template

```python
# src/gensie/my_agent.py
import os
import json
from typing import Any, Dict
from openai import OpenAI
from gensie.agent import GenSIEAgent
from gensie.task import Task

class MinimalAgent(GenSIEAgent):
    """
    Minimal example agent showing the required structure.
    """
    
    def __init__(self):
        # Load environment variables
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY", "sk-dummy")
        
        self.client = OpenAI(base_url=base_url, api_key=api_key)
    
    def run(self, task: Task, model: str) -> Dict[str, Any]:
        """
        Extract structured data according to the task schema.
        """
        # Build prompt
        prompt = task.get_input_prompt()
        
        # Call LLM (MUST use the provided model parameter)
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "Extract structured data as valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
        )
        
        # Parse and return JSON
        content = response.choices[0].message.content
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return {"error": "Failed to parse JSON"}
```

---

## 14. Key Takeaways for AI Agents

1. **Focus on Inference-Time Techniques**: Since fine-tuning is prohibited, invest in prompt engineering, Chain-of-Thought, ReAct loops, self-consistency, and RAG.

2. **Zero-Shot Generalization**: Your agent must handle schemas it has never seen before. Leverage schema field names, types, and descriptions dynamically.

3. **Strict Grounding**: The most common failure mode is hallucination. Train your agent to return `null` when information is not explicitly in the text.

4. **Structural Reliability**: Invalid JSON = 0 score for that instance. Implement validation and retry mechanisms.

5. **Efficiency Matters**: The secondary leaderboard rewards low token usage. Balance accuracy with cost-effectiveness.

6. **Model Agnosticism**: Your agent will be tested on multiple models. Don't optimize for a specific model's quirks.

---

## 15. Additional Resources

- **Full Task Description**: `docs/description.md`
- **Starter Kit Guide**: `docs/starter-kit.md`
- **Submission Guidelines**: `docs/submission.md`
- **Example Data**: `data/starter/`
- **Baseline Implementations**: `src/gensie/baseline.py`, `src/gensie/self_correcting_agent.py`

---

*This guide was generated to help AI agents quickly onboard to the GenSIE project and contribute effectively to the information extraction challenge.*
