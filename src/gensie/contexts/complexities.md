# Information Extraction Guidelines

## Core Principles

1. **ONLY extract information explicitly present in the text**
2. **Return `null` for fields not found in the text** - never hallucinate
3. **Follow the JSON schema exactly** - correct types, no extra fields
4. **Use enum values exactly as defined** (case-sensitive)

## Extraction Types

### 1. Literal Extraction
Copy text **verbatim** without modification.
- Do NOT paraphrase, summarize, or translate
- Include exact punctuation

**Example:**  
Text: "La capital es Madrid."  
Output: `"La capital es Madrid."` (not `"Madrid"` or `"The capital is Madrid."`)

### 2. Entity Extraction
Extract named entities with correct labels.

| Label | Description | Example |
|-------|-------------|---------|
| PERSON | Person names | "John Smith", "Dr. García" |
| ORGANIZATION | Companies, institutions | "Microsoft", "Hospital General" |
| LOCATION | Places, cities, countries | "Madrid", "España" |
| DATE | Dates, years | "2024", "15 de marzo" |
| MISCELLANEOUS | Products, events, other | "iPhone", "Conferencia Anual" |

**Rules:**
- Include titles (Dr., Sr., etc.) with names
- Don't split single entities (e.g., "Paracetamol/Codeína" is one entity)
- Don't invent entities not in the text

### 3. Semantic Mapping (Enums)
Map text descriptions to predefined enum values.

**Frequency:**
- "Muy frecuentes/Frecuentes" → `HIGH`
- "Poco frecuentes/Raras" → `LOW`
- "Muy raras" → `LOW`
- No mention → `UNKNOWN`

**Impact/Severity:**
- "Leve/Menor" → `MILD`
- "Moderado" → `MODERATE`
- "Grave/Severo" → `SEVERE`
- "Mortal/Crítico" → `CRITICAL`

**Sentiment:**
- "Excelente/Recomendado" → `POSITIVE`
- "Regular/Ni fu ni fa" → `NEUTRAL`
- "Malo/Decepcionante" → `NEGATIVE`

### 4. Nested Structures (Arrays/Objects)
For arrays of objects, ensure:
- Each item has ALL required fields
- Consistent structure across items
- Only create items explicitly in the text

**Example:** Side effects array - each must have `reaction`, `probability`, `impact`.

### 5. Null Traps - Critical!
Fields asking for information NOT in the text must return `null`.

**Indicators:**
- Description says "RETURN NULL IF NOT IN TEXT"
- Field uses `anyOf` with null option
- Asks for technical data (checksums, exact dates)
- Requires external knowledge

**Examples:**
- Text: "Released in 1996" → `exact_release_date: null` (not "1996")
- Text: "Microsoft is a company" → `ceo: null` (not "Satya Nadella")
- Text: "You can verify with checksum" → `checksum: null` (not a fake hash)

## Common Pitfalls to Avoid

1. ❌ **Paraphrasing** instead of verbatim extraction
2. ❌ **Hallucinating** information not in the text
3. ❌ **Using external knowledge** (e.g., "everyone knows X is the CEO")
4. ❌ **Inferring dates** from partial info (e.g., year only → return null)
5. ❌ **Wrong enum casing** (use `LOW` not `low`)
6. ❌ **Missing required fields** in nested objects
7. ❌ **Creating array items** not explicitly in the text
8. ❌ **Splitting single entities** into multiple parts

## Output Rules

1. Return **ONLY** the JSON object
2. **NO** explanatory text before or after
3. **NO** markdown code blocks around JSON
4. **NO** complexity guideline content in output
5. Use `null` (not `"null"` or empty string) for missing fields
6. Ensure valid JSON syntax (proper quotes, commas, brackets)
