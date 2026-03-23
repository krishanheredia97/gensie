# Start the server (Terminal 1)
uv run gensie serve --port 8000
# Test a single task with full debug output (Terminal 2)
uv run gensie test data/starter/cultural_entities_001.json --url http://localhost:8000 --pipeline self_correcting --model llama3.2:3b
# Run full evaluation with verbose output
uv run gensie eval --data data/starter/ --url http://localhost:8000 --pipeline self_correcting --model llama3.2:3b --verbose
# Run evaluation and save detailed report
uv run gensie eval --data data/starter/ --url http://localhost:8000 --pipeline self_correcting --model llama3.2:3b --output report.json
