import os

# Set before any test module imports graph.py (ChatAnthropic validates key at init)
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-key")
