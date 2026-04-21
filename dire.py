from pathlib import Path

# Base directory
base_dir = Path("google_adk_ollama_project")

# Create main directory
base_dir.mkdir(exist_ok=True)

# Files to create
files = [
    "app.py",
    "agents.py",
    "config.py",
    "guards.py",
    "mlflow_tracking.py",
    "ui_streamlit.py",
    "requirements.txt"
]

# Create files
for file in files:
    (base_dir / file).touch(exist_ok=True)

print("google_adk_ollama_project structure created successfully!")