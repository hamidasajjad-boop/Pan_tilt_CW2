
import os

# Main project directory
project_name = "PDE4446_Sensing_Control"

# Folders to create
folders = [
    "camera",
    "detection",
    "control",
    "hardware",
    "testing",
    "recordings",
    "results"
]

# Create project directory
os.makedirs(project_name, exist_ok=True)

# Create subfolders
for folder in folders:
    path = os.path.join(project_name, folder)
    os.makedirs(path, exist_ok=True)
    print(f"Created folder: {folder}")

# Create initial files
files = [
    "main.py",
    "requirements.txt",
    ".gitignore",
    "camera/webcam.py"
]

for file in files:
    path = os.path.join(project_name, file)
    os.makedirs(os.path.dirname(path), exist_ok=True)

    if not os.path.exists(path):
        with open(path, "w") as f:
            pass

    print(f"Created file: {file}")

print("\nProject structure created successfully!")
