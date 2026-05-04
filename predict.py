import subprocess
import sys
import os

# Define the scripts to run in order
scripts = [
    'scripts/dataClean.py',
    'scripts/linearRegression.py',
    'scripts/svm.py',
    'scripts/fnn.py'
]

def run_scripts():
    """Run all prediction scripts in sequence"""
    print("=" * 60)
    print("Starting Powerlifting Data Pipeline")
    print("=" * 60)
    
    for i, script in enumerate(scripts, 1):
        script_name = os.path.basename(script)
        print(f"\n[{i}/{len(scripts)}] Running {script_name}...")
        print("-" * 60)
        
        try:
            result = subprocess.run(
                [sys.executable, script],
                check=True,
                capture_output=False
            )
            print(f"✓ {script_name} completed successfully")
        except subprocess.CalledProcessError as e:
            print(f"✗ {script_name} failed with exit code {e.returncode}")
            print("Stopping pipeline due to error.")
            return False
        except FileNotFoundError:
            print(f"✗ {script_name} not found")
            print("Stopping pipeline due to error.")
            return False
    
    print("\n" + "=" * 60)
    print("Pipeline completed successfully!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = run_scripts()
    sys.exit(0 if success else 1)
