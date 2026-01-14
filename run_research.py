import os
import sys
import subprocess

def run_project():
    print("="*60)
    print("🚀 NIGERIA MENTAL HEALTH RESEARCH - FULL PIPELINE ORCHESTRATOR")
    print("="*60)
    
    steps = [
        ("1. Preprocessing", "scripts/preprocessing.py"),
        ("2. Feature Engineering", "scripts/feature_engineering.py"),
        ("3. Advanced Visualization", "scripts/analysis_viz.py"),
        ("4. Predictive Modeling", "scripts/modeling.py")
    ]
    
    for name, script in steps:
        print(f"\n▶️ Running {name}...")
        try:
            result = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True)
            print(result.stdout)
            print(f"✅ {name} Completed successfully.")
        except subprocess.CalledProcessError as e:
            print(f"❌ Error in {name}:")
            print(e.stderr)
            print(e.stdout)
            sys.exit(1)

    print("\n" + "="*60)
    print("🎉 ALL RESEARCH MODULES EXECUTED SUCCESSFULLY")
    print("Find visuals in 'results/visuals/' and model metrics in 'results/modeling/'")
    print("Run 'streamlit run app.py' to explore the interactive dashboard.")
    print("="*60)

if __name__ == "__main__":
    run_project()
