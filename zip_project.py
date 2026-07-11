import zipfile
import os

def zipdir(path, ziph):
    for root, dirs, files in os.walk(path):
        for file in files:
            filepath = os.path.join(root, file)
            if "trader_data.csv" in file:
                continue
            if "__pycache__" in root or ".ipynb_checkpoints" in root:
                continue
            archive_path = os.path.relpath(filepath, start=".")
            ziph.write(filepath, arcname=archive_path)

if __name__ == "__main__":
    zip_filename = "trader_sentiment_analysis_project.zip"
    print(f"Creating zip file {zip_filename}...")
    
    with zipfile.ZipFile(zip_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        files_to_add = [
            "trader_sentiment_analysis.ipynb",
            "internship_report.md",
            "README.md",
            "run_analysis.py",
            "download_data.py",
            "create_notebook.py"
        ]
        
        for file in files_to_add:
            if os.path.exists(file):
                zipf.write(file)
                print(f"Added {file}")
        
        if os.path.exists("charts"):
            zipdir("charts", zipf)
            print("Added charts/ directory")
            
        if os.path.exists("data_outputs"):
            zipdir("data_outputs", zipf)
            print("Added data_outputs/ directory")
            
    print(f"Successfully created {zip_filename}!")
