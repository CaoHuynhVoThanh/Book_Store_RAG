import shutil
import os

if os.path.exists("data/cache"):
    shutil.rmtree("data/cache")

print("Cleanup completed")