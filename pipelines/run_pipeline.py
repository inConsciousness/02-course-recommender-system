import subprocess
import sys
from config import config

def run_pipeline(project, region):
    cmd = f"gcloud ai custom-jobs create --project={project} --region={region} --display-name=recommender-training"
    subprocess.run(cmd, shell=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', required=True)
    parser.add_argument('--region', required=True)
    args = parser.parse_args()
    run_pipeline(args.project, args.region)
