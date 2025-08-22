#!/usr/bin/env python3
"""
Setup script for course recommender system virtual environment.
Run this script to set up your development environment.
"""

import os
import sys
import subprocess
import platform

def run_command(command, description):
    """Run a command and handle errors."""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def main():
    print("🚀 Setting up Course Recommender System Development Environment")
    print("=" * 60)
    
    # Check if Python is available
    if not run_command("python --version", "Checking Python installation"):
        print("❌ Python is not installed or not in PATH")
        sys.exit(1)
    
    # Create virtual environment
    venv_name = "venv"
    if os.path.exists(venv_name):
        print(f"⚠️  Virtual environment '{venv_name}' already exists")
        response = input("Do you want to recreate it? (y/N): ").lower()
        if response == 'y':
            run_command(f"rm -rf {venv_name}", f"Removing existing {venv_name}")
        else:
            print("Using existing virtual environment")
    
    if not os.path.exists(venv_name):
        if not run_command(f"python -m venv {venv_name}", f"Creating virtual environment '{venv_name}'"):
            sys.exit(1)
    
    # Determine activation script based on OS
    if platform.system() == "Windows":
        activate_script = os.path.join(venv_name, "Scripts", "activate")
        pip_path = os.path.join(venv_name, "Scripts", "pip")
    else:
        activate_script = os.path.join(venv_name, "bin", "activate")
        pip_path = os.path.join(venv_name, "bin", "pip")
    
    # Install dependencies
    if not run_command(f"{pip_path} install --upgrade pip", "Upgrading pip"):
        sys.exit(1)
    
    if not run_command(f"{pip_path} install -r requirements.txt", "Installing dependencies"):
        sys.exit(1)
    
    # Create .env file if it doesn't exist
    if not os.path.exists(".env"):
        if os.path.exists("example.env"):
            run_command("cp example.env .env", "Creating .env file from example.env")
            print("📝 Please edit .env file with your actual API keys and configuration")
        else:
            print("⚠️  No example.env file found. Please create .env file manually.")
    
    print("\n" + "=" * 60)
    print("✅ Setup completed successfully!")
    print("\n📋 Next steps:")
    print("1. Edit .env file with your actual API keys and configuration")
    print("2. Activate virtual environment:")
    if platform.system() == "Windows":
        print(f"   {venv_name}\\Scripts\\activate")
    else:
        print(f"   source {venv_name}/bin/activate")
    print("3. Run your application")
    print("\n🔧 Available commands:")
    print("   python setup_venv.py  # Re-run setup")
    print("   python -m pytest      # Run tests")
    print("   python main.py        # Run application")

if __name__ == "__main__":
    main()
