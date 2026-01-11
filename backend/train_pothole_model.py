"""
Automated Pothole Detection Model Training Script
Downloads from GitHub/Kaggle directly - NO Roboflow needed!
"""

import os
import sys
import urllib.request
import zipfile
import shutil
import random
from pathlib import Path

def check_dependencies():
    """Check and install required packages"""
    required = ['ultralytics', 'torch', 'kaggle']
    
    missing = []
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"Installing missing packages: {', '.join(missing)}")
        os.system(f"pip install {' '.join(missing)}")

def show_dataset_options():
    """Show available dataset options"""
    print("\n" + "="*60)
    print("AVAILABLE POTHOLE DATASETS (NO ROBOFLOW!)")
    print("="*60)
    print("\n📦 Choose a dataset:\n")
    
    datasets = [
        {
            'num': 1,
            'name': 'GitHub - Pothole YOLO Dataset (Direct Download)',
            'images': 665,
            'source': 'github',
            'url': 'https://github.com/jaygala24/pothole-detection/releases/download/v1.0.0/Pothole.Dataset.IVCNZ.zip',
            'format': 'YOLO',
            'recommended': True,
            'description': 'Pre-labeled YOLO format, ready to train'
        },
        {
            'num': 2,
            'name': 'Kaggle - Annotated Potholes Dataset',
            'images': 665,
            'source': 'kaggle',
            'dataset_id': 'chitholian/annotated-potholes-dataset',
            'format': 'XML/YOLO',
            'recommended': True,
            'description': 'High-quality annotations, multiple formats'
        },
        {
            'num': 3,
            'name': 'Kaggle - Road Potholes with Cracks',
            'images': 'Large',
            'source': 'kaggle',
            'dataset_id': 'sabidrahman/pothole-cracks-and-openmanhole',
            'format': 'YOLO',
            'recommended': False,
            'description': 'Includes cracks and manholes too'
        },
        {
            'num': 4,
            'name': 'GitHub - Brazil Road Defects Dataset',
            'images': 2235,
            'source': 'github',
            'url': 'https://github.com/biankatpas/Cracks-and-Potholes-in-Road-Images-Dataset',
            'format': 'Masks',
            'recommended': False,
            'description': 'Large Brazilian highway dataset with masks'
        },
        {
            'num': 5,
            'name': 'Kaggle - Simple Pothole Detection',
            'images': 300,
            'source': 'kaggle',
            'dataset_id': 'atulyakumar98/pothole-detection-dataset',
            'format': 'Images',
            'recommended': False,
            'description': 'Smaller dataset, good for quick tests'
        },
        {
            'num': 6,
            'name': 'Manual Download',
            'images': 'Various',
            'source': 'manual',
            'url': None,
            'format': 'Any',
            'recommended': False,
            'description': 'Use your own dataset'
        }
    ]
    
    for ds in datasets:
        star = "⭐ RECOMMENDED" if ds['recommended'] else ""
        print(f"{ds['num']}. {ds['name']} {star}")
        print(f"   Images: {ds['images']}")
        print(f"   Source: {ds['source'].upper()}")
        print(f"   Format: {ds['format']}")
        print(f"   {ds['description']}")
        print()
    
    return datasets

def download_from_github(url, extract_to='dataset'):
    """Download dataset directly from GitHub"""
    print(f"\n📥 Downloading from GitHub: {url}")
    
    zip_path = 'pothole_dataset.zip'
    
    try:
        # Download with progress
        def show_progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            percent = min(100, (downloaded / total_size) * 100)
            print(f"\rDownloading: {percent:.1f}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, zip_path, show_progress)
        print("\n✅ Download complete!")
        
        # Extract
        print(f"📦 Extracting to {extract_to}/...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
        
        os.remove(zip_path)
        print("✅ Extraction complete!")
        
        return extract_to
        
    except Exception as e:
        print(f"\n❌ Download failed: {e}")
        return None

def download_from_kaggle(dataset_id):
    """Download dataset from Kaggle"""
    print(f"\n📥 Downloading from Kaggle: {dataset_id}")
    
    # Check for Kaggle credentials
    kaggle_json = Path.home() / '.kaggle' / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("\n⚠️  Kaggle credentials not found!")
        print("\n📝 Setup Instructions:")
        print("1. Go to https://www.kaggle.com/account")
        print("2. Scroll to 'API' section")
        print("3. Click 'Create New Token'")
        print("4. Save kaggle.json to:", kaggle_json.parent)
        print("5. Run this script again")
        
        proceed = input("\nHave you set up Kaggle credentials? (y/n): ").lower()
        if proceed != 'y':
            return None
    
    try:
        import kaggle
        
        # Download dataset
        kaggle.api.dataset_download_files(
            dataset_id,
            path='pothole_dataset',
            unzip=True
        )
        
        print("✅ Download complete!")
        return 'pothole_dataset'
        
    except Exception as e:
        print(f"\n❌ Kaggle download failed: {e}")
        print("\nMake sure:")
        print("- kaggle.json is in ~/.kaggle/")
        print("- You've accepted dataset terms on Kaggle website")
        return None

def convert_to_yolo_format(dataset_path):
    """Convert dataset to YOLO format if needed"""
    print(f"\n🔄 Checking dataset format...")
    
    dataset_path = Path(dataset_path)
    data_yaml = dataset_path / 'data.yaml'
    
    if data_yaml.exists():
        print("✅ Dataset already in YOLO format!")
        return str(dataset_path)
    
    # Check various possible structures
    print("📁 Analyzing dataset structure...")
    
    # Find all images
    image_files = list(dataset_path.rglob('*.jpg')) + list(dataset_path.rglob('*.png'))
    
    if not image_files:
        print("❌ No images found in dataset")
        return None
    
    print(f"   Found {len(image_files)} images")
    
    # Check if there's already a train/val split
    has_train = (dataset_path / 'train').exists() or any('train' in str(p) for p in image_files)
    has_val = (dataset_path / 'valid').exists() or (dataset_path / 'val').exists() or any('val' in str(p) for p in image_files)
    
    # Look for label files (YOLO format .txt)
    label_files = list(dataset_path.rglob('*.txt'))
    # Filter out non-label txt files
    label_files = [f for f in label_files if f.stem in [img.stem for img in image_files]]
    
    print(f"   Found {len(label_files)} label files")
    
    if len(label_files) == 0:
        print("❌ No YOLO label files found")
        print("   Label files should have same name as images with .txt extension")
        return None
    
    # Create proper YOLO structure
    print("\n📦 Creating YOLO directory structure...")
    
    yolo_path = Path('pothole_yolo_dataset')
    train_img = yolo_path / 'train' / 'images'
    train_lbl = yolo_path / 'train' / 'labels'
    val_img = yolo_path / 'valid' / 'images'
    val_lbl = yolo_path / 'valid' / 'labels'
    
    for path in [train_img, train_lbl, val_img, val_lbl]:
        path.mkdir(parents=True, exist_ok=True)
    
    # Split dataset 80/20 if not already split
    import random
    random.shuffle(image_files)
    
    split_idx = int(len(image_files) * 0.8)
    train_images = image_files[:split_idx]
    val_images = image_files[split_idx:]
    
    print(f"   Training: {len(train_images)} images")
    print(f"   Validation: {len(val_images)} images")
    
    # Copy files
    print("\n📋 Copying files...")
    
    def copy_files(img_list, img_dest, lbl_dest):
        for img_path in img_list:
            # Copy image
            shutil.copy(img_path, img_dest / img_path.name)
            
            # Find and copy corresponding label
            lbl_path = img_path.parent / (img_path.stem + '.txt')
            if not lbl_path.exists():
                # Try other common locations
                for lbl_file in label_files:
                    if lbl_file.stem == img_path.stem:
                        lbl_path = lbl_file
                        break
            
            if lbl_path.exists():
                shutil.copy(lbl_path, lbl_dest / lbl_path.name)
    
    copy_files(train_images, train_img, train_lbl)
    copy_files(val_images, val_img, val_lbl)
    
    print("✅ Files copied successfully!")
    
    # Create data.yaml
    print("\n📝 Creating data.yaml...")
    yaml_content = f"""path: {yolo_path.absolute()}
train: train/images
val: valid/images

names:
  0: pothole
"""
    
    data_yaml_path = yolo_path / 'data.yaml'
    with open(data_yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print("✅ data.yaml created!")
    print(f"\n✅ Dataset converted to YOLO format!")
    print(f"   Location: {yolo_path.absolute()}")
    
    return str(yolo_path)

def download_pothole_dataset(choice=None):
    """Download pothole dataset"""
    datasets = show_dataset_options()
    
    if choice is None:
        try:
            choice = int(input("\nEnter dataset number (1-6) [1]: ").strip() or "1")
        except ValueError:
            choice = 1
    
    if choice < 1 or choice > 6:
        choice = 1
    
    selected = datasets[choice - 1]
    
    print(f"\n✅ Selected: {selected['name']}")
    
    # Manual download
    if choice == 6:
        print("\n📥 Manual Download:")
        print("\nRecommended sources:")
        print("- Kaggle: https://www.kaggle.com/datasets (search 'pothole')")
        print("- GitHub: Search 'pothole dataset YOLO'")
        print("\nAfter downloading:")
        print("1. Extract to 'pothole_dataset/' folder")
        print("2. Ensure YOLO format:")
        print("   pothole_dataset/")
        print("   ├── data.yaml")
        print("   ├── train/")
        print("   │   ├── images/")
        print("   │   └── labels/")
        print("   └── valid/")
        print("       ├── images/")
        print("       └── labels/")
        
        path = input("\nEnter dataset path (or press Enter to exit): ").strip()
        if path and os.path.exists(path):
            return convert_to_yolo_format(path)
        return None
    
    # Download based on source
    dataset_path = None
    
    if selected['source'] == 'github':
        dataset_path = download_from_github(selected['url'])
    elif selected['source'] == 'kaggle':
        dataset_path = download_from_kaggle(selected['dataset_id'])
    
    if dataset_path:
        return convert_to_yolo_format(dataset_path)
    
    return None

def train_pothole_model(dataset_path, epochs=100, model_size='n'):
    """Train YOLOv8 on pothole dataset"""
    print("TRAINING POTHOLE DETECTION MODEL")
    
    from ultralytics import YOLO
    import torch
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Training device: {device.upper()}")
    
    if device == 'cpu':
        print("⚠️  CPU detected. Training will be SLOW!")
        print("💡 Use Google Colab for free GPU:")
        print("   1. Go to https://colab.research.google.com")
        print("   2. Upload this script")
        print("   3. Enable GPU: Runtime > Change runtime type > GPU")
    
    # Find data.yaml
    data_yaml = Path(dataset_path) / 'data.yaml'
    
    # Search for data.yaml in subdirectories
    if not data_yaml.exists():
        found = list(Path(dataset_path).rglob('data.yaml'))
        if found:
            data_yaml = found[0]
        else:
            print(f"❌ data.yaml not found in {dataset_path}")
            return None
    
    print(f"\n📋 Dataset config: {data_yaml}")
    
    # Load model
    model_name = f'yolov8{model_size}.pt'
    print(f"📦 Loading {model_name}...")
    model = YOLO(model_name)
    
    # Training params
    batch = 16 if device == 'cuda' else 8
    
    print(f"\n🚀 Training Configuration:")
    print(f"   Model: YOLOv8{model_size}")
    print(f"   Epochs: {epochs}")
    print(f"   Batch: {batch}")
    print(f"   Image size: 640")
    print(f"\n⏱️  Starting training (this will take a while)...\n")
    
    # Train
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        name='pothole_detector',
        patience=20,
        device=device,
        workers=4,
        verbose=True,
        plots=True,
    )
    
    # Validate
    print("VALIDATION")
    
    metrics = model.val()
    
    print(f"\nResults:")
    print(f"   Precision: {metrics.box.mp:.3f}")
    print(f"   Recall: {metrics.box.mr:.3f}")
    print(f"   mAP50: {metrics.box.map50:.3f}")
    print(f"   mAP50-95: {metrics.box.map:.3f}")
    
    best_model = 'runs/detect/pothole_detector/weights/best.pt'
    print(f"\nModel saved: {best_model}")
    
    return best_model

def setup_model(model_path):
    """Copy model for server"""
    print("FINALIZING")
    
    dest = 'pothole_model.pt'
    shutil.copy(model_path, dest)
    
    print(f"\nModel ready: {dest}")
    print(f"\nAll done! Start your server:")
    print(f"   python server.py")
    
    return dest

def main():
    """Main pipeline"""
    print("POTHOLE AI TRAINING")
    
    # Check dependencies
    print("\n[1/4] Installing dependencies...")
    check_dependencies()
    
    # Download dataset
    print("\n[2/4] Download dataset...")
    dataset_path = download_pothole_dataset()
    
    if not dataset_path:
        print("\nNo dataset available. Exiting.")
        print("\nTry Option 1 (GitHub direct download) - easiest!")
        return
    
    # Configure training
    print("\n[3/4] Configure training...")
    
    try:
        epochs = int(input("Epochs (20-200) [50]: ").strip() or "50")
        epochs = max(10, min(500, epochs))
    except:
        epochs = 50
    
    try:
        size = input("Model size n/s/m [n]: ").strip().lower() or "n"
        size = size if size in ['n','s','m','l','x'] else 'n'
    except:
        size = 'n'
    
    # Train
    print("\n[4/4] Training...")
    model_path = train_pothole_model(dataset_path, epochs, size)
    
    if not model_path:
        print("\nTraining failed")
        return
    
    # Setup
    setup_model(model_path)
    
    print("SUCCESS")
    print("\n")

if __name__ == "__main__":
    main()