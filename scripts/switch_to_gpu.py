"""Switch embedding device from CPU to GPU (ROCm)

Run after installing PyTorch with ROCm support.
Updates config.py to use GPU for embeddings.
"""
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def update_config():
    """Update config.py to use GPU"""
    config_path = project_root / "config" / "config.py"

    if not config_path.exists():
        print(f"ERROR: Config file not found at {config_path}")
        return False

    # Read current config
    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    # Backup original
    backup_path = config_path.with_suffix(".py.cpu_backup")
    with open(backup_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"✓ Backup created: {backup_path}")

    # Replace CPU with cuda
    original_line = 'EMBEDDING_DEVICE: str = Field(\n        default="cpu",'
    new_line = 'EMBEDDING_DEVICE: str = Field(\n        default="cuda",'

    if original_line in content:
        updated_content = content.replace(original_line, new_line)

        # Also update the description
        updated_content = updated_content.replace(
            'description="Device embeddings (cpu uniquement, GPU réservé LM Studio)"',
            'description="Device embeddings (cuda=GPU ROCm, cpu=CPU)"'
        )

        # Write updated config
        with open(config_path, "w", encoding="utf-8") as f:
            f.write(updated_content)

        print("✓ Config updated: EMBEDDING_DEVICE = 'cuda'")
        return True
    else:
        print("WARNING: Could not find expected config pattern")
        print("Please manually update config/config.py:")
        print("  EMBEDDING_DEVICE: str = Field(default='cuda', ...)")
        return False

def verify_pytorch_rocm():
    """Verify PyTorch ROCm installation"""
    try:
        import torch
        print(f"\n=== PyTorch Installation ===")
        print(f"Version: {torch.__version__}")
        print(f"CUDA (ROCm) available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"Device count: {torch.cuda.device_count()}")
            print(f"Device name: {torch.cuda.get_device_name(0)}")
            print(f"Device capability: {torch.cuda.get_device_capability(0)}")

            # Test tensor creation on GPU
            test_tensor = torch.randn(100, 100).cuda()
            print(f"✓ GPU tensor created successfully: {test_tensor.device}")
            return True
        else:
            print("WARNING: ROCm not detected by PyTorch")
            print("Possible issues:")
            print("  1. ROCm not installed correctly")
            print("  2. GPU not supported (need gfx1151)")
            print("  3. Driver issue")
            return False

    except ImportError:
        print("ERROR: PyTorch not installed")
        return False
    except Exception as e:
        print(f"ERROR: {e}")
        return False

if __name__ == "__main__":
    print("=== Switch LangRag Embeddings to GPU ===\n")

    # Verify PyTorch
    if not verify_pytorch_rocm():
        print("\n❌ PyTorch ROCm verification failed")
        print("Please run install_pytorch_rocm.bat first")
        sys.exit(1)

    # Update config
    print("\n=== Updating Configuration ===")
    if update_config():
        print("\n✅ Configuration updated successfully!")
        print("\nNext steps:")
        print("  1. Restart your application")
        print("  2. Check logs for 'Device: cuda'")
        print("  3. Monitor GPU usage with:")
        print("     - Task Manager (Performance tab)")
        print("     - rocm-smi (if installed)")
    else:
        print("\n⚠️  Please update config manually")
        sys.exit(1)
