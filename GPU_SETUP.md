# GPU Setup for LangRag Embeddings

## Current Status: CPU Only ⚠️

**Problem**: PyTorch standard only supports NVIDIA CUDA, not AMD GPUs.
- Your GPU: **AMD Radeon (Ryzen AI Max+ 395 - gfx1151)**
- Current embeddings: **CPU only** (32 threads)
- GPU status: **Idle during ingestion**

## Solution: PyTorch with ROCm

Install PyTorch with AMD ROCm support (same as your ComfyUI setup).

### Expected Performance Gain

| Operation | CPU (32 threads) | GPU (ROCm) | Speedup |
|-----------|------------------|------------|---------|
| SemanticChunker | ~5 min | ~1-2 min | **3-5x** |
| Embedding 10k chunks | ~10 min | ~2-3 min | **3-5x** |
| Total ingestion (357 pages) | ~15 min | ~4-6 min | **~3x** |

---

## Installation (Automated)

### Option 1: One-Click Setup (Recommended)

```batch
setup_gpu_embeddings.bat
```

This script will:
1. ✅ Uninstall PyTorch CPU version
2. ✅ Install PyTorch with ROCm (gfx1151)
3. ✅ Update `config/config.py` to use GPU
4. ✅ Verify installation

### Option 2: Manual Steps

#### Step 1: Install PyTorch ROCm

```batch
install_pytorch_rocm.bat
```

#### Step 2: Update Configuration

```batch
venv_rag\Scripts\activate
python scripts\switch_to_gpu.py
```

---

## Verification

After installation, verify GPU is detected:

```python
python -c "import torch; print(torch.cuda.is_available())"
# Expected: True

python -c "import torch; print(torch.cuda.get_device_name(0))"
# Expected: AMD Radeon Graphics (or similar)
```

Check logs when starting app:

```
INFO:src.core.embedding_manager:Device: cuda
INFO:src.core.embedding_manager:PyTorch threads: 32
```

Monitor GPU usage:
- **Task Manager** → Performance → GPU
- **rocm-smi** (if installed)

---

## Configuration Details

### Before (CPU)

```python
# config/config.py
EMBEDDING_DEVICE: str = Field(
    default="cpu",
    description="Device embeddings (cpu uniquement, GPU réservé LM Studio)"
)
```

### After (GPU/ROCm)

```python
# config/config.py
EMBEDDING_DEVICE: str = Field(
    default="cuda",  # ROCm uses "cuda" API
    description="Device embeddings (cuda=GPU ROCm, cpu=CPU)"
)
```

**Note**: ROCm uses the same PyTorch API as CUDA (`torch.cuda.*`), so the device is called `"cuda"` even on AMD GPUs.

---

## Rollback to CPU

If you encounter issues with ROCm:

### Option 1: Restore Backup

```batch
copy config\config.py.cpu_backup config\config.py
```

### Option 2: Manual Edit

Edit `config/config.py` line 84:

```python
EMBEDDING_DEVICE: str = Field(default="cpu", ...)
```

### Option 3: Reinstall PyTorch CPU

```batch
venv_rag\Scripts\activate
pip uninstall torch torchvision torchaudio
pip install torch==2.6.0 torchvision torchaudio
```

---

## Troubleshooting

### Issue: `torch.cuda.is_available() == False`

**Causes**:
1. ROCm not installed correctly
2. GPU architecture mismatch (need gfx1151 for Ryzen AI Max+ 395)
3. Driver issue

**Solutions**:
- Verify installation: `pip show torch | findstr Version`
- Check device: `rocm-smi` (if installed)
- Reinstall: `pip uninstall torch && pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1151/ --pre torch`

### Issue: Out of Memory (OOM)

Reduce batch size in `config/config.py`:

```python
EMBEDDING_BATCH_SIZE: int = Field(
    default=32,  # Reduced from 64
    description="Batch size for GPU embeddings"
)
```

### Issue: Slower than CPU

ROCm may have overhead for small batches. GPU is faster for:
- Batch size ≥ 32
- Sequence length ≥ 128 tokens
- Large datasets (>1000 documents)

For small datasets (<100 docs), CPU may be sufficient.

---

## Technical Details

### ROCm Index URL

```
https://rocm.nightlies.amd.com/v2/gfx1151/
```

- **gfx1151**: GPU architecture ID for AMD Ryzen AI Max+ 395
- **v2**: ROCm version 2.x nightlies
- **nightlies**: Latest builds (more hardware support)

### Installed Packages

```
rocm[libraries,devel]  # ROCm runtime + dev tools
torch (ROCm build)     # PyTorch with AMD GPU support
torchvision            # Vision utilities
torchaudio             # Audio utilities
```

### Compatibility

- ✅ **sentence-transformers**: Works with ROCm PyTorch
- ✅ **LangChain SemanticChunker**: Compatible
- ✅ **ChromaDB**: No changes needed
- ❌ **xformers**: Not supported on AMD (use built-in attention)

---

## Why ROCm Works on Windows 11

ROCm officially supports **Linux only**, but AMD provides **Windows nightlies** for newer GPUs:

- **gfx1151** (Ryzen AI Max+ 395): Windows support via nightlies
- **gfx1030** (RX 6000 series): Partial Windows support
- **Older GPUs**: Linux only

You successfully used this for ComfyUI, so it should work for LangRag too.

---

## When to Use GPU vs CPU

### Use GPU (cuda) when:
- ✅ Ingesting large corpora (>1000 documents)
- ✅ Frequent re-indexing
- ✅ Real-time embedding generation
- ✅ Batch size ≥ 32

### Use CPU when:
- ✅ Small datasets (<100 documents)
- ✅ One-time ingestion
- ✅ GPU needed for LM Studio (though they don't conflict here)
- ✅ ROCm installation issues

---

## References

- **ComfyUI ROCm Setup**: `F:\ComfyUI\install_comfyui_rocm_windows11.bat`
- **ROCm Nightlies**: https://rocm.nightlies.amd.com/
- **PyTorch ROCm Docs**: https://pytorch.org/get-started/locally/ (select ROCm)
- **sentence-transformers GPU**: https://www.sbert.net/docs/installation.html#gpu-support

---

**Created**: 2025-01-XX
**Author**: Based on successful ComfyUI ROCm installation
**GPU**: AMD Ryzen AI Max+ 395 (gfx1151)
