# CP-VTON+ Model Checkpoints

This directory contains the pre-trained model weights for the CP-VTON+ virtual try-on system.

## Required Model Files

### 1. GMM (Geometric Matching Module)
**Location:** `gmm/`
- `gmm_final.pth` - Pre-trained GMM model weights

### 2. TOM (Try-On Module)
**Location:** `tom/`
- `tom_final.pth` - Pre-trained TOM model weights

### 3. Human Parser
**Location:** `human_parser/`
- `lip_final.pth` - Pre-trained LIP human parsing model weights

## Download Instructions

### Option 1: Official CP-VTON+ Repository
1. Visit the official repository: https://github.com/minar09/cp-vton-plus
2. Follow their instructions to download pre-trained weights
3. Place the downloaded files in the corresponding directories above

### Option 2: Manual Download (if available)
```bash
# Example download commands (update URLs as needed)
cd backend/checkpoints

# Download GMM weights
wget -O gmm/gmm_final.pth [GMM_WEIGHTS_URL]

# Download TOM weights
wget -O tom/tom_final.pth [TOM_WEIGHTS_URL]

# Download Human Parser weights
wget -O human_parser/lip_final.pth [HUMAN_PARSER_WEIGHTS_URL]
```

### Option 3: Train Your Own Models
If pre-trained weights are not available, you can train the models using:
1. VITON dataset or VITON-HD dataset
2. Follow the training instructions in the CP-VTON+ repository
3. Save the trained weights in the appropriate directories

## Model Architecture Compatibility

The models in this implementation are compatible with:
- **GMM**: Geometric Matching Module with TPS transformation
- **TOM**: Try-On Module with U-Net architecture
- **Human Parser**: DeepLabV3+ with ResNet backbone for LIP dataset

## File Structure
```
checkpoints/
├── README.md
├── gmm/
│   └── gmm_final.pth
├── tom/
│   └── tom_final.pth
└── human_parser/
    └── lip_final.pth
```

## Notes
- Model files are typically 50-200MB each
- Ensure sufficient disk space before downloading
- The system will work without pre-trained weights but with reduced quality
- For production use, pre-trained weights are highly recommended

## Troubleshooting

### Missing Weights
If model weights are missing, the system will:
1. Log a warning message
2. Initialize models with random weights
3. Continue operation (with poor results)

### Invalid Weights
If weights don't match the model architecture:
1. Check the model version compatibility
2. Ensure weights are from CP-VTON+ (not original CP-VTON)
3. Verify file integrity (not corrupted)

### Performance Issues
For optimal performance:
1. Use GPU acceleration (CUDA)
2. Ensure sufficient VRAM (4GB+ recommended)
3. Use pre-trained weights for best results