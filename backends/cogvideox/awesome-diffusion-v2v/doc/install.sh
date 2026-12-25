#!/bin/bash
set -e  # Exit on error

# Create checkpoints directory if it doesn't exist
mkdir -p checkpoints

# ViCLIP
# Create ViCLIP directory if it doesn't exist
mkdir -p checkpoints/ViCLIP

# tokenizers
if [ ! -f "checkpoints/ViCLIP/bpe_simple_vocab_16e6.txt.gz" ]; then
    echo "Downloading ViCLIP tokenizer..."
    wget https://raw.githubusercontent.com/openai/CLIP/main/clip/bpe_simple_vocab_16e6.txt.gz \
        -P checkpoints/ViCLIP || {
        echo "Warning: Failed to download ViCLIP tokenizer."
    }
else
    echo "ViCLIP tokenizer already exists, skipping..."
fi

# model weights
# if [ ! -f "checkpoints/ViCLIP/ViClip-InternVid-10M-FLT.pth" ]; then
#     echo "Downloading ViCLIP model weights..."
#     wget https://pjlab-gvm-data.oss-cn-shanghai.aliyuncs.com/internvideo/viclip/ViClip-InternVid-10M-FLT.pth \
#         -P checkpoints/ViCLIP || {
#         echo "Warning: Failed to download ViCLIP model weights from primary URL."
#         echo "You may need to download it manually from: https://github.com/OpenGVLab/InternVideo"
#     }
# else
#     echo "ViCLIP model weights already exist, skipping..."
# fi

# model weights
if [ ! -f "checkpoints/ViCLIP/ViClip-InternVid-10M-FLT.pth" ]; then
    echo "Downloading ViCLIP model weights from Hugging Face..."
    wget https://huggingface.co/OpenGVLab/VBench_Used_Models/resolve/main/ViClip-InternVid-10M-FLT.pth \
        -P checkpoints/ViCLIP || {
        echo "Warning: Failed to download ViCLIP model weights from Hugging Face."
        echo "Please download it manually from: https://huggingface.co/OpenGVLab/VBench_Used_Models"
    }
else
    echo "ViCLIP model weights already exist, skipping..."
fi


# GMFlow
# Check if gdown is installed
if ! command -v gdown &> /dev/null; then
    echo "gdown is not installed. Installing gdown..."
    pip install gdown || {
        echo "Error: Failed to install gdown. Please install it manually: pip install gdown"
        exit 1
    }
fi

# download the pretrained model from google drive
if [ ! -d "checkpoints/gmflow" ]; then
    echo "Downloading GMFlow pretrained model..."
    gdown 1d5C5cgHIxWGsFR1vYs5XrQbbUiZl9TX2 -O checkpoints/pretrained.zip || {
        echo "Error: Failed to download GMFlow model. Please check your internet connection."
        exit 1
    }
    # unzip the model and move it to the correct directory
    unzip -n checkpoints/pretrained.zip -d checkpoints/ || {
        echo "Error: Failed to unzip pretrained.zip"
        exit 1
    }
    mv checkpoints/pretrained checkpoints/gmflow || {
        echo "Error: Failed to move pretrained directory"
        exit 1
    }
    rm checkpoints/pretrained.zip
    echo "GMFlow model downloaded successfully."
else
    echo "GMFlow checkpoints already exist, skipping..."
fi

echo "Installation completed!"
