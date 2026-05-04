# coding=UTF-8
import os
import pandas as pd
import torch
import torch.nn as nn
from torchvision import transforms as T
from PIL import Image
from transformers import AutoModel
from huggingface_hub import snapshot_download
import json
from pathlib import Path
from tqdm import tqdm

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

perception = ['safety', 'lively', 'wealthy',
              'beautiful', 'boring', 'depressing']
model_dict = {
    'safety': 'safety.pth',
    'lively': 'lively.pth',
    'wealthy': 'wealthy.pth',
    'beautiful': 'beautiful.pth',
    'boring': 'boring.pth',
    'depressing': 'depressing.pth',
}


train_transform = T.Compose([
    T.Resize((384, 384)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225])
])


def predict(model, img_path, device):
    img = Image.open(img_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = train_transform(img)
    img = img.view(1, 3, 384, 384)
    # inference
    if device == 'cuda:0':
        pred = model(img.cuda())
    else:
        pred = model(img)
    softmax = nn.Softmax(dim=1)
    pred = softmax(pred)[0][1].item()
    pred = round(pred*10, 2)

    return pred

def get_all_images(folder_path, extensions=(".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".gif")):
      """Recursively get all image file paths in a folder and subfolders."""
    image_paths = []
    for root, _, files in os.walk(folder_path):
        for file in files:
            if file.lower().endswith(extensions):
                image_paths.append(os.path.join(root, file))
    return image_paths

if __name__ == "__main__":
    
    model_load_path = "./model"   # model dir path
    img_paths = "/mnt/mmlab2024nas/danh/place-pulse-dataset/samples/" #"./test_image"      # input image path
    folder = "/mnt/mmlab2024nas/danh/human-perception-place-pulse/test_image/svi_mapilary/"
    img_paths = get_all_images(folder)
    out_path = "./output/svi_mapilary/predictions_svi_mapilary_v2.json"     # output path
    
    
    # download model
    print("Downloading models ...")
    snapshot_download(repo_id="Jiani11/human-perception-place-pulse",
                      allow_patterns=["*.pth", "README.md"], local_dir=model_load_path)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print("using device:{} ".format(device))
    
    results = []
    
    for p in perception:
        # load model
        model_path = os.path.join(model_load_path, model_dict[p])
        model = torch.load(model_path, map_location=torch.device(device))
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(model)
        model = model.to(device)
        print("######### {}  #########".format(p))
        model.eval()
        
        # Iterate through images
        for img_path in tqdm(img_paths):
            # img_path = os.path.join(images_path, img)
              
            # Find or initialize the image's prediction entry
            prediction_entry = next(
                (entry for entry in results if entry["image_path"] == img_path), None
            )
            if prediction_entry is None:
                prediction_entry = {
                    "image_path": img_path,
                    "predictions": {}
                }
                results.append(prediction_entry)
  
            # Predict score for current perception type
            score = predict(model, img_path, device)
            prediction_entry["predictions"][p] = score
            # print(img_path.split("/")[-1], score)

    # Compute the highest score for each image
    for entry in results:
        predictions = entry["predictions"]
        highest_type, highest_score = max(predictions.items(), key=lambda x: x[1])
        entry["highest_score"] = {
            "type": highest_type,
            "score": highest_score
        }
        
    # Save results to JSON
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
  
    print(f"Predictions saved to '{out_path}'")