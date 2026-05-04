import json
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score


# 1. Dataset Class
class SemanticDataset(Dataset):
    def __init__(self, json_file):
        with open(json_file, "r") as f:
            data = json.load(f)

        # Gather all possible keys from semantic_statistic
        self.all_keys = sorted(
            {key for item in data for key in item["semantic_statistic"].keys()}
        )

        self.samples = []
        self.labels = []
        self.label_mapping = {}

        # Prepare samples and labels
        for item in data:
            semantic_statistic = item["semantic_statistic"]
            # Create a fixed-length vector for each sample
            fixed_vector = [semantic_statistic.get(key, 0) for key in self.all_keys]
            self.samples.append(fixed_vector)

            # Map highest_score type to a numeric label
            label = item["highest_score"]["type"]
            if label not in self.label_mapping:
                self.label_mapping[label] = len(self.label_mapping)
            self.labels.append(self.label_mapping[label])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return torch.tensor(self.samples[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)

    def get_input_size(self):
        return len(self.all_keys)

    def get_label_mapping(self):
        return {v: k for k, v in self.label_mapping.items()}


# 2. Neural Network Definition
class SemanticNet(nn.Module):
    def __init__(self, input_size, num_classes):
        super(SemanticNet, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


# 3. Train and Evaluate
def train_and_evaluate(json_file, model_path="model.pth", epochs=10, batch_size=32, split_ratio=0.8):
    # Load dataset
    dataset = SemanticDataset(json_file=json_file)

    # Split dataset into train and validation sets
    train_size = int(split_ratio * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model, loss, and optimizer
    input_size = dataset.get_input_size()
    num_classes = len(dataset.get_label_mapping())
    model = SemanticNet(input_size=input_size, num_classes=num_classes)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        all_preds, all_labels = [], []

        for features, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            all_preds.extend(torch.argmax(outputs, dim=1).tolist())
            all_labels.extend(labels.tolist())

        train_acc = accuracy_score(all_labels, all_preds)
        print(f"Epoch {epoch+1}, Loss: {total_loss:.4f}, Train Accuracy: {train_acc:.4f}")

        # Validation loop
        model.eval()
        with torch.no_grad():
            val_preds, val_labels = [], []
            for features, labels in val_loader:
                outputs = model(features)
                val_preds.extend(torch.argmax(outputs, dim=1).tolist())
                val_labels.extend(labels.tolist())
            val_acc = accuracy_score(val_labels, val_preds)
            print(f"Validation Accuracy: {val_acc:.4f}")

    # Save the trained model
    torch.save(model, model_path)
    print(f"Model saved to {model_path}")


# 4. Inference
def predict(json_file, model_path="model.pth"):
    with open(json_file, "r") as f:
        data = json.load(f)

    # Load the trained model
    model = torch.load(model_path)
    model.eval()

    # Extract all_keys to ensure input consistency
    all_keys = sorted(
        {key for item in data for key in item["semantic_statistic"].keys()}
    )

    predictions = []
    for item in data:
        semantic_statistic = item["semantic_statistic"]
        input_vector = [semantic_statistic.get(key, 0) for key in all_keys]
        input_tensor = torch.tensor(input_vector, dtype=torch.float32).unsqueeze(0)  # Add batch dimension

        with torch.no_grad():
            output = model(input_tensor)
            predicted_label_idx = output.argmax(dim=1).item()

        # Reverse label mapping
        dataset = SemanticDataset(json_file=json_file)  # Recreate dataset to get label mapping
        label_mapping = dataset.get_label_mapping()
        predicted_label = label_mapping[predicted_label_idx]

        predictions.append({
            "image_path": item["image_path"],
            "predicted_label": predicted_label
        })

    return predictions


# 5. Main
if __name__ == "__main__":
    # Input JSON file
    input_json = "/mnt/mmlab2024nas/danh/human-perception-place-pulse/semantic_classififcation/final_statistic_output_training.json" #"data.json"

    # Train and evaluate
    print("Training and evaluating the model...")
    train_and_evaluate(input_json, model_path="model.pth", epochs=10)

    # Inference
    print("\nRunning inference on the dataset...")
    predictions = predict(input_json, model_path="model.pth")

    # Print predictions
    print("\nPredictions:")
    for pred in predictions:
        print(pred)
