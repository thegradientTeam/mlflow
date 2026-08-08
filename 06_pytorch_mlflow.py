from pathlib import Path
import tempfile

import mlflow
import mlflow.pytorch

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# Enable system metrics
mlflow.enable_system_metrics_logging()

mlflow.set_experiment("FashionMNIST - PyTorch")


# Hyperparameters
batch_size = 64
learning_rate = 1e-3
epochs = 10

# Dataset
transform = transforms.ToTensor()

dataset = datasets.FashionMNIST(
    root="data",
    train=True,
    download=True,
    transform=transform,
)

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
)

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
)

# Model
class FeedForwardNet(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(28 * 28, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.network(x)


model = FeedForwardNet()

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=learning_rate,
)

# MLflow
with mlflow.start_run():

    mlflow.log_params(
        {
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "epochs": epochs,
            "optimizer": "Adam",
        }
    )

    best_val_loss = float("inf")

    Path("checkpoints").mkdir(exist_ok=True)

    # Training
    for epoch in range(epochs):

        
        # Train
        model.train()

        train_loss = 0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            train_loss += loss.item() * labels.size(0)

            prediction = outputs.argmax(dim=1)

            train_correct += (prediction == labels).sum().item()

            train_total += labels.size(0)

        train_loss /= train_total
        train_acc = train_correct / train_total

        
        # Validation
        model.eval()

        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)

                prediction = outputs.argmax(dim=1)

                val_correct += (prediction == labels).sum().item()

                val_total += labels.size(0)

        val_loss /= val_total
        val_acc = val_correct / val_total

        
        # MLflow Metrics
        mlflow.log_metrics(
            {
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "validation_loss": val_loss,
                "validation_accuracy": val_acc,
            },
            step=epoch,
        )

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss {train_loss:.4f} | "
            f"Train Acc {train_acc:.4f} | "
            f"Val Loss {val_loss:.4f} | "
            f"Val Acc {val_acc:.4f}"
        )

        
        # Checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = Path(tmpdir) / f"epoch_{epoch+1}.pt"
            torch.save(
                model.state_dict(),
                checkpoint,
            )
            mlflow.log_artifact(
                checkpoint,
                artifact_path="checkpoints",
            )


    
    # Save Full Model
    mlflow.pytorch.log_model(
        model,
        name="fashion_mnist_model",
        serialization_format="pickle"
    )