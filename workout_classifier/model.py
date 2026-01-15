"""
1D Convolutional Neural Network for Workout Classification
This model processes sensor data (gyroscope, accelerometer, magnetometer) 
to predict workout types.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WorkoutCNN1D(nn.Module):
    """
    1D CNN for workout classification from sensor data.
    
    Input shape: (batch_size, input_channels, sequence_length)
    - input_channels: 9 (gyro_x, gyro_y, gyro_z, acc_x, acc_y, acc_z, mag_x, mag_y, mag_z)
    - sequence_length: number of time steps in the window
    
    Args:
        input_channels (int): Number of input channels (default: 9 for 3 sensors × 3 axes)
        num_classes (int): Number of workout types to classify
        sequence_length (int): Length of the input sequence
        dropout_rate (float): Dropout rate for regularization
    """
    
    def __init__(self, input_channels=9, num_classes=10, sequence_length=128, dropout_rate=0.5):
        super(WorkoutCNN1D, self).__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.sequence_length = sequence_length
        
        # Convolutional layers
        # Conv1: Extract low-level features
        self.conv1 = nn.Conv1d(
            in_channels=input_channels,
            out_channels=64,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn1 = nn.BatchNorm1d(64)
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Conv2: Extract mid-level features
        self.conv2 = nn.Conv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=5,
            stride=1,
            padding=2
        )
        self.bn2 = nn.BatchNorm1d(128)
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Conv3: Extract high-level features
        self.conv3 = nn.Conv1d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn3 = nn.BatchNorm1d(256)
        self.pool3 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Conv4: Deep feature extraction
        self.conv4 = nn.Conv1d(
            in_channels=256,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn4 = nn.BatchNorm1d(256)
        self.pool4 = nn.MaxPool1d(kernel_size=2, stride=2)
        
        # Calculate the size after convolutions and pooling
        self.feature_size = self._get_conv_output_size()
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.feature_size, 512)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(512, 256)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(256, num_classes)
        
    def _get_conv_output_size(self):
        """Calculate the output size after all conv and pooling layers."""
        # Create a dummy input to calculate output size
        dummy_input = torch.zeros(1, self.input_channels, self.sequence_length)
        x = self.pool1(self.conv1(dummy_input))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.pool4(self.conv4(x))
        return x.view(1, -1).size(1)
    
    def forward(self, x):
        """
        Forward pass through the network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, input_channels, sequence_length)
            
        Returns:
            torch.Tensor: Output logits of shape (batch_size, num_classes)
        """
        # Convolutional layers with batch norm, activation, and pooling
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        x = self.pool4(F.relu(self.bn4(self.conv4(x))))
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # Fully connected layers with dropout
        x = F.relu(self.fc1(x))
        x = self.dropout1(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x
    
    def predict(self, x):
        """
        Make predictions with softmax probabilities.
        
        Args:
            x (torch.Tensor): Input tensor
            
        Returns:
            tuple: (predicted_classes, probabilities)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
            predicted_classes = torch.argmax(probabilities, dim=1)
        return predicted_classes, probabilities


def get_model_summary(model, input_shape=(1, 9, 128)):
    """
    Print a summary of the model architecture.
    
    Args:
        model: PyTorch model
        input_shape: Shape of input tensor (batch_size, channels, sequence_length)
    """
    print("=" * 80)
    print(f"Model: {model.__class__.__name__}")
    print("=" * 80)
    print(f"Input shape: {input_shape}")
    print(f"Number of classes: {model.num_classes}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("=" * 80)
    
    # Test forward pass
    dummy_input = torch.randn(*input_shape)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    print("=" * 80)


if __name__ == "__main__":
    # Example usage
    print("Creating Workout Classification 1D CNN Model...")
    
    # Create model instance
    model = WorkoutCNN1D(
        input_channels=9,      # 3 sensors × 3 axes
        num_classes=10,        # Number of workout types
        sequence_length=128,   # Time window size
        dropout_rate=0.5
    )
    
    # Print model summary
    get_model_summary(model)
    
    # Test with sample input
    batch_size = 4
    sample_input = torch.randn(batch_size, 9, 128)
    
    print("\nTesting forward pass...")
    output = model(sample_input)
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    
    # Test prediction
    predicted_classes, probabilities = model.predict(sample_input)
    print(f"\nPredicted classes: {predicted_classes}")
    print(f"Probabilities shape: {probabilities.shape}")
