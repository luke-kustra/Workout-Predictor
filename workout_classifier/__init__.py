# Workout classifier package
from .model import WorkoutCNN1D
from .dataset import WorkoutDataset, create_dataloaders

__version__ = "1.0.0"
__all__ = ['WorkoutCNN1D', 'WorkoutDataset', 'create_dataloaders']
