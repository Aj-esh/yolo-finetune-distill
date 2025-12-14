import torch
from torch import nn
from ultralytics import YOLO

class student_module(nn.Module):
    def __init__(self):
        super().__init__()

        # Load the YOLO model
        self.model = YOLO("yolov8s.pt").model
        
        # Add an adaptor layer
        self.adaptor = nn.Conv2d(144, 70, kernel_size=1)

    def forward(self, x):
        # Pass input through the YOLO model
        x = self.model(x)
        
        # Apply the adaptor layer to each output
        return [self.adaptor(x_) for x_ in x]
