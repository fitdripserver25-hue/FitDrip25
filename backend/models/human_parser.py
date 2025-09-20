import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np

class ASPPModule(nn.Module):
    """Atrous Spatial Pyramid Pooling Module"""
    def __init__(self, features, inner_features=256, out_features=512, dilations=(12, 24, 36)):
        super(ASPPModule, self).__init__()
        
        self.conv1 = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(features, inner_features, kernel_size=1, padding=0, dilation=1, bias=False),
            nn.BatchNorm2d(inner_features),
            nn.ReLU(inplace=True)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(features, inner_features, kernel_size=1, padding=0, dilation=1, bias=False),
            nn.BatchNorm2d(inner_features),
            nn.ReLU(inplace=True)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(features, inner_features, kernel_size=3, padding=dilations[0], dilation=dilations[0], bias=False),
            nn.BatchNorm2d(inner_features),
            nn.ReLU(inplace=True)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(features, inner_features, kernel_size=3, padding=dilations[1], dilation=dilations[1], bias=False),
            nn.BatchNorm2d(inner_features),
            nn.ReLU(inplace=True)
        )
        
        self.conv5 = nn.Sequential(
            nn.Conv2d(features, inner_features, kernel_size=3, padding=dilations[2], dilation=dilations[2], bias=False),
            nn.BatchNorm2d(inner_features),
            nn.ReLU(inplace=True)
        )
        
        self.bottleneck = nn.Sequential(
            nn.Conv2d(inner_features * 5, out_features, kernel_size=1, padding=0, dilation=1, bias=False),
            nn.BatchNorm2d(out_features),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )
        
    def forward(self, x):
        _, _, h, w = x.size()
        
        feat1 = F.interpolate(self.conv1(x), size=(h, w), mode='bilinear', align_corners=True)
        feat2 = self.conv2(x)
        feat3 = self.conv3(x)
        feat4 = self.conv4(x)
        feat5 = self.conv5(x)
        
        out = torch.cat((feat1, feat2, feat3, feat4, feat5), 1)
        bottle = self.bottleneck(out)
        return bottle

class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ for human parsing"""
    def __init__(self, num_classes=20, backbone='resnet101', pretrained=True):
        super(DeepLabV3Plus, self).__init__()
        
        # Backbone
        if backbone == 'resnet101':
            self.backbone = models.resnet101(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
            backbone_features = 2048
        elif backbone == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])
            backbone_features = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
        
        # ASPP
        self.aspp = ASPPModule(backbone_features, inner_features=256, out_features=256)
        
        # Low-level feature processing
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, kernel_size=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1)
        )
        
        # Final classifier
        self.classifier = nn.Conv2d(256, num_classes, kernel_size=1)
        
    def forward(self, x):
        input_size = x.size()[2:]
        
        # Extract features
        features = []
        for i, layer in enumerate(self.backbone):
            x = layer(x)
            if i == 4:  # After first conv block
                low_level_features = x
            features.append(x)
        
        # ASPP
        x = self.aspp(x)
        x = F.interpolate(x, size=low_level_features.size()[2:], mode='bilinear', align_corners=True)
        
        # Process low-level features
        low_level_features = self.low_level_conv(low_level_features)
        
        # Concatenate and decode
        x = torch.cat([x, low_level_features], dim=1)
        x = self.decoder(x)
        x = self.classifier(x)
        
        # Upsample to input size
        x = F.interpolate(x, size=input_size, mode='bilinear', align_corners=True)
        
        return x

class HumanParser:
    """Human parsing wrapper class"""
    def __init__(self, num_classes=20, device='cuda'):
        self.device = device
        self.num_classes = num_classes
        self.model = DeepLabV3Plus(num_classes=num_classes)
        self.model.to(device)
        
        # LIP dataset labels
        self.labels = [
            'Background', 'Hat', 'Hair', 'Glove', 'Sunglasses', 'Upper-clothes',
            'Dress', 'Coat', 'Socks', 'Pants', 'Jumpsuits', 'Scarf', 'Skirt',
            'Face', 'Left-arm', 'Right-arm', 'Left-leg', 'Right-leg', 'Left-shoe', 'Right-shoe'
        ]
        
    def load_pretrained(self, checkpoint_path):
        """Load pretrained weights"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        if 'state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        
    def preprocess(self, image):
        """Preprocess image for human parsing"""
        # Normalize with ImageNet stats
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        
        if len(image.shape) == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        image = (image - mean) / std
        return image
        
    def parse(self, image):
        """Parse human body parts"""
        with torch.no_grad():
            preprocessed = self.preprocess(image)
            output = self.model(preprocessed)
            parsing = torch.argmax(output, dim=1)
            return parsing
    
    def get_body_mask(self, parsing):
        """Extract body mask from parsing result"""
        # Body parts: face, arms, legs (excluding clothes)
        body_parts = [13, 14, 15, 16, 17]  # Face, left-arm, right-arm, left-leg, right-leg
        body_mask = torch.zeros_like(parsing)
        for part in body_parts:
            body_mask = body_mask | (parsing == part)
        return body_mask.float()
    
    def get_clothing_mask(self, parsing, clothing_type='upper'):
        """Extract clothing mask from parsing result"""
        if clothing_type == 'upper':
            clothing_parts = [5, 7]  # Upper-clothes, Coat
        elif clothing_type == 'lower':
            clothing_parts = [9, 12]  # Pants, Skirt
        elif clothing_type == 'dress':
            clothing_parts = [6]  # Dress
        else:
            clothing_parts = [5, 6, 7, 9, 10, 12]  # All clothing
        
        clothing_mask = torch.zeros_like(parsing)
        for part in clothing_parts:
            clothing_mask = clothing_mask | (parsing == part)
        return clothing_mask.float()
    
    def get_person_representation(self, image, parsing):
        """Create person representation for CP-VTON+"""
        # Get different body part masks
        body_mask = self.get_body_mask(parsing)
        upper_clothing_mask = self.get_clothing_mask(parsing, 'upper')
        
        # Create pose map (simplified - in practice you'd use pose estimation)
        pose_map = torch.zeros_like(image[:, :1])  # Placeholder
        
        # Combine into person representation
        person_rep = torch.cat([
            image * body_mask.unsqueeze(1),  # Visible body parts
            body_mask.unsqueeze(1),  # Body mask
            pose_map,  # Pose map
            upper_clothing_mask.unsqueeze(1)  # Clothing to be replaced
        ], dim=1)
        
        return person_rep

def create_human_parser(checkpoint_path=None, device='cuda'):
    """Factory function to create human parser"""
    parser = HumanParser(device=device)
    if checkpoint_path:
        parser.load_pretrained(checkpoint_path)
    return parser