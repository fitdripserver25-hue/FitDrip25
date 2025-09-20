import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import numpy as np
import functools

class FeatureExtraction(nn.Module):
    """Feature extraction network using VGG19"""
    def __init__(self, input_nc, ngf=64, n_layers=3, norm_layer=nn.BatchNorm2d):
        super(FeatureExtraction, self).__init__()
        downconv = nn.Conv2d(input_nc, ngf, kernel_size=4, stride=2, padding=1)
        model = [downconv, nn.ReLU(True), norm_layer(ngf)]
        
        for i in range(n_layers):
            in_ngf = 2**i * ngf
            out_ngf = 2**(i+1) * ngf
            downconv = nn.Conv2d(in_ngf, out_ngf, kernel_size=4, stride=2, padding=1)
            model += [downconv, nn.ReLU(True), norm_layer(out_ngf)]
        
        model += [nn.Conv2d(out_ngf, out_ngf, kernel_size=3, stride=1, padding=1),
                  nn.ReLU(True),
                  norm_layer(out_ngf)]
        
        self.model = nn.Sequential(*model)
        
    def forward(self, x):
        return self.model(x)

class FeatureL2Norm(nn.Module):
    """L2 normalization layer"""
    def __init__(self):
        super(FeatureL2Norm, self).__init__()

    def forward(self, feature):
        epsilon = 1e-6
        norm = torch.pow(torch.sum(torch.pow(feature, 2), 1) + epsilon, 0.5).unsqueeze(1).expand_as(feature)
        return torch.div(feature, norm)

class FeatureCorrelation(nn.Module):
    """Feature correlation layer for geometric matching"""
    def __init__(self):
        super(FeatureCorrelation, self).__init__()
    
    def forward(self, feature_A, feature_B):
        b, c, h, w = feature_A.size()
        feature_A = feature_A.transpose(2, 3).contiguous().view(b, c, h*w)
        feature_B = feature_B.view(b, c, h*w).transpose(1, 2)
        feature_mul = torch.bmm(feature_B, feature_A)
        correlation_tensor = feature_mul.view(b, h, w, h*w).transpose(2, 3).transpose(1, 2)
        return correlation_tensor

class FeatureRegression(nn.Module):
    """Feature regression network for transformation parameters"""
    def __init__(self, input_nc=225*16, output_dim=6, use_cuda=True):
        super(FeatureRegression, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(input_nc, 128, kernel_size=7, padding=0),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=5, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.linear = nn.Linear(64 * 5 * 5, output_dim)
        self.tanh = nn.Tanh()
        if use_cuda:
            self.conv.cuda()
            self.linear.cuda()

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        x = self.tanh(x)
        return x

class TpsGridGen(nn.Module):
    """Thin Plate Spline grid generation"""
    def __init__(self, out_h=256, out_w=192, use_regular_grid=True, grid_size=3, reg_factor=0, use_cuda=True):
        super(TpsGridGen, self).__init__()
        self.out_h, self.out_w = out_h, out_w
        self.reg_factor = reg_factor
        self.use_cuda = use_cuda

        # Create regular grid
        self.grid = np.zeros([self.out_h, self.out_w, 3], dtype=np.float32)
        
        # Grid coordinates
        for i in range(self.out_h):
            for j in range(self.out_w):
                self.grid[i, j, 0] = (i - self.out_h/2.0) / (self.out_h/2.0)
                self.grid[i, j, 1] = (j - self.out_w/2.0) / (self.out_w/2.0)
                self.grid[i, j, 2] = 1

        self.grid = torch.FloatTensor(self.grid)
        if use_cuda:
            self.grid = self.grid.cuda()

        # Initialize control points
        if use_regular_grid:
            axis_coords = np.linspace(-1, 1, grid_size)
            self.N = grid_size * grid_size
            P_Y, P_X = np.meshgrid(axis_coords, axis_coords)
            P_X = np.reshape(P_X, (-1, 1))
            P_Y = np.reshape(P_Y, (-1, 1))
            P_X = torch.FloatTensor(P_X)
            P_Y = torch.FloatTensor(P_Y)
            self.Li = self.compute_L_inverse(P_X, P_Y).unsqueeze(0)
            self.P_X = P_X.unsqueeze(2).unsqueeze(3).unsqueeze(4).transpose(0, 4)
            self.P_Y = P_Y.unsqueeze(2).unsqueeze(3).unsqueeze(4).transpose(0, 4)
            if use_cuda:
                self.P_X = self.P_X.cuda()
                self.P_Y = self.P_Y.cuda()

    def compute_L_inverse(self, X, Y):
        N = X.size()[0]
        Xmat = X.expand(N, N)
        Ymat = Y.expand(N, N)
        P_dist_squared = torch.pow(Xmat - Xmat.transpose(0, 1), 2) + torch.pow(Ymat - Ymat.transpose(0, 1), 2)
        P_dist_squared[P_dist_squared == 0] = 1
        K = torch.mul(P_dist_squared, torch.log(P_dist_squared))
        O = torch.FloatTensor(N, 1).fill_(1)
        Z = torch.FloatTensor(3, 3).fill_(0)
        P = torch.cat([O, X, Y], 1)
        L = torch.cat([torch.cat([K, P], 1), torch.cat([P.transpose(0, 1), Z], 1)], 0)
        Li = torch.inverse(L)
        if self.use_cuda:
            Li = Li.cuda()
        return Li

    def forward(self, theta):
        warped_grid = self.apply_transformation(theta, torch.cat([self.P_X, self.P_Y], 4))
        return warped_grid

    def apply_transformation(self, theta, points):
        if theta.dim() == 2:
            theta = theta.unsqueeze(2).unsqueeze(3)
        batch_size = theta.size()[0]
        
        # Compute weighting matrix
        W_X = torch.bmm(self.Li[:, :self.N, :].expand((batch_size, self.N, self.N + 3)), theta[:, :, 0])
        W_Y = torch.bmm(self.Li[:, :self.N, :].expand((batch_size, self.N, self.N + 3)), theta[:, :, 1])
        
        # Reshape grid
        grid = self.grid.expand(batch_size, self.out_h, self.out_w, 3)
        grid_X = grid[:, :, :, 0].unsqueeze(3)
        grid_Y = grid[:, :, :, 1].unsqueeze(3)
        grid_Xmat = grid_X.expand(batch_size, self.out_h, self.out_w, self.N)
        grid_Ymat = grid_Y.expand(batch_size, self.out_h, self.out_w, self.N)
        P_X_batch = self.P_X.expand(batch_size, self.out_h, self.out_w, 1, self.N)
        P_Y_batch = self.P_Y.expand(batch_size, self.out_h, self.out_w, 1, self.N)
        
        # Compute distances
        dist_squared = torch.pow(grid_Xmat - P_X_batch.squeeze(3), 2) + torch.pow(grid_Ymat - P_Y_batch.squeeze(3), 2)
        dist_squared[dist_squared == 0] = 1
        U = torch.mul(dist_squared, torch.log(dist_squared))
        
        # Apply transformation
        points_X_batch = W_X.unsqueeze(1).unsqueeze(1).expand(batch_size, self.out_h, self.out_w, self.N)
        points_Y_batch = W_Y.unsqueeze(1).unsqueeze(1).expand(batch_size, self.out_h, self.out_w, self.N)
        
        delta_X = torch.sum(torch.mul(U, points_X_batch), 3)
        delta_Y = torch.sum(torch.mul(U, points_Y_batch), 3)
        
        warped_grid_X = grid_X.squeeze(3) + delta_X
        warped_grid_Y = grid_Y.squeeze(3) + delta_Y
        
        warped_grid = torch.cat([warped_grid_X.unsqueeze(3), warped_grid_Y.unsqueeze(3)], 3)
        return warped_grid

class GMM(nn.Module):
    """Geometric Matching Module"""
    def __init__(self, input_nc, use_cuda=True):
        super(GMM, self).__init__()
        self.extractionA = FeatureExtraction(22, ngf=64, n_layers=3, norm_layer=nn.BatchNorm2d)
        self.extractionB = FeatureExtraction(input_nc, ngf=64, n_layers=3, norm_layer=nn.BatchNorm2d)
        self.l2norm = FeatureL2Norm()
        self.correlation = FeatureCorrelation()
        self.regression = FeatureRegression(input_nc=225*16, output_dim=2*9, use_cuda=use_cuda)
        self.gridGen = TpsGridGen(256, 192, use_cuda=use_cuda)
        
    def forward(self, inputA, inputB):
        featureA = self.extractionA(inputA)
        featureB = self.extractionB(inputB)
        featureA = self.l2norm(featureA)
        featureB = self.l2norm(featureB)
        correlation = self.correlation(featureA, featureB)
        
        theta = self.regression(correlation)
        theta = theta.view(-1, 9, 2)
        grid = self.gridGen(theta)
        return grid, theta

class ResidualBlock(nn.Module):
    """Residual block for TOM network"""
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        conv_block = [nn.ReflectionPad2d(1),
                      nn.Conv2d(in_features, in_features, 3),
                      nn.InstanceNorm2d(in_features),
                      nn.ReLU(inplace=True),
                      nn.ReflectionPad2d(1),
                      nn.Conv2d(in_features, in_features, 3),
                      nn.InstanceNorm2d(in_features)]
        self.conv_block = nn.Sequential(*conv_block)

    def forward(self, x):
        return x + self.conv_block(x)

class TOM(nn.Module):
    """Try-On Module"""
    def __init__(self, input_nc, output_nc, ngf=64, norm_layer=nn.BatchNorm2d, use_dropout=False, n_blocks=6):
        super(TOM, self).__init__()
        if type(norm_layer) == functools.partial:
            use_bias = norm_layer.func == nn.InstanceNorm2d
        else:
            use_bias = norm_layer == nn.InstanceNorm2d

        # Encoder
        model = [nn.ReflectionPad2d(3),
                 nn.Conv2d(input_nc, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        n_downsampling = 2
        for i in range(n_downsampling):
            mult = 2 ** i
            model += [nn.Conv2d(ngf * mult, ngf * mult * 2, kernel_size=3, stride=2, padding=1, bias=use_bias),
                      norm_layer(ngf * mult * 2),
                      nn.ReLU(True)]

        # Residual blocks
        mult = 2 ** n_downsampling
        for i in range(n_blocks):
            model += [ResidualBlock(ngf * mult)]

        # Decoder
        for i in range(n_downsampling):
            mult = 2 ** (n_downsampling - i)
            model += [nn.ConvTranspose2d(ngf * mult, int(ngf * mult / 2),
                                         kernel_size=3, stride=2,
                                         padding=1, output_padding=1,
                                         bias=use_bias),
                      norm_layer(int(ngf * mult / 2)),
                      nn.ReLU(True)]
        
        model += [nn.ReflectionPad2d(3)]
        model += [nn.Conv2d(ngf, output_nc, kernel_size=7, padding=0)]
        model += [nn.Tanh()]

        self.model = nn.Sequential(*model)

    def forward(self, input):
        return self.model(input)

class CPVTONPlus(nn.Module):
    """Complete CP-VTON+ model combining GMM and TOM"""
    def __init__(self, use_cuda=True):
        super(CPVTONPlus, self).__init__()
        self.gmm = GMM(input_nc=4, use_cuda=use_cuda)
        self.tom = TOM(input_nc=13, output_nc=4, use_cuda=use_cuda)
        self.use_cuda = use_cuda
        
    def forward(self, person_representation, cloth):
        # GMM stage: geometric matching
        grid, theta = self.gmm(person_representation, cloth)
        warped_cloth = F.grid_sample(cloth, grid, padding_mode='border')
        
        # TOM stage: try-on synthesis
        tom_input = torch.cat([person_representation, warped_cloth], 1)
        result = self.tom(tom_input)
        
        return result, warped_cloth, grid