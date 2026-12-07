import torch
import torch.nn as nn
import torch.nn.functional as F

# 残差网络中的basicblock
from attention import ChannelAttention, SpatialAttention


class BasicBlock(nn.Module):
    expansion = 1  #expansion是区分BasicBlock和BottleBlock的关键，=1输出维度与输入维度是一致的

    def __init__(self, in_planes, planes, stride=1):  # in_planes代表输入通道数，planes代表输出通道数。
        super(BasicBlock, self).__init__()
        #Conv1
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # Conv2
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )
    # 前向传播
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4  # 输出通道数的倍乘，=4还表示输出维度是输入维度的4倍

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        #Conv1:1*1维度压缩
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # Conv2:3*3卷积
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # Conv:1*1恢复维度输出通道数变为expansion*planes
        self.conv3 = nn.Conv2d(planes, self.expansion*planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=15):
        super(ResNet, self).__init__()
        self.in_planes = 64  # 64
                            # 3    64
        self.conv1 = nn.Conv2d(6, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        #add attention
        # self.ca = ChannelAttention(self.in_planes)
        # self.sa = SpatialAttention()
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # add attention
        # self.ca1 = ChannelAttention(self.in_planes)
        # self.sa1 = SpatialAttention()
        # self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.linear = nn.Linear(512*block.expansion, num_classes)
        self.linear1 = nn.Linear(512 * block.expansion, num_classes)  #########





    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:  # 将每个blocks的剩下residual 结构保存在layers列表中，这样就完成了一个blocks的构造。
            layers.append(block(self.in_planes, planes, stride))  # 将每个blocks的第一个residual结构保存在layers列表中
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # print(x.shape)  # torch.Size([30, 6, 9, 9])
        out = F.relu(self.bn1(self.conv1(x)))
        # print(out.shape)  # torch.Size([30, 64, 9, 9])
        out1 = self.layer1(out)
        # print(out1.shape)  # torch.Size([30, 64, 9, 9])
        out2 = self.layer2(out1)
        # print(out2.shape)  # torch.Size([30, 128, 5, 5])
        out3 = self.layer3(out2)
        # print(out3.shape)  # torch.Size([30, 256, 3, 3])
        out4 = self.layer4(out3)
        # print(out4.shape)  # torch.Size([30, 512, 2, 2])
        out5 = F.adaptive_avg_pool2d(out4, 1)
        out5 = out5.view(out5.size(0), -1)
        out = self.linear(out5)
        out_cons = self.linear1(out5)  #########
        return out, out_cons, [out1, out2, out3, out4]
        # x = F.relu(self.bn1(self.conv1(x)))
        # # add attention
        # x = self.ca(x) * x
        # x = self.sa(x) * x
        # x = self.maxpool(x)
        # out1 = self.layer1(x)
        # out2 = self.layer2(out1)
        # out3 = self.layer3(out2)
        # out4 = self.layer4(out3)
        # # add attention
        # x = self.ca1(out4) * out4
        # x = self.sa1(x) * x
        # out5 = self.avgpool(x)
        # out5 = out5.reshape(out5.size(0), -1)
        # out = self.linear(out5)
        # out_cons = self.linear1(out5)
        # return out, out_cons, [out1, out2, out3, out4]


def ResNet18(num_classes = 15):
    return ResNet(BasicBlock, [2,2,2,2], num_classes)  

def ResNet34():
    return ResNet(BasicBlock, [3,4,6,3])

def ResNet50():
    return ResNet(Bottleneck, [3,4,6,3])

def ResNet101():
    return ResNet(Bottleneck, [3,4,23,3])

def ResNet152():
    return ResNet(Bottleneck, [3,8,36,3])
