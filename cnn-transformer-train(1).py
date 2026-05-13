import os
import pickle
import numpy as np
import pandas as pd
import scipy
from tqdm import tqdm
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, 
    classification_report, confusion_matrix, matthews_corrcoef,
    precision_score, recall_score
)
import joblib
import warnings
from dataclasses import dataclass, field
from typing import Tuple, List, Optional, Dict, Any
from scipy import signal
from scipy.signal import savgol_filter, butter, filtfilt, firwin
import adaptfilt
from concurrent.futures import ProcessPoolExecutor, as_completed
import logging
from pathlib import Path
import multiprocessing

# ==================== 深度学习库 ====================
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import optuna
from optuna.pruners import MedianPruner
from optuna.samplers import TPESampler
import copy
from collections import OrderedDict
import json
import random
from datetime import datetime
import time

warnings.filterwarnings("ignore")

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - [%(funcName)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# 获取CPU核心数用于DataLoader
NUM_WORKERS = min(multiprocessing.cpu_count(), 8)


@dataclass
class WESADConfig:
    """配置类，集中管理所有参数"""
    dataset_path: str
    subjects: List[str]
    wrist_fs: Dict[str, int] = None
    window_sec: int = 60
    stride_sec: int = 5
    seq_length: int = 10
    target_fs: int = 64
    min_window_ratio: float = 0.3
    use_lms_filter: bool = True
    lms_filter_order: int = 32
    lms_mu: float = 0.1
    use_preprocessing: bool = True
    checkpoint_enabled: bool = False
    checkpoint_path: str = "wesad_checkpoint.pkl"
    window_samples: int = None
    
    # 数据增强参数
    use_augmentation: bool = True
    noise_std: float = 0.05
    scale_range: tuple = (0.8, 1.2)
    
    # 深度学习参数
    batch_size: int = 64
    learning_rate: float = 0.0005  # 降低学习率防止NaN
    epochs: int = 50
    early_stopping_patience: int = 10
    
    # 模型架构参数
    cnn_filters: List[int] = field(default_factory=lambda: [32, 64, 128])
    cnn_kernel_sizes: List[int] = field(default_factory=lambda: [7, 5, 3])
    # Transformer 参数
    transformer_d_model: int = 256
    transformer_nhead: int = 8
    transformer_num_layers: int = 3
    transformer_dim_feedforward: int = 512
    transformer_dropout: float = 0.1
    # 通用参数
    dropout: float = 0.3
    use_focal_loss: bool = True
    focal_gamma: float = 2.0
    focal_alpha: float = 0.85  # 添加alpha参数处理类别不平衡
    channel_attention_reduction: int = 8
    use_positional_encoding: bool = True
    use_depthwise_separable: bool = True
    
    # GPU优化参数
    num_workers: int = 0  # 启用多worker
    pin_memory: bool = False  # 启用pin_memory
    use_amp: bool = False
    prefetch_factor: int = 2
    gradient_accumulation_steps: int = 1
    
    def __post_init__(self):
        if self.wrist_fs is None:
            self.wrist_fs = {'ACC': 32, 'EDA': 4, 'TEMP': 4, 'BVP': 64}
        self.original_to_binary = {1: 0, 2: 1, 3: 0}
        
        # 计算每个窗口的样本数
        self.window_samples = self.window_sec * self.target_fs
        self.n_channels = 6  # BVP, EDA, TEMP, ACC_X, ACC_Y, ACC_Z


class LMSFilter:
    """LMS自适应滤波器"""
    
    def __init__(self, filter_order: int = 32, mu: float = 0.1):
        self.filter_order = filter_order
        self.mu = mu

        
    def filter(self, signal_data: np.ndarray, desired: Optional[np.ndarray] = None) -> np.ndarray:
        try:
            signal_data = signal_data.astype(np.float64)
            
            if desired is None:
                desired = np.roll(signal_data, 1)
                desired[0] = signal_data[0]
            else:
                desired = desired.astype(np.float64)
            
            if len(signal_data) <= self.filter_order:
                return signal_data
            
            w = np.zeros(self.filter_order)
            y, e, w = adaptfilt.lms(signal_data, desired, self.filter_order, self.mu, returnCoeffs=True)
            
            filtered_signal = y
            if len(filtered_signal) < len(signal_data):
                filtered_signal = np.concatenate([signal_data[:len(signal_data)-len(filtered_signal)], filtered_signal])
            
            return filtered_signal
            
        except Exception as e:
            logger.warning(f"LMS滤波失败: {e}，返回原始信号")
            return signal_data


class Preprocessor:
    """论文SELF-CARE预处理类 - 仅做基础信号清洗"""
    
    @staticmethod
    def preprocess_wrist_acc(acc: np.ndarray, fs: int) -> np.ndarray:
        """预处理手腕ACC: FIR滤波器, 长度64, 截止频率0.4Hz"""
        try:
            nyquist = fs / 2
            cutoff = 0.4 / nyquist
            filter_order = 64
            fir_coeff = firwin(filter_order, cutoff)
            
            if acc.ndim == 2 and acc.shape[1] == 3:
                filtered = np.zeros_like(acc, dtype=np.float64)
                for i in range(3):
                    filtered[:, i] = filtfilt(fir_coeff, 1.0, acc[:, i])
                return filtered
            else:
                acc_flat = np.array(acc).flatten()
                filtered = filtfilt(fir_coeff, 1.0, acc_flat)
                return filtered
        except Exception as e:
            logger.debug(f"ACC预处理失败: {e}")
            return acc
    
    @staticmethod
    def preprocess_wrist_bvp(bvp: np.ndarray, fs: int) -> np.ndarray:
        """预处理手腕BVP: 3阶Butterworth带通滤波器 0.7-3.7Hz"""
        try:
            nyquist = fs / 2
            low = 0.7 / nyquist
            high = 3.7 / nyquist
            b, a = butter(3, [low, high], btype='band')
            filtered = filtfilt(b, a, bvp)
            return filtered
        except Exception as e:
            logger.debug(f"BVP预处理失败: {e}")
            return bvp
    
    @staticmethod
    def preprocess_wrist_eda(eda: np.ndarray, fs: int) -> np.ndarray:
        """预处理手腕EDA: 6阶Butterworth低通滤波器 1Hz"""
        try:
            nyquist = fs / 2
            cutoff = 1.0 / nyquist
            b, a = butter(6, cutoff, btype='low')
            filtered = filtfilt(b, a, eda)
            return filtered
        except Exception as e:
            logger.debug(f"EDA预处理失败: {e}")
            return eda
    
    @staticmethod
    def preprocess_wrist_temp(temp: np.ndarray) -> np.ndarray:
        """预处理手腕TEMP: Savitzky-Golay滤波器"""
        try:
            temp = np.array(temp).flatten()
            if len(temp) > 11:
                filtered = savgol_filter(temp, window_length=11, polyorder=3)
                return filtered
            return temp
        except Exception as e:
            logger.debug(f"TEMP预处理失败: {e}")
            return temp


class RandomAugment:
    """时间序列数据增强类 - 优化版，支持批量处理"""
    
    def __init__(self, noise_std=0.05, scale_range=(0.8, 1.2), p=0.5):
        self.noise_std = noise_std
        self.scale_range = scale_range
        self.p = p
        
    def __call__(self, signal: np.ndarray) -> np.ndarray:
        if random.random() > self.p:
            return signal
        
        augmented = signal.copy()
        
        if self.scale_range:
            scale = random.uniform(self.scale_range[0], self.scale_range[1])
            augmented = augmented * scale
            
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, augmented.shape)
            augmented = augmented + noise
            
        return augmented


class AdvancedWESAD:
    """WESAD数据处理类 - 输出原始信号窗口"""
    
    def __init__(self, config: WESADConfig):
        self.config = config
        self.lms_filter = LMSFilter(
            filter_order=config.lms_filter_order,
            mu=config.lms_mu
        ) if config.use_lms_filter else None
        self.preprocessor = Preprocessor()
        
    def load_subject(self, subject: str) -> Dict:
        """加载单个被试数据"""
        path = Path(self.config.dataset_path) / subject / f"{subject}.pkl"
        
        try:
            with open(path, "rb") as f:
                data = pickle.load(f, encoding='latin1')
            logger.debug(f"成功加载 {subject}")
            return data
        except FileNotFoundError:
            logger.error(f"文件不存在: {path}")
            raise
        except Exception as e:
            logger.error(f"加载 {subject} 时出错: {e}")
            raise
    
    def apply_lms_filter(self, signal_data: np.ndarray, fs: int, 
                         acc_reference: Optional[np.ndarray] = None) -> np.ndarray:
        """应用LMS滤波"""
        if self.lms_filter is None or len(signal_data) < self.config.lms_filter_order * 2:
            return signal_data

        try:
            if acc_reference is not None and len(acc_reference) == len(signal_data):
                if acc_reference.ndim == 2 and acc_reference.shape[1] == 3:
                    acc_magnitude = np.linalg.norm(acc_reference, axis=1)
                else:
                    acc_magnitude = acc_reference.flatten()
                
                min_len = min(len(signal_data), len(acc_magnitude))
                signal_data = signal_data[:min_len]
                acc_magnitude = acc_magnitude[:min_len]

                filtered_signal = self.lms_filter.filter(signal_data, acc_magnitude)
                return filtered_signal
            else:
                nyquist = fs / 2
                b, a = butter(4, [0.5/nyquist, 4/nyquist], btype='band')
                desired = filtfilt(b, a, signal_data)
                filtered = self.lms_filter.filter(signal_data, desired)
                return filtered

        except Exception as e:
            logger.warning(f"LMS滤波应用失败: {e}，返回原始信号")
            return signal_data
    
    def resample_signal(self, signal: np.ndarray, orig_fs: int, target_fs: int) -> np.ndarray:
        """将信号重采样到目标频率"""
        if orig_fs == target_fs:
            return signal
        
        orig_len = len(signal)
        target_len = int(orig_len * target_fs / orig_fs)
        resampled = scipy.signal.resample(signal, target_len)
        return resampled
    
    def validate_window(self, signal_window: np.ndarray) -> bool:
        """验证窗口数据是否有效"""
        if len(signal_window) < self.config.window_samples * 0.5:
            return False
        if np.std(signal_window) < 1e-6:
            return False
        return True
    
    def process_subject_raw(self, subject: str) -> Tuple[List[np.ndarray], List[int], List[int]]:
        """处理单个被试数据 - 输出原始信号窗口"""
        try:
            data = self.load_subject(subject)
        except Exception as e:
            logger.error(f"处理 {subject} 失败: {e}")
            return [], [], []
        
        bvp_raw = np.array(data["signal"]["wrist"]["BVP"]).flatten()
        eda_raw = np.array(data["signal"]["wrist"]["EDA"]).flatten()
        temp_raw = np.array(data["signal"]["wrist"]["TEMP"]).flatten()
        acc_raw = np.array(data["signal"]["wrist"]["ACC"])
        
        if len(bvp_raw) == 0:
            logger.warning(f"{subject} BVP信号为空")
            return [], [], []
        
        # 应用预处理
        if self.config.use_preprocessing:
            if len(acc_raw) > 0:
                acc = self.preprocessor.preprocess_wrist_acc(acc_raw, self.config.wrist_fs["ACC"])
            else:
                acc = acc_raw
            
            bvp = self.preprocessor.preprocess_wrist_bvp(bvp_raw, self.config.wrist_fs["BVP"])
            
            if self.config.use_lms_filter and len(bvp) > self.config.lms_filter_order * 2:
                if acc.ndim == 2 and acc.shape[1] == 3:
                    acc_for_reference = np.linalg.norm(acc, axis=1)
                else:
                    acc_for_reference = acc.flatten()
                bvp = self.apply_lms_filter(bvp, self.config.wrist_fs["BVP"], acc_for_reference)
            
            eda = self.preprocessor.preprocess_wrist_eda(eda_raw, self.config.wrist_fs["EDA"])
            temp = self.preprocessor.preprocess_wrist_temp(temp_raw)
        else:
            acc = acc_raw
            bvp = bvp_raw
            eda = eda_raw
            temp = temp_raw
        
        # 重采样
        target_fs = self.config.target_fs
        
        bvp_resampled = self.resample_signal(bvp, self.config.wrist_fs["BVP"], target_fs)
        eda_resampled = self.resample_signal(eda, self.config.wrist_fs["EDA"], target_fs)
        temp_resampled = self.resample_signal(temp, self.config.wrist_fs["TEMP"], target_fs)
        
        if acc.ndim == 2 and acc.shape[1] == 3:
            acc_x = self.resample_signal(acc[:, 0], self.config.wrist_fs["ACC"], target_fs)
            acc_y = self.resample_signal(acc[:, 1], self.config.wrist_fs["ACC"], target_fs)
            acc_z = self.resample_signal(acc[:, 2], self.config.wrist_fs["ACC"], target_fs)
            acc_resampled = np.stack([acc_x, acc_y, acc_z], axis=1)
        else:
            if acc.ndim == 1 and len(acc) % 3 == 0:
                acc = acc.reshape(-1, 3)
                acc_x = self.resample_signal(acc[:, 0], self.config.wrist_fs["ACC"], target_fs)
                acc_y = self.resample_signal(acc[:, 1], self.config.wrist_fs["ACC"], target_fs)
                acc_z = self.resample_signal(acc[:, 2], self.config.wrist_fs["ACC"], target_fs)
                acc_resampled = np.stack([acc_x, acc_y, acc_z], axis=1)
            else:
                logger.warning(f"{subject} ACC格式异常，跳过")
                return [], [], []
        
        min_len = min(len(bvp_resampled), len(eda_resampled), len(temp_resampled), len(acc_resampled))
        bvp_resampled = bvp_resampled[:min_len]
        eda_resampled = eda_resampled[:min_len]
        temp_resampled = temp_resampled[:min_len]
        acc_resampled = acc_resampled[:min_len]
        
        # 获取标签
        labels = np.array(data["label"])
        label_indices = np.linspace(0, len(labels) - 1, min_len).astype(int)
        labels_resampled = labels[label_indices]
        
        # 切分成窗口
        window_size = self.config.window_samples
        stride = int(self.config.stride_sec * target_fs)
        
        signals_list = []
        labels_list = []
        groups_list = []
        
        valid_windows = 0
        invalid_windows = 0
        tied_windows = 0
        
        for start in range(0, min_len - window_size, stride):
            end = start + window_size
            
            bvp_win = bvp_resampled[start:end]
            eda_win = eda_resampled[start:end]
            temp_win = temp_resampled[start:end]
            acc_win = acc_resampled[start:end]
            
            window_labels = labels_resampled[start:end]
            valid_mask = np.isin(window_labels, [1, 2, 3])
            valid_labels = window_labels[valid_mask]
            
            if len(valid_labels) == 0:
                invalid_windows += 1
                continue
            
            stress_count = np.sum(valid_labels == 2)
            non_stress_count = len(valid_labels) - stress_count
            
            if stress_count > non_stress_count:
                binary_label = 1
            elif stress_count < non_stress_count:
                binary_label = 0
            else:
                binary_label = 0
                tied_windows += 1
            
            if not self.validate_window(bvp_win):
                invalid_windows += 1
                continue
            
            if acc_win.ndim == 2 and acc_win.shape[1] == 3:
                multi_channel_signal = np.stack([
                    bvp_win, eda_win, temp_win,
                    acc_win[:, 0], acc_win[:, 1], acc_win[:, 2]
                ], axis=0)
            else:
                multi_channel_signal = np.stack([
                    bvp_win, eda_win, temp_win,
                    acc_win.flatten()[:window_size],
                    np.zeros(window_size), np.zeros(window_size)
                ], axis=0)[:, :window_size]
            
            signals_list.append(multi_channel_signal)
            labels_list.append(binary_label)
            groups_list.append(int(subject[1:]))
            valid_windows += 1
        
        logger.info(f"{subject}: 有效窗口={valid_windows}, 无效窗口={invalid_windows}, 平票窗口={tied_windows}")
        
        return signals_list, labels_list, groups_list


class SequenceRawDataset(Dataset):
    """为CNN+Transformer准备的序列数据集 - 添加数据归一化"""
    
    def __init__(self, signals, labels, groups, seq_length, config, transform=None, normalize=True):
        if len(signals) == 0:
            raise ValueError("输入信号为空")
    
    # 检查输入数据
        if np.isnan(signals).any() or np.isinf(signals).any():
            logger.warning("输入信号包含NaN/Inf，正在清理...")
            signals = np.nan_to_num(signals, nan=0.0, posinf=0.0, neginf=0.0)
        self.seq_length = seq_length
        self.config = config
        self.transform = transform
        
        self.sequences = []
        self.labels = []
        self.groups = []
        
        unique_groups = np.unique(groups)
        
        for group in unique_groups:
            group_mask = groups == group
            group_signals = signals[group_mask]
            group_labels = labels[group_mask]
            
            for i in range(0, len(group_signals) - seq_length + 1):
                seq_signals = group_signals[i:i+seq_length]
                seq_labels = group_labels[i:i+seq_length]
                
                if len(np.unique(seq_labels)) == 1:
                    self.sequences.append(seq_signals)
                    self.labels.append(seq_labels[-1])
                    self.groups.append(group)
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.labels = np.array(self.labels)
        self.groups = np.array(self.groups)
        
        # 添加数据归一化
        if normalize:
            # 按通道计算均值和标准差
            self.mean = np.mean(self.sequences, axis=(0, 1, 3), keepdims=True)
            self.std = np.std(self.sequences, axis=(0, 1, 3), keepdims=True) + 1e-8
            self.sequences = (self.sequences - self.mean) / self.std
            logger.info(f"数据归一化: mean={self.mean[0,0,0,0]:.4f}, std={self.std[0,0,0,0]:.4f}")
        
        logger.info(f"创建序列数据集: {len(self.sequences)} 个序列")
        logger.info(f"序列形状: {self.sequences.shape}")
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        label = self.labels[idx]
        
        if self.transform is not None:
            augmented_seq = []
            for i in range(seq.shape[0]):
                window = seq[i]
                augmented_window = self.transform(window)
                augmented_seq.append(augmented_window)
            seq = np.stack(augmented_seq, axis=0)
        
        return torch.FloatTensor(seq), torch.LongTensor([label])[0]


# ==================== 优化版多模态CNN+Transformer模型 ====================

class ChannelAttention(nn.Module):
    """通道注意力模块"""
    
    def __init__(self, channel, reduction=8):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


class ModalAttention(nn.Module):
    """模态注意力模块 - 学习不同模态的重要性权重"""
    
    def __init__(self, n_modals=6, d_model=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(d_model * n_modals, d_model),
            nn.ReLU(),
            nn.Linear(d_model, n_modals),
            nn.Softmax(dim=-1)
        )
        self.n_modals = n_modals
        
    def forward(self, modal_features):
        # modal_features: [batch, n_modals, d_model]
        batch_size, n_modals, d_model = modal_features.shape
        
        # 计算注意力权重
        concat_features = modal_features.view(batch_size, -1)  # [batch, n_modals * d_model]
        weights = self.attention(concat_features)  # [batch, n_modals]
        weights = weights.unsqueeze(-1)  # [batch, n_modals, 1]
        
        # 加权融合
        fused = (modal_features * weights).sum(dim=1)  # [batch, d_model]
        
        return fused, weights


class PositionalEncoding(nn.Module):
    """可学习的位置编码"""
    
    def __init__(self, d_model, max_len=20):
        super().__init__()
        self.position_emb = nn.Embedding(max_len, d_model)
        self.register_buffer('position_ids', torch.arange(max_len))
        
    def forward(self, x):
        seq_len = x.size(1)
        position_ids = self.position_ids[:seq_len].unsqueeze(0)
        position_embeddings = self.position_emb(position_ids)
        return x + position_embeddings


class FocalLoss(nn.Module):
    """改进的焦点损失函数 - 支持alpha参数处理类别不平衡"""
    
    def __init__(self, alpha=0.25, gamma=2.0, weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        
    def forward(self, pred, target):
        ce_loss = F.cross_entropy(pred, target, reduction='none', weight=self.weight)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()


class DepthwiseSeparableConv1d(nn.Module):
    """深度可分离卷积"""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size, 
            stride=stride, padding=padding, groups=in_channels, bias=False
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


class MultiModalCNNEncoder(nn.Module):
    """多模态CNN编码器 - 为每个模态独立提取特征"""
    
    def __init__(self, n_channels=6, window_len=3840, cnn_filters=[32, 64, 128],
                 cnn_kernel_sizes=[7, 5, 3], dropout=0.1, use_depthwise_separable=True):
        super().__init__()
        
        self.n_channels = n_channels
        self.cnn_filters = cnn_filters
        self.cnn_kernel_sizes = cnn_kernel_sizes
        
        # 为每个模态创建独立的CNN编码器
        self.modal_encoders = nn.ModuleList()
        
        for channel_idx in range(n_channels):
            layers = []
            in_channels = 1  # 每个模态是单通道
            
            for i, (out_channels, kernel_size) in enumerate(zip(cnn_filters, cnn_kernel_sizes)):
                if use_depthwise_separable:
                    conv_layer = DepthwiseSeparableConv1d(
                        in_channels, out_channels, kernel_size, 
                        stride=2, padding=kernel_size//2
                    )
                else:
                    conv_layer = nn.Conv1d(
                        in_channels, out_channels, kernel_size, 
                        stride=2, padding=kernel_size//2
                    )
                
                layers.extend([
                    conv_layer,
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(),
                    nn.Dropout(dropout)
                ])
                in_channels = out_channels
            
            self.modal_encoders.append(nn.Sequential(*layers))
        
        # 计算CNN输出特征维度
        self.cnn_out_channels = cnn_filters[-1]
        cnn_out_len = window_len
        for _ in range(len(cnn_filters)):
            cnn_out_len = cnn_out_len // 2
        self.cnn_out_len = cnn_out_len
        self.feature_dim = self.cnn_out_channels * self.cnn_out_len
        
        logger.info(f"多模态CNN编码器: 每个模态输出 {self.cnn_out_channels} × {self.cnn_out_len} = {self.feature_dim}")
    
    def forward(self, x):
        """
        x: [batch * seq_len, n_channels, window_len]
        returns: [batch * seq_len, n_channels, feature_dim]
        """
        batch_seq, n_channels, window_len = x.shape
        modal_features = []
        
        for channel_idx in range(n_channels):
            # 提取单模态信号
            modal_signal = x[:, channel_idx:channel_idx+1, :]  # [batch*seq, 1, window_len]
            
            # 通过CNN编码器
            encoded = self.modal_encoders[channel_idx](modal_signal)  # [batch*seq, cnn_out_channels, cnn_out_len]
            
            # 展平
            encoded_flat = encoded.view(batch_seq, -1)  # [batch*seq, feature_dim]
            modal_features.append(encoded_flat)
        
        # 堆叠模态特征
        modal_features = torch.stack(modal_features, dim=1)  # [batch*seq, n_channels, feature_dim]
        
        return modal_features


class EndToEndCNNTransformer(nn.Module):
    """
    优化版端到端CNN+Transformer模型（修复版）
    特点：
    1. 多模态独立编码
    2. 模态注意力融合
    3. 混合精度训练支持
    """
    
    def __init__(self,
                 n_channels=6,
                 window_len=3840,
                 seq_len=10,
                 cnn_filters=[32, 64, 128],
                 cnn_kernel_sizes=[7, 5, 3],
                 d_model=256,
                 nhead=8,
                 num_layers=3,
                 dim_feedforward=512,
                 dropout=0.1,
                 use_focal_loss=True,
                 focal_gamma=2.0,
                 focal_alpha=0.7,
                 channel_attention_reduction=8,
                 use_positional_encoding=True,
                 use_depthwise_separable=True):
        
        super().__init__()
        
        self.n_channels = n_channels
        self.window_len = window_len
        self.seq_len = seq_len
        self.use_focal_loss = use_focal_loss
        self.focal_gamma = focal_gamma
        self.focal_alpha = focal_alpha
        self.use_positional_encoding = use_positional_encoding
        self.d_model = d_model
        
        # ===== 1. 多模态CNN编码器 =====
        self.modal_cnn = MultiModalCNNEncoder(
            n_channels=n_channels,
            window_len=window_len,
            cnn_filters=cnn_filters,
            cnn_kernel_sizes=cnn_kernel_sizes,
            dropout=dropout,
            use_depthwise_separable=use_depthwise_separable
        )
        self.cnn_feature_dim = self.modal_cnn.feature_dim
        
        # ===== 2. 模态注意力融合 =====
        self.modal_attention = ModalAttention(n_modals=n_channels, d_model=d_model)
        
        # ===== 3. 特征投影层 =====
        self.feature_projection = nn.Linear(self.cnn_feature_dim, d_model)
        
        # ===== 4. 位置编码 =====
        if self.use_positional_encoding:
            self.positional_encoding = PositionalEncoding(d_model=d_model, max_len=seq_len)
        
        # ===== 5. Transformer编码器 =====
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # ===== 6. 分类头 =====
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0, std=0.01)
        
        for p in self.transformer_encoder.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def forward(self, x):
        """
        x: [batch, seq_len, n_channels, window_len]
        """
        batch_size, seq_len, n_channels, window_len = x.shape
        
        # === Step 1: 合并batch和seq维度进行CNN处理 ===
        x_cnn = x.view(batch_size * seq_len, n_channels, window_len)
        
        # === Step 2: 多模态CNN编码 ===
        modal_features = self.modal_cnn(x_cnn)  # [batch*seq, n_channels, feature_dim]
        
        # === Step 3: 投影到d_model维度 ===
        projected = self.feature_projection(modal_features)  # [batch*seq, n_channels, d_model]
        
        # === Step 4: 模态注意力融合 ===
        fused_features, attention_weights = self.modal_attention(projected)  # [batch*seq, d_model]
        
        # === Step 5: 重塑回序列形式 ===
        seq_features = fused_features.view(batch_size, seq_len, self.d_model)
        
        # === Step 6: 位置编码 ===
        if self.use_positional_encoding:
            seq_features = self.positional_encoding(seq_features)
        
        # === Step 7: Transformer编码 ===
        transformer_out = self.transformer_encoder(seq_features)
        
        # === Step 8: 全局平均池化 ===
        pooled = transformer_out.mean(dim=1)
        
        # === Step 9: 分类 ===
        output = self.classifier(pooled)
        
        return output, attention_weights
    
    def get_loss(self, pred, target):
        """根据配置获取损失函数 - 修复类别不平衡"""
        if self.use_focal_loss:
            # 使用改进的Focal Loss
            criterion = FocalLoss(alpha=self.focal_alpha, gamma=self.focal_gamma)
        else:
            # 计算类别权重
            class_counts = torch.bincount(target)
            if len(class_counts) > 1 and class_counts[0] > 0 and class_counts[1] > 0:
                # 计算权重：多数类权重小，少数类权重大
                weight = class_counts[0].float() / class_counts[1].float()
                weight = torch.tensor([1.0, weight]).to(target.device)
                # 限制权重最大为3，避免过激
                weight = torch.clamp(weight, max=3.0)
            else:
                weight = None
            criterion = nn.CrossEntropyLoss(weight=weight)
        
        return criterion(pred, target)


# ==================== 优化版训练函数 ====================

class Trainer:
    """训练器 - 封装训练逻辑，优化GPU利用率"""
    
    def __init__(self, model, device, config, writer=None):
        self.model = model
        self.device = device
        self.config = config
        self.writer = writer
        
        self.scaler = GradScaler() if config.use_amp else None
        self.best_val_acc = 0
        self.best_val_f1 = 0
        self.best_model_state = None
        self.best_optimizer_state = None
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.val_f1s = []
        
    def train_epoch(self, dataloader, optimizer, epoch_num=None):
        """训练一个epoch - 修复NaN问题"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        # NaN检测标志
        nan_detected = False
        valid_batches = 0
        
        epoch_str = f"Epoch {epoch_num}/{self.config.epochs}" if epoch_num else "训练"
        pbar = tqdm(dataloader, desc=f"{epoch_str} - 训练", leave=False, ncols=100)
        
        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.to(self.device, non_blocking=True)
            batch_y = batch_y.to(self.device, non_blocking=True)
            
            # 检查输入是否有NaN或Inf
            if torch.isnan(batch_x).any() or torch.isinf(batch_x).any():
                logger.warning(f"输入数据包含NaN/Inf at batch {batch_idx}，跳过")
                continue
            
            optimizer.zero_grad()
            
            if self.config.use_amp and self.scaler is not None:
                with autocast():
                    outputs, _ = self.model(batch_x)
                    loss = self.model.get_loss(outputs, batch_y)
                
                # 检查loss
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"Loss is NaN/Inf at epoch {epoch_num}, batch {batch_idx}")
                    nan_detected = True
                    continue
                
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                
                # 梯度裁剪（降低阈值）
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                
                # 检查梯度
                grad_norm = 0
                for p in self.model.parameters():
                    if p.grad is not None:
                        grad_norm += p.grad.norm().item() ** 2
                grad_norm = grad_norm ** 0.5
                if grad_norm > 10 or np.isnan(grad_norm) or np.isinf(grad_norm):
                    logger.warning(f"梯度异常: {grad_norm}，跳过更新")
                    continue
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                outputs, _ = self.model(batch_x)
                loss = self.model.get_loss(outputs, batch_y)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    logger.warning(f"Loss is NaN/Inf at epoch {epoch_num}, batch {batch_idx}")
                    nan_detected = True
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=0.5)
                optimizer.step()
            
            total_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch_y.cpu().numpy())
            valid_batches += 1
            
            avg_loss = total_loss / valid_batches if valid_batches > 0 else float('nan')
            batch_acc = accuracy_score(batch_y.cpu().numpy(), preds.cpu().numpy())
            pbar.set_postfix({
                'loss': f'{avg_loss:.4f}' if not np.isnan(avg_loss) else 'nan',
                'acc': f'{batch_acc:.4f}',
                'lr': f'{optimizer.param_groups[0]["lr"]:.6f}'
            })
        
        pbar.close()
        
        # 如果检测到NaN，降低学习率
        if nan_detected:
            logger.warning("检测到NaN/Inf，降低学习率")
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 0.5
        
        if valid_batches == 0:
            logger.error("没有有效的训练批次")
            return float('nan'), 0.0
        
        avg_loss = total_loss / valid_batches
        accuracy = accuracy_score(all_labels, all_preds) if all_labels else 0.0
        
        return avg_loss, accuracy
    
    def validate(self, dataloader, desc="验证"):
        """验证一个epoch - 修复缺失的键"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        all_probs = []
        
        pbar = tqdm(dataloader, desc=desc, leave=False, ncols=100)
        
        with torch.no_grad():
            for batch_x, batch_y in pbar:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs, _ = self.model(batch_x)
                loss = self.model.get_loss(outputs, batch_y)
                
                total_loss += loss.item()
                probs = F.softmax(outputs, dim=1)
                preds = torch.argmax(outputs, dim=1)
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch_y.cpu().numpy())
                all_probs.extend(probs[:, 1].cpu().numpy())
                
                pbar.set_postfix({'loss': f'{total_loss/len(dataloader):.4f}'})
        
        pbar.close()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = accuracy_score(all_labels, all_preds)
        cm = confusion_matrix(all_labels, all_preds)
        f1_binary = f1_score(all_labels, all_preds, average='binary', zero_division=0)
        f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        f1_weighted = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
        precision = precision_score(all_labels, all_preds, average='binary', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='binary', zero_division=0)
        
        # 特异性
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        else:
            specificity = 0.0
        
        mcc = matthews_corrcoef(all_labels, all_preds)
        
        try:
            auc = roc_auc_score(all_labels, all_probs)
        except:
            auc = 0.5
        
        return {
            'loss': avg_loss,
            'accuracy': accuracy,
            'f1_binary': f1_binary,
            'f1_macro': f1_macro,
            'f1_weighted': f1_weighted,
            'precision': precision,
            'recall': recall,
            'specificity': specificity,
            'mcc': mcc,
            'auc': auc,
            'confusion_matrix': cm,
            'predictions': all_preds,
            'true_labels': all_labels,
            'probabilities': all_probs
        }
    
    def train(self, train_loader, val_loader, optimizer, scheduler=None):
        """完整训练流程"""
        
        for epoch in range(self.config.epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, epoch_num=epoch+1)
            
            # 如果训练失败，跳过验证
            if np.isnan(train_loss):
                logger.error(f"Epoch {epoch+1} 训练失败，训练停止")
                break
            
            # 验证
            val_metrics = self.validate(val_loader, desc=f"Epoch {epoch+1}/{self.config.epochs} - 验证")
            
            if scheduler is not None:
                scheduler.step()
            
            # 记录到TensorBoard
            if self.writer is not None:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
                self.writer.add_scalar('Accuracy/train', train_acc, epoch)
                self.writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
                self.writer.add_scalar('F1_binary/val', val_metrics['f1_binary'], epoch)
                self.writer.add_scalar('F1_macro/val', val_metrics['f1_macro'], epoch)
                self.writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
                self.writer.add_scalar('MCC/val', val_metrics['mcc'], epoch)
            
            self.train_losses.append(train_loss)
            self.val_losses.append(val_metrics['loss'])
            self.train_accs.append(train_acc)
            self.val_accs.append(val_metrics['accuracy'])
            self.val_f1s.append(val_metrics['f1_binary'])
            
            # 早停检查
            if val_metrics['f1_binary'] > self.best_val_f1:
                self.best_val_f1 = val_metrics['f1_binary']
                self.best_val_acc = val_metrics['accuracy']
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.best_optimizer_state = copy.deepcopy(optimizer.state_dict())
                self.patience_counter = 0
                logger.info(f"Epoch {epoch+1}: 新最佳模型! F1={self.best_val_f1:.4f}, Acc={self.best_val_acc:.4f}")
            else:
                self.patience_counter += 1
                if self.patience_counter >= self.config.early_stopping_patience:
                    logger.info(f"早停于 epoch {epoch+1}")
                    break
            
            logger.info(f"Epoch {epoch+1}/{self.config.epochs}: "
                       f"Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
                       f"Val Loss={val_metrics['loss']:.4f}, Val Acc={val_metrics['accuracy']:.4f}, "
                       f"Val F1={val_metrics['f1_binary']:.4f}, Val AUC={val_metrics['auc']:.4f}, "
                       f"Val MCC={val_metrics['mcc']:.4f}")
        
        # 恢复最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        return self.model


# ==================== 数据划分函数 ====================

def temporal_train_val_split(signals, labels, groups, val_ratio=0.15):
    """按时间顺序划分训练集和验证集"""
    train_idx = []
    val_idx = []
    
    unique_groups = np.unique(groups)
    
    for group in unique_groups:
        group_mask = groups == group
        group_indices = np.where(group_mask)[0]
        
        n_samples = len(group_indices)
        val_size = max(1, int(n_samples * val_ratio))
        val_size = min(val_size, n_samples - 1)
        
        if val_size <= 0 or val_size >= n_samples:
            train_idx.extend(group_indices)
        else:
            train_idx.extend(group_indices[:-val_size])
            val_idx.extend(group_indices[-val_size:])
    
    return np.array(train_idx), np.array(val_idx)

# ==================== 评估函数 ====================

def compute_detailed_metrics(true_labels, pred_labels, probs=None):
    """计算详细的评估指标"""
    metrics = {
        'accuracy': accuracy_score(true_labels, pred_labels),
        'precision': precision_score(true_labels, pred_labels, average='binary', zero_division=0),
        'recall': recall_score(true_labels, pred_labels, average='binary', zero_division=0),
        'f1_binary': f1_score(true_labels, pred_labels, average='binary', zero_division=0),
        'f1_macro': f1_score(true_labels, pred_labels, average='macro', zero_division=0),
        'f1_weighted': f1_score(true_labels, pred_labels, average='weighted', zero_division=0),
        'mcc': matthews_corrcoef(true_labels, pred_labels),
        'confusion_matrix': confusion_matrix(true_labels, pred_labels)
    }
    
    # 计算特异性
    cm = metrics['confusion_matrix']
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        metrics['specificity'] = 0.0
    
    if probs is not None:
        try:
            metrics['auc'] = roc_auc_score(true_labels, probs)
        except ValueError:
            metrics['auc'] = 0.5
    
    return metrics


def plot_confusion_matrix(cm, class_names=['非压力', '压力'], save_path=None):
    """绘制混淆矩阵"""
    import matplotlib.pyplot as plt
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    
    ax.set(xticks=np.arange(cm.shape[1]),
           yticks=np.arange(cm.shape[0]),
           xticklabels=class_names,
           yticklabels=class_names,
           title='Confusion Matrix',
           ylabel='True Label',
           xlabel='Predicted Label')
    
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    
    fmt = 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    
    fig.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# ==================== 主函数 ====================

def main():
    """主函数"""
    
    # 基础配置（启用多worker和pin_memory）
    config = WESADConfig(
        dataset_path=r"C:\Users\Project_Uplift\Desktop\archive\WESAD",
        subjects=[f"S{i}" for i in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]],
        window_sec=60,
        stride_sec=5,
        seq_length=10,
        target_fs=64,
        use_lms_filter=True,
        use_preprocessing=True,
        checkpoint_enabled=False,
        checkpoint_path="wesad_raw_checkpoint.pkl",
        use_augmentation=True,
        noise_std=0.05,
        scale_range=(0.8, 1.2),
        batch_size=64,
        learning_rate=0.0005,  # 降低学习率
        epochs=50,
        early_stopping_patience=10,
        # 模型参数
        cnn_filters=[32, 64, 128],
        cnn_kernel_sizes=[7, 5, 3],
        transformer_d_model=256,
        transformer_nhead=8,
        transformer_num_layers=3,
        transformer_dim_feedforward=512,
        transformer_dropout=0.1,
        dropout=0.3,
        use_focal_loss=True,
        focal_gamma=2.0,
        focal_alpha=0.7,  # 添加alpha参数
        channel_attention_reduction=8,
        use_positional_encoding=True,
        use_depthwise_separable=True,
        # GPU优化参数 - 启用多worker和pin_memory
        num_workers=0,
        pin_memory=False,
        prefetch_factor=2
    )
    
    logger.info("="*60)
    logger.info("WESAD压力检测系统 - 优化版CNN+Transformer模型（修复版）")
    logger.info(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*60)
    logger.info(f"数据集路径: {config.dataset_path}")
    logger.info(f"被试数量: {len(config.subjects)}")
    logger.info(f"窗口大小: {config.window_sec}秒, 步长: {config.stride_sec}秒")
    logger.info(f"目标采样率: {config.target_fs}Hz")
    logger.info(f"每个窗口样本数: {config.window_samples}")
    logger.info(f"通道数: 6 (BVP, EDA, TEMP, ACC_X, ACC_Y, ACC_Z)")
    logger.info(f"序列长度: {config.seq_length}个连续窗口")
    logger.info(f"数据增强: {config.use_augmentation}")
    logger.info(f"混合精度训练: {config.use_amp}")
    logger.info(f"DataLoader workers: {config.num_workers}")
    logger.info(f"学习率: {config.learning_rate}")
    logger.info("="*60)
    
    # 检查数据集路径
    if not Path(config.dataset_path).exists():
        logger.error(f"数据集路径不存在: {config.dataset_path}")
        return
    
    # 数据处理
    processor = AdvancedWESAD(config)
    
    checkpoint_data = None
    if config.checkpoint_enabled:
        try:
            with open(config.checkpoint_path, 'rb') as f:
                checkpoint_data = pickle.load(f)
            logger.info("从检查点恢复数据")
        except:
            pass
    
    if checkpoint_data:
        all_signals = checkpoint_data['signals']
        all_labels = checkpoint_data['labels']
        all_groups = checkpoint_data['groups']
        processed_subjects = checkpoint_data.get('processed_subjects', [])
        remaining_subjects = [s for s in config.subjects if s not in processed_subjects]
    else:
        all_signals = []
        all_labels = []
        all_groups = []
        processed_subjects = []
        remaining_subjects = config.subjects
    
    if remaining_subjects:
        logger.info(f"开始处理剩余 {len(remaining_subjects)} 个被试...")
        
        for subject in tqdm(remaining_subjects, desc="处理被试"):
            try:
                signals_list, labels_list, groups_list = processor.process_subject_raw(subject)
                if len(signals_list) > 0:
                    all_signals.extend(signals_list)
                    all_labels.extend(labels_list)
                    all_groups.extend(groups_list)
                    processed_subjects.append(subject)
                    
                    if config.checkpoint_enabled and len(processed_subjects) % 3 == 0:
                        with open(config.checkpoint_path, 'wb') as f:
                            pickle.dump({
                                'signals': all_signals,
                                'labels': all_labels,
                                'groups': all_groups,
                                'processed_subjects': processed_subjects
                            }, f)
            except Exception as e:
                logger.error(f"处理 {subject} 时出错: {e}")
    
    if not all_signals:
        logger.error("没有有效数据！")
        return
    
    signals = np.array(all_signals, dtype=np.float32)
    labels = np.array(all_labels)
    groups = np.array(all_groups)
    
    logger.info("="*60)
    logger.info("数据处理完成")
    logger.info(f"总样本数: {len(signals)}")
    logger.info(f"信号形状: {signals.shape}")
    logger.info(f"类别分布: 非压力={np.sum(labels==0)} ({np.sum(labels==0)/len(labels)*100:.1f}%), "
                f"压力={np.sum(labels==1)} ({np.sum(labels==1)/len(labels)*100:.1f}%)")
    logger.info("="*60)
    
    # 保存处理后的数据
    output_dir = Path("./processed_data_raw")
    output_dir.mkdir(exist_ok=True)
    np.savez(output_dir / "raw_signals.npz", signals=signals, labels=labels, groups=groups)
    
    # 创建序列数据集（启用归一化）
    transform = RandomAugment(noise_std=config.noise_std, scale_range=config.scale_range) if config.use_augmentation else None
    
    full_dataset = SequenceRawDataset(
        signals, labels, groups,
        seq_length=config.seq_length,
        config=config,
        transform=transform,
        normalize=True  # 启用数据归一化
    )
    
    # 按时间顺序划分训练/验证集
    train_indices, val_indices = temporal_train_val_split(signals, labels, groups, val_ratio=0.15)
    # 确保索引在有效范围内
    train_indices = train_indices[train_indices < len(full_dataset)]
    val_indices = val_indices[val_indices < len(full_dataset)]
    
    train_dataset = torch.utils.data.Subset(full_dataset, train_indices)
    val_dataset = torch.utils.data.Subset(full_dataset, val_indices)
    
    logger.info(f"训练集大小: {len(train_dataset)}, 验证集大小: {len(val_dataset)}")
    
    # 创建DataLoader（优化GPU利用率）
    if config.num_workers > 0:
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size, 
            shuffle=True,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            persistent_workers=True
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.batch_size, 
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
            prefetch_factor=config.prefetch_factor,
            persistent_workers=True
        )
    else:
        train_loader = DataLoader(
            train_dataset, 
            batch_size=config.batch_size, 
            shuffle=True,
            num_workers=0,
            pin_memory=config.pin_memory
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=config.batch_size, 
            shuffle=False,
            num_workers=0,
            pin_memory=config.pin_memory
        )
    
    # 创建模型
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name()}")
        logger.info(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    model = EndToEndCNNTransformer(
        n_channels=config.n_channels,
        window_len=config.window_samples,
        seq_len=config.seq_length,
        cnn_filters=config.cnn_filters,
        cnn_kernel_sizes=config.cnn_kernel_sizes,
        d_model=config.transformer_d_model,
        nhead=config.transformer_nhead,
        num_layers=config.transformer_num_layers,
        dim_feedforward=config.transformer_dim_feedforward,
        dropout=config.transformer_dropout,
        use_focal_loss=config.use_focal_loss,
        focal_gamma=config.focal_gamma,
        focal_alpha=config.focal_alpha,
        channel_attention_reduction=config.channel_attention_reduction,
        use_positional_encoding=config.use_positional_encoding,
        use_depthwise_separable=config.use_depthwise_separable
    ).to(device)
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"模型参数总数: {total_params:,}")
    logger.info(f"可训练参数: {trainable_params:,}")
    
    # 创建优化器和调度器
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=1e-4)
    
    # 使用OneCycleLR调度器（包含预热）
    from torch.optim.lr_scheduler import OneCycleLR
    scheduler = OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        steps_per_epoch=len(train_loader),
        epochs=config.epochs,
        pct_start=0.1  # 10%的epoch用于预热
    )
    
    # 创建TensorBoard writer
    log_dir = Path("./logs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir)
    logger.info(f"TensorBoard日志目录: {log_dir}")
    
    # 训练
    trainer = Trainer(model, device, config, writer)
    model = trainer.train(train_loader, val_loader, optimizer, scheduler)
    
    # 最终验证
    logger.info("\n" + "="*60)
    logger.info("最终验证结果")
    val_metrics = trainer.validate(val_loader, desc="最终验证")
    from sklearn.metrics import precision_recall_curve

    # val_metrics 中已经包含了验证集的概率和真实标签
    y_true = val_metrics['true_labels']
    y_proba = val_metrics['probabilities']   # 模型输出的压力类概率

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)

    # 计算每个阈值对应的 F1 分数
    f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if len(thresholds) > 0 else 0.5
    best_f1 = f1_scores[best_idx]

    logger.info(f"最佳阈值: {best_threshold:.3f}, 对应 F1: {best_f1:.3f}")

    # 可选：打印不同阈值下的精确率和召回率
    logger.info("阈值\t精确率\t召回率")
    for t, p, r in zip(thresholds[::10], precisions[::10], recalls[::10]):
        logger.info(f"{t:.2f}\t{p:.3f}\t{r:.3f}")

    # 将最佳阈值保存到配置或结果文件中
    results['best_threshold'] = best_threshold
    with open(model_dir / "final_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"准确率: {val_metrics['accuracy']:.4f}")
    logger.info(f"F1分数 (binary): {val_metrics['f1_binary']:.4f}")
    logger.info(f"F1分数 (macro): {val_metrics['f1_macro']:.4f}")
    logger.info(f"精确率: {val_metrics['precision']:.4f}")
    logger.info(f"召回率: {val_metrics['recall']:.4f}")
    logger.info(f"特异性: {val_metrics['specificity']:.4f}")
    logger.info(f"MCC: {val_metrics['mcc']:.4f}")
    logger.info(f"AUC: {val_metrics['auc']:.4f}")
    logger.info("\n分类报告:")
    logger.info(classification_report(val_metrics['true_labels'], val_metrics['predictions'], 
                                      target_names=['非压力', '压力']))
    logger.info(f"混淆矩阵:\n{val_metrics['confusion_matrix']}")
    
    # 保存模型
    model_dir = Path("C:/models_cnn_transformer_optimized")
    model_dir.mkdir(exist_ok=True)
    
    # 保存完整检查点
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.best_optimizer_state,
        'config': {
            'n_channels': config.n_channels,
            'window_len': config.window_samples,
            'seq_length': config.seq_length,
            'cnn_filters': config.cnn_filters,
            'cnn_kernel_sizes': config.cnn_kernel_sizes,
            'd_model': config.transformer_d_model,
            'nhead': config.transformer_nhead,
            'num_layers': config.transformer_num_layers,
            'dim_feedforward': config.transformer_dim_feedforward,
            'dropout': config.transformer_dropout,
            'use_focal_loss': config.use_focal_loss,
            'focal_gamma': config.focal_gamma,
            'focal_alpha': config.focal_alpha,
            'channel_attention_reduction': config.channel_attention_reduction,
            'use_positional_encoding': config.use_positional_encoding,
            'use_depthwise_separable': config.use_depthwise_separable
        },
        'best_val_metrics': {
            'accuracy': trainer.best_val_acc,
            'f1': trainer.best_val_f1
        },
        'training_history': {
            'train_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
            'train_accs': trainer.train_accs,
            'val_accs': trainer.val_accs,
            'val_f1s': trainer.val_f1s
        }
    }
    
    torch.save(checkpoint, model_dir / "cnn_transformer_optimized_final.pt")
    
    # 保存为可部署格式（仅模型权重）
    torch.save(model.state_dict(), model_dir / "model_weights_only.pt")
    
    # 保存配置
    with open(model_dir / "config.json", 'w') as f:
        json.dump({
            'n_channels': config.n_channels,
            'window_len': config.window_samples,
            'seq_length': config.seq_length,
            'target_fs': config.target_fs,
            'window_sec': config.window_sec,
            'cnn_filters': config.cnn_filters,
            'cnn_kernel_sizes': config.cnn_kernel_sizes,
            'd_model': config.transformer_d_model,
            'nhead': config.transformer_nhead,
            'num_layers': config.transformer_num_layers,
            'dim_feedforward': config.transformer_dim_feedforward,
            'dropout': config.transformer_dropout,
            'use_focal_loss': config.use_focal_loss,
            'focal_gamma': config.focal_gamma,
            'focal_alpha': config.focal_alpha,
            'channel_attention_reduction': config.channel_attention_reduction,
            'use_positional_encoding': config.use_positional_encoding,
            'use_depthwise_separable': config.use_depthwise_separable,
            'class_names': ['非压力', '压力']
        }, f, indent=2)
    
    # 绘制混淆矩阵
    cm_fig = plot_confusion_matrix(
        val_metrics['confusion_matrix'],
        class_names=['非压力', '压力'],
        save_path=model_dir / "confusion_matrix.png"
    )
    
    # 绘制训练曲线
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    axes[0].plot(trainer.train_losses, label='Train Loss')
    axes[0].plot(trainer.val_losses, label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training and Validation Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(trainer.train_accs, label='Train Acc')
    axes[1].plot(trainer.val_accs, label='Val Acc')
    axes[1].plot(trainer.val_f1s, label='Val F1')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Training and Validation Metrics')
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(model_dir / "training_curves.png", dpi=150, bbox_inches='tight')
    
    # 保存最终结果
    results = {
        'final_metrics': {
            'accuracy': float(val_metrics['accuracy']),
            'f1_binary': float(val_metrics['f1_binary']),
            'f1_macro': float(val_metrics['f1_macro']),
            'precision': float(val_metrics['precision']),
            'recall': float(val_metrics['recall']),
            'specificity': float(val_metrics['specificity']),
            'mcc': float(val_metrics['mcc']),
            'auc': float(val_metrics['auc']),
            'confusion_matrix': val_metrics['confusion_matrix'].tolist()
        },
        'best_val_accuracy': float(trainer.best_val_acc),
        'best_val_f1': float(trainer.best_val_f1),
        'training_history': {
            'train_losses': [float(x) for x in trainer.train_losses],
            'val_losses': [float(x) for x in trainer.val_losses],
            'train_accs': [float(x) for x in trainer.train_accs],
            'val_accs': [float(x) for x in trainer.val_accs],
            'val_f1s': [float(x) for x in trainer.val_f1s]
        },
        'config': {
            'batch_size': config.batch_size,
            'learning_rate': config.learning_rate,
            'epochs': config.epochs,
            'use_amp': config.use_amp,
            'num_workers': config.num_workers
        },
        'evaluation_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(model_dir / "final_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n✅ 所有结果已保存到 {model_dir}")
    logger.info(f"最终模型: {model_dir / 'cnn_transformer_optimized_final.pt'}")
    logger.info(f"模型权重: {model_dir / 'model_weights_only.pt'}")
    logger.info(f"配置文件: {model_dir / 'config.json'}")
    logger.info(f"混淆矩阵: {model_dir / 'confusion_matrix.png'}")
    logger.info(f"训练曲线: {model_dir / 'training_curves.png'}")
    logger.info(f"TensorBoard日志: {log_dir}")
    logger.info("="*60)


if __name__ == "__main__":
    main()