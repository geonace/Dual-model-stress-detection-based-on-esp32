#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import json
import time
import threading
import sqlite3
import logging
import asyncio
from datetime import datetime, timedelta
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional, Any
import argparse
import hashlib
import functools
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from bleak import BleakClient, BleakScanner
from flask import Flask, render_template, jsonify, request, send_file, session, redirect, url_for
from flask_cors import CORS
from flask_socketio import SocketIO, emit
import yaml
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import warnings

warnings.filterwarnings("ignore")

# ==================== 导入深度学习库 ====================
import torch
import torch.nn as nn
import torch.nn.functional as F

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ==================== 配置类 ====================

class Config:
    """配置管理类"""
    
    def __init__(self, config_file='config.yaml'):
        self.config_file = config_file
        self.load_config()
    
    def __getitem__(self, key):
        return getattr(self, key)
    
    def __setitem__(self, key, value):
        setattr(self, key, value)
    
    def load_config(self):
        """加载配置文件"""
        default_config = {
            'ble': {
                'device_name': 'StressMonitor',
                'nus_tx_uuid': '6E400003-B5F3-F393-E0A9-E50E24DCCA9E',
                'nus_rx_uuid': '6E400002-B5F3-F393-E0A9-E50E24DCCA9E',
                'nus_service_uuid': '6E400001-B5F3-F393-E0A9-E50E24DCCA9E',
                'reconnect_interval': 5,
                'scan_timeout': 15,
                'cached_address': None
            },
            'sampling': {
                'window_sec': 60,
                'stride_sec': 5,
                'infer_interval': 5,
                'seq_length': 10
            },
            'database': {
                'path': 'data/stress_monitor.db',
                'archive_path': 'data/archives',
                'retention_days': 30
            },
            'web': {
                'host': '0.0.0.0',
                'port': 5000,
                'debug': False,
                'secret_key': 'stress-monitor-secret-key-2024'
            },
            'alert': {
                'enabled': True,
                'min_duration_hours': 1.0,
                'reminder_interval_minutes': 30,
                'max_alerts_per_day': 10,
                'message_max_length': 50,
                'cooldown_minutes': 5,
                'stress_threshold': 0.5,
                'history_minutes': 1440
            },
            'auth': {
                'enabled': True,
                'users': {
                    'admin': '21232f297a57a5a743894a0e4a801fc3',
                    'user': 'ee11cbb19052e40b07aac0ca060c23ee'
                }
            },
            'model': {
                'model_path': 'C:/models_cnn_transformer_optimized/model_weights_only.pt',
                'config_path': 'C:/models_cnn_transformer_optimized/config.json',
                'device': 'cpu',
                'window_len': 3840,
                'seq_length': 10,
                'n_channels': 6
            }
        }
        
        if os.path.exists(self.config_file):
            with open(self.config_file, 'r', encoding='utf-8') as f:
                user_config = yaml.safe_load(f)
                self._merge_config(default_config, user_config)
        
        self.__dict__.update(default_config)
    
    def _merge_config(self, base, update):
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def save_config(self):
        """保存配置到文件（公开方法）"""
        try:
            config_dict = {}
            for key, value in self.__dict__.items():
                if not key.startswith('_') and key != 'config_file':
                    config_dict[key] = value
            with open(self.config_file, 'w', encoding='utf-8') as f:
                yaml.dump(config_dict, f, allow_unicode=True, default_flow_style=False)
            logger.info(f"配置已保存到: {self.config_file}")
        except Exception as e:
            logger.error(f"保存配置失败: {e}")


# ==================== CNN-Transformer 模型定义 ====================

class ChannelAttention(nn.Module):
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
        batch_size, n_modals, d_model = modal_features.shape
        concat_features = modal_features.view(batch_size, -1)
        weights = self.attention(concat_features)
        weights = weights.unsqueeze(-1)
        fused = (modal_features * weights).sum(dim=1)
        return fused, weights


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20):
        super().__init__()
        self.position_emb = nn.Embedding(max_len, d_model)
        self.register_buffer('position_ids', torch.arange(max_len))
        
    def forward(self, x):
        seq_len = x.size(1)
        position_ids = self.position_ids[:seq_len].unsqueeze(0)
        position_embeddings = self.position_emb(position_ids)
        return x + position_embeddings


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv1d(in_channels, in_channels, kernel_size, 
                                   stride=stride, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return x


class MultiModalCNNEncoder(nn.Module):
    def __init__(self, n_channels=6, window_len=3840, cnn_filters=[32, 64, 128],
                 cnn_kernel_sizes=[7, 5, 3], dropout=0.1, use_depthwise_separable=True):
        super().__init__()
        
        self.n_channels = n_channels
        self.cnn_filters = cnn_filters
        
        self.modal_encoders = nn.ModuleList()
        
        for channel_idx in range(n_channels):
            layers = []
            in_channels = 1
            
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
        
        self.cnn_out_channels = cnn_filters[-1]
        cnn_out_len = window_len
        for _ in range(len(cnn_filters)):
            cnn_out_len = cnn_out_len // 2
        self.cnn_out_len = cnn_out_len
        self.feature_dim = self.cnn_out_channels * self.cnn_out_len
    
    def forward(self, x):
        batch_seq, n_channels, window_len = x.shape
        modal_features = []
        
        for channel_idx in range(n_channels):
            modal_signal = x[:, channel_idx:channel_idx+1, :]
            encoded = self.modal_encoders[channel_idx](modal_signal)
            encoded_flat = encoded.view(batch_seq, -1)
            modal_features.append(encoded_flat)
        
        modal_features = torch.stack(modal_features, dim=1)
        return modal_features


class EndToEndCNNTransformer(nn.Module):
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
                 use_positional_encoding=True,
                 use_depthwise_separable=True):
        
        super().__init__()
        
        self.n_channels = n_channels
        self.window_len = window_len
        self.seq_len = seq_len
        self.d_model = d_model
        
        self.modal_cnn = MultiModalCNNEncoder(
            n_channels=n_channels,
            window_len=window_len,
            cnn_filters=cnn_filters,
            cnn_kernel_sizes=cnn_kernel_sizes,
            dropout=dropout,
            use_depthwise_separable=use_depthwise_separable
        )
        self.cnn_feature_dim = self.modal_cnn.feature_dim
        
        self.modal_attention = ModalAttention(n_modals=n_channels, d_model=d_model)
        self.feature_projection = nn.Linear(self.cnn_feature_dim, d_model)
        
        if use_positional_encoding:
            self.positional_encoding = PositionalEncoding(d_model=d_model, max_len=seq_len)
        else:
            self.positional_encoding = None
        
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
        
        self.classifier = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2)
        )
    
    def forward(self, x):
        batch_size, seq_len, n_channels, window_len = x.shape
        
        x_cnn = x.view(batch_size * seq_len, n_channels, window_len)
        modal_features = self.modal_cnn(x_cnn)
        projected = self.feature_projection(modal_features)
        fused_features, attention_weights = self.modal_attention(projected)
        seq_features = fused_features.view(batch_size, seq_len, self.d_model)
        
        if self.positional_encoding is not None:
            seq_features = self.positional_encoding(seq_features)
        
        transformer_out = self.transformer_encoder(seq_features)
        pooled = transformer_out.mean(dim=1)
        output = self.classifier(pooled)
        
        return output, attention_weights


# ==================== 压力预测器（CNN-Transformer） ====================

class StressPredictor:
    """压力预测器 - CNN-Transformer模型"""
    
    def __init__(self, config):
        self.config = config
        self.model = None
        self.device = config['model']['device']
        self.window_len = config['model']['window_len']
        self.seq_length = config['model']['seq_length']
        self.n_channels = config['model']['n_channels']
        
        # 数据缓冲区（用于实时预测）
        self.buffer_size = self.window_len * self.seq_length
        self.data_buffer = deque(maxlen=self.buffer_size)
        
        # 最后预测时间
        self.last_predict_time = 0
        self.min_predict_interval = 5  # 5秒间隔
        self._last_prob = 0.5
        
        # 加载模型
        self._load_model()
    
    def _load_model(self):
        """加载CNN-Transformer模型"""
        try:
            model_path = self.config['model']['model_path']
            config_path = self.config['model']['config_path']
            
            if not os.path.exists(model_path):
                logger.error(f"模型文件不存在: {model_path}")
                return
            
            # 加载配置
            if os.path.exists(config_path):
                with open(config_path, 'r') as f:
                    model_config = json.load(f)
            else:
                model_config = {
                    'n_channels': 6,
                    'window_len': 3840,
                    'seq_length': 10,
                    'cnn_filters': [32, 64, 128],
                    'cnn_kernel_sizes': [7, 5, 3],
                    'd_model': 256,
                    'nhead': 8,
                    'num_layers': 3,
                    'dim_feedforward': 512,
                    'dropout': 0.1,
                    'use_positional_encoding': True,
                    'use_depthwise_separable': True
                }
            
            # 创建模型
            self.model = EndToEndCNNTransformer(
                n_channels=model_config.get('n_channels', 6),
                window_len=model_config.get('window_len', 3840),
                seq_len=model_config.get('seq_length', 10),
                cnn_filters=model_config.get('cnn_filters', [32, 64, 128]),
                cnn_kernel_sizes=model_config.get('cnn_kernel_sizes', [7, 5, 3]),
                d_model=model_config.get('d_model', 256),
                nhead=model_config.get('nhead', 8),
                num_layers=model_config.get('num_layers', 3),
                dim_feedforward=model_config.get('dim_feedforward', 512),
                dropout=model_config.get('dropout', 0.1),
                use_positional_encoding=model_config.get('use_positional_encoding', True),
                use_depthwise_separable=model_config.get('use_depthwise_separable', True)
            )
            
            # 加载权重
            state_dict = torch.load(model_path, map_location=self.device)
            if 'model_state_dict' in state_dict:
                state_dict = state_dict['model_state_dict']
            self.model.load_state_dict(state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            
            # 更新配置中的参数
            self.window_len = model_config.get('window_len', 3840)
            self.seq_length = model_config.get('seq_length', 10)
            self.n_channels = model_config.get('n_channels', 6)
            self.buffer_size = self.window_len * self.seq_length
            
            logger.info(f"CNN-Transformer模型加载成功: {model_path}")
            logger.info(f"窗口长度: {self.window_len}, 序列长度: {self.seq_length}, 通道数: {self.n_channels}")
            
        except Exception as e:
            logger.error(f"加载CNN模型失败: {e}")
            self.model = None
    
    def update_buffer(self, data: Dict):
        """更新数据缓冲区"""
        # 构建6通道数据
        sample = np.zeros(self.n_channels)
        
        # PPG (BVP)
        if 'ppg_raw' in data:
            sample[0] = data['ppg_raw']
        elif 'ppg' in data:
            sample[0] = data['ppg']
        
        # EDA
        if 'eda' in data:
            sample[1] = data['eda']
        
        # TEMP
        if 'temp' in data:
            sample[2] = data['temp']
        
        # ACC X, Y, Z
        if 'ax' in data:
            sample[3] = data['ax']
            sample[4] = data['ay']
            sample[5] = data['az']
        
        self.data_buffer.append(sample)
    
    def _prepare_input(self) -> Optional[torch.Tensor]:
        """准备模型输入"""
        if len(self.data_buffer) < self.buffer_size:
            return None
        
        # 转换为numpy数组
        data = np.array(list(self.data_buffer))  # [buffer_size, n_channels]
        
        # 重塑为 [seq_length, n_channels, window_len]
        total_samples = len(data)
        seq_length = self.seq_length
        window_len = self.window_len
        
        if total_samples < seq_length * window_len:
            return None
        
        # 取最近的完整序列
        data = data[-seq_length * window_len:]
        
        # 重塑
        input_data = data.reshape(seq_length, window_len, self.n_channels)
        input_data = np.transpose(input_data, (0, 2, 1))  # [seq_length, n_channels, window_len]
        
        # 转换为tensor
        input_tensor = torch.FloatTensor(input_data).unsqueeze(0)  # [1, seq_length, n_channels, window_len]
        
        return input_tensor
    
    def predict(self, timestamp: datetime = None) -> float:
        """预测压力概率"""
        if self.model is None:
            return 0.5
        
        current_time = time.time()
        
        # 检查最小预测间隔
        if current_time - self.last_predict_time < self.min_predict_interval:
            return self._last_prob
        
        # 准备输入
        input_tensor = self._prepare_input()
        
        if input_tensor is None:
            logger.debug("缓冲区数据不足，等待更多数据...")
            return self._last_prob
        
        try:
            with torch.no_grad():
                input_tensor = input_tensor.to(self.device)
                output, _ = self.model(input_tensor)
                prob = F.softmax(output, dim=1)[0, 1].item()
            
            # 限制范围
            prob = np.clip(prob, 0.05, 0.95)
            
            self._last_prob = prob
            self.last_predict_time = current_time
            
            logger.debug(f"预测压力概率: {prob:.3f}")
            return prob
            
        except Exception as e:
            logger.error(f"预测失败: {e}")
            return self._last_prob
    
    def is_ready(self) -> bool:
        """检查模型是否就绪"""
        return self.model is not None and len(self.data_buffer) >= self.buffer_size


# ==================== 数据库管理 ====================

class DatabaseManager:
    def __init__(self, config):
        self.config = config
        self.db_path = config['database']['path']
        
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_database()
    
    def init_database(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # 实时数据表
        cursor.execute('''CREATE TABLE IF NOT EXISTS raw_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            source TEXT DEFAULT 'realtime',
            ppg_raw INTEGER,
            ax REAL, ay REAL, az REAL,
            eda REAL,
            temp REAL,
            valid BOOLEAN
        )''')
        
        # 预测结果表
        cursor.execute('''CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            window_start DATETIME,
            probability REAL,
            is_stress BOOLEAN,
            source TEXT DEFAULT 'realtime'
        )''')
        
        # 预警记录表
        cursor.execute('''CREATE TABLE IF NOT EXISTS stress_alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME,
            message TEXT,
            continuous_hours REAL,
            alert_count_today INTEGER
        )''')
        
        # 添加索引
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_raw_timestamp ON raw_data(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_timestamp ON predictions(timestamp)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_pred_source ON predictions(source)')
        
        conn.commit()
        conn.close()
        logger.info("数据库初始化完成")
    
    def insert_raw_data(self, data: Dict, source: str = 'realtime'):
        """插入原始数据"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO raw_data (timestamp, source, ppg_raw, ax, ay, az, eda, temp, valid)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            data['timestamp'].isoformat(),
            source,
            data.get('ppg_raw', data.get('ppg', 0)),
            data.get('ax', 0), data.get('ay', 0), data.get('az', 0),
            data.get('eda', 0),
            data.get('temp', 25),
            data.get('valid', True)
        ))
        conn.commit()
        conn.close()
    
    def insert_prediction(self, data: Dict, source: str = 'realtime'):
        """插入预测结果"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO predictions (timestamp, window_start, probability, is_stress, source)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            data['timestamp'].isoformat(),
            data['window_start'].isoformat(),
            data['probability'],
            data['is_stress'],
            source
        ))
        conn.commit()
        conn.close()
    
    def insert_offline_batch(self, records: List[Dict]):
        """批量插入离线历史数据"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for record in records:
            try:
                # 检查是否已存在（避免重复）
                cursor.execute('''
                    SELECT id FROM raw_data 
                    WHERE timestamp = ? AND source = 'offline'
                    LIMIT 1
                ''', (record['timestamp'].isoformat(),))
                
                if cursor.fetchone() is None:
                    cursor.execute('''
                        INSERT INTO raw_data (timestamp, source, ppg_raw, ax, ay, az, eda, temp, valid)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        record['timestamp'].isoformat(),
                        'offline',
                        record.get('ppg_raw', 0),
                        record.get('ax', 0), record.get('ay', 0), record.get('az', 0),
                        record.get('eda', 0),
                        record.get('temp', 25),
                        True
                    ))
                    
                    # 插入预测结果
                    if 'prediction' in record:
                        cursor.execute('''
                            INSERT INTO predictions (timestamp, window_start, probability, is_stress, source)
                            VALUES (?, ?, ?, ?, ?)
                        ''', (
                            record['timestamp'].isoformat(),
                            record['timestamp'].isoformat(),
                            record['prediction'],
                            record['prediction'] > 0.5,
                            'offline'
                        ))
            except Exception as e:
                logger.error(f"插入离线记录失败: {e}")
        
        conn.commit()
        conn.close()
        logger.info(f"批量插入 {len(records)} 条离线记录")
    
    def get_realtime_data(self, limit=100):
        conn = sqlite3.connect(self.db_path)
        
        df_raw = pd.read_sql_query('''
            SELECT timestamp, ppg_raw as ppg, eda, temp 
            FROM raw_data 
            WHERE source = 'realtime'
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', conn, params=[limit])
        
        df_pred = pd.read_sql_query('''
            SELECT timestamp, probability 
            FROM predictions 
            WHERE source = 'realtime'
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', conn, params=[limit])
        
        conn.close()
        
        return {
            'raw': df_raw.to_dict('records'),
            'predictions': df_pred.to_dict('records')
        }
    
    def get_all_predictions(self, limit=500):
        """获取所有预测（实时+离线）"""
        conn = sqlite3.connect(self.db_path)
        
        df = pd.read_sql_query('''
            SELECT timestamp, source, probability, is_stress
            FROM predictions 
            ORDER BY timestamp DESC 
            LIMIT ?
        ''', conn, params=[limit])
        
        conn.close()
        return df.to_dict('records')
    
    def get_alert_history(self, limit=50):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT timestamp, message, continuous_hours, alert_count_today
            FROM stress_alerts
            ORDER BY timestamp DESC
            LIMIT ?
        ''', (limit,))
        rows = cursor.fetchall()
        conn.close()
        
        return [{'timestamp': r[0], 'message': r[1], 'continuous_hours': r[2], 'alert_count_today': r[3]} for r in rows]
    
    def get_stats(self, days=7):
        conn = sqlite3.connect(self.db_path)
        start_date = datetime.now() - timedelta(days=days)
        
        df_daily = pd.read_sql_query('''
            SELECT 
                strftime('%Y-%m-%d', timestamp) as date,
                AVG(probability) as avg_stress,
                COUNT(*) as count,
                SUM(CASE WHEN is_stress = 1 THEN 1 ELSE 0 END) as stress_count
            FROM predictions
            WHERE timestamp > ?
            GROUP BY date
            ORDER BY date
        ''', conn, params=[start_date.isoformat()])
        
        df_hourly = pd.read_sql_query('''
            SELECT 
                strftime('%H', timestamp) as hour,
                AVG(probability) as avg_stress,
                COUNT(*) as count
            FROM predictions
            WHERE timestamp > ?
            GROUP BY hour
            ORDER BY hour
        ''', conn, params=[start_date.isoformat()])
        
        conn.close()
        
        total_readings = len(df_daily)
        avg_stress = df_daily['avg_stress'].mean() if not df_daily.empty else 0
        stress_days = len(df_daily[df_daily['avg_stress'] > 0.5]) if not df_daily.empty else 0
        
        return {
            'daily': df_daily.to_dict('records'),
            'hourly': df_hourly.to_dict('records'),
            'total_readings': total_readings,
            'avg_stress': avg_stress,
            'stress_days': stress_days
        }
    
    def get_all_data_for_export(self, days=7):
        """获取指定天数的所有数据用于导出"""
        conn = sqlite3.connect(self.db_path)
        start_date = datetime.now() - timedelta(days=days)
        
        # 获取原始数据
        df_raw = pd.read_sql_query('''
            SELECT timestamp, source, ppg_raw, ax, ay, az, eda, temp, valid
            FROM raw_data 
            WHERE timestamp > ?
            ORDER BY timestamp
        ''', conn, params=[start_date.isoformat()])
        
        # 获取预测数据
        df_pred = pd.read_sql_query('''
            SELECT timestamp, source, probability, is_stress
            FROM predictions 
            WHERE timestamp > ?
            ORDER BY timestamp
        ''', conn, params=[start_date.isoformat()])
        
        conn.close()
        return df_raw, df_pred


# ==================== 压力预警管理器 ====================

class StressAlertManager:
    def __init__(self, config, db_manager, ble_receiver):
        self.config = config
        self.alert_config = config['alert']
        self.db_manager = db_manager
        self.ble_receiver = ble_receiver
        self.stress_start_time = None
        self.last_alert_time = None
        self.alert_count_today = 0
        self.last_reset_date = datetime.now().date()
        
        # 存储连续压力分钟
        self.stressed_minutes = set()
    
    def update_stress_status(self, is_stress: bool, timestamp: datetime = None):
        """更新压力状态"""
        if timestamp is None:
            timestamp = datetime.now()
        
        current_date = timestamp.date()
        if current_date != self.last_reset_date:
            self.alert_count_today = 0
            self.last_reset_date = current_date
        
        minute_key = timestamp.replace(second=0, microsecond=0)
        
        if is_stress:
            self.stressed_minutes.add(minute_key)
            if self.stress_start_time is None:
                self.stress_start_time = timestamp
        else:
            if minute_key in self.stressed_minutes:
                self.stressed_minutes.remove(minute_key)
            if not self.stressed_minutes:
                self.stress_start_time = None
        
        # 检查连续压力
        self._check_continuous_stress(timestamp)
    
    def _calculate_continuous_minutes(self, current_time: datetime) -> int:
        """计算连续压力分钟数"""
        if not self.stressed_minutes:
            return 0
        
        current_minute = current_time.replace(second=0, microsecond=0)
        
        if current_minute not in self.stressed_minutes:
            return 0
        
        continuous = 0
        check_minute = current_minute
        
        while check_minute in self.stressed_minutes:
            continuous += 1
            check_minute -= timedelta(minutes=1)
        
        return continuous
    
    def _check_continuous_stress(self, current_time: datetime):
        """检查连续压力并触发预警"""
        if not self.alert_config.get('enabled', True):
            return
        
        if self.alert_count_today >= self.alert_config.get('max_alerts_per_day', 10):
            return
        
        continuous_minutes = self._calculate_continuous_minutes(current_time)
        continuous_hours = continuous_minutes / 60.0
        min_hours = self.alert_config.get('min_duration_hours', 1.0)
        
        if continuous_hours >= min_hours:
            if self._should_send_alert(current_time):
                self._send_stress_alert(continuous_hours, current_time)
                self.last_alert_time = current_time
    
    def _should_send_alert(self, current_time: datetime) -> bool:
        """判断是否应该发送预警"""
        if self.last_alert_time is None:
            return True
        
        cooldown_minutes = self.alert_config.get('cooldown_minutes', 5)
        elapsed_minutes = (current_time - self.last_alert_time).total_seconds() / 60
        
        return elapsed_minutes >= cooldown_minutes
    
    def _send_stress_alert(self, continuous_hours: float, current_time: datetime):
        """发送压力预警"""
        try:
            hours_rounded = round(continuous_hours, 1)
            max_length = self.alert_config.get('message_max_length', 50)
            message = f"Stress {hours_rounded}h, take a break"
            
            if len(message) > max_length:
                message = message[:max_length]
            
            # 通过BLE发送预警
            if self.ble_receiver and self.ble_receiver.connected:
                loop = self.ble_receiver.loop
                if loop is not None and not loop.is_closed():
                    asyncio.run_coroutine_threadsafe(
                        self._send_ble_alert(message),
                        loop
                    )
            
            logger.info(f"压力预警已发送: {message}")
            self.last_alert_time = current_time
            self.alert_count_today += 1
            self._save_alert_to_db(message, continuous_hours, current_time)
            
        except Exception as e:
            logger.error(f"发送压力预警失败: {e}")
    
    async def _send_ble_alert(self, message: str):
        """通过BLE发送预警消息"""
        try:
            if not self.ble_receiver or not self.ble_receiver.client:
                return
            
            loop = self.ble_receiver.loop
            if loop is None or loop.is_closed():
                return
            
            alert_data = {
                'type': 'stress_alert',
                'message': message,
                'timestamp': datetime.now().isoformat()
            }
            alert_json = json.dumps(alert_data) + '\n'
            
            await self.ble_receiver.client.write_gatt_char(
                self.ble_receiver.config['ble']['nus_rx_uuid'],
                alert_json.encode('utf-8')
            )
            logger.debug(f"BLE预警已发送: {message}")
        except Exception as e:
            logger.error(f"BLE发送预警失败: {e}")
    
    def _save_alert_to_db(self, message: str, continuous_hours: float, timestamp: datetime):
        """保存预警记录到数据库"""
        try:
            conn = sqlite3.connect(self.db_manager.db_path)
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO stress_alerts (timestamp, message, continuous_hours, alert_count_today)
                VALUES (?, ?, ?, ?)
            ''', (timestamp.isoformat(), message, continuous_hours, self.alert_count_today))
            conn.commit()
            conn.close()
        except Exception as e:
            logger.error(f"保存预警记录失败: {e}")
    
    def get_alert_stats(self) -> Dict[str, Any]:
        """获取预警统计信息"""
        continuous_minutes = self._calculate_continuous_minutes(datetime.now())
        continuous_hours = continuous_minutes / 60.0
        
        return {
            'alert_count_today': self.alert_count_today,
            'stress_start_time': self.stress_start_time.isoformat() if self.stress_start_time else None,
            'last_alert_time': self.last_alert_time.isoformat() if self.last_alert_time else None,
            'continuous_hours': continuous_hours,
            'continuous_minutes': continuous_minutes
        }


# ==================== BLE接收器 ====================

class BLEReceiver:
    def __init__(self, config, db_manager, stress_predictor, alert_manager):
        self.config = config
        self.db_manager = db_manager
        self.stress_predictor = stress_predictor
        self.alert_manager = alert_manager
        
        self.client = None
        self.line_buffer = ""
        self.running = False
        self.connected = False
        self.loop = None
        self.cached_address = config['ble'].get('cached_address', None)
        self.reconnect_attempts = 0
        
        # 最后发送预测值的时间
        self.last_prob_send_time = 0
        self.prob_send_interval = 5  # 5秒发送一次
    
    async def notification_handler(self, sender, data):
        self.line_buffer += data.decode('utf-8', errors='ignore')
        while '\n' in self.line_buffer:
            line, self.line_buffer = self.line_buffer.split('\n', 1)
            await self.process_packet(line.strip())
    
    async def process_packet(self, packet):
        try:
            data = json.loads(packet)
            timestamp = datetime.now()
            
            # 检查是否是历史数据
            if data.get('type') == 'history':
                await self.process_history_data(data, timestamp)
                return
            
            # 处理实时数据
            # 提取原始数据
            ppg_raw = data.get('ppg', 0)
            ax, ay, az = data.get('ax', 0), data.get('ay', 0), data.get('az', 0)
            eda_raw = float(data.get('eda', 0.0))
            temp_raw = data.get('temp', 25)
            valid = data.get('valid', True)
            
            logger.debug(f"收到实时数据 - PPG: {ppg_raw}, EDA: {eda_raw:.2f}")
            
            # 存储原始数据
            record = {
                'timestamp': timestamp,
                'ppg_raw': ppg_raw,
                'ax': ax,
                'ay': ay,
                'az': az,
                'eda': eda_raw,
                'temp': temp_raw,
                'valid': valid
            }
            self.db_manager.insert_raw_data(record, source='realtime')
            
            # 更新预测器缓冲区
            self.stress_predictor.update_buffer(record)
            
            # 预测压力概率
            probability = self.stress_predictor.predict(timestamp)
            
            # 发送预测结果到ESP32
            current_time = time.time()
            if self.connected and self.client and current_time - self.last_prob_send_time >= self.prob_send_interval:
                stress_msg = json.dumps({'stress': probability}) + '\n'
                try:
                    await self.client.write_gatt_char(
                        self.config['ble']['nus_rx_uuid'],
                        stress_msg.encode('utf-8')
                    )
                    self.last_prob_send_time = current_time
                    logger.debug(f"发送压力概率: {probability:.3f}")
                except Exception as e:
                    logger.error(f"发送压力概率失败: {e}")
            
            # 存储预测结果
            stress_threshold = self.config['alert']['stress_threshold']
            is_stress = probability > stress_threshold
            
            prediction_record = {
                'timestamp': timestamp,
                'window_start': timestamp - timedelta(seconds=60),
                'probability': probability,
                'is_stress': is_stress
            }
            self.db_manager.insert_prediction(prediction_record, source='realtime')
            
            # 更新压力预警
            if self.alert_manager:
                self.alert_manager.update_stress_status(is_stress, timestamp)
            
            logger.info(f"预测 - 压力概率: {probability:.3f}, 是否压力: {is_stress}")
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON解析失败: {e}, 原始数据: {packet}")
        except Exception as e:
            logger.error(f"数据包处理失败: {e}")
    
    async def process_history_data(self, data: Dict, timestamp: datetime):
        """处理历史数据"""
        try:
            history_data = data.get('data', '')
            count = data.get('count', 0)
            
            logger.info(f"收到历史数据，共 {count} 条记录")
            
            # 解析CSV数据
            records = []
            # 去除外层的 [ ] 和转义
            if history_data.startswith('[') and history_data.endswith(']'):
                history_data = history_data[1:-1]
            
            # 分割每条记录
            items = history_data.split('},{')
            
            for item in items:
                item = item.strip()
                if not item:
                    continue
                
                # 确保JSON格式正确
                if not item.startswith('{'):
                    item = '{' + item
                if not item.endswith('}'):
                    item = item + '}'
                
                try:
                    record_data = json.loads(item)
                    csv_line = record_data.get('data', '')
                    
                    # 解析CSV行: timestamp,hr,eda,temp,acc_mag,prediction
                    parts = csv_line.split(',')
                    if len(parts) >= 6:
                        record = {
                            'timestamp': datetime.fromtimestamp(float(parts[0]) / 1000) if parts[0].isdigit() else datetime.now(),
                            'ppg_raw': 0,  # 历史数据中没有PPG
                            'ax': 0, 'ay': 0, 'az': 0,
                            'eda': float(parts[2]) if len(parts) > 2 else 0,
                            'temp': float(parts[3]) if len(parts) > 3 else 25,
                            'prediction': float(parts[5]) if len(parts) > 5 else 0.5,
                            'valid': True
                        }
                        records.append(record)
                except json.JSONDecodeError:
                    continue
            
            # 批量插入数据库
            if records:
                self.db_manager.insert_offline_batch(records)
                logger.info(f"成功存储 {len(records)} 条历史数据")
            
            # 发送确认消息，通知ESP32清除SD卡中的历史数据
            if self.connected and self.client:
                clear_msg = json.dumps({'type': 'clear_history'}) + '\n'
                await self.client.write_gatt_char(
                    self.config['ble']['nus_rx_uuid'],
                    clear_msg.encode('utf-8')
                )
                logger.info("已发送 clear_history 确认")
                
        except Exception as e:
            logger.error(f"处理历史数据失败: {e}")
    
    async def run(self):
        self.running = True
        self.loop = asyncio.get_running_loop()
        self.reconnect_attempts = 0
        
        while self.running:
            try:
                device = None
                
                if self.cached_address:
                    logger.info(f"尝试使用缓存地址连接: {self.cached_address}")
                    device = await BleakScanner.find_device_by_address(self.cached_address)
                    if device is None:
                        logger.info("缓存地址无效，重新扫描")
                        self.cached_address = None
                
                if device is None:
                    logger.info(f"扫描设备: {self.config['ble']['device_name']}")
                    device = await BleakScanner.find_device_by_name(
                        self.config['ble']['device_name'],
                        timeout=min(5 + self.reconnect_attempts, 15)
                    )
                
                if device is None:
                    wait_time = min(1 + self.reconnect_attempts, 10)
                    logger.info(f"设备未找到，{wait_time}秒后重试...")
                    await asyncio.sleep(wait_time)
                    self.reconnect_attempts += 1
                    continue
                
                self.cached_address = device.address
                self.config['ble']['cached_address'] = device.address
                
                logger.info(f"连接到设备: {device.address}")
                async with BleakClient(device, timeout=15.0) as client:
                    self.client = client
                    self.connected = True
                    self.reconnect_attempts = 0
                    logger.info(f"已连接到 {device.address}")
                    
                    await client.start_notify(self.config['ble']['nus_tx_uuid'], self.notification_handler)
                    logger.info("已启动通知监听")
                    
                    while client.is_connected:
                        await asyncio.sleep(1)
                    
                    self.connected = False
                    logger.warning("连接断开，准备重连...")
                    
            except Exception as e:
                logger.error(f"BLE错误: {e}")
                self.connected = False
                wait_time = min(1 + self.reconnect_attempts, 10)
                await asyncio.sleep(wait_time)
                self.reconnect_attempts += 1
    
    def stop(self):
        self.running = False


# ==================== AI 对话管理 ====================

import requests

@dataclass
class ConversationSession:
    session_id: str
    created_at: datetime
    last_activity: datetime
    messages: List[Dict] = field(default_factory=list)


class AIManager:
    """AI对话管理器 - 支持SiliconFlow等API"""
    
    def __init__(self):
        self.sessions: Dict[str, ConversationSession] = {}
        self.config = {
            'api_key': '',
            'base_url': 'https://api.siliconflow.cn/v1/',
            'model': 'deepseek-ai/DeepSeek-R1-Distill-Qwen-7B'
        }
        self._load_config()
    
    def _load_config(self):
        """加载AI配置"""
        config_file = 'ai_config.json'
        if os.path.exists(config_file):
            try:
                with open(config_file, 'r', encoding='utf-8') as f:
                    saved = json.load(f)
                    self.config.update(saved)
                logger.info("AI配置已加载")
            except Exception as e:
                logger.error(f"加载AI配置失败: {e}")
    
    def _save_config(self):
        """保存AI配置"""
        config_file = 'ai_config.json'
        try:
            with open(config_file, 'w', encoding='utf-8') as f:
                json.dump(self.config, f, indent=2, ensure_ascii=False)
            logger.info("AI配置已保存")
        except Exception as e:
            logger.error(f"保存AI配置失败: {e}")
    
    def get_config(self) -> Dict:
        """获取AI配置（隐藏API Key）"""
        config_copy = self.config.copy()
        if config_copy.get('api_key'):
            key = config_copy['api_key']
            if len(key) > 8:
                config_copy['api_key'] = key[:4] + '***' + key[-4:]
        return config_copy
    
    def update_config(self, api_key: str = None, base_url: str = None, model: str = None) -> None:
        """更新AI配置"""
        if api_key is not None and api_key != '***':
            self.config['api_key'] = api_key
        if base_url is not None:
            self.config['base_url'] = base_url
        if model is not None:
            self.config['model'] = model
        self._save_config()
    
    def start_session(self) -> str:
        """开始新会话"""
        session_id = str(uuid.uuid4())[:8]
        self.sessions[session_id] = ConversationSession(
            session_id=session_id,
            created_at=datetime.now(),
            last_activity=datetime.now()
        )
        logger.info(f"开始新会话: {session_id}")
        return session_id
    
    def end_session(self, session_id: str) -> bool:
        """结束会话"""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"结束会话: {session_id}")
            return True
        return False
    
   async def chat(self, session_id: str, message: str, current_stress: float = None) -> str:
    """发送聊天消息，可选传入当前实时压力值"""
    
    # 获取实时压力值（如果没有传入）
    if current_stress is None and self.db_manager:
        conn = sqlite3.connect(self.db_manager.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            SELECT probability FROM predictions 
            WHERE source = 'realtime'
            ORDER BY timestamp DESC 
            LIMIT 1
        ''')
        row = cursor.fetchone()
        conn.close()
        current_stress = row[0] if row else 0.5
    
    # 获取压力趋势（最近1小时）
    if self.db_manager:
        conn = sqlite3.connect(self.db_manager.db_path)
        df_trend = pd.read_sql_query('''
            SELECT timestamp, probability
            FROM predictions 
            WHERE timestamp > datetime('now', '-1 hour')
            ORDER BY timestamp
        ''', conn)
        conn.close()
        
        if not df_trend.empty:
            trend = "increasing" if df_trend['probability'].iloc[-1] > df_trend['probability'].iloc[0] else "decreasing"
            trend_text = f"Stress trend over the last hour: {trend}"
        else:
            trend_text = "Insufficient data for trend analysis"
    
    # 构建包含实时数据的系统提示词
    system_prompt = f"""You are a stress analysis assistant. Current user stress level: {current_stress*100:.1f}%. {trend_text}
    
Provide warm, practical advice in English. Keep responses under 150 words."""
        
        # 构建消息列表
        messages = [
            {"role": "system", "content": system_prompt}
        ]
        # 添加最近10条对话历史
        for msg in session.messages[-10:]:
            messages.append(msg)
        
        # 调用API
        try:
            response = await self._call_api(messages)
            # 添加助手回复到历史
            session.messages.append({"role": "assistant", "content": response})
            return response
        except Exception as e:
            logger.error(f"AI对话失败: {e}")
            return f"抱歉，AI服务暂时不可用: {str(e)}"
    
    async def _call_api(self, messages: List[Dict]) -> str:
        """调用AI API"""
        if not self.config.get('api_key'):
            return "请先在设置中配置API Key。"
        
        url = self.config['base_url'].rstrip('/') + '/chat/completions'
        
        headers = {
            'Authorization': f'Bearer {self.config["api_key"]}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': self.config['model'],
            'messages': messages,
            'temperature': 0.7,
            'max_tokens': 500,
            'stream': False
        }
        
        # 使用asyncio.to_thread执行同步请求
        loop = asyncio.get_event_loop()
        response = await loop.run_in_executor(
            None, 
            lambda: requests.post(url, headers=headers, json=data, timeout=30)
        )
        
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            logger.error(f"API错误: {response.status_code} - {response.text}")
            raise Exception(f"API请求失败: {response.status_code}")


# ==================== Web应用 ====================

app = Flask(__name__)
app.config['SECRET_KEY'] = 'stress-monitor-secret-key-2024'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

config = None
db_manager = None
alert_manager = None
ble_receiver = None
stress_predictor = None
ai_manager = None


# ==================== 认证装饰器 ====================

def login_required(f):
    @functools.wraps(f)
    def decorated_function(*args, **kwargs):
        if config['auth']['enabled'] and not session.get('logged_in'):
            return redirect(url_for('login_page'))
        return f(*args, **kwargs)
    return decorated_function


# ==================== 路由 ====================

@app.route('/login')
def login_page():
    return render_template('login.html')


@app.route('/api/login', methods=['POST'])
def login():
    data = request.get_json()
    username = data.get('username', '')
    password = data.get('password', '')
    
    password_hash = hashlib.md5(password.encode()).hexdigest()
    
    users = config['auth']['users']
    if username in users and users[username] == password_hash:
        session['logged_in'] = True
        session['username'] = username
        return jsonify({'success': True})
    
    return jsonify({'success': False, 'error': '用户名或密码错误'})


@app.route('/api/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})


@app.route('/')
@login_required
def index():
    return render_template('index.html')


@app.route('/api/status', methods=['GET'])
def get_status():
    status = {
        'timestamp': datetime.now().isoformat(),
        'ble_connected': ble_receiver.connected if ble_receiver else False,
        'model_ready': stress_predictor.is_ready() if stress_predictor else False,
        'alert_enabled': config['alert']['enabled']
    }
    if alert_manager:
        status.update(alert_manager.get_alert_stats())
    return jsonify(status)


@app.route('/api/realtime', methods=['GET'])
def get_realtime():
    limit = request.args.get('limit', default=100, type=int)
    data = db_manager.get_realtime_data(limit) if db_manager else {'raw': [], 'predictions': []}
    return jsonify(data)


@app.route('/api/predictions', methods=['GET'])
def get_predictions():
    limit = request.args.get('limit', default=500, type=int)
    data = db_manager.get_all_predictions(limit) if db_manager else []
    return jsonify(data)


@app.route('/api/realtime/hourly', methods=['GET'])
def get_realtime_hourly():
    stats = db_manager.get_stats() if db_manager else {}
    hourly = stats.get('hourly', [])
    
    result = []
    for h in range(24):
        hour_str = f"{h:02d}"
        row = next((h for h in hourly if h.get('hour') == hour_str), None)
        if row:
            result.append({
                'hour': hour_str,
                'avg_stress': float(row['avg_stress']) * 100 if row['avg_stress'] else 0,
                'count': row['count']
            })
        else:
            result.append({'hour': hour_str, 'avg_stress': 0, 'count': 0})
    
    return jsonify(result)


@app.route('/api/realtime/daily', methods=['GET'])
def get_realtime_daily():
    days = request.args.get('days', default=7, type=int)
    stats = db_manager.get_stats(days) if db_manager else {}
    daily = stats.get('daily', [])
    
    result = []
    for row in daily:
        result.append({
            'date': row['date'],
            'avg_stress': float(row['avg_stress']) * 100 if row['avg_stress'] else 0,
            'count': row['count'],
            'stress_count': row['stress_count'],
            'stress_percentage': (row['stress_count'] / row['count'] * 100) if row['count'] > 0 else 0
        })
    
    return jsonify(result)


@app.route('/api/alert/config', methods=['GET', 'POST'])
def alert_config_endpoint():
    if request.method == 'GET':
        return jsonify(config['alert'])
    else:
        data = request.get_json()
        for key, value in data.items():
            if key in config['alert']:
                if key == 'min_duration_hours':
                    config['alert'][key] = max(0.5, min(12.0, float(value)))
                elif key == 'reminder_interval_minutes':
                    config['alert'][key] = max(5, min(120, int(value)))
                elif key == 'stress_threshold':
                    config['alert'][key] = max(0.1, min(0.9, float(value)))
                elif key == 'max_alerts_per_day':
                    config['alert'][key] = max(1, min(50, int(value)))
                elif key == 'message_max_length':
                    config['alert'][key] = max(10, min(100, int(value)))
                elif key == 'enabled':
                    config['alert'][key] = bool(value)
                else:
                    config['alert'][key] = value
        config.save_config()
        return jsonify({'success': True, 'message': '配置更新成功'})


@app.route('/api/alert/history', methods=['GET'])
def get_alert_history():
    if not db_manager:
        return jsonify([])
    limit = request.args.get('limit', default=50, type=int)
    return jsonify(db_manager.get_alert_history(limit))


@app.route('/api/plot/stress_trend', methods=['GET'])
def plot_stress_trend():
    days = request.args.get('days', default=7, type=int)
    stats = db_manager.get_stats(days) if db_manager else {}
    daily = stats.get('daily', [])
    
    if not daily:
        return jsonify({'error': '没有数据'}), 404
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    dates = [d['date'] for d in daily]
    values = [float(d['avg_stress']) * 100 for d in daily]
    
    ax.plot(dates, values, marker='o', linewidth=2, color='#FF6B4A')
    ax.axhline(y=50, color='orange', linestyle='--', label='阈值 (50%)')
    ax.set_xlabel('日期')
    ax.set_ylabel('压力概率 (%)')
    ax.set_title(f'压力趋势图 ({days}天)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png', dpi=100)
    img.seek(0)
    plt.close()
    
    img_base64 = base64.b64encode(img.getvalue()).decode('utf-8')
    return jsonify({'image': f'data:image/png;base64,{img_base64}'})


@app.route('/api/data/export', methods=['GET'])
def export_data():
    days = request.args.get('days', default=7, type=int)
    
    if not db_manager:
        return jsonify({'error': '数据库未初始化'}), 500
    
    df_raw, df_pred = db_manager.get_all_data_for_export(days)
    
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df_raw.to_excel(writer, sheet_name='Raw Data', index=False)
        df_pred.to_excel(writer, sheet_name='Predictions', index=False)
    
    output.seek(0)
    filename = f'stress_data_{datetime.now().strftime("%Y%m%d_%H%M%S")}.xlsx'
    return send_file(output, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                    as_attachment=True, download_name=filename)


# ==================== AI 路由 ====================

@app.route('/api/ai/config', methods=['GET', 'POST'])
@login_required
def ai_config():
    global ai_manager
    if ai_manager is None:
        ai_manager = AIManager()
    
    if request.method == 'GET':
        return jsonify(ai_manager.get_config())
    else:
        data = request.get_json()
        api_key = data.get('api_key', '')
        base_url = data.get('base_url', '')
        model = data.get('model', '')
        
        ai_manager.update_config(
            api_key=api_key if api_key else None,
            base_url=base_url if base_url else None,
            model=model if model else None
        )
        return jsonify({'success': True, 'message': 'AI配置已保存'})


@app.route('/api/ai/start', methods=['POST'])
@login_required
def ai_start():
    global ai_manager
    if ai_manager is None:
        ai_manager = AIManager()
    
    session_id = ai_manager.start_session()
    return jsonify({'success': True, 'session_id': session_id})


@app.route('/api/ai/chat', methods=['POST'])
@login_required
def ai_chat():
    global ai_manager
    if ai_manager is None:
        ai_manager = AIManager()
    
    data = request.get_json()
    session_id = data.get('session_id')
    message = data.get('message', '')
    
    if not session_id:
        return jsonify({'success': False, 'error': '会话ID不存在'})
    
    if not message:
        return jsonify({'success': False, 'error': '消息不能为空'})
    
    # 异步处理聊天
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        reply = loop.run_until_complete(ai_manager.chat(session_id, message))
        return jsonify({'success': True, 'reply': reply})
    except Exception as e:
        logger.error(f"AI聊天失败: {e}")
        return jsonify({'success': False, 'error': str(e)})
    finally:
        loop.close()


@app.route('/api/ai/end', methods=['POST'])
@login_required
def ai_end():
    global ai_manager
    if ai_manager is None:
        ai_manager = AIManager()
    
    data = request.get_json()
    session_id = data.get('session_id')
    
    if session_id:
        ai_manager.end_session(session_id)
    
    return jsonify({'success': True})


@socketio.on('connect')
def handle_connect():
    emit('connected', {'message': 'Connected to stress monitor'})


def background_data_thread():
    """后台数据推送线程"""
    while True:
        try:
            if db_manager:
                data = db_manager.get_realtime_data(limit=50)
                socketio.emit('realtime_data', data)
            
            if ble_receiver and alert_manager:
                status = {
                    'timestamp': datetime.now().isoformat(),
                    'ble_connected': ble_receiver.connected,
                    'model_ready': stress_predictor.is_ready() if stress_predictor else False,
                    'alert_enabled': config['alert']['enabled']
                }
                status.update(alert_manager.get_alert_stats())
                socketio.emit('system_status', status)
            
            time.sleep(2)
        except Exception as e:
            logger.error(f"数据推送线程错误: {e}")
            time.sleep(5)


# ==================== 主函数 ====================

def main():
    global config, db_manager, alert_manager, ble_receiver, stress_predictor, ai_manager
    
    parser = argparse.ArgumentParser(description='压力监测服务器')
    parser.add_argument('--config', type=str, default='config.yaml', help='配置文件路径')
    parser.add_argument('--no-auth', action='store_true', help='禁用用户验证')
    args = parser.parse_args()
    
    # 加载配置
    config = Config(args.config)
    
    if args.no_auth:
        config['auth']['enabled'] = False
    
    # 初始化数据库
    db_manager = DatabaseManager(config)
    
    # 初始化压力预测器
    stress_predictor = StressPredictor(config)
    
    # 初始化BLE接收器（先创建，后面设置alert_manager）
    ble_receiver = BLEReceiver(config, db_manager, stress_predictor, None)
    
    # 初始化压力预警管理器
    alert_manager = StressAlertManager(config, db_manager, ble_receiver)
    ble_receiver.alert_manager = alert_manager
    
    # 初始化AI管理器
    ai_manager = AIManager()
    
    # 启动BLE线程
    def run_ble():
        asyncio.run(ble_receiver.run())
    
    ble_thread = threading.Thread(target=run_ble, daemon=True)
    ble_thread.start()
    
    # 启动数据推送线程
    data_thread = threading.Thread(target=background_data_thread, daemon=True)
    data_thread.start()
    
    logger.info(f"启动Web服务器: {config['web']['host']}:{config['web']['port']}")
    socketio.run(
        app,
        host=config['web']['host'],
        port=config['web']['port'],
        debug=config['web']['debug'],
        allow_unsafe_werkzeug=True
    )


if __name__ == "__main__":
    main()
