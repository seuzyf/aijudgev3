from utils import read_device_settings
from review_preview import publish
from history_store import write_to_history
import cv2
import torch
from PIL import Image
from torchvision import transforms
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import math
import os
import xml.etree.ElementTree as ET
from PyQt5.QtWidgets import QApplication, QWidget
import time
import pandas as pd
import shutil
import logging
import numpy as np
import io
import pickle

logging.basicConfig(filename='check.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
name2label = {'NG': 0, 'OK': 1}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resize = 256  

# ================= CPU 性能全局优化设置 =================
optimal_threads = max(1, os.cpu_count() // 2)
torch.set_num_threads(optimal_threads)
logging.info(f"PyTorch CPU 计算线程数已优化为: {optimal_threads}")

# ================= 中高频语义特征提取器 (严格对齐训练端 f1+f2) =================
class FeatureExtractor(nn.Module):
    def __init__(self, weight_path):
        super(FeatureExtractor, self).__init__()
        self.backbone = models.wide_resnet50_2(weights=None)
        
        try:
            self.backbone.load_state_dict(torch.load(weight_path, map_location='cpu'))
            logging.info(f"成功加载特征提取骨干网络: {weight_path}")
        except Exception as e:
            logging.error(f"加载骨干网络失败，请检查路径: {e}")
            
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        self.stage0 = nn.Sequential(self.backbone.conv1, self.backbone.bn1, self.backbone.relu, self.backbone.maxpool)
        self.stage1 = self.backbone.layer1 
        self.stage2 = self.backbone.layer2 

    def forward(self, x):
        x = x.to(memory_format=torch.channels_last)
        with torch.inference_mode():
            x = self.stage0(x)
            f1 = self.stage1(x)    
            f2 = self.stage2(f1) 
            
            # 【对齐训练端】使用 f1 + f2 特征组合
            f2_up = F.interpolate(f2, size=f1.shape[2:], mode='bilinear', align_corners=False)
            feat = torch.cat([f1, f2_up], dim=1) 
            
            # 1x1 步长高频池化
            feat = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
            feat = F.normalize(feat, p=2, dim=1)
        return feat

# ================= 预处理修改 =================
tf = transforms.Compose([
    transforms.Resize((resize, resize)), 
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ================= 加载模型与记忆词典 =================
MODEL_WEIGHT_PATH = './model/yw.pth'
MEMORY_BANK_PATH = './model/yw.pkl'

model = FeatureExtractor(MODEL_WEIGHT_PATH).to(device)
model = model.to(memory_format=torch.channels_last)
model.eval()

gallery_tensor = None
try:
    with open(MEMORY_BANK_PATH, 'rb') as f:
        knn = pickle.load(f)
    logging.info(f"成功加载 PatchCore 记忆词典: {MEMORY_BANK_PATH}")
    
    # 强制将内存转换为连续格式，避免矩阵乘法跨内存页导致 CPU 变慢
    if hasattr(knn, '_fit_X'):
        gallery_tensor = torch.from_numpy(knn._fit_X).float().to(device).T.contiguous()
        logging.info(f"已构建高速矩阵检索域，特征维度: {gallery_tensor.shape}")
        
except Exception as e:
    logging.error(f"加载记忆词典失败，系统无法进行推演: {e}")

# ================= 【核心优化】连片滤波与熔断推演 =================
def fast_inference_with_early_stop(image_tensor, model, gallery_tensor, threshold):
    """
    单图流式推演：借助 PyTorch 的全矩阵并行运算，直接免去低效的 Python 切片循环。
    返回: (判定结果: "OK"/"NG", 最终得分, 耗时秒数)
    """
    t0 = time.perf_counter()
    with torch.inference_mode():
        # 1. 提取特征图并转为张量
        feats = model(image_tensor)
        _, C, H, W = feats.shape
        feats_flat = feats.contiguous().view(1, C, -1).permute(0, 2, 1).squeeze(0) 
        
        # 2. 一次性矩阵乘法 (摒弃 for 循环扫描，提速百倍)
        sim = torch.matmul(feats_flat, gallery_tensor) 
        
        # 取 Top-3 近邻平滑噪点
        topk_sim, _ = sim.topk(3, dim=1, largest=True)
        mean_sim = topk_sim.mean(dim=1)
        
        # 换算回异常距离
        patch_scores = torch.sqrt(torch.clamp(2.0 - 2.0 * mean_sim, min=0.0))
        dist_map = patch_scores.view(1, 1, H, W)
        
        # 3. 5x5 连片异物过滤 (杜绝单像素反光误杀)
        smoothed = F.avg_pool2d(dist_map, kernel_size=5, stride=1, padding=2)
        
        # 4. 判断熔断
        score = smoothed.max().item()
        if score >= threshold:
            t1 = time.perf_counter()
            return "NG", score, (t1 - t0)
                    
    t1 = time.perf_counter()
    return "OK", score, (t1 - t0)

# ================= 原有的辅助函数 =================


def read_threshold_from_config(config_path='config.txt'):
    threshold, collect, lag = read_device_settings(config_path, 0.5, with_lag=True)
    return max(0.0, min(1.0, threshold)), collect, lag


def copy_image_with_suffix(src_path, dest_folder, ngtype, result):
    base_name, ext = os.path.splitext(os.path.basename(src_path))
    ngtype_safe = str(ngtype).replace('/', '_')
    base_filename = f"{base_name}_{ngtype_safe}_{result}{ext}"
    dest_path = os.path.join(dest_folder, base_filename)
    counter = 1
    while os.path.exists(dest_path):
        new_filename = f"{base_name}_{ngtype_safe}_{result}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1
    shutil.copy(src_path, dest_path)
    logging.info(f"图片已归档复制到 {dest_path}")


# ================= 主流程控制 =================
def process_all_files(check, directory, xmlPath):
    logging.info(f"智能电动异物检测模块已启动，监控主路径: {directory}")
    logging.info(f"当前复判xml读取路径: {xmlPath}")
    
    parent_dir = os.path.dirname(directory)
    historyPath = os.path.join(parent_dir, 'history')
    okPath = os.path.join(historyPath, 'OK')
    ngPath = os.path.join(historyPath, 'NG')
    resPath = os.path.join(parent_dir, 'AI')
    
    os.makedirs(historyPath, exist_ok=True)
    os.makedirs(okPath, exist_ok=True)
    os.makedirs(ngPath, exist_ok=True)
    os.makedirs(resPath, exist_ok=True)
    
    processed_folders = set()

    while check:
        if not os.path.exists(directory):
            time.sleep(2)
            continue

        items = os.listdir(directory)
        folders = [item for item in items if os.path.isdir(os.path.join(directory, item))]
        pending_folders = [f for f in folders if f not in processed_folders and f not in ['history', 'AI', 'display']]

        if not pending_folders:
            time.sleep(2)
            continue

        current_folder_name = pending_folders[0]
        okrange_strictness, collect, lag = read_threshold_from_config()
        
        # 【判定基准线更新】匹配 f1+f2 训练空间指定的绝对得分基准
        base_threshold = 0.4351
        threshold_margin = 0.2
        patchcore_threshold = base_threshold + (0.5 - okrange_strictness) * threshold_margin
        
        logging.info(f"扫描到复判文件夹: {current_folder_name}，等待 {lag} 秒输出...")
        time.sleep(lag)
        
        checkPath = os.path.join(directory, current_folder_name) 
        checkPath_nested = os.path.join(checkPath, current_folder_name) 
        if os.path.exists(checkPath_nested) and os.path.isdir(checkPath_nested):
            checkPath = checkPath_nested

        imagePath = os.path.join(checkPath, 'NGPartImage')
        csv_files = [f for f in os.listdir(checkPath) if f.endswith(".csv")]
        
        if not csv_files:
            processed_folders.add(current_folder_name)
            continue

        for filename in csv_files:
            csvPath = os.path.join(checkPath, filename)
            try:
                with open(csvPath, 'rb') as f:
                    content_bytes = f.read()
                try:
                    decoded_content = content_bytes.decode('utf-8-sig')
                except UnicodeDecodeError:
                    decoded_content = content_bytes.decode('gbk', errors='ignore')
                df = pd.read_csv(io.StringIO(decoded_content))
            except Exception as e:
                logging.error(f"读取CSV文件 {csvPath} 失败: {e}")
                continue 
                
            logging.info(f"CSV读取成功，共 {len(df)} 行数据准备进行复判。")

            for index, row in df.iterrows():
                program_name = row.get('JOBNAME', '')   
                board_code = row.get('ARRAY_BARCODE', '')  
                ngtype = row.get('NG_NAME', '')         
                
                try:
                    file_name_part = f"{row.iloc[4]}@{row.iloc[7]}"  
                except IndexError:
                    file_name_part = f"{row.iloc[4]}" if len(row) > 4 else "unknown"

                suffix_list = [".jpg", ".JPG", "_AC.jpg", "_ac.jpg", "_AC.JPG", "_AC.png", ".png"]
                
                image_path = None
                for suffix in suffix_list:
                    temp_path = os.path.join(imagePath, f"{file_name_part}{suffix}")
                    if os.path.exists(temp_path):
                        image_path = temp_path
                        break
                        
                if not image_path:
                    df.at[index, 'FLAG'] = 'AING'
                    continue
                
                imgname = os.path.splitext(os.path.basename(image_path))[0]
                col_g_val = str(row.iloc[6]) if len(row) > 6 else ""
                
                is_target = col_g_val.lower().startswith('partcode')
                if is_target:
                    ngtype = col_g_val  
                    logging.info(f"开始推断图片 {imgname}, 类别:{ngtype}")
                    
                    preview_image = None
                    if gallery_tensor is None:
                        logging.error("严重错误：未加载特征词典矩阵，默认输出 AING")
                        checkresult, res = "AING", "NG"
                    else:
                        preview_image = Image.open(image_path).convert('RGB')
                        img = tf(preview_image).unsqueeze(0).to(device).to(memory_format=torch.channels_last)
                        
                        # 调用优化后的全局矩阵部署推演
                        result_label, anomaly_score, time_cost = fast_inference_with_early_stop(
                            img, model, gallery_tensor, patchcore_threshold
                        )
                        
                        time_ms = time_cost * 1000
                        if result_label == "OK":
                            checkresult, res = "AIOK", "OK"
                            logging.info(f"【判定 OK】 耗时: {time_ms:.1f}ms | 异常分: {anomaly_score:.4f} < 阈值: {patchcore_threshold:.4f} (严格度:{okrange_strictness})")
                        else:
                            checkresult, res = "AING", "NG"
                            logging.info(f"【判定 NG】 耗时: {time_ms:.1f}ms | 异常分: {anomaly_score:.4f} >= 阈值: {patchcore_threshold:.4f} (严格度:{okrange_strictness})")

                    write_to_history('Unknown', program_name, board_code, imgname, ngtype, res)
                    publish(image_path, checkresult, preview_image)
                    
                    if collect == 1:
                        dest_folder = ngPath if checkresult == "AING" else okPath
                        refid = row.get('REFID', '')        
                        copy_image_with_suffix(image_path, dest_folder, ngtype, refid)
                        
                    df.at[index, 'FLAG'] = checkresult
                else:
                    df.at[index, 'FLAG'] = "AING"

            try:
                df.to_csv(csvPath, index=False)
                shutil.copy(csvPath, resPath)
                shutil.copy(csvPath, historyPath)
                os.remove(csvPath)
                logging.info(f"CSV文件已保存并归档: {csvPath}")
            except Exception as e:
                logging.error(f"处理 CSV 归档时出错: {e}")

        processed_folders.add(current_folder_name)
        logging.info(f"文件夹 {current_folder_name} 的复判流程全部结束。")
    time.sleep(2)