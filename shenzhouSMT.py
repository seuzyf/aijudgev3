from utils import read_device_settings
from review_preview import publish
from history_store import write_to_history
import torch
import os
import sys
from PIL import Image
from torchvision import transforms
import time
import logging
import shutil
import torch.nn as nn
import timm  # 新增：加载 ViT 模型

logging.basicConfig(filename='check.log', level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
name2label = {'NG': 0, 'OK': 1}
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
resize = 224

# ----- 历史记录写入（保持不变）-----


# ================== 预处理：与训练验证集完全一致 ==================
val_transform = transforms.Compose([
    transforms.Resize((resize, resize)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ================== 加载单一 ViT 模型 ==================
MODEL_PATH = './model/shenzhou_rc.pth'
model = None

try:
    model = timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=2)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    # 兼容两种保存格式：直接保存 state_dict 或包含 model_state_dict 的字典
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    logging.info(f"模型 {MODEL_PATH} 加载成功")
except Exception as e:
    logging.error(f"模型加载失败: {e}")
    sys.exit(1)

# ================== 读取阈值配置 ==================
def read_threshold_from_config(config_path='config.txt'):
    return read_device_settings(config_path, 0.9)


def copy_image_with_suffix(src_path, dest_folder, result, probability):
    prob_str = f"{probability:.4f}".replace('.', '_')
    base_name, ext = os.path.splitext(os.path.basename(src_path))
    base_filename = f"{base_name}_{result}_{prob_str}{ext}"
    dest_path = os.path.join(dest_folder, base_filename)
    counter = 1
    while os.path.exists(dest_path):
        new_filename = f"{base_name}_{result}_{prob_str}_{counter}{ext}"
        dest_path = os.path.join(dest_folder, new_filename)
        counter += 1
    shutil.copy(src_path, dest_path)
    logging.info(f"图片已复制到 {dest_path} (分类：{result}，概率：{probability:.4f})")

# ================== 主处理循环 ==================
def process_all_files(check, directory, resPath):
    image_extensions = ['.jpg', '.jpeg', '.png']
    imagePath = os.path.join(directory, '1')
    txtPath = os.path.join(directory, '3')
    distPath = os.path.join(directory, '4')
    collectPath = os.path.join(directory, '6')
    os.makedirs(os.path.join(collectPath, 'OK'), exist_ok=True)
    os.makedirs(os.path.join(collectPath, 'NG'), exist_ok=True)
    logging.info("标识文件扫描路径：%s", txtPath)
    logging.info("标识文件生成路径：%s", distPath)
    logging.info("结果文件扫描路径：%s", resPath)

    while check:
        for filename in os.listdir(txtPath):
            if filename.endswith(".txt"):
                ok_threshold, collect_enabled = read_threshold_from_config()
                txt_path = os.path.join(txtPath, filename)
                with open(txt_path, 'r') as file:
                    lines = file.readlines()
                    first_line = lines[0]
                    second_line = lines[1]
                    imagedir = os.path.join(imagePath, second_line)
                    image_dir = imagedir.replace("\n", "").replace("\r", "")
                    output_txt_path = os.path.join(resPath, filename)

                    if os.path.exists(image_dir):
                        logging.info("开始复判")
                        with open(output_txt_path, 'a') as file:
                            file.write(first_line)

                        for file_name in os.listdir(image_dir):
                            if any(file_name.lower().endswith(ext) for ext in image_extensions):
                                img_path = os.path.join(image_dir, file_name)
                                imgname = os.path.splitext(os.path.basename(img_path))[0]
                                logging.info("处理图片: %s", imgname)

                                # ===== 按首字母分类，只对 R 和 C 使用模型推理 =====
                                first_char = file_name[0].upper()
                                img = None
                                if first_char in ['R', 'C']:
                                    try:
                                        img = Image.open(img_path).convert('RGB')
                                        img_tensor = val_transform(img).unsqueeze(0).to(device)
                                        with torch.no_grad():
                                            outputs = model(img_tensor)
                                            probabilities = torch.softmax(outputs, dim=1)
                                            ng_prob = probabilities[:, 0].item()
                                            ok_prob = probabilities[:, 1].item()
                                        if ok_prob >= ok_threshold:
                                            result = "OK"
                                            prob = ok_prob
                                        else:
                                            result = "NG"
                                            prob = ng_prob
                                    except Exception as e:
                                        logging.error(f"推理失败 {img_path}: {e}")
                                        result = "NG"
                                        prob = 1.0
                                else:
                                    # 其他开头的图片直接判 NG
                                    logging.info(f"图片 '{file_name}' (首字母 '{first_char}') 不在 R/C 范围内，直接判定为 NG")
                                    result = "NG"
                                    prob = 1.0

                                # ----- 保存与记录 -----
                                publish(img_path, result, img)
                                with open(output_txt_path, 'a') as file:
                                    file.write(f"{file_name},{result}\n")
                                logging.info(f"图片 {file_name}，最终处理结果为: {result}")

                                if collect_enabled == 1:
                                    result_folder = os.path.join(collectPath, result)
                                    copy_image_with_suffix(img_path, result_folder, result, prob)

                                # 解析程序名和单板条码
                                parts = second_line.strip().rstrip('\\').split('\\')
                                if len(parts) >= 4:
                                    program_name = parts[1]
                                    last_part = parts[-1]
                                    segments = last_part.split('_')
                                    board_code = segments[1] if len(segments) >= 3 else "Unknown"
                                else:
                                    program_name = "Unknown"
                                    board_code = "Unknown"

                                # 提取缺陷类型
                                image_parts = file_name.split(",")
                                ngtype = image_parts[-1].split(".")[0] if len(image_parts) >= 3 else "Unknown"

                                try:
                                    write_to_history(
                                        task_order="Unknown",
                                        program_name=program_name,
                                        board_code=board_code,
                                        image_name=file_name,
                                        ngtype=ngtype,
                                        result=result
                                    )
                                except Exception as e:
                                    logging.error(f"写入历史记录异常: {e}", exc_info=True)

                        end_path = os.path.join(distPath, filename)
                        with open(end_path, 'w') as file:
                            file.write(first_line)

                logging.info("删除%s", txt_path)
                os.remove(txt_path)
                logging.info("复判完成，5秒后启动下次扫描")

        time.sleep(2)
