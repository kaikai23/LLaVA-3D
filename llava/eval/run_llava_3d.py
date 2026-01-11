import argparse
import torch
import numpy as np
import os
from pathlib import Path

from llava.constants import (
    IMAGE_TOKEN_INDEX,
    DEFAULT_IMAGE_TOKEN,
    DEFAULT_IM_START_TOKEN,
    DEFAULT_IM_END_TOKEN,
    IMAGE_PLACEHOLDER,
)
from llava.conversation import conv_templates, SeparatorStyle
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import (
    process_images,
    process_videos,
    tokenizer_special_token,
    get_model_name_from_path,
)

from PIL import Image

import requests
from PIL import Image
from io import BytesIO
import re
from tqdm import tqdm

# 导入点云生成函数
import sys
# 获取项目根目录（LLaVA-3D）
current_file = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_file)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from depth2points import depth_to_pointcloud

# 导入 trimesh 用于保存 GLB
import trimesh


def image_parser(args):
    out = args.image_file.split(args.sep)
    return out


def load_image(image_file):
    if image_file.startswith("http") or image_file.startswith("https"):
        response = requests.get(image_file)
        image = Image.open(BytesIO(response.content)).convert("RGB")
    else:
        image = Image.open(image_file).convert("RGB")
    return image


def load_images(image_files):
    out = []
    for image_file in image_files:
        image = load_image(image_file)
        out.append(image)
    return out


def eval_model(args):
    # Model
    disable_torch_init()

    torch_dtype = torch.float32
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
    elif args.precision == "fp16":
        torch_dtype = torch.half

    mode = None

    if args.video_path:
        print(f"Video path provided: {args.video_path}")
        mode = 'video'
    if args.image_file:
        print(f"Image file provided: {args.image_file}")
        mode = 'image'

    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, processor, context_len = load_pretrained_model(
        args.model_path, args.model_base, model_name, torch_dtype=torch_dtype
    )

    qs = args.query

    matches = re.search(r"\[([^\]]+)\]", qs)
    if matches:
        coord_list = [float(x) for x in matches.group(1).split(',')]
        coord_list = [round(coord, 3) for coord in coord_list[:3]]
        qs = re.sub(r"\[([^\]]+)\]", "<boxes>", qs)
        clicks = torch.tensor([coord_list])
    else:
        clicks = torch.zeros((0,3))

    image_token_se = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
    if IMAGE_PLACEHOLDER in qs:
        if model.config.mm_use_im_start_end:
            qs = re.sub(IMAGE_PLACEHOLDER, image_token_se, qs)
        else:
            qs = re.sub(IMAGE_PLACEHOLDER, DEFAULT_IMAGE_TOKEN, qs)
    else:
        if model.config.mm_use_im_start_end:
            qs = image_token_se + "\n" + qs
        else:
            qs = DEFAULT_IMAGE_TOKEN + "\n" + qs

    if "llama-2" in model_name.lower():
        conv_mode = "llava_llama_2"
    elif "mistral" in model_name.lower():
        conv_mode = "mistral_instruct"
    elif "v1.6-34b" in model_name.lower():
        conv_mode = "chatml_direct"
    elif "v1" in model_name.lower():
        conv_mode = "llava_v1"
    elif "3D" in model_name.lower():
        conv_mode = "llava_v1"
    elif "mpt" in model_name.lower():
        conv_mode = "mpt"
    else:
        conv_mode = "llava_v0"

    if args.conv_mode is not None and conv_mode != args.conv_mode:
        print(
            "[WARNING] the auto inferred conversation mode is {}, while `--conv-mode` is {}, using {}".format(
                conv_mode, args.conv_mode, args.conv_mode
            )
        )
    else:
        args.conv_mode = conv_mode

    conv = conv_templates[args.conv_mode].copy()
    conv.append_message(conv.roles[0], qs)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    if mode == 'image':
        image_files = image_parser(args)
        images = load_images(image_files)
        image_sizes = [x.size for x in images]
        images_tensor = process_images(
            images,
            processor['image'],
            model.config
        ).to(model.device, dtype=torch_dtype)
        depths_tensor = None
        poses_tensor = None
        intrinsics_tensor = None
        clicks_tensor = None

    if mode == 'video':
        videos_dict = process_videos(
            args.video_path,
            processor['video'],
            mode='random',
            device=model.device,
            text=args.query
        )
        images_tensor = videos_dict['images'].to(model.device, dtype=torch_dtype)
        depths_tensor = videos_dict['depths'].to(model.device, dtype=torch_dtype)
        poses_tensor = videos_dict['poses'].to(model.device, dtype=torch_dtype)
        intrinsics_tensor = videos_dict['intrinsics'].to(model.device, dtype=torch_dtype)
        clicks_tensor = clicks.to(model.device, dtype=torch.bfloat16)

    input_ids = (
        tokenizer_special_token(prompt, tokenizer, return_tensors="pt")
        .unsqueeze(0)
        .cuda()
    )

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids,
            images=images_tensor,
            depths=depths_tensor,
            poses=poses_tensor,
            intrinsics=intrinsics_tensor,
            clicks=clicks_tensor,
            image_sizes=None,
            do_sample=True if args.temperature > 0 else False,
            temperature=args.temperature,
            top_p=args.top_p,
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
            use_cache=True,
        )

    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
    print(outputs)
    
    # 提取边界框坐标并转换为 numpy 数组
    # 匹配方括号中的数字列表，例如 [0.030, -0.151, 0.510, 1.089, 2.221, 1.088]
    # 格式: [center_x, center_y, center_z, x_length, y_length, z_length]
    bbox_pattern = r'\[([^\]]+)\]'
    matches = re.findall(bbox_pattern, outputs)
    
    bbox_array = None
    for match in matches:
        # 提取所有数字（包括负数和小数）
        bbox_values = [float(x.strip()) for x in re.findall(r'-?\d+\.?\d*', match)]
        
        if len(bbox_values) == 6:
            bbox_array = np.array(bbox_values, dtype=np.float32)
            break
    
    if bbox_array is not None:
        print(f"\n提取的边界框 (6维, shape={bbox_array.shape}):")
        print(f"  [center_x, center_y, center_z, x_length, y_length, z_length]")
        print(f"  {bbox_array}")
    else:
        print("\n未找到有效的6维边界框坐标")
    
    # 如果是 video 模式，生成点云并保存 GLB 文件
    if mode == 'video':
        # 从 video_path 提取 scene_id
        scene_id = os.path.basename(os.path.normpath(args.video_path))
        
        # 从 query 中提取第8个单词到问号的内容
        # 例如: "What is the bounding box for the bed? Please output..."
        # 第8个单词是 "bed"（索引7），到问号为止
        words = args.query.split()
        if len(words) >= 8:
            # 找到第8个单词（索引7）到问号的位置
            query_part = ' '.join(words[7:])  # 从第8个单词开始
            # 提取到问号
            qs_match = re.search(r'^([^?]+)', query_part)
            if qs_match:
                qs = qs_match.group(1).strip().lower().replace(' ', '_')
            else:
                qs = '_'.join(words[7:10]).lower() if len(words) >= 10 else 'object'
        else:
            qs = 'object'
        
        # 创建输出目录
        output_dir = Path(f"output/{scene_id}/{qs}")
        output_dir.mkdir(parents=True, exist_ok=True)
        output_glb_path = output_dir / "scene_with_bbox.glb"
        
        print(f"\n生成点云并保存到: {output_glb_path}")
        
        # Tensor shapes 都是确定的:
        # images_tensor: (1, N, 3, H, W) - 这是归一化后的值，需要反归一化
        # depths_tensor: (1, N, H, W)
        # poses_tensor: (1, N, 4, 4)
        # intrinsics_tensor: (1, N, 4, 4)
        
        print("从 images_tensor 反归一化获取 RGB 颜色...")
        
        # 获取 CLIP 的归一化参数（从 processor 中获取实际使用的参数）
        video_processor = processor['video']
        clip_processor = video_processor.image_processor
        
        # CLIP 的预处理流程：pixel_value -> rescale (除以255) -> normalize ((x - mean) / std)
        # 所以 images_tensor 的值是: (pixel_value / 255 - mean) / std
        # 反归一化: pixel_value = ((images_tensor * std) + mean) * 255
        
        image_mean = np.array(clip_processor.image_mean)  # [0.48145466, 0.4578275, 0.40821073]
        image_std = np.array(clip_processor.image_std)    # [0.26862954, 0.26130258, 0.27577711]
        
        # 转换为 numpy 并处理第一个 batch (B=1)
        # images: (1, N, 3, H, W) -> (N, 3, H, W)
        images_normalized = images_tensor[0].cpu().float().numpy()  # (N, 3, H, W)
        
        # 将 (N, 3, H, W) 转换为 (N, H, W, 3) 以便进行逐通道的反归一化
        images_normalized = images_normalized.transpose(0, 2, 3, 1)  # (N, H, W, 3)
        
        # 反归一化: original_pixel = (normalized * std + mean) * 255
        # images_normalized 的 shape 是 (N, H, W, 3)，需要广播 mean 和 std
        images_np = (images_normalized * image_std + image_mean) * 255.0
        images_np = np.clip(images_np, 0, 255).astype(np.uint8)  # (N, H, W, 3)
        
        print(f"反归一化后的 RGB 图像 shape: {images_np.shape}, dtype: {images_np.dtype}, 值范围: [{images_np.min()}, {images_np.max()}]")
        
        # depths: (1, N, H, W) -> (N, H, W)
        depths_np = depths_tensor[0].cpu().float().numpy()  # (N, H, W)
        
        # poses: (1, N, 4, 4) -> (N, 4, 4) - 应该是 camera_to_world (已经经过 axis_align_matrix 转换)
        poses_np = poses_tensor[0].cpu().float().numpy()  # (N, 4, 4)
        
        # 获取 axis_align_matrix 并进行反向转换
        # poses_tensor 中的 poses 已经经过了 axis_align_matrix @ pose 的转换（在 video_processor 的 preprocess 中）
        # 需要在生成点云前反向转换：左乘 inv(axis_align_matrix)
        # 从 videos_dict 中获取 axis_align_matrix（只在点云生成环节使用）
        axis_align_matrix = videos_dict['axis_align_matrix'].cpu().float().numpy()  # (4, 4)
        
        # 对 poses 进行反向转换：左乘 axis_align_matrix 的逆
        axis_align_matrix_inv = np.linalg.inv(axis_align_matrix)  # (4, 4)
        # 对每个 pose 进行反向转换：inv(axis_align_matrix) @ pose
        # poses_np = np.array([axis_align_matrix_inv @ pose for pose in poses_np])  # (N, 4, 4)
        # print(f"已对 poses 进行 axis_align_matrix 反向转换 (左乘逆矩阵)")
        
        # intrinsics: (1, N, 4, 4) -> (N, 4, 4) -> 提取前 3x3 部分
        intrinsics_4x4 = intrinsics_tensor[0].cpu().float().numpy()  # (N, 4, 4)
        intrinsics_np = intrinsics_4x4[:, :3, :3]  # (N, 3, 3) - 提取前 3x3 内参矩阵
        
        # depth_to_pointcloud 需要 world_to_camera (extrinsics)，所以对 poses 取逆
        # poses 是 camera_to_world，取逆后得到 world_to_camera
        extrinsics_np = np.linalg.inv(poses_np)  # (N, 4, 4) - world to camera
        
        # 生成点云
        print("正在生成点云...")
        points, colors = depth_to_pointcloud(
            depth=depths_np,
            intrinsics=intrinsics_np,
            extrinsics=extrinsics_np,
            images=images_np
        )
        
        print(f"生成的点云包含 {len(points)} 个点")
        
        # 确保颜色格式正确：uint8, 范围 [0, 255], shape (N, 3) 或 (N, 4)
        if colors.dtype != np.uint8:
            colors = np.clip(colors, 0, 255).astype(np.uint8)
        if colors.shape[1] == 3:
            # 如果是 RGB，添加 alpha 通道以更好地在 GLB 中显示
            colors_with_alpha = np.column_stack([colors, np.full(len(colors), 255, dtype=np.uint8)])
        else:
            colors_with_alpha = colors
        
        # 创建点云 mesh，确保颜色被正确设置
        point_cloud = trimesh.PointCloud(vertices=points, colors=colors_with_alpha)
        
        # 验证点云有颜色信息
        if hasattr(point_cloud.visual, 'vertex_colors'):
            print(f"点云颜色信息: shape={point_cloud.visual.vertex_colors.shape}, dtype={point_cloud.visual.vertex_colors.dtype}")
        
        # 创建 AABB box mesh（如果找到了边界框）
        scene = trimesh.Scene([point_cloud])
        
        if bbox_array is not None:
            # 创建 AABB box 线框（线段）
            cx, cy, cz, lx, ly, lz = bbox_array
            box_center = np.array([cx, cy, cz])
            half_size = np.array([lx, ly, lz]) / 2.0
            
            # 计算 8 个顶点的坐标
            # 使用相对中心点的偏移
            offsets = np.array([
                [-1, -1, -1],  # 0: 左下后
                [ 1, -1, -1],  # 1: 右下后
                [-1,  1, -1],  # 2: 左上后
                [ 1,  1, -1],  # 3: 右上后
                [-1, -1,  1],  # 4: 左下前
                [ 1, -1,  1],  # 5: 右下前
                [-1,  1,  1],  # 6: 左上前
                [ 1,  1,  1],  # 7: 右上前
            ], dtype=np.float32)
            
            # 应用尺寸和中心点
            vertices = box_center + offsets * half_size
            
            # 定义 12 条边（每个立方体有 12 条边）
            edges = np.array([
                [0, 1], [1, 3], [3, 2], [2, 0],  # 后面（z=-1）
                [4, 5], [5, 7], [7, 6], [6, 4],  # 前面（z=1）
                [0, 4], [1, 5], [2, 6], [3, 7],  # 连接前后的边
            ], dtype=np.int32)
            
            # 创建线框：使用 Path3D 来创建线段集合
            # 收集所有唯一的顶点和边连接
            all_vertices = vertices.copy()  # 8 个顶点
            all_edges = edges.copy()  # 12 条边
            
            # 创建 Path3D 的 entities（线段实体）
            from trimesh.path.entities import Line
            line_entities = []
            for edge in all_edges:
                line_entity = Line(points=edge)
                line_entities.append(line_entity)
            
            # 创建 Path3D 对象
            from trimesh.path import Path3D
            box_wireframe = Path3D(entities=line_entities, vertices=all_vertices)
            
            # 设置颜色为红色，半透明（128 = 50% 透明度）
            # Path3D 的 colors 必须是 per-entity，为每条线段设置颜色
            num_edges = len(line_entities)
            box_wireframe.colors = np.tile([255, 0, 0, 128], (num_edges, 1)).astype(np.uint8)
            
            scene.add_geometry(box_wireframe, node_name='bbox')
        
        # 保存 GLB 文件
        scene.export(str(output_glb_path))
        print(f"✓ 已保存 GLB 文件到: {output_glb_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video-path", type=str, help="Path to the video file")
    group.add_argument("--image-file", type=str, help="Path to the image file")

    parser.add_argument("--model-path", type=str, default="facebook/opt-350m")
    parser.add_argument("--model-base", type=str, default=None)
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--conv-mode", type=str, default="llava_v1")
    parser.add_argument("--sep", type=str, default=",")
    parser.add_argument(
        "--precision",
        default="bf16",
        type=str,
        choices=["fp32", "bf16", "fp16"],
        help="precision for inference",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=None)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    eval_model(args)
