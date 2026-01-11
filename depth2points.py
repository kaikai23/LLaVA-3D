import numpy as np
from tqdm import tqdm


def depth_to_pointcloud(depth, intrinsics, extrinsics, images, conf=None, conf_threshold=0.5):
    """
    从深度图生成点云
    
    Args:
        depth: 深度图 (N, H, W)
        intrinsics: 内参矩阵 (N, 3, 3)
        extrinsics: 外参矩阵 (N, 4, 4) - world to camera
        images: 图像 (N, H, W, 3) - 用于颜色
        conf: 置信度图 (N, H, W) - 可选
        conf_threshold: 置信度阈值
    
    Returns:
        points: 点云坐标 (M, 3)
        colors: 点云颜色 (M, 3)
    """
    N, H, W = depth.shape
    us, vs = np.meshgrid(np.arange(W), np.arange(H))
    ones = np.ones_like(us)
    pix = np.stack([us, vs, ones], axis=-1).reshape(-1, 3)  # (H*W, 3)
    
    points_all = []
    colors_all = []
    
    for i in tqdm(range(N)):
        d = depth[i]  # (H, W)
        valid = np.isfinite(d) & (d > 0)
        
        if conf is not None:
            valid &= conf[i] >= conf_threshold
        
        if not np.any(valid):
            continue
        
        d_flat = d.reshape(-1)
        vidx = np.flatnonzero(valid.reshape(-1))
        
        # 计算逆变换
        K_inv = np.linalg.inv(intrinsics[i])  # (3, 3)
        c2w = np.linalg.inv(extrinsics[i])  # (4, 4) - camera to world
        
        # 将像素坐标转换为相机坐标
        rays = K_inv @ pix[vidx].T  # (3, M)
        Xc = rays * d_flat[vidx][None, :]  # (3, M)
        Xc_h = np.vstack([Xc, np.ones((1, Xc.shape[1]))])  # (4, M)
        
        # 转换为世界坐标
        Xw = (c2w @ Xc_h)[:3].T.astype(np.float32)  # (M, 3)
        
        # 提取颜色
        cols = images[i].reshape(-1, 3)[vidx].astype(np.uint8)  # (M, 3)
        
        points_all.append(Xw)
        colors_all.append(cols)
    
    if len(points_all) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    
    return np.concatenate(points_all, 0), np.concatenate(colors_all, 0)