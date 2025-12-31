import os
import argparse
import numpy as np
import tifffile
import shutil
from tqdm import tqdm

def get_args():
    parser = argparse.ArgumentParser(description="Filter cropped patches based on background fraction and signal intensity.")
    
    # 경로 (필수)
    parser.add_argument("--input_dir", type=str, default=r"C:\Users\admin\Desktop\cropped_image", help="Directory containing cropped patches.")
    parser.add_argument("--output_dir", type=str, default=r"C:\Users\admin\Desktop\cropped_image\Rejected_cropped_image", help="Directory to move REJECTED patches to.")
    
    # 1. 배경 필터링 (Background Fraction)
    # Raw 값 기준으로 500~1000 정도가 안전 (16bit 기준). Scaling 후라면 값 조절 필요.
    parser.add_argument("--bg_threshold", type=float, default=500.0, 
                        help="Pixel value threshold. Pixels below this are considered background.")
    parser.add_argument("--max_bg_fraction", type=float, default=0.70, 
                        help="Reject if background fraction is > 0.70 (70%).")
    
    # 2. 시그널 강도 필터링 (Top 5% Intensity Sum)
    # 상위 5% 픽셀들의 합이 이 값보다 작으면 '시그널 부족'으로 판단
    # 값은 실험적으로 찾아야 함 (예: 128*128*0.05 * 2000(밝기) ≈ 1,600,000)
    parser.add_argument("--min_signal_sum", type=float, default=8000.0, 
                        help="Reject if sum of top 5%% pixels (RGB combined) is below this.")
    
    # 옵션
    parser.add_argument("--use_scaling", action='store_true', 
                        help="If set, applies linear scaling (ignoring top 0.5%) before checking background. (NOT RECOMMENDED for patches)")
    
    return parser.parse_args()

def check_patch_quality(img, bg_thresh, max_bg_frac, min_signal_sum, use_scaling=False):
    """
    Returns: (is_rejected (bool), reason (str))
    """
    # 이미지 차원 확인 (H, W, C)
    if img.ndim == 2:
        img = img[..., np.newaxis]
    
    h, w, c = img.shape
    
    # --- Step 1: Background Fraction ---
    # Linear Scaling 옵션 (사용자 요청 시 적용)
    if use_scaling:
        processed_img = np.zeros_like(img, dtype=np.float32)
        for i in range(c):
            ch = img[..., i].astype(np.float32)
            robust_max = np.percentile(ch, 99.5)
            ch = np.clip(ch, 0, robust_max)
            if robust_max > 0:
                ch = (ch / robust_max) * 65535.0
            processed_img[..., i] = ch
    else:
        # Raw Data 사용 (권장)
        processed_img = img.astype(np.float32)

    # RGB 채널 합산 (채널 중 하나라도 밝으면 배경 아님)
    # 또는 평균 사용. 여기선 합산 사용.
    sum_img = np.sum(processed_img, axis=2)
    
    # 배경 픽셀 개수
    bg_mask = sum_img < bg_thresh
    bg_frac = np.sum(bg_mask) / bg_mask.size
    
    if bg_frac > max_bg_frac:
        return True, f"Background {bg_frac*100:.1f}% > {max_bg_frac*100}%"

    # --- Step 2: Signal Strength (Top 5%) ---
    # 각 채널별 상위 5% 픽셀 추출 및 합산
    top_5_percent_idx = int(h * w * 0.05)
    total_signal = 0
    
    for i in range(c):
        # 채널별로 1차원 배열로 펴서 정렬
        flat = img[..., i].flatten()
        # 오름차순 정렬 후 뒤에서부터(상위) 자르기
        sorted_pixels = np.sort(flat)
        top_pixels = sorted_pixels[-top_5_percent_idx:]
        total_signal += np.sum(top_pixels)
        
    if total_signal < min_signal_sum:
        return True, f"Weak Signal {total_signal:.0f} < {min_signal_sum}"
        
    return False, "Pass"

def run_patch_filtering(args):
    print("🚀 Starting Patch-level Quality Control...")
    print(f"   - Input: {args.input_dir}")
    
    # 통계용 변수
    stats = {"Total": 0, "Rejected": 0, "Passed": 0}
    
    # 모든 파일 탐색
    files_to_process = []
    for root, dirs, files in os.walk(args.input_dir):
        # 출력 폴더는 건너뛰기 (혹시 input 안에 output이 있을 경우)
        if os.path.abspath(args.output_dir) in os.path.abspath(root):
            continue
            
        for f in files:
            if f.lower().endswith(('.tif', '.tiff')):
                files_to_process.append(os.path.join(root, f))
    
    print(f"   - Found {len(files_to_process)} patches.")

    for file_path in tqdm(files_to_process, desc="Filtering Patches"):
        stats["Total"] += 1
        
        try:
            img = tifffile.imread(file_path)
            
            is_rejected, reason = check_patch_quality(
                img, 
                bg_thresh=args.bg_threshold,
                max_bg_frac=args.max_bg_fraction,
                min_signal_sum=args.min_signal_sum,
                use_scaling=args.use_scaling
            )
            
            if is_rejected:
                stats["Rejected"] += 1
                
                # 원본 폴더 구조 유지하며 이동
                rel_path = os.path.relpath(file_path, args.input_dir)
                dest_path = os.path.join(args.output_dir, rel_path)
                
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                shutil.move(file_path, dest_path)
                
            else:
                stats["Passed"] += 1
                
        except Exception as e:
            print(f"⚠️ Error reading {file_path}: {e}")

    print("\n" + "="*50)
    print("📊 Patch Filtering Summary")
    print("="*50)
    print(f"Total Patches:   {stats['Total']}")
    print(f"✅ Passed:       {stats['Passed']} ({(stats['Passed']/stats['Total'])*100:.1f}%)")
    print(f"❌ Rejected:     {stats['Rejected']} ({(stats['Rejected']/stats['Total'])*100:.1f}%)")
    print(f"📂 Rejected to:  {args.output_dir}")
    print("="*50)

if __name__ == "__main__":
    args = get_args()
    if not os.path.exists(args.input_dir):
        print("❌ Error: Input directory does not exist.")
    else:
        run_patch_filtering(args)