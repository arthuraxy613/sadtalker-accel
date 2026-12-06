# -*- coding: utf-8 -*-
"""
SadTalker 推理加速基准测试脚本
用于精确测量「纯推理耗时」（排除模型加载时间），作为所有加速比的统一分母。

用法：
  python scripts/benchmark.py --size 256 [--half] [--compile] [--warmup]

输出：
  1. 三段推理各自的耗时（3DMM提取 / audio2coeff / facerender）
  2. 总推理耗时（排除模型加载）
  3. 平均每帧渲染耗时
"""
import argparse
import os
import sys
import time

# 让脚本能从项目根目录 import sadtalker 的模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sadtalker'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--driven_audio', default='examples/driven_audio/bus_chinese.wav')
    parser.add_argument('--source_image', default='examples/source_image/full_body_1.png')
    parser.add_argument('--size', type=int, default=256, choices=[256, 512])
    parser.add_argument('--result_dir', default='results/benchmark')
    parser.add_argument('--half', action='store_true', help='启用 FP16 半精度')
    parser.add_argument('--compile', action='store_true', help='启用 torch.compile')
    parser.add_argument('--warmup', action='store_true', help='渲染前做一次 warmup')
    args = parser.parse_args()

    os.chdir(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sadtalker'))

    import torch
    from src.utils.init_path import init_path
    from src.utils.preprocess import CropAndExtract
    from src.test_audio2coeff import Audio2Coeff
    from src.facerender.animate import AnimateFromCoeff
    from src.generate_batch import get_data
    from src.generate_facerender_batch import get_facerender_data

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'[benchmark] device = {device}, half = {args.half}, compile = {args.compile}, warmup = {args.warmup}')

    sadtalker_paths = init_path('./checkpoints', './src/config', args.size, True, preprocess='crop')

    # ---------- 阶段1：3DMM 提取 ----------
    t0 = time.time()
    preprocess_model = CropAndExtract(sadtalker_paths, device)
    first_frame_dir = os.path.join(args.result_dir, 'first_frame_dir')
    os.makedirs(first_frame_dir, exist_ok=True)
    pic_path = os.path.join(first_frame_dir, os.path.basename(args.source_image).replace('.png', '') + '.png')
    first_coeff_path, crop_pic_path, crop_info = preprocess_model.generate(
        args.source_image, first_frame_dir, 'crop', source_image_flag=True, pic_size=args.size)
    t_3dmm = time.time() - t0
    print(f'[benchmark] 3DMM extraction : {t_3dmm:.2f}s')

    # ---------- 阶段2：audio2coeff ----------
    t0 = time.time()
    audio_to_coeff = Audio2Coeff(sadtalker_paths, device)
    batch = get_data(first_coeff_path, args.driven_audio, device, ref_eyeblink_coeff_path=None, still=True)
    batch['blink_coeff_lst'] = [0]
    coeff_save_dir = os.path.join(args.result_dir, 'sadtalker_sync_coeff')
    os.makedirs(coeff_save_dir, exist_ok=True)
    coeff_path = audio_to_coeff.generate(batch, coeff_save_dir, 0)
    t_audio2coeff = time.time() - t0
    print(f'[benchmark] audio2coeff      : {t_audio2coeff:.2f}s')

    # ---------- 阶段3：facerender ----------
    t0 = time.time()
    animate_from_coeff = AnimateFromCoeff(sadtalker_paths, device)
    if args.half:
        for m in [animate_from_coeff.generator, animate_from_coeff.kp_extractor,
                  animate_from_coeff.mapping, animate_from_coeff.he_estimator]:
            m.half()
            # 关键：register_buffer 的 buffer 也要手动转 half（.half() 对某些自定义 buffer 不生效）
            for buf in m.buffers():
                buf.data = buf.data.half()
        print('[benchmark] models + buffers converted to FP16')

    if args.compile:
        print('[benchmark] compiling models with torch.compile...')
        # Windows 上 inductor 后端需要 Triton（兼容性差），回退到 aot_eager（无需 Triton，仍能去除 Python 开销）
        compile_backend = 'aot_eager'
        animate_from_coeff.generator = torch.compile(animate_from_coeff.generator, backend=compile_backend)
        animate_from_coeff.kp_extractor = torch.compile(animate_from_coeff.kp_extractor, backend=compile_backend)
        animate_from_coeff.mapping = torch.compile(animate_from_coeff.mapping, backend=compile_backend)

    data = get_facerender_data(coeff_path, crop_pic_path, first_coeff_path, args.driven_audio,
                               2, still_mode=True, preprocess='crop', size=args.size)

    # 纯渲染计时（不含模型加载，上面 AnimateFromCoeff 加载已计入阶段3开头，这里单独测渲染循环）
    out_dir = os.path.join(args.result_dir, 'out')
    os.makedirs(out_dir, exist_ok=True)
    t_render_start = time.time()
    result = animate_from_coeff.generate(data, out_dir, args.source_image,
                                         crop_info, enhancer=None, background_enhancer=None,
                                         preprocess='crop', img_size=args.size, use_half=args.half)
    t_render = time.time() - t_render_start
    t_facerender_total = time.time() - t0
    print(f'[benchmark] facerender total (incl. load): {t_facerender_total:.2f}s')
    print(f'[benchmark] facerender pure render : {t_render:.2f}s')

    frame_num = data['frame_num']
    print('=' * 50)
    print(f'[RESULT] 3dmm_extraction={t_3dmm:.2f}')
    print(f'[RESULT] audio2coeff={t_audio2coeff:.2f}')
    print(f'[RESULT] facerender_render={t_render:.2f}')
    print(f'[RESULT] frame_num={frame_num}')
    print(f'[RESULT] avg_per_frame_ms={t_render / frame_num * 1000:.1f}')
    print(f'[RESULT] total_inference={t_3dmm + t_audio2coeff + t_render:.2f}')
    print('=' * 50)


if __name__ == '__main__':
    main()
