# Standalone V6 candidate transforms. GT is not an argument.
from pathlib import Path
import json
import sys
import numpy as np
import cv2
from skimage.color import rgb2lab, lab2rgb
sys.path.insert(0,str(Path(__file__).resolve().parent))
from same_v21 import same_v21
params = {'detail_blur_sigma': 1.3, 'tone_blur_sigma': 12.0, 'detail_gain': 0.45, 'detail_cap': 0.018, 'guide_dark_floor': 0.025, 'guide_dark_width': 0.12, 'contrast_floor': 0.065, 'tone_anchor': 0.55, 'tone_strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03}
d04 = {'clip_limit': 6.0, 'alpha': 1.0, 'contrast_min_weight': 0.3, 'gains': [12.0, 6.0, 0.5], 'noise_strength': 1.0, 'min_gain': 0.1, 'structure_gamma': 0.8, 'detail_mix': 0.25, 'fusion_mode': 'parallel', 'gamma': 0.95, 'sigmas': [0.7, 1.5, 3.0]}
detail_configs = {'Detail_pilot': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_raw_low': {'source': 'original_luminance', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_local_normalized': {'source': 'normalized_residual', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_v4_hf': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_fine_medium': {'source': 'input_guided', 'scale': 'fine+medium', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_fine_narrow': {'source': 'input_guided', 'scale': 'fine', 'sigma': 0.9, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_threshold_002': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.002, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_threshold_005': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.005, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_structure_008': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.008, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_structure_016': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.016, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_noise_006': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.006, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_noise_012': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.012, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_gain_015': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.15, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_gain_030': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.3, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_gain_065': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.65, 'align': True, 'soft': False, 'cap': 0.018}, 'Detail_no_alignment': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': False, 'soft': False, 'cap': 0.018}, 'Detail_soft_cap': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': True, 'cap': 0.018}, 'Detail_cap_009': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.009}, 'Detail_conservative': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.002, 'structure': 0.012, 'noise': 0.008, 'gain': 0.25, 'align': True, 'soft': True, 'cap': 0.012}, 'Detail_medium_conservative': {'source': 'input_guided', 'scale': 'fine+medium', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.01, 'noise': 0.01, 'gain': 0.3, 'align': True, 'soft': True, 'cap': 0.015}}
tone_configs = {'Tone_pilot': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_target_048': {'anchor': 0.48, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_target_062': {'anchor': 0.62, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_target_070': {'anchor': 0.7, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_contrast_low': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': -0.08, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_contrast_high': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.08, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_gamma_more': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.85, 'gamma_max': 1.03, 'gamma_shift': -0.04, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_gamma_less': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.035, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_local_low': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': -0.08, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_local_high': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.1, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_chroma_guard': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 0.94, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_shadow_highlight': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.25, 'highlight_compression': 0.35, 'order': 'tone_only'}, 'Tone_gentle': {'anchor': 0.55, 'strength': 0.28, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 1.5, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'Tone_tone_then_detail': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_then_detail'}, 'Tone_detail_then_tone': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'detail_then_tone'}, 'Tone_parallel': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'parallel'}}
detail_best = 'Detail_v4_hf'
tone_best = 'Tone_local_high'
refinement = {'detail_weight': 0.25, 'tone_weight': 0.25, 'cap': 0.008, 'fusion_floor': 0.15, 'fusion_scale': 0.55, 'guide_start': 0.035, 'guide_width': 0.13}
fusion_detail = {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.012, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}
shortlist = {'Detail_pilot': {'family': 'detail', 'config': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Detail_gain_065': {'family': 'detail', 'config': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.65, 'align': True, 'soft': False, 'cap': 0.018}}, 'Detail_v4_hf': {'family': 'detail', 'config': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Detail_noise_012': {'family': 'detail', 'config': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.012, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_pilot': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_local_high': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.1, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_contrast_low': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': -0.08, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_tone_then_detail': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_then_detail'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_detail_then_tone': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'detail_then_tone'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'Tone_parallel': {'family': 'tone', 'config': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.0, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'parallel'}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}, 'SAME_A': {'family': 'same', 'design': {'flow': 'V4 -> D04', 'inject': 'none', 'clahe': 'native', 'conversion': 'D04 Lab round trip'}, 'config': {'clip_limit': 6.0, 'alpha': 1.0, 'contrast_min_weight': 0.3, 'gains': [12.0, 6.0, 0.5], 'noise_strength': 1.0, 'min_gain': 0.1, 'structure_gamma': 0.8, 'detail_mix': 0.25, 'fusion_mode': 'parallel', 'gamma': 0.95, 'sigmas': [0.7, 1.5, 3.0]}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'tone': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.1, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'refinement': {'detail_weight': 0.25, 'tone_weight': 0.25, 'cap': 0.008, 'fusion_floor': 0.15, 'fusion_scale': 0.55, 'guide_start': 0.035, 'guide_width': 0.13}, 'fusion_detail': None}, 'SAME_D': {'family': 'same', 'design': {'flow': 'V4 -> parallel V6 detail+tone -> D04', 'inject': 'before CLAHE', 'clahe': 'may amplify injected residual', 'conversion': 'one combined V6 Lab round trip plus D04'}, 'config': {'clip_limit': 6.0, 'alpha': 1.0, 'contrast_min_weight': 0.3, 'gains': [12.0, 6.0, 0.5], 'noise_strength': 1.0, 'min_gain': 0.1, 'structure_gamma': 0.8, 'detail_mix': 0.25, 'fusion_mode': 'parallel', 'gamma': 0.95, 'sigmas': [0.7, 1.5, 3.0]}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'tone': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.1, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'refinement': {'detail_weight': 0.25, 'tone_weight': 0.25, 'cap': 0.008, 'fusion_floor': 0.15, 'fusion_scale': 0.55, 'guide_start': 0.035, 'guide_width': 0.13}, 'fusion_detail': None}, 'SAME_F': {'family': 'same', 'design': {'flow': 'V4 + confidence-weighted input detail -> D04', 'inject': 'before CLAHE; bounded reliability blend', 'clahe': 'may amplify remaining residual', 'conversion': 'one fusion Lab round trip plus D04'}, 'config': {'clip_limit': 6.0, 'alpha': 1.0, 'contrast_min_weight': 0.3, 'gains': [12.0, 6.0, 0.5], 'noise_strength': 1.0, 'min_gain': 0.1, 'structure_gamma': 0.8, 'detail_mix': 0.25, 'fusion_mode': 'parallel', 'gamma': 0.95, 'sigmas': [0.7, 1.5, 3.0]}, 'detail': {'source': 'v4_hf', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.0, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}, 'tone': {'anchor': 0.55, 'strength': 0.45, 'gamma_min': 0.9, 'gamma_max': 1.03, 'gamma_shift': 0.0, 'global_contrast': 0.0, 'local_contrast': 0.1, 'chroma': 1.0, 'protect': 2.0, 'shadow_compression': 0.0, 'highlight_compression': 0.0, 'order': 'tone_only'}, 'refinement': {'detail_weight': 0.25, 'tone_weight': 0.25, 'cap': 0.008, 'fusion_floor': 0.15, 'fusion_scale': 0.55, 'guide_start': 0.035, 'guide_width': 0.13}, 'fusion_detail': {'source': 'input_guided', 'scale': 'fine', 'sigma': 1.3, 'threshold': 0.0, 'structure': 0.0, 'noise': 0.012, 'gain': 0.45, 'align': True, 'soft': False, 'cap': 0.018}}}

def blur(channel, sigma):
    return cv2.GaussianBlur(channel, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT_101)


def lightness(rgb):
    return rgb2lab(rgb.astype(np.float32) / 255.0)


def with_lightness(lab, luma):
    changed = lab.copy()
    changed[..., 0] = np.clip(luma, 0, 1) * 100
    return np.rint(np.clip(lab2rgb(changed), 0, 1) * 255).astype(np.uint8)


def grad(x):
    return x[:-1,1:]-x[:-1,:-1], x[1:,:-1]-x[:-1,:-1]


def candidates(low_lab, v4_lab):
    guide = low_lab[..., 0] / 100
    v4 = v4_lab[..., 0] / 100
    guide_base = blur(guide, params['detail_blur_sigma'])
    base = blur(v4, params['detail_blur_sigma'])
    guide_detail = (guide-guide_base) / np.maximum(guide_base, params['contrast_floor'])
    v4_detail = v4-base
    reliable = np.clip((guide_base-params['guide_dark_floor'])/params['guide_dark_width'], 0, 1)
    already_present = np.maximum(0, np.sign(guide_detail)*v4_detail)
    aligned = (np.abs(v4_detail) < 0.005) | (guide_detail*v4_detail >= 0)
    needed = np.maximum(0, np.abs(guide_detail)*np.maximum(base, params['contrast_floor'])-already_present)
    detail = np.clip(np.sign(guide_detail)*params['detail_gain']*needed*reliable*aligned,
                     -params['detail_cap'],params['detail_cap'])
    smooth = blur(v4, params['tone_blur_sigma'])
    median = float(np.median(smooth))
    anchor = float(np.clip(median, 0.08, 0.9))
    input_darkness = float(np.clip(1-np.median(guide)/0.30, 0, 1))
    target = float(np.clip(anchor + 0.25*input_darkness*(params['tone_anchor']-anchor), 0.08, 0.9))
    gamma = float(np.clip(np.log(target)/np.log(anchor), params['gamma_min'],params['gamma_max']))
    # Adjust the smooth base while keeping high-frequency residual and protecting bright regions.
    tone = params['tone_strength'] * (smooth**gamma-smooth) * (1-smooth**2)
    return dict(V6_Detail=with_lightness(v4_lab,v4+detail), V6_Tone=with_lightness(v4_lab,v4+tone),
                V6_Detail_Tone=with_lightness(v4_lab,v4+tone+detail)), gamma


def detail_delta(low_lab,v4_lab,c):
    guide=low_lab[...,0]/100; v4_l=v4_lab[...,0]/100
    gb=blur(guide,c['sigma']); vb=blur(v4_l,c['sigma'])
    gh=guide-gb; vh=v4_l-vb
    if c['scale']=='fine+medium':
        gh=gh+0.5*(gb-blur(guide,3.0)); vh=vh+0.5*(vb-blur(v4_l,3.0))
    norm=gh/np.maximum(gb,params['contrast_floor'])
    rel=np.clip((gb-params['guide_dark_floor'])/params['guide_dark_width'],0,1)
    if c['source']=='original_luminance':
        signal=gh
    elif c['source']=='normalized_residual':
        signal=norm*np.maximum(vb,params['contrast_floor'])
    elif c['source']=='v4_hf':
        signal=vh
    else:
        supported=np.maximum(0,np.sign(norm)*vh)
        signal=np.sign(norm)*np.maximum(0,np.abs(norm)*np.maximum(vb,params['contrast_floor'])-supported)
    signal=np.sign(signal)*np.maximum(np.abs(signal)-c['threshold'],0)
    confidence=rel if c['source']!='v4_hf' else np.ones_like(rel)
    if c['structure']:
        dx,dy=grad(blur(guide,0.8))
        edge=np.pad(blur(np.hypot(dx,dy),1.5),((0,1),(0,1)),mode='edge')
        confidence=confidence*np.clip(edge/c['structure'],0,1)
    if c['noise']:
        noise=blur(np.abs(guide-blur(guide,0.7)),2.0)
        confidence=confidence*np.clip(1-noise/c['noise'],0,1)
    if c['align']:
        confidence=confidence*((np.abs(vh)<.005)|(gh*vh>=0))
    residual=c['gain']*signal*confidence
    cap=c['cap']
    if c['soft']:
        return cap*np.tanh(residual/cap)
    return np.clip(residual,-cap,cap)


def detail_rgb(low,v4,c):
    vl=lightness(v4)
    return with_lightness(vl,vl[...,0]/100+detail_delta(lightness(low),vl,c))


def tone_delta(low_lab,v4_lab,c):
    guide=low_lab[...,0]/100; v4=v4_lab[...,0]/100
    smooth=blur(v4,params['tone_blur_sigma'])
    pivot=float(np.clip(np.median(smooth),.08,.9))
    dark=float(np.clip(1-np.median(guide)/.30,0,1))
    target=float(np.clip(pivot+.25*dark*(c['anchor']-pivot),.08,.9))
    gamma=float(np.clip(np.log(target)/np.log(pivot)+c['gamma_shift'],c['gamma_min'],c['gamma_max']))
    weight=(1-smooth**c['protect'])*(1-c['shadow_compression']*(1-smooth)**4)*(1-c['highlight_compression']*smooth**4)
    return c['strength']*(smooth**gamma-smooth)*weight+c['global_contrast']*(smooth-pivot)*weight+c['local_contrast']*(v4-smooth)*weight


def tone_apply(low_lab,v4_lab,c):
    lab=v4_lab.copy()
    if c['chroma']!=1:
        saturation=np.hypot(lab[...,1],lab[...,2]); scale=1-(1-c['chroma'])*np.clip(saturation/70,0,1)
        lab[...,1:]*=scale[...,None]
    return with_lightness(lab,v4_lab[...,0]/100+tone_delta(low_lab,v4_lab,c))


def combined_rgb(low,v4,tone_c,detail_c):
    ll,vl=lightness(low),lightness(v4)
    order=tone_c['order']
    if order=='tone_only':
        return tone_apply(ll,vl,tone_c)
    if order=='tone_then_detail':
        return detail_rgb(low,tone_apply(ll,vl,tone_c),detail_c)
    if order=='detail_then_tone':
        return tone_apply(ll,lightness(detail_rgb(low,v4,detail_c)),tone_c)
    return with_lightness(vl,vl[...,0]/100+detail_delta(ll,vl,detail_c)+tone_delta(ll,vl,tone_c))


def detail_runner(name,low,v4,i):
    return detail_rgb(low,v4,detail_configs[name])


def tone_runner(name,low,v4,i):
    return combined_rgb(low,v4,tone_configs[name],detail_configs[detail_best])


def same_runner(name,low,v4,i):
    if name=='SAME_A':
        return same_v21(v4,**d04)
    dc=detail_configs[detail_best]; tc=tone_configs[tone_best]
    if name=='SAME_B':
        return same_v21(detail_rgb(low,v4,dc),**d04)
    if name=='SAME_C':
        return same_v21(combined_rgb(low,v4,tc,dc),**d04)
    if name=='SAME_D':
        return same_v21(combined_rgb(low,v4,{**tc,'order':'parallel'},dc),**d04)
    ll=lightness(low)
    if name=='SAME_E':
        lab=lightness(same_v21(v4,**d04))
        residual=refinement['detail_weight']*detail_delta(ll,lab,dc)+refinement['tone_weight']*tone_delta(ll,lab,tc)
        bounded=refinement['cap']*np.tanh(residual/refinement['cap'])
        return with_lightness(lab,lab[...,0]/100+bounded)
    if name=='SAME_F':
        lab=lightness(v4); g=ll[...,0]/100
        mask=np.clip((blur(g,1.3)-refinement['guide_start'])/refinement['guide_width'],0,1)
        weight=refinement['fusion_floor']+refinement['fusion_scale']*mask
        return same_v21(with_lightness(lab,lab[...,0]/100+weight*detail_delta(ll,lab,fusion_detail)),**d04)
    raise KeyError(name)


def render(name, low_rgb_u8, v4_rgb_u8):
    family=shortlist[name]['family']
    runner={'detail':detail_runner, 'tone':tone_runner, 'same':same_runner}[family]
    return runner(name,low_rgb_u8,v4_rgb_u8,None)
