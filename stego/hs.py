"""
پیاده‌سازی آموزشی روش شیفت هیستوگرام (Histogram Shifting - HS) برای تصاویر خاکستری.
"""
import numpy as np
from .utils import text_to_bits, bits_to_text

def embed_hs(image: np.ndarray, secret_text: str, peak: int = 150, zero: int = 255) -> np.ndarray:
    img = image.copy().astype(np.int32)
    bits = text_to_bits(secret_text)
    length_bits = [(len(bits) >> i) & 1 for i in range(31, -1, -1)]
    all_bits = length_bits + bits
    
    flat = img.flatten()
    bit_idx = 0
    total_bits = len(all_bits)
    
    # Shift histogram between peak and zero
    for i in range(len(flat)):
        v = flat[i]
        if peak < v < zero:
            flat[i] = v + 1
        elif v == peak and bit_idx < total_bits:
            flat[i] = v + all_bits[bit_idx]
            bit_idx += 1
            
    return flat.reshape(img.shape).astype(np.uint8)

def extract_hs(image: np.ndarray, peak: int = 150, zero: int = 255) -> str:
    flat = image.flatten().astype(np.int32)
    extracted_bits = []
    length_bits = []
    
    for v in flat:
        if v == peak:
            extracted_bits.append(0)
        elif v == peak + 1:
            extracted_bits.append(1)
            
    # Now parse length and bits
    if len(extracted_bits) >= 32:
        length = 0
        for i in range(32):
            length = (length << 1) | extracted_bits[i]
        if 32 + length <= len(extracted_bits):
            return bits_to_text(extracted_bits[32:32+length])
    return ""
