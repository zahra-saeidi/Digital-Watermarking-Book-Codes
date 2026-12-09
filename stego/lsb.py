"""
پیاده‌سازی آموزشی روش LSB (Least Significant Bit) برای تصاویر خاکستری.
"""
import numpy as np
from .utils import text_to_bits, bits_to_text

def embed_lsb(image: np.ndarray, secret_text: str) -> np.ndarray:
    img = image.copy().astype(np.uint8)
    flat = img.flatten()
    
    # Add termination marker or length header (4 bytes for length in bits)
    bits = text_to_bits(secret_text)
    length_bits = [(len(bits) >> i) & 1 for i in range(31, -1, -1)]
    all_bits = length_bits + bits
    
    if len(all_bits) > len(flat):
        raise ValueError("طول پیام بیشتر از ظرفیت تصویر با روش LSB است.")
    
    for i in range(len(all_bits)):
        flat[i] = (flat[i] & ~1) | all_bits[i]
        
    return flat.reshape(img.shape)

def extract_lsb(image: np.ndarray) -> str:
    flat = image.flatten()
    
    # Read 32 bits for length
    length_bits = []
    for i in range(32):
        length_bits.append(flat[i] & 1)
        
    length = 0
    for b in length_bits:
        length = (length << 1) | b
        
    if 32 + length > len(flat):
        raise ValueError("طول پیام استخراج شده نامعتبر است.")
        
    secret_bits = []
    for i in range(32, 32 + length):
        secret_bits.append(flat[i] & 1)
        
    return bits_to_text(secret_bits)
