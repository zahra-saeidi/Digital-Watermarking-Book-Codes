"""
پیاده‌سازی آموزشی روش توسعه تفاوت برگشت‌پذیر (Difference Expansion - DE) برای تصاویر خاکستری.
"""
import numpy as np
from .utils import text_to_bits, bits_to_text

def embed_de(image: np.ndarray, secret_text: str) -> np.ndarray:
    img = image.copy().astype(np.int32)
    h, w = img.shape
    bits = text_to_bits(secret_text)
    length_bits = [(len(bits) >> i) & 1 for i in range(31, -1, -1)]
    all_bits = length_bits + bits
    
    flat = img.reshape(-1)
    if len(flat) % 2 != 0:
        flat = np.append(flat, flat[-1])
        
    bit_idx = 0
    total_bits = len(all_bits)
    
    for i in range(0, len(flat) - 1, 2):
        if bit_idx >= total_bits:
            break
        x = flat[i]
        y = flat[i+1]
        
        l = (x + y) // 2
        h_diff = x - y
        
        # Expand difference and embed 1 bit if capacity allows
        if bit_idx < total_bits and -127 <= h_diff <= 127:
            b = all_bits[bit_idx]
            bit_idx += 1
            h_prime = 2 * h_diff + b
        else:
            h_prime = 2 * h_diff
            
        x_prime = l + (h_prime + 1) // 2
        y_prime = l - h_prime // 2
        
        flat[i] = np.clip(x_prime, 0, 255)
        flat[i+1] = np.clip(y_prime, 0, 255)
        
    return flat[:h*w].reshape((h, w)).astype(np.uint8)

def extract_de(image: np.ndarray) -> str:
    flat = image.flatten().astype(np.int32)
    if len(flat) % 2 != 0:
        flat = np.append(flat, flat[-1])
        
    extracted_bits = []
    length_bits = []
    
    for i in range(0, len(flat) - 1, 2):
        x = flat[i]
        y = flat[i+1]
        
        l = (x + y) // 2
        h_prime = x - y
        
        h_diff = h_prime // 2
        b = h_prime % 2
        
        extracted_bits.append(b)
        
        if len(extracted_bits) >= 32 and len(length_bits) == 0:
            length_bits = extracted_bits[:32]
            length = 0
            for bit in length_bits:
                length = (length << 1) | bit
            if len(extracted_bits) >= 32 + length:
                msg_bits = extracted_bits[32:32+length]
                return bits_to_text(msg_bits)
                
    length = 0
    for bit in length_bits[:32]:
        length = (length << 1) | bit
    if 32 + length <= len(extracted_bits):
        return bits_to_text(extracted_bits[32:32+length])
    return ""
