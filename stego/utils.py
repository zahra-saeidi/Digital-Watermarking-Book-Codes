"""
ابزارهای مشترک برای تبدیل پیام به بیت و بالعکس، محاسبه سنجه‌های ارزیابی (PSNR، MSE) و توابع کمکی.
"""
import numpy as np
import math

def text_to_bits(text: str) -> list:
    bytes_data = text.encode('utf-8')
    bits = []
    for b in bytes_data:
        for i in range(7, -1, -1):
            bits.append((b >> i) & 1)
    return bits

def bits_to_text(bits: list) -> str:
    bytes_data = bytearray()
    for i in range(0, len(bits) - 7, 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bits[i + j]
        bytes_data.append(byte)
    try:
        return bytes_data.decode('utf-8', errors='ignore')
    except:
        return ""

def calculate_psnr(original: np.ndarray, stego: np.ndarray) -> float:
    mse = np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    MAX_I = 255.0
    return 20 * math.log10(MAX_I / math.sqrt(mse))

def calculate_mse(original: np.ndarray, stego: np.ndarray) -> float:
    return float(np.mean((original.astype(np.float64) - stego.astype(np.float64)) ** 2))
