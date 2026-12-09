"""روش آموزشی نهان‌نگاری DCT با کوانتیزه‌سازی زوج/فرد مقاوم‌تر به گردکردن پیکسل‌ها.

این روش فقط برای نمایش مفهومی است و پیاده‌سازی استاندارد JSteg/F5 نیست.
"""
import numpy as np
from scipy.fftpack import dct, idct
from .utils import text_to_bits, bits_to_text

BLOCK = 8
COEFFICIENT = (4, 3)
QUANT_STEP = 16.0


def _dct2(block):
    return dct(dct(block.T, norm="ortho").T, norm="ortho")


def _idct2(block):
    return idct(idct(block.T, norm="ortho").T, norm="ortho")


def _blocks(image):
    h, w = image.shape
    return [(r, c) for r in range(0, h - BLOCK + 1, BLOCK)
            for c in range(0, w - BLOCK + 1, BLOCK)]


def block_dct(image: np.ndarray, secret_text: str) -> np.ndarray:
    """جاسازی پیام UTF-8 در ضرایب DCT تصویر خاکستری؛ ورودی باید دوبعدی باشد."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("روش DCT فقط تصویر خاکستری دوبعدی را می‌پذیرد.")
    h, w = img.shape
    bits = text_to_bits(secret_text)
    all_bits = [(len(bits) >> i) & 1 for i in range(31, -1, -1)] + bits
    positions = _blocks(img)
    if len(all_bits) > len(positions):
        raise ValueError("ظرفیت تصویر برای پیام در روش DCT کافی نیست.")

    stego = img.astype(np.float64).copy()
    for bit, (r, c) in zip(all_bits, positions):
        block = stego[r:r + BLOCK, c:c + BLOCK]
        coeffs = _dct2(block)
        y, x = COEFFICIENT
        q = int(np.rint(coeffs[y, x] / QUANT_STEP))
        # نزدیک‌ترین اندیس زوج/فرد؛ هر کلاس با فاصله 2*QUANT_STEP از دیگری جداست.
        if (q & 1) != bit:
            q += 1 if coeffs[y, x] >= q * QUANT_STEP else -1
        coeffs[y, x] = q * QUANT_STEP
        stego[r:r + BLOCK, c:c + BLOCK] = _idct2(coeffs)
    return np.clip(np.rint(stego), 0, 255).astype(np.uint8)


def extract_block_dct(image: np.ndarray) -> str:
    """استخراج پیام از تصویر سالمِ بدون فشرده‌سازی/تغییر اندازه."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("روش DCT فقط تصویر خاکستری دوبعدی را می‌پذیرد.")
    positions = _blocks(img)
    if len(positions) < 32:
        return ""
    bits = []
    for r, c in positions:
        coeff = _dct2(img[r:r + BLOCK, c:c + BLOCK].astype(np.float64))[COEFFICIENT]
        bits.append(int(np.rint(coeff / QUANT_STEP)) & 1)
        if len(bits) == 32:
            length = 0
            for bit in bits:
                length = (length << 1) | bit
            if 32 + length > len(positions):
                return ""
            break
    needed = 32 + length
    for r, c in positions[len(bits):needed]:
        coeff = _dct2(img[r:r + BLOCK, c:c + BLOCK].astype(np.float64))[COEFFICIENT]
        bits.append(int(np.rint(coeff / QUANT_STEP)) & 1)
    return bits_to_text(bits[32:needed])
