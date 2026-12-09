"""پیاده‌سازی آموزشی روش PVD (Pixel Value Differencing) برای تصاویر خاکستری."""
import numpy as np
from .utils import text_to_bits, bits_to_text

# بازه‌های اختلاف PVD سنتی؛ هر بازه دارای عرضی برابر توان دو است.
RANGES = [(0, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 255)]
WIDTHS = [3, 3, 4, 5, 6, 7]


def get_range_index(diff):
    """شمارهٔ بازهٔ متناظر با قدر مطلق اختلاف دو پیکسل را برمی‌گرداند."""
    d = abs(int(diff))
    for idx, (low, high) in enumerate(RANGES):
        if low <= d <= high:
            return idx
    return len(RANGES) - 1


def _set_difference(p1, p2, target_difference):
    """دو مقدار ۸بیتی با اختلاف دقیق خواسته‌شده، نزدیک به زوج اصلی می‌سازد."""
    delta = target_difference - (p2 - p1)
    # p1' = p1-a و p2' = p2+(delta-a). بازهٔ a طوری انتخاب می‌شود که
    # هر دو مقدار در [0, 255] بمانند؛ بنابراین clipping اختلاف را خراب نمی‌کند.
    lower = max(p1 - 255, p2 + delta - 255)
    upper = min(p1, p2 + delta)
    if lower > upper:  # برای اختلاف هدف معتبر 8 بیتی نباید رخ دهد.
        raise ValueError("اختلاف هدف PVD قابل نمایش نیست.")
    a = min(max(int(np.floor(delta / 2)), lower), upper)
    return p1 - a, p2 + delta - a


def embed_pvd(image: np.ndarray, secret_text: str) -> np.ndarray:
    """پیام UTF-8 را در اختلاف جفت‌پیکسل‌ها جاسازی می‌کند.

    هر جفت همیشه به اندازهٔ کامل بازهٔ خودش بیت می‌گیرد. صفرهای افزوده در
    انتهای پیام با سربرگ ۳۲بیتی طول نادیده گرفته می‌شوند؛ این قرارداد باعث
    می‌شود استخراج‌کننده در انتهای پیام از مرز جفت‌ها خارج نشود.
    """
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("روش PVD فقط تصویر خاکستری دوبعدی را می‌پذیرد.")
    flat = img.astype(np.int32).reshape(-1).copy()
    pair_count = len(flat) // 2
    widths = [WIDTHS[get_range_index(flat[i + 1] - flat[i])]
              for i in range(0, pair_count * 2, 2)]

    payload = text_to_bits(secret_text)
    all_bits = [(len(payload) >> i) & 1 for i in range(31, -1, -1)] + payload
    capacity = sum(widths)
    if len(all_bits) > capacity:
        raise ValueError("طول پیام بیشتر از ظرفیت تصویر با روش PVD است.")
    all_bits.extend([0] * (capacity - len(all_bits)))

    bit_idx = 0
    for pair_index, i in enumerate(range(0, pair_count * 2, 2)):
        width = widths[pair_index]
        value = 0
        for bit in all_bits[bit_idx:bit_idx + width]:
            value = (value << 1) | bit
        bit_idx += width
        p1, p2 = int(flat[i]), int(flat[i + 1])
        original_diff = p2 - p1
        low, _ = RANGES[get_range_index(original_diff)]
        target = low + value
        if original_diff < 0:
            target = -target
        flat[i], flat[i + 1] = _set_difference(p1, p2, target)

    return flat.reshape(img.shape).astype(np.uint8)


def extract_pvd(image: np.ndarray) -> str:
    """پیام را از تصویر PVD سالم و بدون پردازش بعدی استخراج می‌کند."""
    img = np.asarray(image)
    if img.ndim != 2:
        raise ValueError("روش PVD فقط تصویر خاکستری دوبعدی را می‌پذیرد.")
    flat = img.astype(np.int32).reshape(-1)
    bits = []
    message_length = None

    for i in range(0, (len(flat) // 2) * 2, 2):
        diff = int(flat[i + 1] - flat[i])
        idx = get_range_index(diff)
        low, _ = RANGES[idx]
        width = WIDTHS[idx]
        value = abs(diff) - low
        bits.extend((value >> shift) & 1 for shift in range(width - 1, -1, -1))

        if message_length is None and len(bits) >= 32:
            message_length = 0
            for bit in bits[:32]:
                message_length = (message_length << 1) | bit
            if 32 + message_length > sum(WIDTHS[get_range_index(flat[j + 1] - flat[j])]
                                         for j in range(0, (len(flat) // 2) * 2, 2)):
                return ""
        if message_length is not None and len(bits) >= 32 + message_length:
            return bits_to_text(bits[32:32 + message_length])
    return ""
